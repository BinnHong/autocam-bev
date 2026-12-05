"""E2E Autonomous Driving Trajectory Representations (Alpamayo / nuScenes / Generic BEV).

Supports:
1. Direct 2D/3D BEV trajectory waypoints:
   tau = {(x_i, y_i [, yaw_i])}_{i=1..N} in ISO-8855 Ego frame (+X forward, +Y left).
2. NVIDIA Alpamayo-R1 / Alpamayo-2 kinematic action rollouts:
   a = {(accel_i, curvature_i)}_{i=1..64} at dt = 0.1s (10 Hz, 6.4s horizon), integrated
   via exact midpoint unicycle/kinematic model.
3. Multi-modal candidate trajectory sets (e.g., minADE_6 reasoning rollouts with scores
   and Chain-of-Causation reasoning text).
4. Preset trajectory generators (straight, lane-change left/right, gentle curve, S-curve)
   for instant testing and interactive calibration inspection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import csv
import json
import math
import numpy as np


@dataclass
class Trajectory2D:
    """A 2D top-view (BEV) ego trajectory in ISO-8855 coordinates (+X forward, +Y left)."""

    xy: np.ndarray  # Shape (N, 2), meters [x_forward, y_left]
    yaw_rad: Optional[np.ndarray] = None  # Shape (N,), heading in radians (+CCW from +X)
    timestamps_s: Optional[np.ndarray] = None  # Shape (N,), seconds from current t=0
    label: str = "primary"
    probability: float = 1.0
    reasoning_trace: Optional[str] = None
    vehicle_width_m: float = 1.85
    preserve_yaw_on_densify: bool = False

    def __post_init__(self) -> None:
        arr = np.asarray(self.xy, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Expected trajectory xy of shape (N, >=2), got {arr.shape}")
        self.xy = arr[:, :2]
        n = self.xy.shape[0]

        if self.yaw_rad is None:
            self.yaw_rad = self._estimate_headings(self.xy)
        else:
            self.yaw_rad = np.asarray(self.yaw_rad, dtype=np.float64).reshape(n)

        if self.timestamps_s is None:
            self.timestamps_s = np.arange(1, n + 1, dtype=np.float64) * 0.1
        else:
            self.timestamps_s = np.asarray(self.timestamps_s, dtype=np.float64).reshape(n)

    @staticmethod
    def _estimate_headings(xy: np.ndarray) -> np.ndarray:
        n = xy.shape[0]
        if n == 0:
            return np.zeros((0,), dtype=np.float64)
        if n == 1:
            return np.array([math.atan2(xy[0, 1], max(xy[0, 0], 1e-6))], dtype=np.float64)
        diffs = np.zeros_like(xy)
        diffs[0] = xy[1] - xy[0]
        diffs[-1] = xy[-1] - xy[-2]
        if n > 2:
            diffs[1:-1] = xy[2:] - xy[:-2]
        return np.arctan2(diffs[:, 1], diffs[:, 0])

    def densify(self, step_m: float = 0.35) -> "Trajectory2D":
        """Arc-length resample trajectory for smooth perspective ribbon rendering."""
        if self.xy.shape[0] < 2:
            return self
        seg = np.diff(self.xy, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg_len)])
        total_len = float(s[-1])
        if total_len < step_m:
            return self
        num_samples = max(int(math.ceil(total_len / step_m)) + 1, 2)
        s_new = np.linspace(0.0, total_len, num_samples)
        x_new = np.interp(s_new, s, self.xy[:, 0])
        y_new = np.interp(s_new, s, self.xy[:, 1])
        t_new = np.interp(s_new, s, self.timestamps_s) if self.timestamps_s is not None else None
        xy_new = np.column_stack([x_new, y_new])
        yaw_new = (
            np.interp(s_new, s, np.unwrap(self.yaw_rad))
            if self.preserve_yaw_on_densify else self._estimate_headings(xy_new)
        )
        return Trajectory2D(
            xy=xy_new,
            yaw_rad=yaw_new,
            timestamps_s=t_new,
            label=self.label,
            probability=self.probability,
            reasoning_trace=self.reasoning_trace,
            vehicle_width_m=self.vehicle_width_m,
            preserve_yaw_on_densify=self.preserve_yaw_on_densify,
        )

    def corridor_boundaries(
        self, half_width_m: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute left and right ego-corridor boundaries (N, 2) in BEV coordinates."""
        hw = (self.vehicle_width_m * 0.5) if half_width_m is None else half_width_m
        yaw = self.yaw_rad if self.yaw_rad is not None else self._estimate_headings(self.xy)
        # Unit normal pointing Left (+Y when yaw=0): [-sin(yaw), cos(yaw)]
        normals_left = np.column_stack([-np.sin(yaw), np.cos(yaw)])
        left_xy = self.xy + hw * normals_left
        right_xy = self.xy - hw * normals_left
        return left_xy, right_xy

    @classmethod
    def from_alpamayo_actions(
        cls,
        actions_accel_curvature: Sequence[Sequence[float]],
        v0_mps: float = 11.0,
        dt_s: float = 0.1,
        x0_m: float = 0.0,
        y0_m: float = 0.0,
        yaw0_rad: float = 0.0,
        label: str = "alpamayo_action_rollout",
        probability: float = 1.0,
        reasoning_trace: Optional[str] = None,
    ) -> "Trajectory2D":
        """Convert Alpamayo action sequence {(a_i, k_i)}_{i=1..T} (10Hz default) to BEV (x, y, yaw).

        Matches Alpamayo-R1 / Alpamayo-2 kinematic rollout where a_i is longitudinal
        acceleration (m/s^2) and k_i is path curvature (1/m) at timestep i.
        """
        acts = np.asarray(actions_accel_curvature, dtype=np.float64)
        if acts.ndim != 2 or acts.shape[1] < 2:
            raise ValueError("Expected actions array of shape (T, 2) with [acceleration, curvature].")
        T = acts.shape[0]
        xy = np.zeros((T, 2), dtype=np.float64)
        yaws = np.zeros((T,), dtype=np.float64)
        ts = np.zeros((T,), dtype=np.float64)

        x, y, yaw, v = float(x0_m), float(y0_m), float(yaw0_rad), float(v0_mps)
        for i in range(T):
            accel, kappa = float(acts[i, 0]), float(acts[i, 1])
            v_next = max(0.0, v + accel * dt_s)
            v_mid = 0.5 * (v + v_next)
            ds = v_mid * dt_s
            dyaw = ds * kappa
            yaw_mid = yaw + 0.5 * dyaw
            x += ds * math.cos(yaw_mid)
            y += ds * math.sin(yaw_mid)
            yaw += dyaw
            v = v_next
            xy[i] = [x, y]
            yaws[i] = yaw
            ts[i] = (i + 1) * dt_s

        return cls(
            xy=xy,
            yaw_rad=yaws,
            timestamps_s=ts,
            label=label,
            probability=probability,
            reasoning_trace=reasoning_trace,
        )


def load_trajectories(
    source: Union[str, Path, Dict[str, Any], List[Any], np.ndarray],
    coord_convention: Literal["iso8855_x_fwd_y_left", "x_right_y_fwd"] = "iso8855_x_fwd_y_left",
) -> List[Trajectory2D]:
    """Load one or multiple E2E BEV trajectories from JSON, CSV, NPY, or Python dict/array."""
    if isinstance(source, np.ndarray):
        xy = _convert_coords(source, coord_convention)
        return [Trajectory2D(xy=xy)]

    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix == ".npy":
            arr = np.load(str(path))
            if arr.ndim == 3:
                return [
                    Trajectory2D(xy=_convert_coords(arr[k], coord_convention), label=f"candidate_{k}")
                    for k in range(arr.shape[0])
                ]
            return [Trajectory2D(xy=_convert_coords(arr, coord_convention))]
        if suffix == ".csv":
            rows: List[List[float]] = []
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row:
                        continue
                    try:
                        vals = [float(v) for v in row]
                        rows.append(vals)
                    except ValueError:
                        continue  # Skip header row
            arr = np.asarray(rows, dtype=np.float64)
            xy = _convert_coords(arr[:, :2], coord_convention)
            yaw = arr[:, 2] if arr.shape[1] >= 3 else None
            return [Trajectory2D(xy=xy, yaw_rad=yaw)]
        if suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return load_trajectories(data, coord_convention=coord_convention)
        raise ValueError(f"Unsupported trajectory file format: {path}")

    if isinstance(source, list):
        arr = np.asarray(source, dtype=np.float64)
        xy = _convert_coords(arr[:, :2], coord_convention)
        yaw = arr[:, 2] if arr.shape[1] >= 3 else None
        return [Trajectory2D(xy=xy, yaw_rad=yaw)]

    if isinstance(source, dict):
        conv = source.get("coord_convention", coord_convention)
        if "pred_trajectories" in source:
            from .integrations.alpamayo import load_nim_trajectories

            if conv != "iso8855_x_fwd_y_left":
                raise ValueError("Alpamayo NIM trajectories use ISO-8855 ego coordinates.")
            return load_nim_trajectories(source)
        if "trajectories" in source:
            out: List[Trajectory2D] = []
            for idx, item in enumerate(source["trajectories"]):
                if "actions" in item:
                    out.append(
                        Trajectory2D.from_alpamayo_actions(
                            item["actions"],
                            v0_mps=float(item.get("v0_mps", 11.0)),
                            dt_s=float(item.get("dt_s", 0.1)),
                            label=item.get("label", f"candidate_{idx}"),
                            probability=float(item.get("probability", 1.0)),
                            reasoning_trace=item.get("reasoning_trace"),
                        )
                    )
                else:
                    pts = np.asarray(item.get("waypoints", item.get("xy")), dtype=np.float64)
                    xy = _convert_coords(pts[:, :2], conv)
                    yaw = pts[:, 2] if pts.shape[1] >= 3 else item.get("yaw_rad")
                    out.append(
                        Trajectory2D(
                            xy=xy,
                            yaw_rad=yaw,
                            timestamps_s=item.get("timestamps_s"),
                            label=item.get("label", f"candidate_{idx}"),
                            probability=float(item.get("probability", 1.0)),
                            reasoning_trace=item.get("reasoning_trace"),
                            vehicle_width_m=float(item.get("vehicle_width_m", 1.85)),
                        )
                    )
            return out
        if "actions" in source:
            return [
                Trajectory2D.from_alpamayo_actions(
                    source["actions"],
                    v0_mps=float(source.get("v0_mps", 11.0)),
                    dt_s=float(source.get("dt_s", 0.1)),
                    label=source.get("label", "alpamayo_rollout"),
                    reasoning_trace=source.get("reasoning_trace"),
                )
            ]
        pts = np.asarray(source.get("waypoints", source.get("xy")), dtype=np.float64)
        xy = _convert_coords(pts[:, :2], conv)
        yaw = pts[:, 2] if pts.shape[1] >= 3 else source.get("yaw_rad")
        return [
            Trajectory2D(
                xy=xy,
                yaw_rad=yaw,
                timestamps_s=source.get("timestamps_s"),
                label=source.get("label", "primary"),
                probability=float(source.get("probability", 1.0)),
                reasoning_trace=source.get("reasoning_trace"),
            )
        ]

    raise TypeError(f"Unsupported trajectory input type: {type(source)}")


def _convert_coords(xy: np.ndarray, convention: str) -> np.ndarray:
    arr = np.asarray(xy, dtype=np.float64)
    if convention == "x_right_y_fwd":
        # Convert [x_right, y_fwd] -> ISO-8855 [X_fwd = y_fwd, Y_left = -x_right]
        return np.column_stack([arr[:, 1], -arr[:, 0]])
    return arr[:, :2]


def make_demo_alpamayo_trajectories(
    preset: Literal[
        "straight",
        "lane_change_left",
        "lane_change_right",
        "gentle_left_curve",
        "gentle_right_curve",
        "multimodal_highway",
        "multimodal_urban_curve",
    ] = "multimodal_highway",
    horizon_s: float = 6.4,
    dt_s: float = 0.1,
    speed_mps: float = 11.0,
) -> List[Trajectory2D]:
    """Generate realistic 64-step (6.4s @ 10Hz) Alpamayo-style ego trajectories."""
    steps = int(round(horizon_s / dt_s))
    t = np.arange(1, steps + 1, dtype=np.float64) * dt_s
    x = speed_mps * t

    if preset == "straight":
        y = np.zeros_like(x)
        return [
            Trajectory2D(
                xy=np.column_stack([x, y]),
                timestamps_s=t,
                label="keep_lane",
                probability=1.0,
                reasoning_trace="Ego lane is clear ahead; maintain steady cruising speed in current lane.",
            )
        ]

    if preset in ("lane_change_left", "lane_change_right"):
        sign = 1.0 if preset == "lane_change_left" else -1.0
        # Minimum-jerk quintic lateral profile over [0.5s, 4.8s] shifting 3.6m
        tau = np.clip((t - 0.4) / 4.4, 0.0, 1.0)
        y = sign * 3.6 * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
        direction = "left" if sign > 0 else "right"
        return [
            Trajectory2D(
                xy=np.column_stack([x, y]),
                timestamps_s=t,
                label=f"lane_change_{direction}",
                probability=1.0,
                reasoning_trace=f"Slower lead vehicle ahead; adjacent {direction} lane is open, executing smooth minimum-jerk lane change.",
            )
        ]

    if preset in ("gentle_left_curve", "gentle_right_curve"):
        kappa = 0.0045 if preset == "gentle_left_curve" else -0.0045
        actions = [[0.0, kappa] for _ in range(steps)]
        return [
            Trajectory2D.from_alpamayo_actions(
                actions,
                v0_mps=speed_mps,
                dt_s=dt_s,
                label=preset,
                probability=1.0,
                reasoning_trace="Following curved boulevard lane geometry at steady speed.",
            )
        ]

    if preset == "multimodal_urban_curve":
        # Primary: gentle left boulevard curve; Secondary: right lane branch
        prim = Trajectory2D.from_alpamayo_actions(
            [[-0.15, 0.0052] for _ in range(steps)],
            v0_mps=9.5,
            dt_s=dt_s,
            label="follow_boulevard_curve",
            probability=0.74,
            reasoning_trace="Road curves gently left past intersection; maintain center of current lane with slight deceleration.",
        )
        tau = np.clip((t - 0.6) / 4.6, 0.0, 1.0)
        alt_xy = prim.xy.copy()
        alt_xy[:, 1] -= 3.5 * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
        alt = Trajectory2D(
            xy=alt_xy,
            timestamps_s=t,
            label="merge_right_lane",
            probability=0.26,
            reasoning_trace="Alternative candidate: merge into right lane after clearing near-side vehicle.",
        )
        return [prim, alt]

    # Default: multimodal_highway (Primary keep lane + Left overtake candidate + Right exit candidate)
    y_keep = np.zeros_like(x)
    tau_l = np.clip((t - 0.5) / 4.5, 0.0, 1.0)
    y_left = 3.6 * (10 * tau_l**3 - 15 * tau_l**4 + 6 * tau_l**5)
    tau_r = np.clip((t - 0.8) / 4.5, 0.0, 1.0)
    y_right = -3.6 * (10 * tau_r**3 - 15 * tau_r**4 + 6 * tau_r**5)
    return [
        Trajectory2D(
            xy=np.column_stack([x, y_keep]),
            timestamps_s=t,
            label="keep_lane (selected)",
            probability=0.68,
            reasoning_trace="CoC: Lead vehicle maintains safe headway; stay centered in ego lane at 11.0 m/s.",
        ),
        Trajectory2D(
            xy=np.column_stack([x * 1.04, y_left]),
            timestamps_s=t,
            label="overtake_left",
            probability=0.22,
            reasoning_trace="CoC: Left lane unobstructed; optional overtake maneuver.",
        ),
        Trajectory2D(
            xy=np.column_stack([x * 0.94, y_right]),
            timestamps_s=t,
            label="change_right",
            probability=0.10,
            reasoning_trace="CoC: Right lane available with gentle deceleration.",
        ),
    ]
