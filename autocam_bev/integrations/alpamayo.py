"""Adapt NVIDIA Alpamayo NIM trajectory responses to flat-ground BEV."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..trajectory import Trajectory2D


def load_nim_trajectories(payload: dict[str, Any]) -> list[Trajectory2D]:
    """Read the canonical /v1/infer trajectory JSON in query-time ego coordinates."""
    if payload.get("task", "trajectory") != "trajectory":
        raise ValueError("Expected an Alpamayo NIM trajectory response.")
    xyz = np.asarray(payload["pred_trajectories"], dtype=np.float64)
    rotations = np.asarray(payload.get("pred_rotations"), dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[0] < 1 or xyz.shape[1:] != (64, 3):
        raise ValueError("Alpamayo pred_trajectories must have shape (samples, 64, 3).")
    count, points, _ = xyz.shape
    if rotations.shape != (count, points, 3, 3):
        raise ValueError("Alpamayo pred_rotations must match (samples, 64, 3, 3).")
    if not np.isfinite(xyz).all() or not np.isfinite(rotations).all():
        raise ValueError("Alpamayo translations and rotations must be finite.")
    if payload.get("num_samples", count) != count or payload.get("num_points", points) != points:
        raise ValueError("Alpamayo sample or point metadata disagrees with the arrays.")
    identity = np.swapaxes(rotations, -1, -2) @ rotations
    if not np.allclose(identity, np.eye(3), atol=5e-3) or not np.allclose(np.linalg.det(rotations), 1, atol=5e-3):
        raise ValueError("Alpamayo rotation matrices must be proper rotations.")
    interval = payload.get("time_step", 0.1)
    if not isinstance(interval, (int, float)) or isinstance(interval, bool) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("Alpamayo time_step must be finite and positive.")
    duration = payload.get("duration", points * interval)
    if not isinstance(duration, (int, float)) or not math.isfinite(duration) or not math.isclose(
        duration, points * interval, abs_tol=1e-5
    ):
        raise ValueError("Alpamayo duration disagrees with the waypoint timestamps.")
    yaw = np.arctan2(rotations[..., 1, 0], rotations[..., 0, 0])
    timestamps = np.arange(1, points + 1, dtype=np.float64) * interval
    metrics = payload.get("metrics") or {}
    texts = metrics.get("reasoning_texts") if isinstance(metrics, dict) else None
    if texts is None:
        texts = [payload.get("reasoning_text"), *([None] * (count - 1))]
    if not isinstance(texts, list) or len(texts) != count or any(t is not None and not isinstance(t, str) for t in texts):
        raise ValueError("Alpamayo reasoning texts must match the trajectory samples.")
    return [
        Trajectory2D(
            xy=xyz[index, :, :2],
            yaw_rad=yaw[index],
            timestamps_s=timestamps,
            reasoning_trace=texts[index],
            label=f"alpamayo_{index + 1}",
            probability=1.0 / count,
            preserve_yaw_on_densify=True,
        )
        for index in range(count)
    ]
