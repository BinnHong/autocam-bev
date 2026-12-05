"""Held-out frame calibration evaluation reporting Center vs. Edge reprojection errors separately."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .camera_model import CalibrationResult
from .calibration.observations import ObservedFrame, parse_observed_frames, points_to_xyz


@dataclass
class RegionReprojectionMetrics:
    """Pixel reprojection error statistics within a specific spatial image region."""

    num_points: int = 0
    mean_px: Optional[float] = None
    rmse_px: Optional[float] = None
    median_px: Optional[float] = None
    p95_px: Optional[float] = None
    mean_pct_width: Optional[float] = None
    max_px: Optional[float] = None


@dataclass
class HeldOutEvaluationReport:
    """Separate Center vs. Edge reprojection error report on frames NOT used for calibration."""

    mode: Literal["ground_truth_3d_2d", "self_supervised_bev_plumbline"]
    num_heldout_frames: int
    image_size: Tuple[int, int]  # (width, height)
    center_radius_ratio: float
    center: RegionReprojectionMetrics
    edge: RegionReprojectionMetrics
    overall: RegionReprojectionMetrics
    edge_to_center_ratio: Optional[float] = None
    per_frame: List[Dict[str, Any]] = field(default_factory=list)
    reference_type: Optional[str] = None
    longitudinal_origin_aligned: Optional[bool] = None
    coverage: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        report = {
            "mode": self.mode,
            "num_heldout_frames": self.num_heldout_frames,
            "image_width": self.image_size[0],
            "image_height": self.image_size[1],
            "center_radius_ratio": self.center_radius_ratio,
            "center_region": asdict(self.center),
            "edge_region": asdict(self.edge),
            "overall": asdict(self.overall),
            "edge_to_center_ratio": self.edge_to_center_ratio,
            "per_frame": self.per_frame,
        }
        for name in ("reference_type", "longitudinal_origin_aligned", "coverage"):
            value = getattr(self, name)
            if value is not None:
                report[name] = value
        return report

    def format_summary_lines(self) -> List[str]:
        def _fmt(m: RegionReprojectionMetrics) -> str:
            if m.num_points == 0 or m.mean_px is None:
                return "N/A (0 pts)"
            return (
                f"mean={m.mean_px:.2f}px ({m.mean_pct_width:.2f}%W) | "
                f"RMSE={m.rmse_px:.2f}px | p95={m.p95_px:.2f}px  [n={m.num_points}]"
            )

        lines = [
            f"  Held-Out Eval   : {self.num_heldout_frames} unused frame(s) ({self.mode}, r_split={self.center_radius_ratio:.2f} half-diag)",
            f"    - Center (중앙)   : {_fmt(self.center)}",
            f"    - Edge (가장자리) : {_fmt(self.edge)}",
            f"    - Overall (전체)  : {_fmt(self.overall)}",
        ]
        if self.coverage is not None and "reference_points" in self.coverage:
            lines.append(
                f"    - Valid projections: {self.coverage['valid_projections']}/"
                f"{self.coverage['reference_points']} reference points "
                f"({self.coverage['in_frame_predictions']} inside image)"
            )
        return lines


def _compute_region_metrics(errors_px: np.ndarray, width: int) -> RegionReprojectionMetrics:
    if errors_px.size == 0:
        return RegionReprojectionMetrics(num_points=0)
    e = np.asarray(errors_px, dtype=np.float64)
    mean_v = float(np.mean(e))
    rmse_v = float(np.sqrt(np.mean(e * e)))
    med_v = float(np.median(e))
    p95_v = float(np.percentile(e, 95))
    return RegionReprojectionMetrics(
        num_points=int(e.size),
        mean_px=round(mean_v, 3),
        rmse_px=round(rmse_v, 3),
        median_px=round(med_v, 3),
        p95_px=round(p95_v, 3),
        mean_pct_width=round(mean_v / max(width, 1) * 100.0, 3),
        max_px=round(float(np.max(e)), 3),
    )


def normalized_field_radius(uv: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalized radial distance from image center (W/2, H/2) divided by half-diagonal 0.5*hypot(W, H)."""
    uv_arr = np.asarray(uv, dtype=np.float64)
    half_diag = max(0.5 * math.hypot(width, height), 1e-6)
    dx = uv_arr[..., 0] - 0.5 * width
    dy = uv_arr[..., 1] - 0.5 * height
    return np.hypot(dx, dy) / half_diag


def split_calibration_and_heldout_frames(
    frames_bgr: List[np.ndarray],
    frame_labels: List[str],
    holdout_count: int,
) -> Tuple[List[np.ndarray], List[str], List[np.ndarray], List[str]]:
    """Deterministically partition a sequence into disjoint calibration frames and held-out test frames."""
    if holdout_count <= 0:
        return frames_bgr, frame_labels, [], []
    n_total = len(frames_bgr)
    if n_total < 2:
        raise ValueError("At least 2 total frames are required when splitting held-out frames.")
    n_hold = min(holdout_count, n_total - 1)
    # Pick evenly spaced interior/trailing indices not overlapping with primary calibration anchors
    hold_idxs = set(
        np.linspace(1, n_total - 1, n_hold).round().astype(int).tolist()
    )
    while len(hold_idxs) < n_hold:
        for cand in range(n_total - 1, -1, -1):
            if cand not in hold_idxs:
                hold_idxs.add(cand)
                break

    calib_f, calib_l, eval_f, eval_l = [], [], [], []
    for i, (f, lbl) in enumerate(zip(frames_bgr, frame_labels)):
        if i in hold_idxs:
            eval_f.append(f)
            eval_l.append(lbl)
        else:
            calib_f.append(f)
            calib_l.append(lbl)
    return calib_f, calib_l, eval_f, eval_l


def make_wide_ground_eval_grid(
    longitudinal_offset_m: float = 1.50,
    hfov_deg: float = 90.0,
) -> np.ndarray:
    """Generate a structured 3D road-plane grid (Z_ego = 0) covering BOTH image center
    (mid/far ego-lane corridor) and wide-angle image periphery (adjacent lanes & near-bumper edges).
    """
    pts: List[np.ndarray] = []
    # 1) Central ego corridor (X = lon+5m .. lon+42m, Y in [-1.8, +1.8]m) -> projects into Center
    xs_c = np.linspace(longitudinal_offset_m + 5.0, longitudinal_offset_m + 42.0, 20)
    for y_c in (-1.6, -0.8, 0.0, 0.8, 1.6):
        pts.append(np.column_stack([xs_c, np.full_like(xs_c, y_c), np.zeros_like(xs_c)]))

    # 2) Wide peripheral road surface (X = lon+2.5m .. lon+26m, wide lateral Y) -> projects into Edge
    tan_half = math.tan(math.radians(min(max(hfov_deg, 50.0), 145.0) * 0.48))
    xs_e = np.linspace(longitudinal_offset_m + 2.6, longitudinal_offset_m + 26.0, 18)
    for x_val in xs_e:
        dx = x_val - longitudinal_offset_m
        y_span = min(max(dx * tan_half * 0.94, 2.5), 18.0)
        ys_ring = np.concatenate(
            [
                np.linspace(-y_span, -0.45 * y_span, 5),
                np.linspace(0.45 * y_span, y_span, 5),
            ]
        )
        pts.append(
            np.column_stack(
                [
                    np.full_like(ys_ring, x_val),
                    ys_ring,
                    np.zeros_like(ys_ring),
                ]
            )
        )
    return np.vstack(pts)


def _inside_image(
    uv: np.ndarray, width: int, height: int, margin: int = 0
) -> np.ndarray:
    return (
        (uv[:, 0] >= margin)
        & (uv[:, 0] < width - margin)
        & (uv[:, 1] >= margin)
        & (uv[:, 1] < height - margin)
    )


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


def _coverage_rates(counts: Dict[str, int]) -> Dict[str, Any]:
    return {
        **counts,
        "valid_projection_rate": _ratio(counts["valid_projections"], counts["reference_points"]),
        "in_frame_prediction_rate": _ratio(counts["in_frame_predictions"], counts["reference_points"]),
        "rejection_rate": _ratio(counts["invalid_projections"], counts["reference_points"]),
    }


def _summarize_reference_projections(
    frames: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    width: int,
    height: int,
    center_radius_ratio: float,
    reference_type: str,
    longitudinal_origin_aligned: bool,
) -> HeldOutEvaluationReport:
    total = dict.fromkeys(
        ("input_points", "reference_points", "valid_projections", "in_frame_predictions", "invalid_projections"),
        0,
    )
    frames_without_reference = 0
    failed_frames = 0
    center_errors: List[np.ndarray] = []
    edge_errors: List[np.ndarray] = []
    per_frame: List[Dict[str, Any]] = []

    for label, uv_ref, ref_valid, uv_pred, pred_valid in frames:
        valid = ref_valid & pred_valid
        errors = np.linalg.norm(uv_pred[valid] - uv_ref[valid], axis=-1)
        is_center = normalized_field_radius(uv_ref[valid], width, height) < center_radius_ratio
        center_errors.append(errors[is_center])
        edge_errors.append(errors[~is_center])

        n_reference = int(np.count_nonzero(ref_valid))
        n_valid = int(np.count_nonzero(valid))
        counts = {
            "input_points": len(uv_ref),
            "reference_points": n_reference,
            "valid_projections": n_valid,
            "in_frame_predictions": int(np.count_nonzero(valid & _inside_image(uv_pred, width, height))),
            "invalid_projections": n_reference - n_valid,
        }
        for name, count in counts.items():
            total[name] += count
        frames_without_reference += int(n_reference == 0)
        failed_frames += int(n_reference > 0 and n_valid == 0)
        per_frame.append({
            "frame": label,
            "center": asdict(_compute_region_metrics(center_errors[-1], width)),
            "edge": asdict(_compute_region_metrics(edge_errors[-1], width)),
            "overall": asdict(_compute_region_metrics(errors, width)),
            "coverage": _coverage_rates(counts),
        })

    center = np.concatenate(center_errors) if center_errors else np.empty(0)
    edge = np.concatenate(edge_errors) if edge_errors else np.empty(0)
    center_summary = _compute_region_metrics(center, width)
    edge_summary = _compute_region_metrics(edge, width)
    center_mean, edge_mean = center_summary.mean_px, edge_summary.mean_px
    edge_ratio = (
        round(edge_mean / center_mean, 3)
        if edge_mean is not None and center_mean is not None and center_mean > 1e-3
        else None
    )
    return HeldOutEvaluationReport(
        mode="ground_truth_3d_2d",
        num_heldout_frames=len(frames),
        image_size=(width, height),
        center_radius_ratio=center_radius_ratio,
        center=center_summary,
        edge=edge_summary,
        overall=_compute_region_metrics(np.concatenate([center, edge]), width),
        edge_to_center_ratio=edge_ratio,
        per_frame=per_frame,
        reference_type=reference_type,
        longitudinal_origin_aligned=longitudinal_origin_aligned,
        coverage={
            **_coverage_rates(total),
            "frames_without_reference": frames_without_reference,
            "failed_frames": failed_frames,
            "failure_rate": _ratio(failed_frames, len(frames) - frames_without_reference),
        },
    )


def evaluate_heldout_with_gt(
    pred_calib: CalibrationResult,
    heldout_gt_calibs: Sequence[CalibrationResult],
    heldout_labels: Optional[Sequence[str]] = None,
    eval_points_ego_list: Optional[Sequence[np.ndarray]] = None,
    center_radius_ratio: float = 0.50,
    align_longitudinal_origin: bool = True,
    *,
    min_depth_m: float = 1.2,
) -> HeldOutEvaluationReport:
    """Compare predictions to reference-model projections of a synthetic grid or supplied 3D points."""
    if not heldout_gt_calibs:
        raise ValueError("heldout_gt_calibs must contain at least 1 held-out frame calibration.")

    w = pred_calib.intrinsics.width
    h = pred_calib.intrinsics.height

    frames = []
    supplied_frames = 0

    for idx, gt_cal in enumerate(heldout_gt_calibs):
        lbl = heldout_labels[idx] if heldout_labels and idx < len(heldout_labels) else f"heldout_{idx:02d}"
        if eval_points_ego_list is not None and idx < len(eval_points_ego_list):
            pts_ego = points_to_xyz(eval_points_ego_list[idx])
            supplied_frames += 1
        else:
            pts_ego = make_wide_ground_eval_grid(
                longitudinal_offset_m=gt_cal.extrinsics.longitudinal_offset_m,
                hfov_deg=gt_cal.intrinsics.hfov_deg,
            )

        pred_eval = pred_calib
        if align_longitudinal_origin:
            pred_eval = replace(
                pred_calib,
                extrinsics=replace(
                    pred_calib.extrinsics,
                    longitudinal_offset_m=gt_cal.extrinsics.longitudinal_offset_m,
                ),
            )
        uv_gt, _, val_gt = gt_cal.project_ego_to_image(pts_ego, min_depth_m=min_depth_m)
        uv_gt *= (w / gt_cal.intrinsics.width, h / gt_cal.intrinsics.height)
        uv_pr, _, val_pr = pred_eval.project_ego_to_image(pts_ego, min_depth_m=min_depth_m)
        ref_valid = val_gt & _inside_image(uv_gt, w, h, margin=2)
        frames.append((lbl, uv_gt, ref_valid, uv_pr, val_pr))

    if supplied_frames == 0:
        source = "synthetic_ground_grid"
    elif supplied_frames == len(frames):
        source = "reference_model_projection"
    else:
        source = "mixed_reference_model_projections"
    return _summarize_reference_projections(
        frames, w, h, center_radius_ratio, source, align_longitudinal_origin
    )


def evaluate_heldout_correspondences_json(
    pred_calib: CalibrationResult,
    gt_json_path: Union[str, Path],
    center_radius_ratio: float = 0.50,
) -> HeldOutEvaluationReport:
    """Evaluate held-out reprojection error from a JSON file containing either:
    1) A CalibrationResult dict (or list of CalibrationResult dicts under `frames`), OR
    2) Explicit 3D-2D correspondences `[{"frame": "...", "points_ego": [[X,Y,Z],...], "uv_gt": [[u,v],...]}]`
    """
    raw = json.loads(Path(gt_json_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "intrinsics" in raw and "extrinsics" in raw:
        gt_cal = CalibrationResult.from_dict(raw)
        return evaluate_heldout_with_gt(pred_calib, [gt_cal], center_radius_ratio=center_radius_ratio)

    items = raw["frames"] if isinstance(raw, dict) and "frames" in raw else raw
    if isinstance(items, list) and items and isinstance(items[0], dict) and "intrinsics" in items[0]:
        gt_cals = [CalibrationResult.from_dict(it) for it in items]
        lbls = [it.get("frame", f"heldout_{i:02d}") for i, it in enumerate(items)]
        return evaluate_heldout_with_gt(pred_calib, gt_cals, heldout_labels=lbls, center_radius_ratio=center_radius_ratio)

    return evaluate_observed_correspondences(
        pred_calib, parse_observed_frames(items, fallback_prefix="heldout"), center_radius_ratio
    )


def evaluate_observed_correspondences(
    pred_calib: CalibrationResult,
    observations: Sequence[ObservedFrame],
    center_radius_ratio: float = 0.50,
) -> HeldOutEvaluationReport:
    """Score a camera against supplied 3D–2D pairs in disjoint held-out frames."""
    w, h = pred_calib.intrinsics.width, pred_calib.intrinsics.height
    frames = []
    for frame in observations:
        uv_pr, _, val_pr = pred_calib.project_ego_to_image(frame.points_ego, min_depth_m=0.5)
        ref_valid = np.isfinite(frame.points_ego).all(axis=1) & _inside_image(frame.pixels, w, h)
        frames.append((frame.frame_id, frame.pixels, ref_valid, uv_pr, val_pr))

    return _summarize_reference_projections(
        frames, w, h, center_radius_ratio, "supplied_3d_2d_correspondences", False
    )


def _point_to_polyline_distances_px(pts_uv: np.ndarray, poly_uv: np.ndarray) -> np.ndarray:
    """Exact orthogonal distance (pixels) from each point (N, 2) to polyline segments (M-1, 2->2)."""
    if len(poly_uv) < 2:
        return np.linalg.norm(pts_uv - poly_uv[0:1], axis=-1)
    a = poly_uv[:-1][None, :, :]  # (1, S, 2)
    b = poly_uv[1:][None, :, :]   # (1, S, 2)
    p = pts_uv[:, None, :]        # (N, 1, 2)
    ab = b - a
    ab_len2 = np.maximum(np.sum(ab * ab, axis=-1), 1e-9)
    t = np.clip(np.sum((p - a) * ab, axis=-1) / ab_len2, 0.0, 1.0)
    proj = a + t[..., None] * ab
    d = np.linalg.norm(p - proj, axis=-1)  # (N, S)
    return np.min(d, axis=-1)


def evaluate_heldout_frames_self_supervised(
    pred_calib: CalibrationResult,
    heldout_frames_bgr: Sequence[np.ndarray],
    heldout_labels: Optional[Sequence[str]] = None,
    center_radius_ratio: float = 0.50,
) -> HeldOutEvaluationReport:
    """Targetless geometric reprojection evaluation on held-out driving frames (when external GT is absent).

    Extracts longitudinal road/lane marking contours across both the central corridor and wide-angle
    periphery of each held-out frame, unprojects them via `pred_calib` onto the BEV ground plane
    (Z_ego = 0), fits road-aligned 3D lines (regularized toward +X_ego forward direction), reprojects
    those 3D lines back through `pred_calib` (including F-theta / radial distortion & optical center),
    and reports pixel reprojection residuals separately for Center vs. Edge.
    """
    if not heldout_frames_bgr:
        raise ValueError("heldout_frames_bgr must contain at least 1 held-out frame.")

    w = pred_calib.intrinsics.width
    h = pred_calib.intrinsics.height
    min_contour_px = max(math.hypot(w, h) * 0.028, 28.0)

    center_errs_all: List[np.ndarray] = []
    edge_errs_all: List[np.ndarray] = []
    per_frame_details: List[Dict[str, Any]] = []
    contour_totals = dict.fromkeys(("detected_contours", "scored_contours", "residual_rejected_contours"), 0)

    for idx, frame_bgr in enumerate(heldout_frames_bgr):
        lbl = heldout_labels[idx] if heldout_labels and idx < len(heldout_labels) else f"heldout_{idx:02d}"
        bgr = (
            cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
            if frame_bgr.shape[:2] != (h, w)
            else frame_bgr
        )
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        kw = max(int(round(w * 0.025)) | 1, 7)
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3)))
        enh = cv2.GaussianBlur(cv2.addWeighted(gray, 0.55, tophat, 1.10, 0.0), (5, 5), 1.0)
        edges = cv2.Canny(enh, 45, 130)

        # Mask out sky above horizon + extreme bottom hood border
        uu_m = np.arange(w, dtype=np.float64)
        h_curve = pred_calib.horizon_curve_uv(num_points=65)
        if len(h_curve) >= 2:
            order = np.argsort(h_curve[:, 0])
            v_hor = np.interp(uu_m, h_curve[order, 0], h_curve[order, 1])
        else:
            v_hor = np.full(w, 0.45 * h)
        vv_grid = np.arange(h, dtype=np.float64)[:, None]
        road_band = (vv_grid >= (v_hor[None, :] + 0.035 * h)) & (vv_grid <= 0.95 * h)
        edges = np.where(road_band, edges, 0).astype(np.uint8)

        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        frame_uvs: List[np.ndarray] = []
        frame_res: List[np.ndarray] = []
        residual_rejections = 0

        for cnt in contours:
            pts = cnt.reshape(-1, 2).astype(np.float64)
            if len(pts) < 18:
                continue
            span_px = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
            if span_px < min_contour_px:
                continue
            # Subsample evenly up to 40 points along chain
            step = max(len(pts) // 40, 1)
            pts_sub = pts[::step]
            xyz_bev, valid_g = pred_calib.unproject_image_to_ground(pts_sub, z_ego=0.0)
            if np.count_nonzero(valid_g) < 10:
                continue
            pts_v = pts_sub[valid_g]
            xy_v = xyz_bev[valid_g, :2]

            # Keep road-range points X in [2.5m, 52m], |Y| <= 18m
            in_rng = (xy_v[:, 0] >= 2.5) & (xy_v[:, 0] <= 52.0) & (np.abs(xy_v[:, 1]) <= 18.0)
            if np.count_nonzero(in_rng) < 10:
                continue
            pts_v = pts_v[in_rng]
            xy_v = xy_v[in_rng]

            dx_bev = float(np.percentile(xy_v[:, 0], 95) - np.percentile(xy_v[:, 0], 5))
            dy_bev = float(np.percentile(xy_v[:, 1], 95) - np.percentile(xy_v[:, 1], 5))
            if dx_bev < 2.2 or dy_bev / max(dx_bev, 1e-3) > 0.35:
                continue

            # Fit road-parallel 3D line Y(X) = y0 + b*(X - x_med) with ridge prior toward b=0 (+X_ego)
            x_med = float(np.median(xy_v[:, 0]))
            xc = xy_v[:, 0] - x_med
            yc = xy_v[:, 1] - float(np.median(xy_v[:, 1]))
            # Ridge regularization toward ego-forward axis (b=0) exposes both Yaw error & F-theta curvature!
            denom_b = float(np.sum(xc * xc) + 25.0)
            b_slope = float(np.clip(np.sum(xc * yc) / denom_b, -0.18, 0.18))
            y0 = float(np.median(xy_v[:, 1] - b_slope * xc))

            xs_line = np.linspace(max(float(xy_v[:, 0].min()) - 0.5, 2.0), float(xy_v[:, 0].max()) + 0.5, 32)
            ys_line = y0 + b_slope * (xs_line - x_med)
            uv_reproj, _, val_rep = pred_calib.project_bev_xy_to_image(
                np.column_stack([xs_line, ys_line]), z_ego=0.0, min_depth_m=1.0
            )
            if np.count_nonzero(val_rep) < 4:
                continue

            res_px = _point_to_polyline_distances_px(pts_v, uv_reproj[val_rep])
            if float(np.median(res_px)) > 45.0:
                residual_rejections += 1
                continue  # Reject non-lane curb/vehicle clutter contours
            frame_uvs.append(pts_v)
            frame_res.append(res_px)

        if frame_uvs:
            uv_cat = np.vstack(frame_uvs)
            res_cat = np.concatenate(frame_res)
            rho = normalized_field_radius(uv_cat, w, h)
            is_c = rho < center_radius_ratio
            c_err, e_err = res_cat[is_c], res_cat[~is_c]
        else:
            c_err, e_err, res_cat = np.zeros(0), np.zeros(0), np.zeros(0)

        center_errs_all.append(c_err)
        edge_errs_all.append(e_err)
        counts = {
            "detected_contours": len(contours),
            "scored_contours": len(frame_res),
            "residual_rejected_contours": residual_rejections,
        }
        for name, count in counts.items():
            contour_totals[name] += count
        per_frame_details.append(
            {
                "frame": lbl,
                "center": asdict(_compute_region_metrics(c_err, w)),
                "edge": asdict(_compute_region_metrics(e_err, w)),
                "overall": asdict(_compute_region_metrics(res_cat, w)),
                "coverage": counts,
            }
        )

    c_all = np.concatenate(center_errs_all) if center_errs_all else np.zeros(0)
    e_all = np.concatenate(edge_errs_all) if edge_errs_all else np.zeros(0)
    o_all = np.concatenate([c_all, e_all])

    c_sum = _compute_region_metrics(c_all, w)
    e_sum = _compute_region_metrics(e_all, w)
    o_sum = _compute_region_metrics(o_all, w)
    ratio = (
        round(e_sum.mean_px / max(c_sum.mean_px, 1e-6), 3)
        if (e_sum.mean_px is not None and c_sum.mean_px is not None and c_sum.mean_px > 1e-3)
        else None
    )

    return HeldOutEvaluationReport(
        mode="self_supervised_bev_plumbline",
        num_heldout_frames=len(heldout_frames_bgr),
        image_size=(w, h),
        center_radius_ratio=center_radius_ratio,
        center=c_sum,
        edge=e_sum,
        overall=o_sum,
        edge_to_center_ratio=ratio,
        per_frame=per_frame_details,
        reference_type="self_supervised_road_contours",
        coverage={
            **contour_totals,
            "residual_gate_rejection_rate": _ratio(
                contour_totals["residual_rejected_contours"],
                contour_totals["scored_contours"] + contour_totals["residual_rejected_contours"],
            ),
            "frames_without_scored_contours": sum(frame["overall"]["num_points"] == 0 for frame in per_frame_details),
        },
    )
