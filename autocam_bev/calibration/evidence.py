"""Camera parameter provenance and model/measurement aggregation."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .fusion import FoVCalibrationFrame, FoVFusionProfile


def _parameter_sources(
    *,
    height_supplied: bool,
    offset_supplied: bool,
    center_supplied: bool,
    num_road_plane_fits: int,
    num_frames: int,
    hfov_supplied: bool = False,
) -> Dict[str, Dict[str, str]]:
    if height_supplied:
        height = {"source": "caller_input", "status": "supplied"}
    elif num_road_plane_fits == 0:
        height = {"source": "road_height_fallback", "status": "fallback"}
    else:
        status = "estimated" if num_road_plane_fits == num_frames else "estimated_with_fallbacks"
        height = {"source": "metric_depth_road_fit", "status": status}
    return {
        "height_m": height,
        "log_focal_scale": (
            {"source": "caller_hfov", "status": "locked"}
            if hfov_supplied else {"source": "foundation_estimates", "status": "estimated"}
        ),
        "longitudinal_offset_m": {
            "source": "caller_prior" if offset_supplied else "configuration_prior",
            "status": "not_observed",
        },
        "principal_point": (
            {"source": "supplied_optical_center", "status": "locked"}
            if center_supplied else {"source": "automatic_calibration", "status": "estimated"}
        ),
    }


def _weighted_median(values: list[float], weights: list[float]) -> float:
    """Compute bounded-weight interpolated median over 1D samples (robust to outlier frames)."""
    if len(values) == 0:
        raise ValueError("Empty values passed to _weighted_median")
    if len(values) == 1:
        return float(values[0])
    arr_v = np.asarray(values, dtype=np.float64)
    arr_w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-8)
    med_w = max(float(np.median(arr_w)), 1e-8)
    arr_w = np.clip(arr_w / med_w, 0.40, 1.80)
    order = np.argsort(arr_v)
    v_sorted = arr_v[order]
    w_sorted = arr_w[order]
    cum_w = np.cumsum(w_sorted)
    mid_w = cum_w - 0.5 * w_sorted
    return float(np.interp(0.5 * float(cum_w[-1]), mid_w, v_sorted))


def _fuse_foundation_hfov(
    width: int,
    height: int,
    hfov_gc_deg: float,
    hfov_moge_deg: float,
    hfov_ac_deg: Optional[float] = None,
) -> Tuple[float, float]:
    """Aspect-lever-arm & wide-angle physical inverse-variance FoV fusion across
    GeoCalib (ECCV 2024), MoGe-2 (CVPR 2025/2026), and AnyCalib (ICCV 2025).

    Returns (fused_hfov_deg, fused_precision_weight).
    """
    ar_wh = width / max(height, 1)
    panoramic_excess = max(ar_wh - 2.05, 0.0)
    wide_ref = hfov_ac_deg if hfov_ac_deg is not None else 0.5 * (hfov_gc_deg + hfov_moge_deg)
    wide_excess = max((wide_ref - 65.0) / 15.0, 0.0)

    sigma_gc = 4.0 + 12.0 * (panoramic_excess ** 1.5) + 3.4 * wide_excess
    sigma_mg = 6.2 + 2.0 * wide_excess
    w_gc = 1.0 / (sigma_gc * sigma_gc)
    w_mg = 1.0 / (sigma_mg * sigma_mg)

    if hfov_ac_deg is not None:
        sigma_ac = 3.8
        w_ac = 1.0 / (sigma_ac * sigma_ac)
        w_sum = w_gc + w_mg + w_ac
        fused = (w_gc * hfov_gc_deg + w_mg * hfov_moge_deg + w_ac * hfov_ac_deg) / w_sum
        return float(fused), float(w_sum)

    w_sum = w_gc + w_mg
    fused = (w_gc * hfov_gc_deg + w_mg * hfov_moge_deg) / w_sum
    return float(fused), float(w_sum)


def fuse_perspective_hfov(
    width: int,
    height: int,
    geocalib_deg: float,
    moge_deg: float,
    anycalib_deg: Optional[float],
    profile: Optional[FoVFusionProfile],
) -> tuple[float, float, bool]:
    """Use empirical fusion when compatible, with the original heuristic as a fallback."""
    if profile is not None:
        estimates = {"geocalib": geocalib_deg, "moge": moge_deg}
        if anycalib_deg is not None:
            estimates["anycalib"] = anycalib_deg
        learned = profile.fuse(estimates)
        if learned is not None:
            hfov, weight = learned
            return hfov, weight, True
    hfov, weight = _fuse_foundation_hfov(width, height, geocalib_deg, moge_deg, anycalib_deg)
    return hfov, weight, False


def score_fov_profile(profile: FoVFusionProfile, frames: Sequence[FoVCalibrationFrame]) -> dict:
    """Compare fixed-profile and heuristic errors on independently named rigs."""
    if not frames:
        raise ValueError("Independent evaluation samples are required.")
    rigs = {frame.rig_id for frame in frames}
    overlap = rigs.intersection(profile.training_rigs)
    if overlap:
        raise ValueError(f"Training and evaluation rigs overlap: {', '.join(sorted(overlap))}.")
    learned_error, heuristic_error = [], []
    for frame in frames:
        if frame.image_size is None or min(frame.image_size) <= 0 or not 0.0 < frame.reference_hfov_deg < 180.0:
            raise ValueError(f"{frame.rig_id}: evaluation requires valid image size and reference FoV.")
        estimates = {name: frame.model_hfov_deg[name] for name in profile.models}
        if not all(np.isfinite(value) and 0.0 < value < 180.0 for value in estimates.values()):
            raise ValueError(f"{frame.rig_id}: all selected model FoVs must be valid for evaluation.")
        learned = profile.fuse(estimates)
        if learned is None:
            raise ValueError(f"{frame.rig_id}: learned profile produced an invalid FoV.")
        width, height = frame.image_size
        baseline, _ = _fuse_foundation_hfov(
            width, height, estimates["geocalib"], estimates["moge"], estimates.get("anycalib")
        )
        learned_error.append(abs(learned[0] - frame.reference_hfov_deg))
        heuristic_error.append(abs(baseline - frame.reference_hfov_deg))
    return {
        "rigs": sorted(rigs),
        "frames": len(frames),
        "profile_mean_abs_error_deg": float(np.mean(learned_error)),
        "heuristic_mean_abs_error_deg": float(np.mean(heuristic_error)),
    }
