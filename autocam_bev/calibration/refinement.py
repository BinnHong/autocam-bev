"""Jointly refine a fixed camera rig from observed 3D–2D matches."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import numpy as np

from ..camera_model import CalibrationResult
from .observations import ObservedFrame
from .parameters import PARAMETER_SCALES, SUPPORTED_PARAMETERS, perturb_calibration, pixel_jacobian, validate_parameters
from .uncertainty import ParameterCovariance

_MIN_DEPTH_M = 0.25
_RELATIVE_SINGULAR_TOL = 1e-6


@dataclass(frozen=True)
class RefinementResult:
    calibration: CalibrationResult
    diagnostics: dict[str, Any]
    covariance: ParameterCovariance | None = None


def _observability(jacobian: np.ndarray, parameters: Sequence[str]) -> tuple[int, list[float]]:
    scales = [PARAMETER_SCALES[name] for name in parameters]
    singular = np.linalg.svd(jacobian * scales, compute_uv=False)
    rank = int(np.count_nonzero(singular > singular[0] * _RELATIVE_SINGULAR_TOL))
    return rank, singular.tolist()


def _local_bounds(calibration: CalibrationResult, parameters: Sequence[str]) -> tuple[list[float], list[float]]:
    height = calibration.extrinsics.height_m
    bounds = {
        "log_focal_scale": (-math.log(2.0), math.log(2.0)),
        "height_m": (-0.75 * height, max(height, 1.0)),
        "pitch_down_deg": (-15.0, 15.0),
        "roll_deg": (-15.0, 15.0),
        "yaw_left_deg": (-15.0, 15.0),
    }
    return ([bounds[name][0] for name in parameters], [bounds[name][1] for name in parameters])


def _fit_points(
    frames: Sequence[ObservedFrame], calibration: CalibrationResult
) -> tuple[np.ndarray, np.ndarray]:
    if len(frames) < 2 or len({frame.frame_id for frame in frames}) != len(frames):
        raise ValueError("Joint refinement needs at least two frames with distinct IDs.")
    w, h = calibration.intrinsics.width, calibration.intrinsics.height
    for frame in frames:
        xyz, uv = frame.points_ego, frame.pixels
        if xyz.ndim != 2 or xyz.shape[1] != 3 or uv.shape != (len(xyz), 2) or len(xyz) == 0:
            raise ValueError(f"{frame.frame_id}: supply at least one matched 3D point and 2D pixel.")
        if not np.isfinite(xyz).all() or not np.isfinite(uv).all():
            raise ValueError(f"{frame.frame_id}: coordinates must be finite.")
        if np.any(uv < 0) or np.any(uv >= (w, h)):
            raise ValueError(f"{frame.frame_id}: observed pixels must be inside the calibration image.")
    return np.vstack([frame.points_ego for frame in frames]), np.vstack([frame.pixels for frame in frames])


def _fit_covariance(
    jacobian: np.ndarray, residuals: np.ndarray, names: tuple[str, ...], loss_scale_px: float
) -> ParameterCovariance:
    dof = residuals.size - len(names)
    weights = 1.0 / np.hypot(1.0, residuals / loss_scale_px)
    sigma2 = float((weights * residuals) @ residuals / dof)
    _, singular, right = np.linalg.svd(jacobian * np.sqrt(weights[:, None]), full_matrices=False)
    covariance = (right.T * (sigma2 / singular**2)) @ right
    return ParameterCovariance(names, covariance, source="local_fit_linearization")


def _finish(
    calibration: CalibrationResult, diagnostics: dict[str, Any], covariance: ParameterCovariance | None = None
) -> RefinementResult:
    camera = replace(calibration, diagnostics=replace(calibration.diagnostics, joint_refinement=diagnostics))
    return RefinementResult(camera, diagnostics, covariance)


def refine_camera_rig(
    initial: CalibrationResult,
    frames: Sequence[ObservedFrame],
    *,
    parameters: Sequence[str] | None = None,
    loss_scale_px: float = 3.0,
) -> RefinementResult:
    """Fit one shared focal scale and pose to disjoint per-frame observations.

    The 3D coordinates are expressed in each frame's metric ego coordinates. The
    principal point, distortion and planar vehicle-origin offsets are held fixed.
    """
    from scipy.optimize import least_squares

    if not math.isfinite(loss_scale_px) or loss_scale_px <= 0:
        raise ValueError("The robust loss scale must be finite and positive.")
    if not math.isfinite(initial.extrinsics.height_m) or initial.extrinsics.height_m <= 0:
        raise ValueError("The initial camera height must be finite and positive.")
    if not all(math.isfinite(value) and value > 0 for value in (initial.intrinsics.fx, initial.intrinsics.fy)):
        raise ValueError("The initial focal lengths must be finite and positive.")
    sources = initial.diagnostics.parameter_sources or {}
    locked = {
        name for name in SUPPORTED_PARAMETERS
        if sources.get(name, {}).get("status") in {"supplied", "locked"}
    }
    if parameters is None:
        parameters = [name for name in SUPPORTED_PARAMETERS if name not in locked]
    names = validate_parameters(parameters)
    requested_locked = locked.intersection(names)
    if requested_locked:
        raise ValueError(f"Cannot refine supplied parameters: {', '.join(sorted(requested_locked))}.")
    xyz, observations = _fit_points(frames, initial)
    report: dict[str, Any] = {
        "frame_ids": [frame.frame_id for frame in frames],
        "num_observations": len(xyz),
        "parameters": list(names),
        "locked_parameters": sorted(locked),
        "loss_scale_px": loss_scale_px,
    }
    initial_px, _, initial_valid = initial.project_ego_to_image(xyz, min_depth_m=_MIN_DEPTH_M)
    report["initial_valid_projections"] = int(initial_valid.sum())
    if not initial_valid.all():
        return _finish(initial, {**report, "status": "invalid_initial_projection"})

    initial_error = initial_px - observations
    report["initial_rmse_px"] = float(np.sqrt(np.mean(np.sum(initial_error**2, axis=1))))
    if initial_error.size <= len(names):
        return _finish(initial, {**report, "status": "insufficient_observations"})
    jacobian_initial = pixel_jacobian(initial, xyz, names).reshape(-1, len(names))
    if not np.isfinite(jacobian_initial).all():
        return _finish(initial, {**report, "status": "invalid_initial_jacobian"})
    rank, singular = _observability(jacobian_initial, names)
    report.update(initial_rank=rank, initial_scaled_singular_values=singular)
    if rank < len(names):
        return _finish(initial, {**report, "status": "unobservable"})

    def residuals(offsets: np.ndarray) -> np.ndarray:
        camera = perturb_calibration(initial, names, offsets)
        uv, depth, _ = camera.project_ego_to_image(xyz, min_depth_m=_MIN_DEPTH_M)
        residual = np.nan_to_num(uv - observations, nan=1e6, posinf=1e6, neginf=-1e6)
        depth_deficit = np.maximum(_MIN_DEPTH_M - depth, 0.0)
        # The fixed-size depth residual discourages crossing the camera plane.
        return np.concatenate([residual.ravel(), 1000.0 * depth_deficit])

    lower, upper = _local_bounds(initial, names)
    report["local_offset_bounds"] = dict(zip(names, zip(lower, upper)))
    zero = np.zeros(len(names))
    fitted = least_squares(
        residuals, zero, bounds=(lower, upper),
        x_scale=[PARAMETER_SCALES[name] for name in names],
        loss="soft_l1", f_scale=loss_scale_px, max_nfev=200,
    )
    camera = perturb_calibration(initial, names, fitted.x)
    uv, _, valid = camera.project_ego_to_image(xyz, min_depth_m=_MIN_DEPTH_M)
    err = uv - observations
    initial_cost = float(np.sum(loss_scale_px**2 * (np.hypot(1, initial_error / loss_scale_px) - 1)))
    report.update(
        evaluations=fitted.nfev,
        initial_robust_cost=initial_cost,
        candidate_robust_cost=float(fitted.cost),
        candidate_valid_projections=int(valid.sum()),
    )
    if not fitted.success or not valid.all() or fitted.cost >= initial_cost:
        return _finish(initial, {**report, "status": "no_improvement"})

    jacobian = pixel_jacobian(camera, xyz, names).reshape(-1, len(names))
    if not np.isfinite(jacobian).all():
        return _finish(initial, {**report, "status": "invalid_final_jacobian"})
    rank, singular = _observability(jacobian, names)
    report.update(final_rank=rank, final_scaled_singular_values=singular)
    if rank < len(names):
        return _finish(initial, {**report, "status": "unobservable_at_solution"})

    at_bounds = [name for name, active in zip(names, fitted.active_mask) if active]
    covariance = None if at_bounds else _fit_covariance(jacobian, err.ravel(), names, loss_scale_px)
    report.update(
        status="refined",
        refined_rmse_px=float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
        offsets={name: float(delta) for name, delta in zip(names, fitted.x)},
        parameters_at_bounds=at_bounds,
        covariance=covariance.to_dict() if covariance is not None else None,
    )
    refined_sources = {
        **sources,
        **{name: {"source": "observed_3d_2d_joint_refinement", "status": "estimated"} for name in names},
    }
    camera = replace(camera, diagnostics=replace(
        camera.diagnostics, parameter_sources=refined_sources,
        vanishing_point_uv=camera.forward_vanishing_point_uv(),
        horizon_uv_left_right=camera.horizon_segment_uv(),
    ))
    return _finish(camera, report, covariance)
