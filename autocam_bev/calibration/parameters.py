"""Shared perturbation coordinates for reprojection fitting and sensitivity."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Sequence

import numpy as np

from ..camera_model import CalibrationResult

# Typical local changes used to scale Jacobian columns for the observability check.
PARAMETER_SCALES = {
    "log_focal_scale": 0.1,
    "height_m": 0.25,
    "pitch_down_deg": 3.0,
    "roll_deg": 3.0,
    "yaw_left_deg": 3.0,
}
SUPPORTED_PARAMETERS = tuple(PARAMETER_SCALES)


def validate_parameters(parameters: Sequence[str]) -> tuple[str, ...]:
    names = tuple(parameters)
    if not names or len(set(names)) != len(names) or any(name not in PARAMETER_SCALES for name in names):
        raise ValueError(f"Choose unique parameters from {', '.join(SUPPORTED_PARAMETERS)}.")
    return names


def perturb_calibration(
    calibration: CalibrationResult, parameters: Sequence[str], offsets: Sequence[float]
) -> CalibrationResult:
    intrinsics, extrinsics = calibration.intrinsics, calibration.extrinsics
    updates = dict(zip(parameters, offsets))
    if "log_focal_scale" in updates:
        scale = math.exp(updates.pop("log_focal_scale"))
        intrinsics = replace(intrinsics, fx=intrinsics.fx * scale, fy=intrinsics.fy * scale)
    if updates:
        extrinsics = replace(extrinsics, **{name: float(getattr(extrinsics, name) + delta) for name, delta in updates.items()})
    return replace(calibration, intrinsics=intrinsics, extrinsics=extrinsics)


def pixel_jacobian(
    calibration: CalibrationResult, points_ego: np.ndarray, parameters: Sequence[str]
) -> np.ndarray:
    """Differentiate each image coordinate around the supplied calibration."""
    offsets = np.zeros(len(parameters))
    columns = []
    for index, name in enumerate(parameters):
        step = 1e-4 * PARAMETER_SCALES[name]
        offsets[index] = step
        plus, _, _ = perturb_calibration(calibration, parameters, offsets).project_ego_to_image(points_ego)
        offsets[index] = -step
        minus, _, _ = perturb_calibration(calibration, parameters, offsets).project_ego_to_image(points_ego)
        offsets[index] = 0.0
        columns.append((plus - minus) / (2.0 * step))
    return np.stack(columns, axis=-1)
