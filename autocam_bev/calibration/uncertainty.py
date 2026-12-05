"""Propagate a supplied or local-fit calibration covariance to image pixels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..camera_model import CalibrationResult
from .parameters import pixel_jacobian, validate_parameters


@dataclass(frozen=True)
class ParameterCovariance:
    """Covariance in natural-log focal scale, metres and degrees, in parameter order."""

    parameters: tuple[str, ...]
    matrix: np.ndarray
    source: str

    def __post_init__(self) -> None:
        names = validate_parameters(self.parameters)
        matrix = np.array(self.matrix, dtype=np.float64, copy=True)
        size = len(names)
        if matrix.shape != (size, size) or not np.isfinite(matrix).all():
            raise ValueError(f"Parameter covariance must be a finite {size} × {size} matrix.")
        scale = max(float(np.max(np.abs(matrix))), np.finfo(float).tiny)
        if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-10 * scale):
            raise ValueError("Parameter covariance must be symmetric.")
        matrix = 0.5 * matrix + 0.5 * matrix.T
        if np.linalg.eigvalsh(matrix)[0] < -1e-10 * scale:
            raise ValueError("Parameter covariance must be positive semidefinite.")
        matrix.setflags(write=False)
        object.__setattr__(self, "parameters", names)
        object.__setattr__(self, "matrix", matrix)

    def to_dict(self) -> dict[str, Any]:
        return {"parameters": list(self.parameters), "matrix": self.matrix.tolist(), "source": self.source}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ParameterCovariance:
        return cls(tuple(payload["parameters"]), payload["matrix"], payload.get("source", "caller_supplied"))


def project_bev_with_uncertainty(
    calibration: CalibrationResult, waypoints_xy: np.ndarray, covariance: ParameterCovariance
) -> dict[str, Any]:
    """Return local pixel covariance for each forward-projectable flat-ground waypoint."""
    xy = np.asarray(waypoints_xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("BEV waypoints must have shape (N, 2).")
    xyz = np.column_stack([xy, np.zeros(len(xy))])
    uv, _, valid = calibration.project_ego_to_image(xyz)
    indices = np.flatnonzero(valid)
    points: list[dict[str, Any] | None] = [None] * len(xyz)
    if len(indices):
        jacobian = pixel_jacobian(calibration, xyz[indices], covariance.parameters)
        pixel_covariance = jacobian @ covariance.matrix @ np.swapaxes(jacobian, -1, -2)
        for index, matrix in zip(indices, pixel_covariance):
            if not np.isfinite(matrix).all():
                continue
            points[int(index)] = {
                "pixel": uv[index].tolist(),
                "covariance_px2": matrix.tolist(),
                "std_px": np.sqrt(np.clip(np.diag(matrix), 0.0, None)).tolist(),
            }
    return {"method": "local_linearization", "covariance_source": covariance.source, "points": points}
