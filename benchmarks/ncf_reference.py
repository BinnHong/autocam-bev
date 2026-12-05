"""Independent pixel-to-ray reference for the native NCF fisheye calibration."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from autocam_bev import CameraIntrinsics


class NativeFThetaReference:
    """Evaluate the supplied increasing-order pixel-distance polynomial directly."""

    def __init__(self, camera: dict):
        if camera.get("model_type") != "ftheta" or camera["reference_poly"] != "PIXELDIST_TO_ANGLE":
            raise ValueError("Expected an NCF FTheta reference pixel-distance polynomial.")
        if not np.allclose(camera["linear_cde"], [1.0, 0.0, 0.0]) or camera.get("external_distortion_parameters") is not None:
            raise ValueError("This comparison requires the camera's circular lens model without external distortion.")
        self.width, self.height = camera["resolution"]
        self.center = tuple(float(value) for value in camera["principal_point"])
        self.coefficients = np.asarray(camera["pixeldist_to_angle_poly"], dtype=np.float64)
        self.max_angle = float(camera["max_angle"])
        if (
            self.width <= 0 or self.height <= 0 or len(self.center) != 2
            or not np.isfinite(self.center).all() or self.coefficients.ndim != 1
            or len(self.coefficients) < 2 or not np.isfinite(self.coefficients).all()
            or not 0 < self.max_angle < math.pi or abs(self.coefficients[0]) > 1e-8
        ):
            raise ValueError("Expected finite native lens coefficients and a valid image domain.")
        diagonal = math.hypot(self.width, self.height)
        # The domain ends where the reference polynomial first reaches max_angle.
        candidates = np.linspace(0, diagonal, 1025)
        crossing = np.flatnonzero(self.angle_for_radius(candidates) >= self.max_angle)
        self.max_radius = diagonal
        if len(crossing):
            high = int(crossing[0])
            self.max_radius = brentq(
                lambda radius: float(self.angle_for_radius(radius)) - self.max_angle,
                candidates[high - 1], candidates[high],
            )

    def angle_for_radius(self, radius: np.ndarray | float) -> np.ndarray:
        return np.polynomial.polynomial.polyval(radius, self.coefficients)

    def rays(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        displacement = pixels - self.center
        radius = np.linalg.norm(displacement, axis=-1)
        direction = displacement / np.where(radius > 0, radius, 1.0)[..., None]
        theta = self.angle_for_radius(radius)
        rays = np.concatenate([np.sin(theta)[..., None] * direction, np.cos(theta)[..., None]], axis=-1)
        valid = (radius <= self.max_radius) & (theta >= 0.0) & (theta <= self.max_angle + 1e-10)
        return rays, theta, valid

    @property
    def horizontal_fov_deg(self) -> float:
        cx, _ = self.center
        radii = np.minimum([cx, self.width - 1 - cx], self.max_radius)
        return math.degrees(float(self.angle_for_radius(radii).sum()))

    def approximate_intrinsics(self) -> CameraIntrinsics:
        """Fit the project's odd radial polynomial to the native reference law."""
        radius = np.linspace(0.0, self.max_radius, 2048)
        theta = self.angle_for_radius(radius)
        powers = (1, 3, 5, 7, 9)
        design = np.stack([theta**exponent for exponent in powers], axis=-1)
        coefficient = np.linalg.lstsq(design, radius, rcond=None)[0]
        focal = coefficient[0]
        k1, k2, k3, k4 = coefficient[1:] / focal
        return CameraIntrinsics(
            self.width, self.height, float(focal), float(focal), *self.center, "f_theta",
            k1=float(k1), k2=float(k2), k3=float(k3), k4=float(k4),
        )


def score_rays(reference: NativeFThetaReference, estimated: CameraIntrinsics, step: int = 12) -> dict:
    """Score unit ray angle on one grid over the native valid lens domain."""
    if (estimated.width, estimated.height) != (reference.width, reference.height) or step <= 0:
        raise ValueError("The ray grid must use the native resolution and a positive pixel step.")
    xx, yy = np.meshgrid(np.arange(0, reference.width, step), np.arange(0, reference.height, step))
    pixels = np.column_stack([xx.ravel(), yy.ravel()])
    target, theta, valid = reference.rays(pixels)
    prediction = estimated.pixel_to_ray(pixels[valid])
    target, theta = target[valid], theta[valid]
    finite = np.isfinite(prediction).all(axis=1)
    angle = np.degrees(np.arctan2(
        np.linalg.norm(np.cross(target[finite], prediction[finite]), axis=1),
        np.sum(target[finite] * prediction[finite], axis=1),
    ))
    center = theta[finite] < reference.max_angle / 2.0

    def summarize(errors):
        return {
            "count": len(errors),
            "mean_deg": float(np.mean(errors)) if len(errors) else None,
            "p95_deg": float(np.percentile(errors, 95)) if len(errors) else None,
        }

    return {
        "reference_rays": int(valid.sum()),
        "finite_estimates": int(finite.sum()),
        "overall": summarize(angle),
        "center": summarize(angle[center]),
        "periphery": summarize(angle[~center]),
    }
