"""Empirical FoV bias and correlated-error fusion for perspective cameras."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import math
from typing import Mapping, Sequence

import numpy as np


FOV_MODELS = ("geocalib", "moge", "anycalib")


def _validate_model_names(models: Sequence[str]) -> tuple[str, ...]:
    names = tuple(models)
    if len(set(names)) != len(names) or not {"geocalib", "moge"} <= set(names) <= set(FOV_MODELS):
        raise ValueError("Include GeoCalib and MoGe, optionally with AnyCalib.")
    return names


@dataclass(frozen=True)
class FoVCalibrationFrame:
    rig_id: str
    reference_hfov_deg: float
    model_hfov_deg: Mapping[str, float]
    image_size: tuple[int, int] | None = None


@dataclass(frozen=True)
class FoVFusionProfile:
    """Model biases and error covariance in degrees and degrees squared."""

    models: tuple[str, ...]
    bias_deg: tuple[float, ...]
    covariance_deg2: tuple[tuple[float, ...], ...]
    training_rigs: tuple[str, ...]
    training_frames: int
    shrinkage: float

    def __post_init__(self) -> None:
        names = _validate_model_names(self.models)
        bias = np.asarray(self.bias_deg, dtype=np.float64)
        covariance = np.asarray(self.covariance_deg2, dtype=np.float64)
        if bias.shape != (len(names),) or covariance.shape != (len(names), len(names)):
            raise ValueError("FoV bias and covariance must match the model order.")
        if not np.isfinite(bias).all() or not np.isfinite(covariance).all():
            raise ValueError("FoV bias and covariance must be finite.")
        if not np.allclose(covariance, covariance.T) or np.linalg.eigvalsh(covariance)[0] <= 0:
            raise ValueError("FoV covariance must be symmetric and positive definite.")
        if not 0 <= self.shrinkage <= 1 or self.training_frames <= len(names):
            raise ValueError("FoV profile has invalid shrinkage or training sample count.")
        rigs = tuple(sorted(set(self.training_rigs)))
        if not rigs or any(not isinstance(rig, str) or not rig.strip() for rig in rigs):
            raise ValueError("FoV profiles must record nonempty training rig IDs.")
        object.__setattr__(self, "models", names)
        object.__setattr__(self, "bias_deg", tuple(bias.tolist()))
        object.__setattr__(self, "covariance_deg2", tuple(tuple(row) for row in covariance.tolist()))
        object.__setattr__(self, "training_rigs", rigs)

    def fuse(self, estimates: Mapping[str, float]) -> tuple[float, float] | None:
        """Use bias-corrected nonnegative weights with the available profiled models."""
        if not estimates or any(model not in self.models for model in estimates):
            return None
        indices = [self.models.index(model) for model in estimates]
        values = np.array(list(estimates.values())) - np.array(self.bias_deg)[indices]
        covariance = np.asarray(self.covariance_deg2)[np.ix_(indices, indices)]
        best = (math.inf, 0.0)
        # The minimum over the simplex lies in the interior of one of its faces.
        # Only three models are supported, so there are at most seven faces to check.
        for size in range(1, len(indices) + 1):
            for face in combinations(range(len(indices)), size):
                sub = covariance[np.ix_(face, face)]
                weights = np.linalg.solve(sub, np.ones(size))
                weights /= weights.sum()
                if np.any(weights < 0):
                    continue
                variance = float(weights @ sub @ weights)
                if variance < best[0]:
                    best = variance, float(values[list(face)] @ weights)
        variance, angle = best
        if not math.isfinite(angle) or not 0.0 < angle < 180.0:
            return None
        return angle, 1.0 / variance

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> FoVFusionProfile:
        return cls(**raw)


def fit_fov_profile(
    frames: Sequence[FoVCalibrationFrame], *, models: Sequence[str] = FOV_MODELS, shrinkage: float = 0.20
) -> FoVFusionProfile:
    """Fit complete-case biases/covariance on reference-labeled calibration rigs."""
    names = _validate_model_names(models)
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("Covariance shrinkage must be in [0, 1].")
    if len(frames) <= len(names):
        raise ValueError("More training frames than model parameters are required.")

    estimates = []
    for frame in frames:
        values = [frame.model_hfov_deg.get(name) for name in names]
        if not all(value is not None and math.isfinite(value) and 0.0 < value < 180.0 for value in values):
            raise ValueError(f"{frame.rig_id}: every selected model needs a valid training FoV.")
        reference = frame.reference_hfov_deg
        if not math.isfinite(reference) or not 0.0 < reference < 180.0:
            raise ValueError(f"{frame.rig_id}: reference FoV must be between 0 and 180 degrees.")
        estimates.append(np.asarray(values) - reference)

    errors = np.asarray(estimates)
    bias = np.mean(errors, axis=0)
    covariance = np.cov(errors, rowvar=False)
    # Keep inversion stable even if two models have identical training errors.
    variance_floor_deg2 = 1e-4
    covariance = (
        (1.0 - shrinkage) * covariance + shrinkage * np.diag(np.diag(covariance))
        + variance_floor_deg2 * np.eye(len(names))
    )
    return FoVFusionProfile(
        names, tuple(bias), tuple(tuple(row) for row in covariance),
        tuple(frame.rig_id for frame in frames), len(frames), shrinkage,
    )
