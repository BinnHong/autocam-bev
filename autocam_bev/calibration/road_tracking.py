"""Time-filtered road-relative pitch and roll for a fixed camera rig."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Literal

import numpy as np

from ..camera_model import CalibrationResult, CameraExtrinsics


@dataclass(frozen=True)
class RoadObservation:
    timestamp_s: float
    normal_cam: tuple[float, float, float] | None
    inlier_count: int
    rmse_m: float | None

    @classmethod
    def from_calibrated_frame(cls, timestamp_s: float, frame: CalibrationResult) -> RoadObservation:
        diagnostics = frame.diagnostics
        return cls(
            timestamp_s,
            diagnostics.road_plane_normal_cam,
            diagnostics.road_plane_inlier_count,
            diagnostics.road_plane_rmse_m,
        )


@dataclass(frozen=True)
class RoadTrackingConfig:
    smoothing_time_s: float = 0.25
    max_hold_s: float = 0.50
    min_inliers: int = 80
    max_rmse_m: float = 0.12
    jump_margin_deg: float = 3.0
    max_angular_rate_deg_s: float = 25.0

    def __post_init__(self) -> None:
        values = (self.smoothing_time_s, self.max_hold_s, self.max_rmse_m,
                  self.jump_margin_deg, self.max_angular_rate_deg_s)
        if any(not math.isfinite(value) or value <= 0.0 for value in values) or self.min_inliers < 3:
            raise ValueError("Road tracking thresholds must be positive with at least three inliers.")


@dataclass(frozen=True)
class RoadPoseEstimate:
    timestamp_s: float
    pitch_down_deg: float
    roll_deg: float
    status: Literal["observed", "held", "stale", "unavailable"]
    observation_status: Literal["used", "low_quality", "jump_rejected"]
    observation_age_s: float | None

    def apply(self, mounting: CalibrationResult) -> CalibrationResult:
        """Build a road-relative projection while preserving rig intrinsics and origin."""
        extrinsics = replace(mounting.extrinsics, pitch_down_deg=self.pitch_down_deg, roll_deg=self.roll_deg)
        result = replace(mounting, extrinsics=extrinsics)
        return replace(result, diagnostics=replace(
            mounting.diagnostics,
            vanishing_point_uv=result.forward_vanishing_point_uv(),
            horizon_uv_left_right=result.horizon_segment_uv(),
        ))


class RoadPoseTracker:
    """Filter measured road normals and fall back to mounting pose as they age."""

    def __init__(self, mounting: CalibrationResult, config: RoadTrackingConfig | None = None):
        self.config = config or RoadTrackingConfig()
        self._mounting = (mounting.extrinsics.pitch_down_deg, mounting.extrinsics.roll_deg)
        self._pose = self._mounting
        self._last_timestamp: float | None = None
        self._last_observed: float | None = None

    def _measurement(self, observation: RoadObservation) -> tuple[float, float] | None:
        if observation.normal_cam is None or observation.inlier_count < self.config.min_inliers:
            return None
        rmse = observation.rmse_m
        if rmse is None or not math.isfinite(rmse) or not 0.0 <= rmse <= self.config.max_rmse_m:
            return None
        normal = np.asarray(observation.normal_cam, dtype=np.float64)
        if normal.shape != (3,) or not np.isfinite(normal).all() or normal[1] >= -1e-6:
            return None
        pose = CameraExtrinsics.from_up_and_yaw(normal, height_m=1.0, yaw_left_deg=0.0)
        return pose.pitch_down_deg, pose.roll_deg

    def update(self, observation: RoadObservation) -> RoadPoseEstimate:
        timestamp = observation.timestamp_s
        if not math.isfinite(timestamp) or self._last_timestamp is not None and timestamp <= self._last_timestamp:
            raise ValueError("Road observation timestamps must be finite and strictly increasing.")
        measurement = self._measurement(observation)
        age = None if self._last_observed is None else timestamp - self._last_observed
        fresh = age is not None and age <= self.config.max_hold_s
        self._last_timestamp = timestamp
        observation_status = "low_quality"
        if measurement is not None:
            if not fresh:
                self._pose = measurement
                observation_status = "used"
            else:
                assert age is not None
                error = tuple(new - old for new, old in zip(measurement, self._pose))
                limit = self.config.jump_margin_deg + self.config.max_angular_rate_deg_s * age
                if math.hypot(*error) <= limit:
                    alpha = -math.expm1(-age / self.config.smoothing_time_s)
                    pitch, roll = self._pose
                    self._pose = (pitch + alpha * error[0], roll + alpha * error[1])
                    observation_status = "used"
                else:
                    observation_status = "jump_rejected"
        if observation_status == "used":
            self._last_observed = timestamp
            return RoadPoseEstimate(timestamp, *self._pose, "observed", "used", 0.0)
        if fresh:
            return RoadPoseEstimate(timestamp, *self._pose, "held", observation_status, age)
        status = "unavailable" if age is None else "stale"
        return RoadPoseEstimate(timestamp, *self._mounting, status, observation_status, age)
