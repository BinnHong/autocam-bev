"""Configuration and outputs shared by the calibration stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..camera_model import CalibrationResult, DistortionModel
from .fusion import FoVFusionProfile


@dataclass
class CalibratorConfig:
    """Configuration for AutoCameraCalibrator."""

    device: str = "auto"
    camera_model: DistortionModel = "pinhole"  # "pinhole", "simple_radial", "radial", "simple_divisional", "f_theta"
    principal_point_xy: Optional[Tuple[float, float]] = None  # Measured optical center (cx, cy) in pixels
    known_distortion: Optional[Tuple[float, ...]] = None  # Optional prior lens distortion (k1, [k2, k3, k4])
    use_anycalib: bool = True  # Enable AnyCalib (ICCV 2025) Tri-Foundation ray-manifold fusion
    moge_repo_id: str = "Ruicheng/moge-2-vits-normal"
    moge_infer_width: int = 640
    moge_num_tokens: int = 1200
    longitudinal_offset_m: float = 1.50  # Rear-axle / ego origin -> windshield camera (+X_ego)
    estimate_yaw_from_lanes: bool = True
    estimate_lateral_offset_from_lanes: bool = True
    lane_width_scale_prior_m: Optional[float] = None  # Set e.g. 3.6 to softly anchor scale to lane width
    min_road_depth_m: float = 2.8
    max_road_depth_m: float = 34.0
    road_normal_max_angle_deg: float = 16.0
    ransac_iterations: int = 280
    ransac_inlier_thresh_m: float = 0.065
    moge_revision: Optional[str] = None
    fov_fusion_profile: Optional[FoVFusionProfile] = None


@dataclass
class CalibrationArtifacts:
    """Intermediate maps useful for debugging and diagnostic visualization."""

    result: CalibrationResult
    depth_map_m: np.ndarray  # (H_orig, W_orig) metric depth in meters
    road_inlier_mask: np.ndarray  # (H_orig, W_orig) bool mask of RANSAC road plane inliers
    lane_segments: np.ndarray  # (M, 4) inlier longitudinal road line segments [x1, y1, x2, y2]
    all_road_segments: np.ndarray  # (K, 4) all candidate road line segments


@dataclass
class MultiFrameCalibrationReport:
    """Output of variable-N frame joint calibration + representative verification frame."""

    calibration: CalibrationResult
    representative_frame_bgr: np.ndarray
    representative_index: int
    representative_artifacts: CalibrationArtifacts
    per_frame_results: list[CalibrationResult]
