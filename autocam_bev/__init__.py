"""autocam_bev: Single- or Multi-Frame Camera Auto-Calibration & E2E BEV Trajectory Overlay."""

from .camera_model import (
    CalibrationDiagnostics,
    CalibrationResult,
    CameraExtrinsics,
    CameraIntrinsics,
    DistortionModel,
)
from .calibrator import (
    AutoCameraCalibrator,
    CalibrationArtifacts,
    CalibratorConfig,
    MultiFrameCalibrationReport,
    load_calibration_frames,
)
from .overlay import (
    render_bev_topdown_panel,
    render_diagnostic_composite,
    render_trajectory_overlay,
)
from .trajectory import (
    Trajectory2D,
    load_trajectories,
    make_demo_alpamayo_trajectories,
)

__all__ = [
    "AutoCameraCalibrator",
    "CalibrationArtifacts",
    "CalibrationDiagnostics",
    "CalibrationResult",
    "CalibratorConfig",
    "CameraExtrinsics",
    "CameraIntrinsics",
    "DistortionModel",
    "MultiFrameCalibrationReport",
    "Trajectory2D",
    "load_calibration_frames",
    "load_trajectories",
    "make_demo_alpamayo_trajectories",
    "render_bev_topdown_panel",
    "render_diagnostic_composite",
    "render_trajectory_overlay",
]
