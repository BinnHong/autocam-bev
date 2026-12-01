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
from .evaluation import (
    HeldOutEvaluationReport,
    RegionReprojectionMetrics,
    evaluate_heldout_correspondences_json,
    evaluate_heldout_frames_self_supervised,
    evaluate_heldout_with_gt,
    make_wide_ground_eval_grid,
    split_calibration_and_heldout_frames,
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
    "HeldOutEvaluationReport",
    "MultiFrameCalibrationReport",
    "RegionReprojectionMetrics",
    "Trajectory2D",
    "evaluate_heldout_correspondences_json",
    "evaluate_heldout_frames_self_supervised",
    "evaluate_heldout_with_gt",
    "load_calibration_frames",
    "load_trajectories",
    "make_demo_alpamayo_trajectories",
    "make_wide_ground_eval_grid",
    "render_bev_topdown_panel",
    "render_diagnostic_composite",
    "render_trajectory_overlay",
    "split_calibration_and_heldout_frames",
]
