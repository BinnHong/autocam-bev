"""Road-relative pose filtering and loss-of-evidence behavior."""

from dataclasses import asdict
import json

import pytest

from autocam_bev import (
    CalibrationResult, CameraExtrinsics, CameraIntrinsics, RoadObservation, RoadPoseTracker,
)
from autocam_bev.road_tracking_cli import main


def _camera():
    return CalibrationResult(
        CameraIntrinsics.from_fov(640, 480, 70.0),
        CameraExtrinsics(height_m=1.5, pitch_down_deg=2.0, roll_deg=1.0, yaw_left_deg=0.7),
    )


def _observe(timestamp, pitch, roll=1.0):
    normal = CameraExtrinsics(height_m=1.5, pitch_down_deg=pitch, roll_deg=roll).up_vector_in_cam
    return RoadObservation(timestamp, tuple(normal), 200, 0.035)


def test_road_pose_tracker_filters_attitude_and_recovers_after_stale_data():
    mounting = _camera()
    tracker = RoadPoseTracker(mounting)
    no_road = RoadObservation(0.0, None, 0, None)
    assert tracker.update(no_road).status == "unavailable"

    first = tracker.update(_observe(0.1, 2.0))
    assert first.status == "observed"
    assert first.pitch_down_deg == pytest.approx(2.0)
    second = tracker.update(_observe(0.2, 5.0))
    assert second.status == "observed"
    assert 2.0 < second.pitch_down_deg < 5.0
    projected = second.apply(mounting)
    assert projected.intrinsics == mounting.intrinsics
    assert projected.extrinsics.height_m == mounting.extrinsics.height_m
    assert projected.extrinsics.yaw_left_deg == mounting.extrinsics.yaw_left_deg
    assert mounting.extrinsics.pitch_down_deg == 2.0

    held = tracker.update(_observe(0.25, 30.0))
    assert held.status == "held" and held.observation_status == "jump_rejected"
    assert held.pitch_down_deg == second.pitch_down_deg
    assert tracker.update(RoadObservation(0.8, None, 0, None)).status == "stale"
    assert tracker.update(_observe(0.9, 8.0)).pitch_down_deg == pytest.approx(8.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        tracker.update(_observe(0.9, 8.0))


def test_road_tracking_cli_reports_single_frame_plane_evidence(tmp_path):
    mounting = _camera()
    frame = _observe(0.0, 5.0, 2.5)
    mounting.diagnostics.road_plane_normal_cam = frame.normal_cam
    mounting.diagnostics.road_plane_inlier_count = frame.inlier_count
    mounting.diagnostics.road_plane_rmse_m = frame.rmse_m
    assert RoadObservation.from_calibrated_frame(0.0, mounting) == frame

    calibration = tmp_path / "calibration.json"
    road_frames = tmp_path / "observations.json"
    output = tmp_path / "tracking.json"
    mounting.save_json(str(calibration))
    road_frames.write_text(json.dumps({"frames": [asdict(frame), asdict(_observe(0.2, 5.4, 2.7))]}))
    args = ["--calibration", str(calibration), "--observations", str(road_frames), "--output", str(output)]
    assert main(args) == 0
    rows = json.loads(output.read_text())["frames"]
    assert rows[0]["roll_deg"] == pytest.approx(2.5)
    assert rows[1]["status"] == "observed"
