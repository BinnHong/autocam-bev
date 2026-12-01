"""Unit and end-to-end integration tests for autocam_bev geometry, trajectories, and auto-calibration."""

from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pytest

from autocam_bev.camera_model import (
    CalibrationResult,
    CameraExtrinsics,
    CameraIntrinsics,
)
from autocam_bev.trajectory import (
    Trajectory2D,
    load_trajectories,
    make_demo_alpamayo_trajectories,
)
from autocam_bev.overlay import (
    render_bev_topdown_panel,
    render_trajectory_overlay,
)


def test_rotation_matrix_is_proper_so3_and_roundtrips_up_vector():
    extr = CameraExtrinsics(
        height_m=1.42,
        lateral_offset_m=-0.18,
        longitudinal_offset_m=1.65,
        pitch_down_deg=4.75,
        roll_deg=-1.85,
        yaw_left_deg=2.40,
    )
    R = extr.R_ego_to_cam
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-9)

    up_cam = extr.up_vector_in_cam
    recovered = CameraExtrinsics.from_up_and_yaw(
        up_in_cam=up_cam,
        height_m=extr.height_m,
        yaw_left_deg=extr.yaw_left_deg,
        lateral_offset_m=extr.lateral_offset_m,
        longitudinal_offset_m=extr.longitudinal_offset_m,
    )
    assert math.isclose(recovered.pitch_down_deg, extr.pitch_down_deg, abs_tol=1e-5)
    assert math.isclose(recovered.roll_deg, extr.roll_deg, abs_tol=1e-5)
    assert np.allclose(recovered.R_ego_to_cam, R, atol=1e-6)


def test_ground_projection_and_unprojection_exact_inverse():
    intr = CameraIntrinsics.from_fov(
        width=1280,
        height=720,
        hfov_deg=85.0,
        distortion_model="simple_radial",
        k1=-0.08,
    )
    extr = CameraExtrinsics(
        height_m=1.35,
        lateral_offset_m=0.12,
        longitudinal_offset_m=1.50,
        pitch_down_deg=3.5,
        roll_deg=1.2,
        yaw_left_deg=-1.6,
    )
    calib = CalibrationResult(intrinsics=intr, extrinsics=extr)

    xy_gt = np.array(
        [
            [5.0, 0.0],
            [12.0, 1.8],
            [18.5, -1.8],
            [35.0, 3.2],
        ],
        dtype=np.float64,
    )
    uv, depth, valid = calib.project_bev_xy_to_image(xy_gt, z_ego=0.0)
    assert np.all(valid)
    assert np.all(depth > 2.0)

    xyz_rec, val_unproj = calib.unproject_image_to_ground(uv, z_ego=0.0)
    assert np.all(val_unproj)
    assert np.allclose(xyz_rec[:, :2], xy_gt, atol=1e-4)
    assert np.allclose(xyz_rec[:, 2], 0.0, atol=1e-6)


def test_vanishing_point_recovers_exact_yaw_with_nonzero_pitch_and_roll():
    intr = CameraIntrinsics.from_fov(width=1920, height=1080, hfov_deg=72.0)
    true_yaw = -3.25
    extr = CameraExtrinsics(
        height_m=1.50,
        pitch_down_deg=5.2,
        roll_deg=2.1,
        yaw_left_deg=true_yaw,
    )
    calib = CalibrationResult(intrinsics=intr, extrinsics=extr)
    vp_uv = calib.forward_vanishing_point_uv()

    # Even if calib initially had yaw = 0, yaw_from_vanishing_point_uv must recover true_yaw!
    calib_zero_yaw = CalibrationResult(
        intrinsics=intr,
        extrinsics=CameraExtrinsics(
            height_m=1.50,
            pitch_down_deg=5.2,
            roll_deg=2.1,
            yaw_left_deg=0.0,
        ),
    )
    est_yaw = calib_zero_yaw.yaw_from_vanishing_point_uv(vp_uv)
    assert math.isclose(est_yaw, true_yaw, abs_tol=1e-5)


def test_alpamayo_action_rollout_and_coord_conversion():
    # Zero acceleration, zero curvature at 10 m/s for 64 steps (6.4s) -> straight line to x=64.0m
    actions = [[0.0, 0.0] for _ in range(64)]
    traj = Trajectory2D.from_alpamayo_actions(actions, v0_mps=10.0, dt_s=0.1)
    assert traj.xy.shape == (64, 2)
    assert math.isclose(float(traj.xy[-1, 0]), 64.0, abs_tol=1e-6)
    assert math.isclose(float(traj.xy[-1, 1]), 0.0, abs_tol=1e-6)

    # Positive curvature -> turns Left (+Y_ego > 0)
    left_turn = Trajectory2D.from_alpamayo_actions([[0.0, 0.01] for _ in range(30)], v0_mps=8.0)
    assert float(left_turn.xy[-1, 1]) > 1.5

    # Coordinate conversion from [x_right, y_fwd] -> ISO-8855 [X_fwd, Y_left]
    loaded = load_trajectories(
        np.array([[1.8, 20.0], [1.8, 30.0]]),
        coord_convention="x_right_y_fwd",
    )[0]
    assert np.allclose(loaded.xy[0], [20.0, -1.8])


def test_end_to_end_auto_calibration_on_driving_sample():
    sample_path = Path("/home/antigravity/auto_cam_calib/samples/highway_dashcam.jpg")
    if not sample_path.exists():
        pytest.skip("Sample driving photo not present")

    from autocam_bev.calibrator import AutoCameraCalibrator

    calibrator = AutoCameraCalibrator()
    calib = calibrator.calibrate_from_path(sample_path)

    # Sanity-check inferred automotive parameters
    assert 45.0 <= calib.intrinsics.hfov_deg <= 125.0
    assert 0.85 <= calib.extrinsics.height_m <= 2.40
    assert -10.0 <= calib.extrinsics.pitch_down_deg <= 15.0
    assert -8.0 <= calib.extrinsics.roll_deg <= 8.0
    assert -10.0 <= calib.extrinsics.yaw_left_deg <= 10.0

    import cv2

    bgr = cv2.imread(str(sample_path))
    trajs = make_demo_alpamayo_trajectories("multimodal_highway")
    overlay = render_trajectory_overlay(bgr, calib, trajs)
    bev = render_bev_topdown_panel(bgr, calib, trajs)
    assert overlay.shape == bgr.shape
    assert bev.ndim == 3 and bev.shape[2] == 3
