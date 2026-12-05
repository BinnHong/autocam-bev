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


@pytest.mark.model_integration
def test_end_to_end_auto_calibration_on_driving_sample():
    sample_path = Path(__file__).resolve().parents[1] / "samples" / "highway_dashcam.jpg"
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


@pytest.mark.model_integration
def test_variable_frame_loader_and_multiframe_consensus(tmp_path: Path):
    import cv2
    from autocam_bev.calibrator import (
        AutoCameraCalibrator,
        CalibratorConfig,
        _weighted_median,
        load_calibration_frames,
    )
    from autocam_bev.cli import main as cli_main

    # Outlier-robust weighted median check (single extreme outlier at 150.0 ignored)
    med = _weighted_median([80.0, 82.0, 81.5, 150.0], [1.0, 1.2, 1.1, 0.4])
    assert 80.0 <= med <= 82.0

    sample_a = Path(__file__).resolve().parents[1] / "samples" / "highway_dashcam.jpg"
    if not sample_a.exists():
        pytest.skip("Sample driving photo not present")

    bgr_a = cv2.imread(str(sample_a))
    # Simulate a second frame from the same camera with slight brightness/noise shift
    bgr_b = np.clip(bgr_a.astype(np.int16) + 6, 0, 255).astype(np.uint8)
    f1 = tmp_path / "frame_001.jpg"
    f2 = tmp_path / "frame_002.jpg"
    cv2.imwrite(str(f1), bgr_a)
    cv2.imwrite(str(f2), bgr_b)

    # Also test video sampling via OpenCV mp4v writer
    vid_path = tmp_path / "clip.mp4"
    h, w = bgr_a.shape[:2]
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for _ in range(5):
        writer.write(bgr_a)
        writer.write(bgr_b)
    writer.release()

    vid_frames, vid_labels = load_calibration_frames(video_path=vid_path, max_frames=3)
    assert len(vid_frames) == 3
    assert len(vid_labels) == 3
    assert vid_frames[0].shape == bgr_a.shape

    # Run 2-frame consensus via CLI in fast mode -> outputs calibration.json + example_overlay.jpg
    out_dir = tmp_path / "calib_out"
    rc = cli_main(
        [
            "-i",
            str(f1),
            str(f2),
            "--speed-preset",
            "fast",
            "--output-dir",
            str(out_dir),
            "--output-prefix",
            "rig_test",
        ]
    )
    assert rc == 0
    json_out = out_dir / "rig_test_calibration.json"
    img_out = out_dir / "rig_test_example_overlay.jpg"
    assert json_out.exists()
    assert img_out.exists()

    loaded_calib = CalibrationResult.load_json(str(json_out))
    assert loaded_calib.diagnostics.num_frames_used == 2
    assert loaded_calib.diagnostics.frame_dispersion["hfov_std_deg"] < 3.0
    assert math.isclose(loaded_calib.intrinsics.hfov_deg, calib_check_fov := loaded_calib.intrinsics.hfov_deg)
    assert 45.0 <= calib_check_fov <= 125.0


def test_ftheta_and_measured_optical_center_exact_inverse():
    intr = CameraIntrinsics.from_fov(
        width=1920,
        height=1080,
        hfov_deg=126.0,
        cx=992.5,
        cy=508.0,
        distortion_model="f_theta",
        k1=-0.018,
        k2=0.003,
    )
    assert math.isclose(intr.hfov_deg, 126.0, abs_tol=1e-4)
    assert intr.needs_wide_or_center_rectification

    extr = CameraExtrinsics(
        height_m=1.42,
        lateral_offset_m=0.08,
        longitudinal_offset_m=1.50,
        pitch_down_deg=3.8,
        roll_deg=-1.1,
        yaw_left_deg=1.4,
    )
    calib = CalibrationResult(intrinsics=intr, extrinsics=extr)

    # Test both central corridor and extreme wide-angle peripheral ground points
    xy_gt = np.array(
        [
            [8.0, 0.0],
            [25.0, 0.5],
            [5.5, 5.8],   # ~47 deg lateral wide-angle periphery
            [5.5, -6.2],  # ~49 deg lateral wide-angle periphery
            [12.0, 9.5],
        ],
        dtype=np.float64,
    )
    uv, depth, valid = calib.project_bev_xy_to_image(xy_gt, z_ego=0.0)
    assert np.all(valid)
    xyz_rec, val_u = calib.unproject_image_to_ground(uv, z_ego=0.0)
    assert np.all(val_u)
    assert np.allclose(xyz_rec[:, :2], xy_gt, atol=1e-4)


@pytest.mark.model_integration
def test_ftheta_multiframe_with_heldout_center_edge_report(tmp_path: Path):
    import cv2
    from autocam_bev.cli import main as cli_main
    from autocam_bev.evaluation import evaluate_heldout_with_gt

    sample_a = Path(__file__).resolve().parents[1] / "samples" / "highway_dashcam.jpg"
    if not sample_a.exists():
        pytest.skip("Sample driving photo not present")

    src = cv2.imread(str(sample_a))
    h_s, w_s = src.shape[:2]
    src_intr = CameraIntrinsics.from_fov(w_s, h_s, hfov_deg=62.0, distortion_model="pinhole")

    # Synthesize a wide-angle F-theta camera with shifted measured optical center (cx, cy)
    w_ft, h_ft = 1280, 720
    cx_meas, cy_meas = 668.0, 336.0
    gt_ft_intr = CameraIntrinsics.from_fov(
        w_ft, h_ft, hfov_deg=60.0, cx=cx_meas, cy=cy_meas, distortion_model="f_theta", k1=-0.012
    )
    uu, vv = np.meshgrid(np.arange(w_ft, dtype=np.float64), np.arange(h_ft, dtype=np.float64))
    rays = gt_ft_intr.pixel_to_ray(np.stack([uu, vv], axis=-1), normalize=True)
    uv_src, _ = src_intr.cam_to_pixel(rays)
    ft_frame1 = cv2.remap(
        src,
        uv_src[..., 0].astype(np.float32),
        uv_src[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    ft_frame2 = np.clip(ft_frame1.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    ft_holdout = np.clip(ft_frame1.astype(np.int16) - 5, 0, 255).astype(np.uint8)

    c1 = tmp_path / "calib_1.jpg"
    c2 = tmp_path / "calib_2.jpg"
    ho = tmp_path / "heldout_3.jpg"
    cv2.imwrite(str(c1), ft_frame1)
    cv2.imwrite(str(c2), ft_frame2)
    cv2.imwrite(str(ho), ft_holdout)

    out_dir = tmp_path / "ftheta_out"
    rc = cli_main(
        [
            "-i",
            str(c1),
            str(c2),
            "--eval-image",
            str(ho),
            "--camera-model",
            "f_theta",
            "--optical-center",
            str(cx_meas),
            str(cy_meas),
            "--speed-preset",
            "fast",
            "--output-dir",
            str(out_dir),
            "--output-prefix",
            "ftheta_rig",
        ]
    )
    assert rc == 0

    calib = CalibrationResult.load_json(str(out_dir / "ftheta_rig_calibration.json"))
    assert calib.intrinsics.distortion_model == "f_theta"
    assert math.isclose(calib.intrinsics.cx, cx_meas, abs_tol=1e-4)
    assert math.isclose(calib.intrinsics.cy, cy_meas, abs_tol=1e-4)
    assert calib.diagnostics.principal_point_source == "measured_locked"
    assert calib.diagnostics.wide_angle_rectified_pass is True

    ho_rep = calib.diagnostics.heldout_reprojection
    assert ho_rep is not None
    assert ho_rep["num_heldout_frames"] == 1
    assert "center_region" in ho_rep and "edge_region" in ho_rep

    # Also verify Ground-Truth held-out Center vs. Edge evaluator directly
    gt_cal = CalibrationResult(intrinsics=gt_ft_intr, extrinsics=calib.extrinsics)
    gt_eval = evaluate_heldout_with_gt(calib, [gt_cal], heldout_labels=["heldout_gt_01"])
    assert gt_eval.center.num_points > 10
    assert gt_eval.edge.num_points > 10
    assert gt_eval.center.mean_px is not None and gt_eval.edge.mean_px is not None




@pytest.mark.parametrize("model", ["pinhole", "radial", "f_theta"])
def test_projected_pixels_match_opencv_and_scale_invariance(model):
    import cv2

    rng = np.random.default_rng(701)
    intr = CameraIntrinsics(
        width=1280, height=720, fx=605.0, fy=616.0, cx=629.0, cy=348.0,
        distortion_model=model, k1=-0.035, k2=0.002,
    )
    extr = CameraExtrinsics(
        height_m=1.42, longitudinal_offset_m=1.25, lateral_offset_m=0.17,
        pitch_down_deg=4.2, yaw_left_deg=-1.7, roll_deg=2.2,
    )
    calib = CalibrationResult(intr, extr)
    rvec, _ = cv2.Rodrigues(extr.R_ego_to_cam)
    points = rng.uniform([4.0, -4.0, -0.1], [38.0, 4.0, 0.8], (96, 3))
    if model == "f_theta":
        cv_uv, _ = cv2.fisheye.projectPoints(
            points[:, None], rvec, extr.t_ego_to_cam, intr.K, np.array([intr.k1, intr.k2, 0.0, 0.0])
        )
    else:
        coefficients = [intr.k1, intr.k2, 0.0, 0.0, 0.0] if model == "radial" else np.zeros(5)
        cv_uv, _ = cv2.projectPoints(points, rvec, extr.t_ego_to_cam, intr.K, np.asarray(coefficients))
    uv, _, valid = calib.project_ego_to_image(points)
    assert valid.all()
    np.testing.assert_allclose(uv, cv_uv.reshape(-1, 2), rtol=0, atol=1e-8)

    scale = 2.5
    scaled = CalibrationResult(intr, CameraExtrinsics(
        height_m=extr.height_m * scale,
        longitudinal_offset_m=extr.longitudinal_offset_m * scale,
        lateral_offset_m=extr.lateral_offset_m * scale,
        pitch_down_deg=extr.pitch_down_deg,
        yaw_left_deg=extr.yaw_left_deg,
        roll_deg=extr.roll_deg,
    ))
    scaled_uv, _, _ = scaled.project_ego_to_image(points * scale)
    np.testing.assert_allclose(scaled_uv, uv, rtol=0, atol=1e-8)
