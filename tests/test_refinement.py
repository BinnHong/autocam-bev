"""Independent synthetic checks of measured-correspondence refinement."""

from dataclasses import replace
import json

import cv2
import numpy as np
import pytest

from autocam_bev import (
    CalibrationResult,
    CameraExtrinsics,
    CameraIntrinsics,
    ObservedFrame,
    ParameterCovariance,
    project_bev_with_uncertainty,
    refine_camera_rig,
)
from autocam_bev.evaluation import evaluate_observed_correspondences
from autocam_bev.refine_cli import main


def _scene(model="pinhole"):
    intrinsics = CameraIntrinsics(
        width=960, height=600, fx=465, fy=475, cx=451, cy=311,
        distortion_model=model, k1=-0.032 if model == "f_theta" else 0.0,
    )
    extrinsics = CameraExtrinsics(
        height_m=1.52, pitch_down_deg=3.3, roll_deg=1.7, yaw_left_deg=-1.3,
        longitudinal_offset_m=1.28, lateral_offset_m=-0.12,
    )
    truth = CalibrationResult(intrinsics, extrinsics)
    initial = CalibrationResult(
        replace(intrinsics, fx=425, fy=475 * 425 / 465),
        replace(extrinsics, height_m=1.36, pitch_down_deg=2.0, roll_deg=-0.4, yaw_left_deg=1.1),
    )
    rng = np.random.default_rng(71)
    frames = []
    rvec, _ = cv2.Rodrigues(extrinsics.R_ego_to_cam)
    for scene_id in ("calib_a", "calib_b", "eval_c"):
        points = rng.uniform([6.0, -4.0, -0.3], [31.0, 4.0, 1.8], size=(48, 3))
        if model == "f_theta":
            pixels, _ = cv2.fisheye.projectPoints(
                points[:, None], rvec, extrinsics.t_ego_to_cam, intrinsics.K,
                np.array([intrinsics.k1, 0.0, 0.0, 0.0]),
            )
        else:
            pixels, _ = cv2.projectPoints(points, rvec, extrinsics.t_ego_to_cam, intrinsics.K, None)
        pixels = pixels.reshape(-1, 2) + rng.normal(0, 0.10, size=(len(points), 2))
        frames.append(ObservedFrame(scene_id, points, pixels))
    return truth, initial, frames


@pytest.mark.parametrize("model", ["pinhole", "f_theta"])
def test_joint_refinement_improves_disjoint_opencv_observations(model):
    truth, initial, frames = _scene(model)
    outliers = frames[1].pixels.copy()
    outliers[0] += [36.0, -25.0]
    result = refine_camera_rig(initial, [frames[0], replace(frames[1], pixels=outliers)])
    assert result.diagnostics["status"] == "refined"
    assert result.diagnostics["final_rank"] == 5
    updated = result.calibration
    assert updated.intrinsics.fx == pytest.approx(truth.intrinsics.fx, abs=2.0)
    assert updated.intrinsics.cx == initial.intrinsics.cx
    assert updated.intrinsics.k1 == initial.intrinsics.k1
    assert updated.extrinsics.height_m == pytest.approx(truth.extrinsics.height_m, abs=0.025)
    assert updated.extrinsics.longitudinal_offset_m == initial.extrinsics.longitudinal_offset_m
    assert updated.extrinsics.lateral_offset_m == initial.extrinsics.lateral_offset_m
    assert initial.diagnostics.joint_refinement is None
    assert result.covariance is not None
    assert np.linalg.eigvalsh(result.covariance.matrix).min() >= 0
    before = evaluate_observed_correspondences(initial, frames[2:])
    after = evaluate_observed_correspondences(updated, frames[2:])
    assert after.overall.mean_px < 0.35
    assert after.overall.mean_px < before.overall.mean_px / 10


def test_refinement_reports_unobservable_parameters_and_honors_supplied_height():
    truth, initial, frames = _scene()
    xyz = np.tile([10.0, 0.0, 0.0], (6, 1))
    uv, _, _ = truth.project_ego_to_image(xyz)
    rejected = refine_camera_rig(initial, [ObservedFrame("a", xyz, uv), ObservedFrame("b", xyz, uv)])
    assert rejected.diagnostics["status"] == "unobservable"
    assert rejected.calibration.extrinsics == initial.extrinsics
    assert rejected.covariance is None

    initial.diagnostics.parameter_sources = {"height_m": {"source": "caller_input", "status": "supplied"}}
    with pytest.raises(ValueError, match="Cannot refine supplied"):
        refine_camera_rig(initial, frames[:2], parameters=["height_m"])
    fitted = refine_camera_rig(initial, frames[:2])
    assert fitted.diagnostics["status"] == "refined"
    assert fitted.calibration.extrinsics.height_m == initial.extrinsics.height_m
    assert "height_m" not in fitted.diagnostics["parameters"]


def test_linearized_pixel_covariance_for_log_focal_scale():
    _, camera, _ = _scene()
    covariance = ParameterCovariance(("log_focal_scale",), np.array([[0.03**2]]), "caller_supplied")
    projected = project_bev_with_uncertainty(camera, [[10.0, 1.0], [-20, 0]], covariance)
    first, behind = projected["points"]
    uv = np.array(first["pixel"])
    relative_uv = uv - [camera.intrinsics.cx, camera.intrinsics.cy]
    np.testing.assert_allclose(first["covariance_px2"], 0.03**2 * np.outer(relative_uv, relative_uv), rtol=1e-8)
    assert behind is None
    with pytest.raises(ValueError, match="positive semidefinite"):
        ParameterCovariance(("log_focal_scale",), [[-1.0]], "caller_supplied")


def test_refinement_cli_writes_independent_scores_and_uncertainty(tmp_path):
    _, initial, frames = _scene()
    calibration_path = tmp_path / "camera.json"
    initial.save_json(str(calibration_path))

    def save_frames(path, observations):
        path.write_text(json.dumps({"frames": [
            {"frame": f.frame_id, "points_ego": f.points_ego.tolist(), "uv_gt": f.pixels.tolist()}
            for f in observations
        ]}))

    fit_path = tmp_path / "fit.json"
    eval_path = tmp_path / "eval.json"
    trajectory = tmp_path / "trajectory.json"
    output = tmp_path / "out" / "refined.json"
    save_frames(fit_path, frames[:2])
    save_frames(eval_path, frames[2:])
    trajectory.write_text(json.dumps([[8.0, 0.0], [15.0, 1.1]]))
    args = [
        "--calibration", str(calibration_path), "--observations", str(fit_path),
        "--output", str(output), "--trajectory", str(trajectory),
    ]
    assert main(args + ["--eval-observations", str(fit_path)]) == 1
    assert not output.exists()
    assert main(args + ["--eval-observations", str(eval_path)]) == 0
    payload = CalibrationResult.load_json(str(output)).diagnostics.joint_refinement
    assert payload["status"] == "refined"
    assert payload["heldout"]["after"]["overall"]["num_points"] == 48
    assert len(payload["trajectory_uncertainty"][0]["points"]) == 2
