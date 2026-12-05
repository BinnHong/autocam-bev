"""Regression checks for benchmark reference handling and failure accounting."""

from dataclasses import replace
import json

import cv2
import numpy as np
import pytest
import torch

from autocam_bev.camera_model import CalibrationResult, CameraExtrinsics, CameraIntrinsics
from autocam_bev.calibrator import _parameter_sources
from autocam_bev.evaluation import evaluate_heldout_correspondences_json, evaluate_heldout_with_gt
from benchmarks.evaluate_datasets import GroundTruthSample, compute_trajectory_metrics
from benchmarks.evaluate_wide_angle_heldout import _evaluate_case


def _reference() -> CalibrationResult:
    return CalibrationResult(
        CameraIntrinsics.from_fov(width=640, height=480, hfov_deg=70.0),
        CameraExtrinsics(height_m=1.5, longitudinal_offset_m=0.0),
    )


def test_reference_visibility_controls_projection_denominators():
    gt = _reference()
    pred = replace(gt, extrinsics=replace(gt.extrinsics, longitudinal_offset_m=4.0))
    points = np.array([[3.0, 0.0], [8.0, 0.0], [10.0, 50.0]])
    result = evaluate_heldout_with_gt(
        pred, [gt], eval_points_ego_list=[points], align_longitudinal_origin=False
    ).to_dict()
    assert result["overall"]["num_points"] == 1
    assert result["overall"]["max_px"] > 0
    assert result["coverage"] == {
        "input_points": 3,
        "reference_points": 2,
        "valid_projections": 1,
        "in_frame_predictions": 1,
        "invalid_projections": 1,
        "valid_projection_rate": 0.5,
        "in_frame_prediction_rate": 0.5,
        "rejection_rate": 0.5,
        "frames_without_reference": 0,
        "failed_frames": 0,
        "failure_rate": 0.0,
    }

    aligned = compute_trajectory_metrics(gt, pred, points, align_longitudinal_origin=True)
    strict = compute_trajectory_metrics(gt, pred, points)
    assert aligned["longitudinal_origin_aligned"] is True
    assert aligned["overall"]["mean_px"] == 0.0
    assert aligned["bev_backprojection"]["mean_m"] == 0.0
    assert strict["longitudinal_origin_aligned"] is False
    assert strict["coverage"]["valid_projections"] == 1
    assert strict["bev_backprojection"]["mean_m"] == 4.0
    assert pred.extrinsics.longitudinal_offset_m == 4.0


def test_failed_and_outside_image_predictions_are_distinguishable(tmp_path):
    gt = _reference()
    pred = replace(gt, extrinsics=replace(gt.extrinsics, lateral_offset_m=20.0))
    points = np.array([[2.0, 0.0, 0.5], [5.0, 0.0, 0.5]])
    uv, _, _ = gt.project_ego_to_image(points)
    path = tmp_path / "gt.json"
    path.write_text(json.dumps([
        {"frame": "observations", "points_ego": points.tolist(), "uv_gt": uv.tolist()},
        {"frame": "empty", "points_ego": [], "uv_gt": []},
    ]))

    result = evaluate_heldout_correspondences_json(pred, path).to_dict()
    assert result["reference_type"] == "supplied_3d_2d_correspondences"
    assert result["coverage"]["valid_projections"] == 2
    assert result["coverage"]["in_frame_predictions"] == 0
    assert result["coverage"]["frames_without_reference"] == 1
    assert result["overall"]["max_px"] > 640

    behind = replace(pred, extrinsics=replace(pred.extrinsics, longitudinal_offset_m=10.0))
    failed = evaluate_heldout_correspondences_json(behind, path).to_dict()
    assert failed["coverage"]["reference_points"] == 2
    assert failed["coverage"]["failed_frames"] == 1
    assert failed["coverage"]["failure_rate"] == 1.0
    assert failed["overall"]["mean_px"] is None


def test_heldout_case_keeps_reference_height_and_uses_calibration_side_priors(tmp_path):
    reference = _reference()
    training_intr = replace(reference.intrinsics, cx=300.0)
    training_reference = replace(reference, intrinsics=training_intr)
    image_path = tmp_path / "frame.png"
    assert cv2.imwrite(str(image_path), np.zeros((480, 640, 3), np.uint8))
    train = GroundTruthSample("fixture", "calibration", image_path, training_reference, np.empty((0, 2)))
    heldout = GroundTruthSample("fixture", "heldout", image_path, reference, np.empty((0, 2)))

    class FixedCalibrator:
        draws = []

        def calibrate_frames(self, images, **kwargs):
            self.draws.append(torch.rand(1).item())
            center = kwargs["principal_point_xy"]
            if center is not None:
                assert center == (training_intr.cx, training_intr.cy)
            return type("CalibrationRun", (), {"calibration": reference})()

    calibrator = FixedCalibrator()
    report = _evaluate_case(calibrator, [train], [heldout], sensitivity_height_m=1.87)
    assert len(calibrator.draws) == 2 and calibrator.draws[0] == calibrator.draws[1]
    variant = report["variants"]["pinhole_fixed_center"]
    assert report["calibration_principal_point_source"] == "calibration"
    assert report["heldout_reference_extrinsics"]["heldout"]["height_m"] == 1.50
    assert variant["heldout"]["overall"]["mean_px"] == 0.0
    assert variant["height_sensitivity"]["overall"]["mean_px"] > 0.0
    assert reference.extrinsics.height_m == 1.50
    with pytest.raises(ValueError, match="disjoint"):
        _evaluate_case(calibrator, [train], [train])


def test_parameter_sources_roundtrip_without_adding_metadata_to_legacy_calibrations():
    calibration = _reference()
    legacy = calibration.to_dict()
    assert "parameter_sources" not in legacy["diagnostics"]
    assert CalibrationResult.from_dict(legacy).to_dict() == legacy

    sources = _parameter_sources(
        height_supplied=False,
        offset_supplied=False,
        center_supplied=True,
        num_road_plane_fits=1,
        num_frames=2,
    )
    calibration.diagnostics.parameter_sources = sources
    decoded = CalibrationResult.from_dict(calibration.to_dict())
    assert decoded.extrinsics == calibration.extrinsics
    assert decoded.diagnostics.parameter_sources == sources
    assert sources["height_m"]["status"] == "estimated_with_fallbacks"
    assert sources["longitudinal_offset_m"]["status"] == "not_observed"
    assert sources["principal_point"]["status"] == "locked"
