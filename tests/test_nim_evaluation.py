"""Verify future-motion alignment and trajectory scores from measured world poses."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autocam_bev.integrations.nim_evaluation import evaluate_nim_response
from autocam_bev.nim_evaluate_cli import main


def _rotations(angles_deg):
    return Rotation.from_rotvec(np.column_stack([
        np.zeros((len(angles_deg), 2)), np.radians(angles_deg),
    ])).as_matrix()


@pytest.fixture
def recorded_paths():
    prediction_us = 1_800_000_000_000_000
    sample_us = np.arange(0, 6_400_001, 200_000)
    world_headings = 90.0 + np.minimum(179.0, 179.0 * sample_us / 200_000)
    reference = {
        "prediction_timestamp_us": prediction_us,
        "ego_poses": [
            {"timestamp_us": prediction_us + int(timestamp), "xyz_world_m": [45, 70 + 4 * timestamp / 1e6, 2],
             "rotation_world_from_ego": rotation.tolist()}
            for timestamp, rotation in zip(sample_us, _rotations(world_headings), strict=True)
        ],
    }
    future_s = np.arange(1, 65) * 0.1
    positions = np.column_stack([4 * future_s, np.ones(64), np.zeros(64)])
    other = positions.copy()
    other[:, 1] = np.linspace(3.0, 0.0, 64)
    measured_headings = np.minimum(179.0, 179.0 * future_s / 0.2)
    response = {
        "task": "trajectory",
        "time_step": 0.1,
        "pred_trajectories": np.stack([positions, other]).tolist(),
        "pred_rotations": np.stack([_rotations(measured_headings + 2), _rotations(measured_headings)]).tolist(),
    }
    return response, reference


def test_trajectory_scores_use_relative_ego_pose_time_and_wrapped_heading(recorded_paths):
    report = evaluate_nim_response(*recorded_paths)
    assert report["waypoints_per_candidate"] == 64
    assert report["first_waypoint_s"] == pytest.approx(0.1)
    assert report["horizon_s"] == pytest.approx(6.4)
    one, two = report["candidates"]
    assert (one["ade_m"], one["fde_m"], one["heading_mae_deg"], one["final_heading_error_deg"]) == pytest.approx([1, 1, 2, 2])
    assert (two["ade_m"], two["fde_m"], two["heading_mae_deg"]) == pytest.approx([1.5, 0, 0])
    assert report["min_ade_candidate"] == 1
    assert report["min_fde_candidate"] == 2


def test_scoring_cli_rejects_missing_future_and_keeps_existing_report(recorded_paths, tmp_path, capsys):
    response, reference = recorded_paths
    response_file = tmp_path / "response.json"
    reference_file = tmp_path / "reference.json"
    output = tmp_path / "scores.json"
    response_file.write_text(json.dumps(response))
    reference_file.write_text(json.dumps(reference))
    args = ["--response", str(response_file), "--reference", str(reference_file), "--output", str(output)]
    assert main(args) == 0
    prior = output.read_bytes()

    reference["ego_poses"].pop()
    reference_file.write_text(json.dumps(reference))
    assert main(args) == 1
    assert "must cover" in capsys.readouterr().err
    assert output.read_bytes() == prior


def test_evaluation_rejects_an_oversized_interpolation_gap(recorded_paths):
    response, reference = recorded_paths
    del reference["ego_poses"][4]
    with pytest.raises(ValueError, match="pose gap"):
        evaluate_nim_response(response, reference)
