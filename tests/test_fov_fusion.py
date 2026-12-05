"""Empirical FoV fusion and split isolation."""

import json

import numpy as np
import pytest

from autocam_bev.calibration.evidence import _fuse_foundation_hfov, fuse_perspective_hfov
from autocam_bev.calibration.fusion import FoVCalibrationFrame, FoVFusionProfile, fit_fov_profile
from autocam_bev.fov_profile_cli import main


def _frames(group, size, seed):
    rng = np.random.default_rng(seed)
    frames = []
    for reference in np.linspace(55.0, 78.0, size):
        shared = rng.normal(0.0, 0.9)
        frames.append(FoVCalibrationFrame(group, reference, {
            "geocalib": reference + 8.0 + shared,
            "moge": reference + 6.0 + shared + rng.normal(0.0, 0.3),
            "anycalib": reference + 3.0 + rng.normal(0.0, 0.35),
        }))
    return frames


def test_fov_profile_learns_bias_and_covariance_and_handles_a_missing_model():
    profile = fit_fov_profile(_frames("rig_a", 30, 30))
    restored = FoVFusionProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
    assert restored == profile
    assert profile.covariance_deg2[0][1] > 0.1
    assert profile.bias_deg[0] == pytest.approx(8, abs=0.5)

    estimate, precision, used = fuse_perspective_hfov(960, 600, 78, 76, None, profile)
    assert used and precision > 0
    assert estimate == pytest.approx(70, abs=0.5)
    unchanged = _fuse_foundation_hfov(960, 600, 78, 76, 73)
    assert fuse_perspective_hfov(960, 600, 78, 76, 73, None) == (*unchanged, False)


def test_fov_cli_scores_only_disjoint_rigs(tmp_path):
    def write(path, frames):
        path.write_text(json.dumps([{
            "rig_id": frame.rig_id, "reference_hfov_deg": frame.reference_hfov_deg,
            "model_hfov_deg": frame.model_hfov_deg, "image_size": [960, 600],
        } for frame in frames]))

    train = tmp_path / "train.json"
    evaluation = tmp_path / "evaluation.json"
    out = tmp_path / "profile.json"
    write(train, _frames("train", 30, 1))
    write(evaluation, _frames("independent", 8, 2))
    args = ["--training", str(train), "--output", str(out)]
    assert main(args + ["--evaluation", str(train)]) == 1
    assert not out.exists()
    assert main(args + ["--evaluation", str(evaluation)]) == 0
    report = json.loads(out.read_text())
    score = report["evaluation"]
    assert score["rigs"] == ["independent"]
    assert score["profile_mean_abs_error_deg"] < score["heuristic_mean_abs_error_deg"]
