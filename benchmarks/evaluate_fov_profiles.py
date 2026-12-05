"""Pilot a learned FoV profile by holding out one dataset group at a time."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from autocam_bev.calibration.evidence import score_fov_profile
from autocam_bev.calibration.fusion import FOV_MODELS, FoVCalibrationFrame, fit_fov_profile
from autocam_bev.json_io import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/fov_profile_holdout.json"))
    args = parser.parse_args()
    source = args.benchmark_results.read_bytes()
    benchmark = json.loads(source)

    frames = []
    excluded = []
    for row in benchmark["per_scene"]:
        estimates = row.get("foundation_hfov_deg", {})
        if any(estimates.get(name) is None for name in FOV_MODELS):
            excluded.append(row["scene_id"])
            continue
        calibration = row["calibration"]
        size = calibration["reference_intrinsics"]
        frames.append(FoVCalibrationFrame(
            row["dataset"], calibration["reference_hfov_deg"], estimates, (size["width"], size["height"]),
        ))
    groups = list(dict.fromkeys(frame.rig_id for frame in frames))
    if len(groups) < 2:
        raise ValueError("The pilot needs FoV measurements from multiple dataset groups.")

    folds = {}
    for group in groups:
        train = [frame for frame in frames if frame.rig_id != group]
        evaluation = [frame for frame in frames if frame.rig_id == group]
        profile = fit_fov_profile(train)
        folds[group] = {"profile": profile.to_dict(), "scores": score_fov_profile(profile, evaluation)}

    summary = {
        key: sum(fold["scores"][key] * fold["scores"]["frames"] for fold in folds.values()) / len(frames)
        for key in ("profile_mean_abs_error_deg", "heuristic_mean_abs_error_deg")
    }
    report = {
        "evaluation": "leave_one_dataset_group_out",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "frames": len(frames),
        "excluded_scenes": excluded,
        "mean_abs_error_deg": summary,
        "folds": folds,
    }
    write_json(args.output, report)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
