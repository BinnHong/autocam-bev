"""Fit a perspective FoV fusion profile and score it on independent rigs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from numpy.linalg import LinAlgError

from .calibration.evidence import score_fov_profile
from .calibration.fusion import FOV_MODELS, FoVCalibrationFrame, fit_fov_profile
from .json_io import write_json


def _frames(path: Path) -> list[FoVCalibrationFrame]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("samples") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError("Expected a list of FoV samples.")
    return [
        FoVCalibrationFrame(
            item["rig_id"], item["reference_hfov_deg"], item["model_hfov_deg"],
            tuple(item["image_size"]) if "image_size" in item else None,
        )
        for item in items
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True, help="FoV samples from separate rigs.")
    parser.add_argument("--models", nargs="+", choices=FOV_MODELS, default=FOV_MODELS)
    parser.add_argument("--shrinkage", type=float, default=0.20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        train = _frames(args.training)
        evaluation = _frames(args.evaluation)
        profile = fit_fov_profile(train, models=args.models, shrinkage=args.shrinkage)
        payload = {"profile": profile.to_dict(), "evaluation": score_fov_profile(profile, evaluation)}
        write_json(args.output, payload)
    except (OSError, ValueError, KeyError, TypeError, LinAlgError) as exc:
        print(f"Could not fit FoV profile: {exc}", file=sys.stderr)
        return 1
    print(f"Saved FoV fusion profile to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
