"""Track road-relative pose offline from time-stamped road-plane normals."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .calibration.road_tracking import RoadObservation, RoadPoseTracker
from .camera_model import CalibrationResult
from .json_io import write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        mounting = CalibrationResult.load_json(str(args.calibration))
        raw = json.loads(args.observations.read_text(encoding="utf-8"))
        samples = raw.get("frames") if isinstance(raw, dict) else raw
        if not isinstance(samples, list) or not samples:
            raise ValueError("Expected a nonempty list of road-plane observations.")
        tracker = RoadPoseTracker(mounting)
        estimates = [asdict(tracker.update(RoadObservation(**sample))) for sample in samples]
        write_json(args.output, {
            "reference": "camera_pose_relative_to_observed_road",
            "mounting_pitch_down_deg": mounting.extrinsics.pitch_down_deg,
            "mounting_roll_deg": mounting.extrinsics.roll_deg,
            "filter": asdict(tracker.config),
            "frames": estimates,
        })
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Could not track road pose: {exc}", file=sys.stderr)
        return 1

    print(f"Saved road pose for {len(estimates)} frames to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
