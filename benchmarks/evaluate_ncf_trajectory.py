"""Score a saved NIM response or a constant-velocity baseline on a local NCF clip."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from autocam_bev.integrations.ego_history import sample_relative_ego_poses
from autocam_bev.integrations.nim_evaluation import evaluate_nim_response
from autocam_bev.json_io import write_json
from benchmarks.ncf_data import NativeClip


def _constant_velocity(reference: dict) -> tuple[dict, float]:
    start_us, end_us = -600_000, -100_000
    prediction_us = reference["prediction_timestamp_us"]
    poses = reference["ego_poses"]
    if not any(prediction_us + end_us <= pose["timestamp_us"] <= prediction_us for pose in poses):
        raise ValueError("The constant-velocity estimate needs a past pose bracketing its final velocity sample.")
    positions, _ = sample_relative_ego_poses(
        poses, prediction_us, np.array([start_us, end_us]), 200_000,
    )
    velocity = (positions[1] - positions[0]) / ((end_us - start_us) / 1e6)
    velocity[2] = 0.0
    future_times = np.arange(1, 65, dtype=np.float64) * 0.1
    return {
        "task": "trajectory",
        "time_step": 0.1,
        "pred_trajectories": [(future_times[:, None] * velocity).tolist()],
        "pred_rotations": [np.repeat(np.eye(3)[None, :, :], len(future_times), axis=0).tolist()],
    }, float(np.linalg.norm(velocity))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-dir", type=Path, required=True)
    parser.add_argument("--camera", default="camera_front_wide_120fov")
    parser.add_argument("--source-revision", help="Dataset release or commit for local input provenance.")
    parser.add_argument("--sweeps", type=int, nargs="+", required=True, help="Sweep IDs for the camera query frames.")
    parser.add_argument("--response", type=Path, help="Existing NIM response aligned with the single selected sweep.")
    parser.add_argument("--reference-output", type=Path, help="Optional measured reference JSON for a single sweep.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.sweeps != sorted(set(args.sweeps)) or min(args.sweeps) < 0:
        parser.error("Supply distinct nonnegative sweep IDs in increasing order.")
    if (args.response is not None or args.reference_output is not None) and len(args.sweeps) != 1:
        parser.error("Specify exactly one sweep when scoring a response or exporting its reference.")
    paths = [path.resolve() for path in (args.output, args.response, args.reference_output) if path is not None]
    if len(set(paths)) != len(paths):
        parser.error("Use distinct output, response and reference paths.")

    clip = NativeClip(args.clip_dir, args.camera)
    timestamps, matrices = clip.ego_pose_samples()
    poses = [
        {"timestamp_us": int(timestamp), "xyz_world_m": matrix[:, 3].tolist(),
         "rotation_world_from_ego": matrix[:, :3].tolist()}
        for timestamp, matrix in zip(timestamps, matrices, strict=True)
    ]
    saved_response = args.response.read_bytes() if args.response is not None else None
    results = []
    for frame in clip.frame_timings(args.sweeps):
        reference = {"prediction_timestamp_us": frame.camera_us, "ego_poses": poses}
        if saved_response is None:
            response, speed = _constant_velocity(reference)
        else:
            response, speed = json.loads(saved_response), None
        result = evaluate_nim_response(response, reference)
        results.append({
            "sweep_index": frame.sweep_index,
            "native_frame_index": frame.native_index,
            "baseline_speed_mps": speed,
            **result,
        })
        if args.reference_output is not None:
            write_json(args.reference_output, reference)
    report = {
        "schema_version": 1,
        "dataset_revision": args.source_revision,
        "clip_uuid": clip.provenance.get("clip_uuid"),
        "camera": clip.camera,
        "capture_sha256": clip.input_hashes(include_ego_poses=True),
        "prediction_source": "constant_velocity_zero_yaw_baseline" if saved_response is None else "saved_nim_response",
        "response_sha256": hashlib.sha256(saved_response).hexdigest() if saved_response is not None else None,
        "results": results,
    }
    write_json(args.output, report)
    print(f"Saved trajectory evaluation to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
