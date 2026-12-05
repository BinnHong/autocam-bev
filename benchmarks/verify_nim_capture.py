"""Replay one NCF capture through the local Alpamayo request builder."""

from __future__ import annotations

import argparse
import base64
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from autocam_bev.integrations.ego_history import FRAME_INTERVAL_US, HISTORY_COUNT
from autocam_bev.integrations.nim_capture import prepare_trajectory_request
from autocam_bev.json_io import write_bytes, write_json
from benchmarks.ncf_data import EgoPoses, NativeClip


def replay_capture(clip: NativeClip, sweeps: list[int], request_output: Path | None = None) -> dict:
    images, timing = clip.load_images(sweeps)
    capture_us = timing[-1].camera_us
    source_times, source_poses = clip.ego_pose_samples()
    history_times = capture_us + np.arange(1 - HISTORY_COUNT, 1) * FRAME_INTERVAL_US
    with TemporaryDirectory(prefix="autocam-nim-capture-") as directory:
        root = Path(directory)
        frames = []
        for image, frame in zip(images, timing, strict=True):
            filename = f"{frame.native_index}.jpg"
            if not cv2.imwrite(str(root / filename), image):
                raise OSError(f"Cannot encode native frame {frame.native_index} as JPEG.")
            frames.append({"path": filename, "timestamp_us": frame.camera_us})
        manifest = root / "capture.json"
        write_json(manifest, {
            "prediction_timestamp_us": capture_us,
            "cameras": [{"name": clip.camera, "frames": frames}],
            "ego_poses": [
                {"timestamp_us": int(t), "xyz_world_m": pose[:, 3].tolist(),
                 "rotation_world_from_ego": pose[:, :3].tolist()}
                for t, pose in zip(source_times, source_poses, strict=True)
                if history_times[0] - 200_000 <= t <= capture_us + 200_000
            ],
        })
        request_path = root / "request.json"
        prepare_trajectory_request(manifest, request_path)
        body = request_path.read_bytes()
        payload = json.loads(body)
        for image_uri, frame in zip(payload["images"], frames, strict=True):
            if base64.b64decode(image_uri.split(",", 1)[1]) != (root / frame["path"]).read_bytes():
                raise ValueError("A decoded request image differs from its capture input.")

    timeline = EgoPoses(source_times, source_poses)
    world_from_prediction = timeline.at(capture_us)
    reference = np.stack([np.linalg.solve(world_from_prediction, timeline.at(t)) for t in history_times])
    history = payload["egomotion"]
    positions = np.asarray(history["ego_history_xyz"])
    rotations = np.asarray(history["ego_history_rot"])
    np.testing.assert_allclose(positions, reference[:, :3, 3], rtol=0, atol=1e-10)
    np.testing.assert_allclose(rotations, reference[:, :3, :3], rtol=0, atol=1e-10)
    nominal_camera_times = capture_us + np.arange(1 - len(timing), 1) * FRAME_INTERVAL_US
    camera_timing_errors = [
        frame.camera_us - int(timestamp)
        for frame, timestamp in zip(timing, nominal_camera_times, strict=True)
    ]
    if request_output is not None:
        write_bytes(request_output, body)
    return {
        "clip_uuid": clip.provenance.get("clip_uuid"),
        "sweeps": sweeps,
        "prediction_timestamp_us": capture_us,
        "native_frame_indices": [frame.native_index for frame in timing],
        "camera": clip.camera,
        "frame_size": clip.camera_model["resolution"],
        "camera_timing_errors_us": camera_timing_errors,
        "ego_history_poses": len(positions),
        "ego_history_interval_us": FRAME_INTERVAL_US,
        "max_position_delta_m": float(np.max(np.abs(positions - reference[:, :3, 3]))),
        "max_rotation_element_delta": float(np.max(np.abs(rotations - reference[:, :3, :3]))),
        "request_bytes": len(body),
        "request_sha256": hashlib.sha256(body).hexdigest(),
        "capture_sha256": clip.input_hashes(include_ego_poses=True),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-dir", type=Path, required=True)
    parser.add_argument("--camera", default="camera_front_wide_120fov")
    parser.add_argument("--source-revision", help="Dataset release or commit for local input provenance.")
    parser.add_argument("--sweeps", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--request-output", type=Path, help="Optionally write the canonical NIM request to a local file.")
    args = parser.parse_args()
    if args.request_output is not None and args.request_output.resolve() == args.output.resolve():
        parser.error("Use distinct request and verification paths.")
    clip = NativeClip(args.clip_dir, args.camera)
    report = {
        "schema_version": 1,
        "dataset_revision": args.source_revision,
        "packages": {name: version(name) for name in ("opencv-python-headless", "numpy", "scipy", "Pillow", "pyarrow")},
        **replay_capture(clip, args.sweeps, args.request_output),
    }
    write_json(args.output, report)
    print(f"Saved offline Alpamayo input verification to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
