"""Prepare an Alpamayo 2 trajectory request from a timestamped local capture."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any

from PIL import Image

from ..json_io import write_bytes
from .ego_history import FRAME_INTERVAL_US, build_ego_history, timestamp_us
from .nim_request import MAX_REQUEST_BYTES, encode_trajectory_request, validate_camera_order

_IMAGE_TYPES = {"JPEG": "jpeg", "PNG": "png", "WEBP": "webp", "BMP": "bmp"}


def _camera_paths(
    cameras: Any, root: Path, prediction_us: int, max_skew_us: int
) -> tuple[list[str], int, list[Path]]:
    if not isinstance(cameras, list) or not cameras or any(not isinstance(camera, dict) for camera in cameras):
        raise ValueError("cameras must be a nonempty list of named frame groups.")
    names = [camera.get("name") for camera in cameras]
    validate_camera_order(names)

    groups = [camera.get("frames") for camera in cameras]
    if any(not isinstance(group, list) or not group for group in groups):
        raise ValueError("Every camera requires a nonempty frame list.")
    frame_count = len(groups[0])
    if any(len(group) != frame_count for group in groups):
        raise ValueError("All cameras must have the same number of frames.")

    paths = []
    for name, group in zip(names, groups, strict=True):
        previous = None
        for index, frame in enumerate(group):
            if not isinstance(frame, dict) or not isinstance(frame.get("path"), str) or not frame["path"].strip():
                raise ValueError(f"Frame {index} of {name} needs a local image path.")
            actual_us = timestamp_us(frame.get("timestamp_us"), f"{name} frame {index} timestamp_us")
            if previous is not None and previous >= actual_us:
                raise ValueError(f"Frames of {name} must be in strictly increasing capture order.")
            if actual_us > prediction_us:
                raise ValueError(f"Frame {index} of {name} was captured after the prediction timestamp.")
            expected_us = prediction_us + (index + 1 - frame_count) * FRAME_INTERVAL_US
            if abs(actual_us - expected_us) > max_skew_us:
                raise ValueError(f"Frame {index} of {name} exceeds the configured camera time tolerance.")
            previous = actual_us
            paths.append((root / frame["path"]).resolve())
    return names, frame_count, paths


def _encode_images(paths: list[Path]) -> list[str]:
    remaining_bytes = MAX_REQUEST_BYTES
    common_size = None
    images = []
    for path in paths:
        with path.open("rb") as stream:
            raw = stream.read((remaining_bytes // 4) * 3 + 1)
        if 4 * ((len(raw) + 2) // 3) > remaining_bytes:
            raise ValueError("Encoded camera frames exceed the NIM 128 MiB body limit.")
        if not raw:
            raise ValueError(f"Camera image {path.name} is empty.")
        try:
            with Image.open(BytesIO(raw)) as frame:
                image_type = _IMAGE_TYPES.get(frame.format)
                width, height = frame.size
                if image_type is None:
                    raise ValueError(f"Camera image {path.name} must be JPEG, PNG, WebP or BMP.")
                if min(width, height) < 2 or max(width, height) > 200 * min(width, height):
                    raise ValueError(f"Camera image {path.name} is outside the NIM image dimension limits.")
                if common_size is None:
                    common_size = frame.size
                if frame.size != common_size:
                    raise ValueError("All camera images must have identical dimensions.")
                frame.load()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Cannot decode camera image {path.name}.") from exc
        encoded = f"data:image/{image_type};base64,{base64.b64encode(raw).decode('ascii')}"
        remaining_bytes -= len(encoded)
        if remaining_bytes < 0:
            raise ValueError("Encoded camera frames exceed the NIM 128 MiB body limit.")
        images.append(encoded)
    return images


def prepare_trajectory_request(
    manifest_path: Path, output_path: Path, *, max_frame_skew_us: int = 20_000, max_pose_gap_us: int = 200_000
) -> tuple[int, int]:
    """Write a canonical NIM request locally and return camera and per-camera frame counts."""
    if max_frame_skew_us < 0 or max_pose_gap_us <= 0:
        raise ValueError("The camera tolerance must be nonnegative and the pose gap limit must be positive.")
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict):
        raise ValueError("Expected a capture manifest object.")
    prediction_us = timestamp_us(manifest.get("prediction_timestamp_us"), "prediction_timestamp_us")
    cameras, frames_per_camera, image_paths = _camera_paths(
        manifest.get("cameras"), manifest_path.parent, prediction_us, max_frame_skew_us
    )
    output = output_path.resolve()
    if output == manifest_path.resolve() or output in image_paths:
        raise ValueError("The request output must differ from the capture manifest and image paths.")
    history = build_ego_history(manifest.get("ego_poses"), prediction_us, max_pose_gap_us)
    payload = {
        "task": "trajectory",
        "camera_order": cameras,
        "num_frames_per_camera": frames_per_camera,
        "egomotion": history,
        "images": _encode_images(image_paths),
    }
    write_bytes(output_path, encode_trajectory_request(payload))
    return len(cameras), frames_per_camera
