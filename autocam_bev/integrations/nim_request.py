"""Validate the camera layout and ego-motion in an Alpamayo 2 trajectory request."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .ego_history import HISTORY_COUNT, proper_rotation_matrices

MAX_REQUEST_BYTES = 128 * 1024 * 1024

_CAMERA_NAMES = {
    "cross_left": "camera_cross_left_120fov",
    "front_wide": "camera_front_wide_120fov",
    "cross_right": "camera_cross_right_120fov",
    "rear_left": "camera_rear_left_70fov",
    "rear_right": "camera_rear_right_70fov",
    "front_tele": "camera_front_tele_30fov",
}


def _validate_egomotion(history: Any) -> None:
    if not isinstance(history, dict):
        raise ValueError("Alpamayo trajectory requests need an egomotion object.")
    positions = np.asarray(history.get("ego_history_xyz"), dtype=np.float64)
    rotations = history.get("ego_history_rot")
    if positions.shape != (HISTORY_COUNT, 3) or not np.isfinite(positions).all():
        raise ValueError("ego_history_xyz must contain 16 finite XYZ translations in metres.")
    if not np.allclose(positions[-1], 0.0, rtol=0, atol=0.01):
        raise ValueError("The latest ego translation must be at the prediction-time origin.")
    if not isinstance(rotations, list) or len(rotations) != HISTORY_COUNT:
        raise ValueError("ego_history_rot must contain 16 rotations.")

    for index, value in enumerate(rotations):
        rotation = np.asarray(value, dtype=np.float64)
        if not np.isfinite(rotation).all():
            raise ValueError(f"Ego rotation {index} must be finite.")
        if rotation.shape == (4,):
            length = np.linalg.norm(rotation)
            if not np.isclose(length, 1.0, rtol=0, atol=0.005):
                raise ValueError(f"Ego rotation {index} needs a scalar-first unit quaternion.")
            rotation = Rotation.from_quat(rotation[[1, 2, 3, 0]] / length).as_matrix()
        elif rotation.shape == (3, 3):
            if not proper_rotation_matrices(rotation):
                raise ValueError(f"Ego rotation {index} must be a proper rotation matrix.")
        else:
            raise ValueError(f"Ego rotation {index} needs a 3×3 matrix or scalar-first quaternion.")
        if index == HISTORY_COUNT - 1 and not np.allclose(rotation, np.eye(3), rtol=0, atol=0.001):
            raise ValueError("The latest ego rotation must be the identity.")


def validate_camera_order(cameras: Any) -> None:
    if not isinstance(cameras, list) or not cameras:
        raise ValueError("camera_order must be a nonempty array of Alpamayo driving cameras.")
    names = []
    for camera in cameras:
        if not isinstance(camera, str):
            raise ValueError("Each camera name must be a string.")
        full_name = _CAMERA_NAMES.get(camera, camera)
        if full_name not in _CAMERA_NAMES.values():
            raise ValueError(f"Unknown Alpamayo 2 driving camera {camera!r}.")
        names.append(full_name)
    if len(set(names)) != len(names):
        raise ValueError("camera_order contains duplicate cameras.")


def validate_trajectory_request(payload: Any) -> None:
    """Check the request contract without decoding or re-encoding its images."""
    if not isinstance(payload, dict) or payload.get("task") not in (None, "trajectory"):
        raise ValueError("Expected an Alpamayo NIM trajectory request object.")
    if payload.get("mode") not in (None, "trajectory"):
        raise ValueError("This client sends trajectory requests only.")
    cameras = payload.get("camera_order")
    if cameras is None:
        cameras = list(_CAMERA_NAMES)
    validate_camera_order(cameras)
    frame_count = payload.get("num_frames_per_camera", 4)
    if type(frame_count) is not int or frame_count <= 0:
        raise ValueError("num_frames_per_camera must be a positive integer.")
    images = payload.get("images")
    if not isinstance(images, list) or len(images) != len(cameras) * frame_count:
        raise ValueError("images must match camera_order × num_frames_per_camera, in camera-major order.")
    if any(not isinstance(value, str) or not value.strip() for value in images):
        raise ValueError("Each camera frame must be a nonempty base64 image string.")
    _validate_egomotion(payload.get("egomotion"))


def encode_trajectory_request(payload: dict[str, Any]) -> bytes:
    """Serialize the exact HTTP body used by both the capture builder and the client."""
    validate_trajectory_request(payload)
    try:
        data = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    except (ValueError, TypeError) as exc:
        raise ValueError("The Alpamayo request must be valid JSON.") from exc
    if len(data) > MAX_REQUEST_BYTES:
        raise ValueError("The Alpamayo request exceeds the NIM 128 MiB body limit.")
    return data
