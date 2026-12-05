"""Resample world-frame vehicle poses into the Alpamayo prediction-time ego frame."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HISTORY_COUNT = 16
FRAME_INTERVAL_US = 100_000


def timestamp_us(value: Any, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer timestamp in microseconds.")
    return value


def proper_rotation_matrices(rotations: np.ndarray) -> bool:
    return bool(
        np.allclose(np.swapaxes(rotations, -1, -2) @ rotations, np.eye(3), atol=0.005)
        and np.allclose(np.linalg.det(rotations), 1.0, atol=0.005)
    )


def sample_relative_ego_poses(
    poses: Any, prediction_us: int, offsets_us: np.ndarray, max_gap_us: int
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate timestamped world poses in the vehicle frame at prediction time."""
    offsets = np.asarray(offsets_us, dtype=np.float64)
    if offsets.ndim != 1 or len(offsets) == 0 or not np.isfinite(offsets).all():
        raise ValueError("Pose sample offsets must be a nonempty, finite array of microseconds.")
    if max_gap_us <= 0:
        raise ValueError("The pose gap limit must be positive.")
    if not isinstance(poses, list) or len(poses) < 2 or any(not isinstance(pose, dict) for pose in poses):
        raise ValueError("ego_poses must contain at least two timestamped world poses.")
    times_us = [timestamp_us(pose.get("timestamp_us"), "ego_poses timestamp_us") - prediction_us for pose in poses]
    if any(left >= right for left, right in zip(times_us, times_us[1:])):
        raise ValueError("Ego poses must be in strictly increasing capture order.")

    sample_times, lookup = np.unique(np.r_[offsets, 0.0], return_inverse=True)
    if times_us[0] > sample_times[0] or times_us[-1] < sample_times[-1]:
        raise ValueError("Ego poses must cover the requested pose interval and prediction timestamp.")
    times = np.asarray(times_us, dtype=np.float64)
    right = np.searchsorted(times, sample_times)
    interpolated = right[times[right] != sample_times]
    if np.any(times[interpolated] - times[interpolated - 1] > max_gap_us):
        raise ValueError("A requested timestamp falls inside a pose gap larger than the configured limit.")

    positions = np.asarray([pose.get("xyz_world_m") for pose in poses], dtype=np.float64)
    rotations = np.asarray([pose.get("rotation_world_from_ego") for pose in poses], dtype=np.float64)
    if positions.shape != (len(poses), 3) or not np.isfinite(positions).all():
        raise ValueError("Each ego pose must have a finite xyz_world_m position in metres.")
    if rotations.shape != (len(poses), 3, 3) or not proper_rotation_matrices(rotations):
        raise ValueError("Each rotation_world_from_ego must be a proper 3×3 rotation matrix.")

    sampled_positions = np.column_stack([np.interp(sample_times, times, axis) for axis in positions.T])
    sampled_rotations = Slerp(times, Rotation.from_matrix(rotations))(sample_times).as_matrix()
    origin = lookup[-1]
    world_to_prediction = sampled_rotations[origin].T
    translations = (sampled_positions - sampled_positions[origin]) @ world_to_prediction.T
    local_rotations = world_to_prediction @ sampled_rotations
    local_rotations[origin] = np.eye(3)
    return translations[lookup[:-1]], local_rotations[lookup[:-1]]


def build_ego_history(poses: Any, prediction_us: int, max_gap_us: int) -> dict:
    """Sample a measured pose history at 10 Hz and express it relative to its final pose."""
    offsets = np.arange(1 - HISTORY_COUNT, 1) * FRAME_INTERVAL_US
    positions, rotations = sample_relative_ego_poses(poses, prediction_us, offsets, max_gap_us)
    return {"ego_history_xyz": positions.tolist(), "ego_history_rot": rotations.tolist()}
