"""Score Alpamayo NIM paths against timestamped measurements of future ego motion."""

from __future__ import annotations

from typing import Any

import numpy as np

from .alpamayo import load_nim_trajectories
from .ego_history import sample_relative_ego_poses, timestamp_us


def evaluate_nim_response(response: dict[str, Any], reference: dict[str, Any], max_pose_gap_us: int = 200_000) -> dict:
    """Compare each candidate with measured XY and yaw in the prediction-time ego frame."""
    if not isinstance(response, dict) or not isinstance(reference, dict):
        raise ValueError("Expected a NIM response object and a reference pose object.")
    prediction_us = timestamp_us(reference.get("prediction_timestamp_us"), "prediction_timestamp_us")
    candidates = load_nim_trajectories(response)
    times_s = candidates[0].timestamps_s
    with np.errstate(over="ignore"):
        offsets_us = np.rint(times_s * 1e6)
    if not np.isfinite(offsets_us).all() or offsets_us[0] <= 0 or np.any(np.diff(offsets_us) <= 0):
        raise ValueError("Trajectory timestamps must resolve to distinct positive microseconds.")
    measured_positions, measured_rotations = sample_relative_ego_poses(
        reference.get("ego_poses"), prediction_us, offsets_us, max_pose_gap_us,
    )
    measured_yaw = np.arctan2(measured_rotations[:, 1, 0], measured_rotations[:, 0, 0])
    scores = []
    for index, candidate in enumerate(candidates, 1):
        distance = np.linalg.norm(candidate.xy - measured_positions[:, :2], axis=1)
        yaw_delta = candidate.yaw_rad - measured_yaw
        heading_error = np.degrees(np.abs(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta))))
        scores.append({
            "candidate": index,
            "ade_m": float(np.mean(distance)),
            "fde_m": float(distance[-1]),
            "heading_mae_deg": float(np.mean(heading_error)),
            "final_heading_error_deg": float(heading_error[-1]),
        })
    best_ade = min(scores, key=lambda score: score["ade_m"])
    best_fde = min(scores, key=lambda score: score["fde_m"])
    return {
        "schema_version": 1,
        "prediction_timestamp_us": prediction_us,
        "waypoints_per_candidate": len(times_s),
        "first_waypoint_s": float(times_s[0]),
        "horizon_s": float(times_s[-1]),
        "candidates": scores,
        "min_ade_m": best_ade["ade_m"],
        "min_ade_candidate": best_ade["candidate"],
        "min_fde_m": best_fde["fde_m"],
        "min_fde_candidate": best_fde["candidate"],
    }
