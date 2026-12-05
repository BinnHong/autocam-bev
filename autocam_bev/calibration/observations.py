"""Read per-frame ego-space 3D points paired with observed image pixels."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ObservedFrame:
    frame_id: str
    points_ego: np.ndarray
    pixels: np.ndarray


def points_to_xyz(points: np.ndarray) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.shape == (0,):
        return xyz.reshape(0, 3)
    if xyz.ndim != 2 or xyz.shape[1] not in (2, 3):
        raise ValueError("Reference points must have shape (N, 2) or (N, 3).")
    if xyz.shape[1] == 2:
        return np.column_stack([xyz, np.zeros(len(xyz), dtype=np.float64)])
    return xyz


def parse_observed_frames(items: Any, *, fallback_prefix: str | None = None) -> list[ObservedFrame]:
    if not isinstance(items, list):
        raise ValueError("Expected a list of frames with 'points_ego' and 'uv_gt'.")
    frames = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or "points_ego" not in item or "uv_gt" not in item:
            raise ValueError(f"Frame {index + 1} must supply 'points_ego' and 'uv_gt'.")
        label = item.get("frame", f"{fallback_prefix}_{index:02d}" if fallback_prefix else None)
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Frame {index + 1} must have a nonempty 'frame' ID.")
        points = points_to_xyz(item["points_ego"])
        pixels = np.asarray(item["uv_gt"], dtype=np.float64)
        if pixels.shape == (0,):
            pixels = pixels.reshape(0, 2)
        if pixels.shape != (len(points), 2):
            raise ValueError(f"{label}: uv_gt must have shape ({len(points)}, 2).")
        frames.append(ObservedFrame(label.strip(), points, pixels))
    return frames


def load_observed_frames(path: str | Path) -> list[ObservedFrame]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("frames") if isinstance(raw, dict) else raw
    frames = parse_observed_frames(items)
    ids = [frame.frame_id for frame in frames]
    if len(set(ids)) != len(ids):
        raise ValueError("Frame IDs must be unique.")
    return frames
