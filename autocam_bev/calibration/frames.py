"""Image and video input for camera calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np


def load_calibration_frames(
    image_paths: Optional[list[Union[str, Path]]] = None,
    image_dir: Optional[Union[str, Path]] = None,
    video_path: Optional[Union[str, Path]] = None,
    max_frames: int = 6,
) -> Tuple[list[np.ndarray], list[str]]:
    """Load a variable number of calibration frames (1..N) from image path(s), folder, or video.

    Returns
    -------
    frames_bgr : list[np.ndarray]
        Loaded BGR frames ensured to share identical (H, W) dimensions.
    frame_labels : list[str]
        Human-readable source label per frame (filename or video timestamp).
    """
    frames: list[np.ndarray] = []
    labels: list[str] = []

    if image_paths:
        paths = [Path(p) for p in image_paths]
        if max_frames > 0 and len(paths) > max_frames:
            idxs = np.linspace(0, len(paths) - 1, max_frames).round().astype(int)
            paths = [paths[i] for i in idxs]
        for p in paths:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Could not read image at {p}")
            frames.append(bgr)
            labels.append(p.name)

    if image_dir:
        d = Path(image_dir)
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        dir_files = sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts])
        if not dir_files:
            raise FileNotFoundError(f"No image files found in directory {d}")
        if max_frames > 0 and len(dir_files) > max_frames:
            idxs = np.linspace(0, len(dir_files) - 1, max_frames).round().astype(int)
            dir_files = [dir_files[i] for i in idxs]
        for p in dir_files:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None:
                frames.append(bgr)
                labels.append(p.name)

    if video_path:
        vp = Path(video_path)
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video at {vp}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_target = max(int(max_frames), 1)
        if total > 2:
            lo = int(total * 0.05)
            hi = max(int(total * 0.92), lo + 1)
            anchors = np.linspace(lo, hi, min(n_target, hi - lo + 1)).round().astype(int)
            for f_idx in anchors:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
                    labels.append(f"{vp.stem}_f{int(f_idx):04d}({int(f_idx)/max(fps,1e-3):.1f}s)")
        else:
            read_all = []
            while len(read_all) < 180:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                read_all.append(frame)
            if read_all:
                idxs = np.linspace(0, len(read_all) - 1, min(n_target, len(read_all))).round().astype(int)
                for i in idxs:
                    frames.append(read_all[i])
                    labels.append(f"{vp.stem}_f{int(i):04d}")
        cap.release()

    if not frames:
        raise ValueError("No valid calibration frames provided.")

    h0, w0 = frames[0].shape[:2]
    normalized = [
        f if f.shape[:2] == (h0, w0) else cv2.resize(f, (w0, h0), interpolation=cv2.INTER_AREA)
        for f in frames
    ]
    return normalized, labels
