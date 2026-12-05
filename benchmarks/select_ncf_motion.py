"""Select disjoint pitch and roll test windows using only the recorded ego poses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autocam_bev.json_io import write_json
from benchmarks.ncf_data import EgoPoses, FrameTiming, NativeClip


def select_motion_windows(
    frames: list[FrameTiming], poses: EgoPoses, window_frames: int, excluded_sweeps: set[int]
) -> dict:
    if window_frames < 2:
        raise ValueError("A motion window needs at least two frames.")
    times = {frame.sweep_index: frame.camera_us for frame in frames}
    angles = {}
    start_us, stop_us = poses.time_us[[0, -1]]
    for frame in frames:
        if not (start_us <= frame.camera_us <= stop_us and start_us <= frame.lidar_us <= stop_us):
            continue
        up_x, up_y, up_z = poses.at(frame.camera_us)[2, :3]
        pitch = -np.arcsin(np.clip(up_x, -1.0, 1.0))
        roll = np.arctan2(up_y, up_z)
        angles[frame.sweep_index] = np.degrees([pitch, roll])

    windows = []
    for start in sorted(angles):
        indices = list(range(start, start + window_frames))
        if any(index not in angles or index in excluded_sweeps for index in indices):
            continue
        camera_times = [times[index] for index in indices]
        if any(left >= right for left, right in zip(camera_times, camera_times[1:])):
            continue
        angle_range = np.ptp([angles[index] for index in indices], axis=0)
        windows.append({
            "sweeps": indices,
            "camera_duration_s": (camera_times[-1] - camera_times[0]) / 1e6,
            "rig_pitch_range_deg": float(angle_range[0]),
            "rig_roll_range_deg": float(angle_range[1]),
        })
    if not windows:
        raise ValueError("No complete pitch window fits the pose interval and exclusions.")
    pitch = max(windows, key=lambda window: window["rig_pitch_range_deg"])
    roll_candidates = [
        window for window in windows
        if window["sweeps"][-1] < pitch["sweeps"][0] or window["sweeps"][0] > pitch["sweeps"][-1]
    ]
    if not roll_candidates:
        raise ValueError("No complete roll window is disjoint from the selected pitch window.")
    roll = max(roll_candidates, key=lambda window: window["rig_roll_range_deg"])
    return {"pitch": pitch, "roll": roll}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-dir", type=Path, required=True)
    parser.add_argument("--camera", default="camera_front_wide_120fov")
    parser.add_argument("--window-frames", type=int, default=16)
    parser.add_argument("--exclude-sweeps", type=int, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    clip = NativeClip(args.clip_dir, args.camera)
    try:
        selection = select_motion_windows(
            clip.frame_timings(), clip.ego_poses(), args.window_frames, set(args.exclude_sweeps)
        )
    except ValueError as exc:
        parser.error(str(exc))
    report = {
        "method": "largest_recorded_rig_pitch_then_roll_range_with_disjoint_contiguous_windows",
        "camera": clip.camera,
        "clip_uuid": clip.provenance.get("clip_uuid"),
        "window_frames": args.window_frames,
        "exclude_sweeps": sorted(set(args.exclude_sweeps)),
        "windows": selection,
    }
    write_json(args.output, report)
    for axis, window in selection.items():
        print(f"{axis}: sweeps {window['sweeps'][0]}–{window['sweeps'][-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
