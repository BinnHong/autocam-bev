"""Read native NCF camera frames, ego poses and LiDAR in their declared frames."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class FrameTiming:
    sweep_index: int
    native_index: int
    camera_us: int
    lidar_us: int


class NativeClip:
    def __init__(self, root: Path, camera: str):
        self.root = root
        self.camera = camera
        self.camera_model = self.read_json("calib/camera_intrinsics_ftheta.json")[camera]
        self.rig_from_camera = np.asarray(self.read_json("calib/T_camera_rig.json")[camera], dtype=np.float64)
        self.provenance = self.read_json("provenance.json")
        if self.rig_from_camera.shape != (4, 4) or not np.isfinite(self.rig_from_camera).all():
            raise ValueError("Camera pose must be a finite 4×4 matrix.")

    def read_json(self, filename: str) -> dict:
        return json.loads((self.root / filename).read_text(encoding="utf-8"))

    def read_parquet(self, filename: str, columns: list[str]) -> list[dict]:
        import pyarrow.parquet as pq

        return pq.read_table(self.root / filename, columns=columns).to_pylist()

    def input_hashes(
        self, road_sweeps: list[int] | None = None, *, include_ego_poses: bool = False
    ) -> dict[str, str]:
        inputs = [
            "provenance.json", "calib/camera_intrinsics_ftheta.json", "calib/T_camera_rig.json",
            "calib/camera_timestamps.parquet", f"videos/{self.camera}.timestamps.parquet",
            f"videos/{self.camera}.mp4",
        ]
        if include_ego_poses or road_sweeps is not None:
            inputs.append("calib/T_rig_world.parquet")
        if road_sweeps is not None:
            inputs.append("calib/lidar_timestamps.parquet")
            inputs.extend(f"lidar/sweep_{index:04d}.npy" for index in road_sweeps)
            if self.provenance.get("lidar_frame") != "ego":
                inputs.append("calib/T_lidar_rig.json")
        hashes = {}
        for filename in inputs:
            digest = hashlib.sha256()
            with (self.root / filename).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes[filename] = digest.hexdigest()
        return hashes

    def check_lidar_times(self, frames: list[FrameTiming]) -> None:
        rows = self.read_parquet("calib/lidar_timestamps.parquet", ["sweep_idx", "spin_center_us"])
        centres = {row["sweep_idx"]: row["spin_center_us"] for row in rows}
        for frame in frames:
            if centres.get(frame.sweep_index) != frame.lidar_us:
                raise ValueError(f"LiDAR timestamps disagree for sweep {frame.sweep_index}.")

    def frame_timings(self, sweep_indices: list[int] | None = None) -> list[FrameTiming]:
        video_rows = self.read_parquet(f"videos/{self.camera}.timestamps.parquet", ["timestamp", "frame_index"])
        video_times = {row["frame_index"]: row["timestamp"] for row in video_rows}
        source_key = f"{self.camera}_src_frame"
        rows = self.read_parquet(
            "calib/camera_timestamps.parquet", ["timestep_idx", "spin_center_us", self.camera, source_key]
        )
        by_sweep = {row["timestep_idx"]: row for row in rows}
        timing = []
        requested = sorted(by_sweep) if sweep_indices is None else sweep_indices
        for index in requested:
            if index not in by_sweep:
                raise ValueError(f"No camera timing for LiDAR sweep {index}.")
            row = by_sweep[index]
            native_index = row[source_key]
            camera_us = row[self.camera]
            if video_times.get(native_index) != camera_us:
                raise ValueError(f"Native camera timestamps disagree for LiDAR sweep {index}.")
            timing.append(FrameTiming(index, native_index, camera_us, row["spin_center_us"]))
        return timing

    def load_images(self, sweep_indices: list[int]) -> tuple[list[np.ndarray], list[FrameTiming]]:
        timing = self.frame_timings(sweep_indices)
        width, height = self.camera_model["resolution"]
        capture = cv2.VideoCapture(str(self.root / f"videos/{self.camera}.mp4"))
        images = []
        try:
            for frame in timing:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame.native_index)
                ok, image = capture.read()
                if not ok or image.shape[:2] != (height, width):
                    raise ValueError(f"Cannot decode native frame {frame.native_index} at calibrated resolution.")
                images.append(image)
        finally:
            capture.release()
        return images, timing

    def ego_pose_samples(self) -> tuple[np.ndarray, np.ndarray]:
        matrix_columns = [f"T_rig_world_{row}{col}" for row in range(3) for col in range(4)]
        rows = self.read_parquet("calib/T_rig_world.parquet", ["timestamp_us", *matrix_columns])
        array = np.array([[row[key] for key in matrix_columns] for row in rows], dtype=np.float64)
        return np.array([row["timestamp_us"] for row in rows]), array.reshape(-1, 3, 4)

    def ego_poses(self) -> EgoPoses:
        return EgoPoses(*self.ego_pose_samples())

    def lidar_points_in_rig(self, sweep_index: int) -> np.ndarray:
        points = np.load(self.root / f"lidar/sweep_{sweep_index:04d}.npy", allow_pickle=False)
        xyz = points[:, :3].astype(np.float64)
        coordinate_frame = self.provenance.get("lidar_frame")
        if coordinate_frame == "ego":
            return xyz
        if coordinate_frame not in (None, "sensor", "lidar"):
            raise ValueError(f"Unsupported LiDAR coordinate frame {coordinate_frame!r}.")
        rig_from_lidar = np.asarray(self.read_json("calib/T_lidar_rig.json")["lidar_top_360fov"])
        return xyz @ rig_from_lidar[:3, :3].T + rig_from_lidar[:3, 3]


class EgoPoses:
    """World-from-rig poses interpolated in translation and SO(3) at a time stamp."""

    def __init__(self, time_us: np.ndarray, poses: np.ndarray):
        self.time_us = time_us
        self.translation = poses[:, :3, 3]
        self.rotations = Slerp(time_us, Rotation.from_matrix(poses[:, :3, :3]))

    def at(self, timestamp_us: int) -> np.ndarray:
        if timestamp_us < self.time_us[0] or timestamp_us > self.time_us[-1]:
            raise ValueError("Sensor timestamp falls outside the ego-pose interval.")
        transform = np.eye(4)
        transform[:3, :3] = self.rotations(timestamp_us).as_matrix()
        transform[:3, 3] = [
            np.interp(timestamp_us, self.time_us, self.translation[:, axis]) for axis in range(3)
        ]
        return transform


def lidar_at_camera_time(clip: NativeClip, frame: FrameTiming, poses: EgoPoses) -> np.ndarray:
    """Align a sweep-centred cloud to the camera capture-time ego pose."""
    world_from_sweep = poses.at(frame.lidar_us)
    world_from_camera = poses.at(frame.camera_us) @ clip.rig_from_camera
    camera_from_sweep = np.linalg.solve(world_from_camera, world_from_sweep)
    xyz = clip.lidar_points_in_rig(frame.sweep_index)
    return xyz @ camera_from_sweep[:3, :3].T + camera_from_sweep[:3, 3]
