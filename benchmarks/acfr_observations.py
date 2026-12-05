"""Make observed board-centre correspondences from the ACFR VLP-16 release."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from autocam_bev import CalibrationResult, CameraExtrinsics, CameraIntrinsics
from autocam_bev.calibration.observations import ObservedFrame
from autocam_bev.camera_model import R_EGO_TO_CAM_BASE

BOARD_PATTERN = (5, 7)
LIDAR_HEIGHT_ABOVE_ORIGIN_M = 1.5
_CORNERS_PER_BOARD = BOARD_PATTERN[0] * BOARD_PATTERN[1]
_ROWS_PER_POSE = 19


@dataclass(frozen=True)
class BoardObservation:
    pose_id: int
    center_ego_m: np.ndarray
    image_corners: np.ndarray

    def correspondence(self) -> ObservedFrame:
        middle = _CORNERS_PER_BOARD // 2
        return ObservedFrame(f"pose{self.pose_id}", self.center_ego_m[None, :], self.image_corners[middle:middle + 1])


def _detect_checkerboard(image: np.ndarray) -> np.ndarray:
    detected, corners = cv2.findChessboardCorners(
        image, BOARD_PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK,
    )
    if detected:
        corners = cv2.cornerSubPix(
            image, corners, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001),
        )
    else:
        detected, corners = cv2.findChessboardCornersSB(image, BOARD_PATTERN)
    if not detected:
        raise ValueError("Cannot detect the 5×7 inner checkerboard corners.")
    return corners.reshape(_CORNERS_PER_BOARD, 2)


def load_acfr_captures(root: Path) -> tuple[list[BoardObservation], tuple[int, int], dict[str, str]]:
    source = root / "poses.csv"
    data = np.loadtxt(source, delimiter=",", ndmin=2)
    if data.shape[1] != 3 or not len(data) or len(data) % _ROWS_PER_POSE or not np.isfinite(data).all():
        raise ValueError("Expected complete 19-row ACFR pose records with three finite values per row.")
    rows = data.reshape(-1, _ROWS_PER_POSE, 3)
    identifiers = rows[:, -1, 0]
    if not np.array_equal(identifiers, np.arange(1, len(rows) + 1)):
        raise ValueError("Expected ACFR pose IDs in consecutive capture order starting at 1.")

    hashes = {"poses.csv": hashlib.sha256(source.read_bytes()).hexdigest()}
    frames = []
    image_size = None
    for index, record in enumerate(rows, 1):
        filename = f"images/pose{index}.png"
        raw = (root / filename).read_bytes()
        hashes[filename] = hashlib.sha256(raw).hexdigest()
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or (image_size is not None and image.shape[::-1] != image_size):
            raise ValueError(f"{filename}: expected a decodable image at the capture resolution.")
        image_size = image.shape[::-1]
        try:
            corners = _detect_checkerboard(image)
        except ValueError as exc:
            raise ValueError(f"{filename}: {exc}") from exc
        center = record[6] / 1000.0 + [0.0, 0.0, LIDAR_HEIGHT_ABOVE_ORIGIN_M]
        frames.append(BoardObservation(index, center, corners))
    return frames, image_size, hashes


def anchor_calibration(frames: list[BoardObservation], image_size: tuple[int, int]) -> tuple[CalibrationResult, float]:
    """Calibrate camera optics from raw board pixels, then align the LiDAR board centres."""
    if len(frames) < 6:
        raise ValueError("Initial pose calibration needs at least six distinct target placements.")
    board = np.zeros((_CORNERS_PER_BOARD, 1, 3), dtype=np.float32)
    board[:, 0, :2] = np.mgrid[0:BOARD_PATTERN[0], 0:BOARD_PATTERN[1]].T.reshape(-1, 2)
    pixel_corners = [f.image_corners.reshape(-1, 1, 2) for f in frames]
    flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
             | cv2.fisheye.CALIB_FIX_K3 | cv2.fisheye.CALIB_FIX_K4)
    rmse, matrix, distortion, _, _ = cv2.fisheye.calibrate(
        [board] * len(frames), pixel_corners, image_size, np.zeros((3, 3)), np.zeros(4), flags=flags,
    )

    xy = np.vstack([frame.correspondence().pixels for frame in frames]).reshape(-1, 1, 2)
    normalized = cv2.fisheye.undistortPoints(xy.astype(np.float64), matrix, distortion).reshape(-1, 2)
    points = np.stack([f.center_ego_m for f in frames])
    success, rotvec, translation = cv2.solvePnP(points, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not success:
        raise ValueError("Initial pose calibration failed on the anchor captures.")
    ego_to_camera = cv2.Rodrigues(rotvec)[0]
    negative_roll, pitch, yaw = Rotation.from_matrix(ego_to_camera @ R_EGO_TO_CAM_BASE.T).as_euler("ZXY", degrees=True)
    camera_center = (-ego_to_camera.T @ translation).ravel()
    extrinsics = CameraExtrinsics(
        height_m=float(camera_center[2]), lateral_offset_m=float(camera_center[1]), longitudinal_offset_m=float(camera_center[0]),
        pitch_down_deg=float(pitch), roll_deg=-float(negative_roll), yaw_left_deg=float(yaw),
    )
    if not np.allclose(extrinsics.R_ego_to_cam, ego_to_camera, rtol=0, atol=1e-10):
        raise ValueError("The recovered rotation does not round-trip through the camera pose model.")
    intrinsics = CameraIntrinsics(
        *image_size, float(matrix[0, 0]), float(matrix[1, 1]), float(matrix[0, 2]), float(matrix[1, 2]), "f_theta",
        k1=float(distortion.ravel()[0]), k2=float(distortion.ravel()[1]),
    )
    return CalibrationResult(intrinsics, extrinsics), float(rmse)
