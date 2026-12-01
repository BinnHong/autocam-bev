"""Camera intrinsic/extrinsic models and ISO-8855 <-> OpenCV projection geometry.

Coordinate conventions
----------------------
1. Ego-Vehicle / BEV Frame (ISO 8855, used by NVIDIA Alpamayo, nuScenes, Waymo):
   - Origin O_ego = (0, 0, 0) on the road plane (Z_ego = 0) under the ego reference
     point (e.g., rear-axle center or ego center).
   - +X_ego : Forward (longitudinal driving direction, meters)
   - +Y_ego : Left (lateral direction, meters)
   - +Z_ego : Up (perpendicular to the road plane, meters)

2. OpenCV Camera Frame:
   - Origin O_cam at camera optical center, located at
     t_cam_in_ego = [longitudinal_offset_m, lateral_offset_m, height_m]^T in Ego frame.
   - +X_cam : Right in image
   - +Y_cam : Down in image
   - +Z_cam : Forward along optical axis
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Literal, Optional, Tuple
import json
import math
import numpy as np


DistortionModel = Literal["pinhole", "simple_radial", "radial", "simple_divisional"]


def _rot_x(angle_rad: float) -> np.ndarray:
    """Rotation matrix matched to GeoCalib's Rx convention."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, s],
            [0.0, -s, c],
        ],
        dtype=np.float64,
    )


def _rot_y(angle_rad: float) -> np.ndarray:
    """Rotation matrix matched to GeoCalib's Ry convention."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [
            [c, 0.0, -s],
            [0.0, 1.0, 0.0],
            [s, 0.0, c],
        ],
        dtype=np.float64,
    )


def _rot_z(angle_rad: float) -> np.ndarray:
    """Rotation matrix matched to GeoCalib's Rz convention."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [
            [c, s, 0.0],
            [-s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# Base mapping from ISO-8855 Ego (+X fwd, +Y left, +Z up) to OpenCV Camera (+X right, +Y down, +Z fwd)
R_EGO_TO_CAM_BASE = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


@dataclass
class CameraIntrinsics:
    """Camera intrinsic matrix K and optional radial/divisional lens distortion."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: DistortionModel = "pinhole"
    k1: float = 0.0
    k2: float = 0.0

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
        distortion_model: DistortionModel = "pinhole",
        k1: float = 0.0,
        k2: float = 0.0,
    ) -> "CameraIntrinsics":
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        fy = fx
        return cls(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=width / 2.0 if cx is None else cx,
            cy=height / 2.0 if cy is None else cy,
            distortion_model=distortion_model,
            k1=k1,
            k2=k2,
        )

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def K_inv(self) -> np.ndarray:
        return np.array(
            [
                [1.0 / self.fx, 0.0, -self.cx / self.fx],
                [0.0, 1.0 / self.fy, -self.cy / self.fy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.width / (2.0 * self.fx)))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.height / (2.0 * self.fy)))

    @property
    def dfov_deg(self) -> float:
        diag = math.hypot(self.width, self.height)
        f_mean = 0.5 * (self.fx + self.fy)
        return math.degrees(2.0 * math.atan(diag / (2.0 * f_mean)))

    def distort_normalized(self, xy_norm: np.ndarray) -> np.ndarray:
        """Apply forward lens distortion to normalized camera coordinates (N, 2)."""
        if self.distortion_model == "pinhole" or (abs(self.k1) < 1e-9 and abs(self.k2) < 1e-9):
            return xy_norm

        r2 = np.sum(xy_norm * xy_norm, axis=-1, keepdims=True)
        if self.distortion_model == "simple_radial":
            scale = 1.0 + self.k1 * r2
            return xy_norm * scale
        if self.distortion_model == "radial":
            scale = 1.0 + self.k1 * r2 + self.k2 * (r2 * r2)
            return xy_norm * scale
        if self.distortion_model == "simple_divisional":
            # Inverse of undistorted = distorted / (1 + k1 * r_d^2):
            # Solve k1 * r_u * r_d^2 - r_d + r_u = 0 for forward projection
            r_u = np.sqrt(r2)
            out = xy_norm.copy()
            if abs(self.k1) > 1e-9:
                disc = np.clip(1.0 - 4.0 * self.k1 * r2, 0.0, None)
                denom = 2.0 * self.k1 * np.where(r_u > 1e-8, r_u, 1.0)
                r_d = (1.0 - np.sqrt(disc)) / denom
                factor = np.where(r_u > 1e-8, r_d / np.maximum(r_u, 1e-8), 1.0)
                out = xy_norm * factor
            return out
        return xy_norm

    def undistort_normalized(self, xy_dist: np.ndarray, num_iters: int = 8) -> np.ndarray:
        """Invert lens distortion from normalized image coordinates (N, 2) -> undistorted rays."""
        if self.distortion_model == "pinhole" or (abs(self.k1) < 1e-9 and abs(self.k2) < 1e-9):
            return xy_dist

        if self.distortion_model == "simple_divisional":
            r2 = np.sum(xy_dist * xy_dist, axis=-1, keepdims=True)
            denom = np.where(np.abs(1.0 + self.k1 * r2) > 1e-6, 1.0 + self.k1 * r2, 1e-6)
            return xy_dist / denom

        # Fixed-point Gauss-Newton iteration for polynomial radial distortion
        xy = xy_dist.copy()
        for _ in range(num_iters):
            r2 = np.sum(xy * xy, axis=-1, keepdims=True)
            if self.distortion_model == "simple_radial":
                scale = 1.0 + self.k1 * r2
            else:
                scale = 1.0 + self.k1 * r2 + self.k2 * (r2 * r2)
            scale = np.where(np.abs(scale) > 1e-6, scale, 1e-6)
            xy = xy_dist / scale
        return xy

    def cam_to_pixel(self, points_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project 3D points in OpenCV camera coords (..., 3) to pixel coords (..., 2) and depth."""
        pts = np.asarray(points_cam, dtype=np.float64)
        orig_shape = pts.shape[:-1]
        pts_flat = pts.reshape(-1, 3)
        z = pts_flat[:, 2]
        z_safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
        xy_norm = pts_flat[:, :2] / z_safe[:, None]
        xy_dist = self.distort_normalized(xy_norm)
        u = self.fx * xy_dist[:, 0] + self.cx
        v = self.fy * xy_dist[:, 1] + self.cy
        uv = np.stack([u, v], axis=-1).reshape(orig_shape + (2,))
        return uv, z.reshape(orig_shape)

    def pixel_to_ray(self, uv: np.ndarray, normalize: bool = True) -> np.ndarray:
        """Back-project pixel coordinates (..., 2) into 3D rays in OpenCV camera frame."""
        uv_arr = np.asarray(uv, dtype=np.float64)
        orig_shape = uv_arr.shape[:-1]
        uv_flat = uv_arr.reshape(-1, 2)
        xy_dist = np.stack(
            [
                (uv_flat[:, 0] - self.cx) / self.fx,
                (uv_flat[:, 1] - self.cy) / self.fy,
            ],
            axis=-1,
        )
        xy_norm = self.undistort_normalized(xy_dist)
        rays = np.concatenate([xy_norm, np.ones((xy_norm.shape[0], 1), dtype=np.float64)], axis=-1)
        if normalize:
            norms = np.linalg.norm(rays, axis=-1, keepdims=True)
            rays = rays / np.maximum(norms, 1e-12)
        return rays.reshape(orig_shape + (3,))


@dataclass
class CameraExtrinsics:
    """Camera mounting pose relative to the ISO-8855 Ego Vehicle Frame.

    Parameters
    ----------
    height_m : float
        Camera optical center height above the ground plane Z_ego = 0 (meters).
    lateral_offset_m : float
        Camera lateral mounting position in Ego frame (+Y_ego left, -Y_ego right, meters).
    longitudinal_offset_m : float
        Camera longitudinal offset forward of the trajectory origin O_ego (+X_ego forward, meters).
        Set to ~1.8m when trajectory origin is rear axle, or 0.0m when origin is under camera.
    pitch_down_deg : float
        Camera downward pitch angle toward the road (+ve = nose tilted down toward asphalt).
    roll_deg : float
        Camera roll angle around optical axis (matched to GeoCalib roll convention).
    yaw_left_deg : float
        Camera yaw angle relative to vehicle/road forward axis (+ve = camera pointed slightly left).
    """

    height_m: float = 1.35
    lateral_offset_m: float = 0.0
    longitudinal_offset_m: float = 1.50
    pitch_down_deg: float = 3.0
    roll_deg: float = 0.0
    yaw_left_deg: float = 0.0

    @property
    def t_cam_in_ego(self) -> np.ndarray:
        """Camera optical center position [t_x, t_y, h_cam]^T in Ego coordinates."""
        return np.array(
            [self.longitudinal_offset_m, self.lateral_offset_m, self.height_m],
            dtype=np.float64,
        )

    @property
    def R_ego_to_cam(self) -> np.ndarray:
        """3x3 rotation matrix mapping vectors from ISO-8855 Ego frame to OpenCV Camera frame."""
        roll = math.radians(self.roll_deg)
        pitch_gc = -math.radians(self.pitch_down_deg)
        yaw_gc = -math.radians(self.yaw_left_deg)
        return _rot_z(roll) @ _rot_x(pitch_gc) @ _rot_y(yaw_gc) @ R_EGO_TO_CAM_BASE

    @property
    def R_cam_to_ego(self) -> np.ndarray:
        return self.R_ego_to_cam.T

    @property
    def t_ego_to_cam(self) -> np.ndarray:
        """Translation vector t such that p_cam = R_ego_to_cam @ p_ego + t_ego_to_cam."""
        return -self.R_ego_to_cam @ self.t_cam_in_ego

    @property
    def up_vector_in_cam(self) -> np.ndarray:
        """Unit Ego-Up (+Z_ego) road normal expressed in OpenCV camera coordinates."""
        return self.R_ego_to_cam[:, 2].copy()

    @property
    def forward_vector_in_cam(self) -> np.ndarray:
        """Unit Ego-Forward (+X_ego) direction expressed in OpenCV camera coordinates."""
        return self.R_ego_to_cam[:, 0].copy()

    @classmethod
    def from_up_and_yaw(
        cls,
        up_in_cam: np.ndarray,
        height_m: float,
        yaw_left_deg: float = 0.0,
        lateral_offset_m: float = 0.0,
        longitudinal_offset_m: float = 1.50,
    ) -> "CameraExtrinsics":
        """Construct extrinsics from an upward unit normal vector in OpenCV camera coords."""
        u = np.asarray(up_in_cam, dtype=np.float64)
        u = u / np.maximum(np.linalg.norm(u), 1e-12)
        # Ensure u points generally upward in image (-Y_cam)
        if u[1] > 0:
            u = -u

        # Match GeoCalib's exact Gravity(u) decomposition:
        # u = [-sin(roll)*cos(pitch_gc), -cos(roll)*cos(pitch_gc), sin(pitch_gc)]
        pitch_gc = math.asin(float(np.clip(u[2], -1.0, 1.0)))
        cos_p = math.sqrt(max(1.0 - u[2] * u[2], 0.0)) + 1e-8
        sin_r = float(np.clip(-u[0] / cos_p, -1.0, 1.0))
        roll = math.asin(sin_r)
        if u[1] >= 0:
            offset = -math.pi * (1.0 if u[0] >= 0 else -1.0)
            roll = -roll + offset

        return cls(
            height_m=float(height_m),
            lateral_offset_m=float(lateral_offset_m),
            longitudinal_offset_m=float(longitudinal_offset_m),
            pitch_down_deg=-math.degrees(pitch_gc),
            roll_deg=math.degrees(roll),
            yaw_left_deg=float(yaw_left_deg),
        )


@dataclass
class CalibrationDiagnostics:
    """Confidence metrics and intermediate visual cues from single-image auto-calibration."""

    geocalib_hfov_deg: Optional[float] = None
    geocalib_vfov_deg: Optional[float] = None
    geocalib_vfov_uncertainty_deg: Optional[float] = None
    geocalib_pitch_down_deg: Optional[float] = None
    geocalib_pitch_uncertainty_deg: Optional[float] = None
    geocalib_roll_deg: Optional[float] = None
    geocalib_roll_uncertainty_deg: Optional[float] = None
    moge_hfov_deg: Optional[float] = None
    road_plane_inlier_ratio: Optional[float] = None
    road_plane_inlier_count: int = 0
    road_plane_rmse_m: Optional[float] = None
    road_height_raw_m: Optional[float] = None
    vanishing_point_uv: Optional[Tuple[float, float]] = None
    vp_inlier_segments: int = 0
    vp_total_segments: int = 0
    vp_confidence: float = 0.0
    estimated_lane_width_m: Optional[float] = None
    left_lane_y_m: Optional[float] = None
    right_lane_y_m: Optional[float] = None
    lane_scale_factor_applied: float = 1.0
    horizon_uv_left_right: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    overall_confidence: float = 0.0
    num_frames_used: int = 1
    representative_frame_index: int = 0
    frame_dispersion: Optional[Dict[str, float]] = None
    timing_ms: Dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class CalibrationResult:
    """Complete camera calibration model ready for BEV <-> Image projection."""

    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics
    diagnostics: CalibrationDiagnostics = field(default_factory=CalibrationDiagnostics)

    def ego_to_cam(self, points_ego: np.ndarray) -> np.ndarray:
        """Transform 3D points (..., 3) from ISO-8855 Ego frame into OpenCV Camera frame."""
        pts = np.asarray(points_ego, dtype=np.float64)
        delta = pts - self.extrinsics.t_cam_in_ego
        return delta @ self.extrinsics.R_ego_to_cam.T

    def project_ego_to_image(
        self, points_ego: np.ndarray, min_depth_m: float = 0.25
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D Ego points (..., 3) to image pixels (..., 2), depth (...,), and valid mask."""
        pts_cam = self.ego_to_cam(points_ego)
        uv, depth = self.intrinsics.cam_to_pixel(pts_cam)
        valid = (
            (depth >= min_depth_m)
            & np.isfinite(uv[..., 0])
            & np.isfinite(uv[..., 1])
        )
        return uv, depth, valid

    def project_bev_xy_to_image(
        self, xy_ego: np.ndarray, z_ego: float = 0.0, min_depth_m: float = 0.25
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 2D Top-View (BEV) trajectory points (..., 2) [x_fwd, y_left] onto image."""
        xy = np.asarray(xy_ego, dtype=np.float64)
        z_col = np.full(xy.shape[:-1] + (1,), z_ego, dtype=np.float64)
        xyz = np.concatenate([xy, z_col], axis=-1)
        return self.project_ego_to_image(xyz, min_depth_m=min_depth_m)

    def unproject_image_to_ground(
        self, uv: np.ndarray, z_ego: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Intersect image pixel rays (..., 2) with horizontal plane Z_ego = z_ego.

        Returns
        -------
        xyz_ego : np.ndarray of shape (..., 3)
        valid : np.ndarray of bool, True where ray intersects ground in front of camera.
        """
        rays_cam = self.intrinsics.pixel_to_ray(uv, normalize=True)
        rays_ego = rays_cam @ self.extrinsics.R_cam_to_ego.T
        cam_pos = self.extrinsics.t_cam_in_ego
        # cam_pos[2] + lambda * rays_ego[..., 2] = z_ego
        dz = rays_ego[..., 2]
        target_dz = z_ego - cam_pos[2]
        valid = dz < -1e-4  # Ray must point downward toward ground (z_ego < h_cam)
        lam = np.where(valid, target_dz / np.where(valid, dz, -1.0), np.nan)
        valid = valid & (lam > 0.0) & (lam < 500.0)
        xyz_ego = cam_pos + lam[..., None] * rays_ego
        return xyz_ego, valid

    def ground_homography_bev_to_pinhole(self) -> np.ndarray:
        """3x3 homography mapping homogeneous ground coords [X_ego, Y_ego, 1]^T -> [u, v, 1]^T
        under the undistorted pinhole model K.
        """
        R = self.extrinsics.R_ego_to_cam
        t = self.extrinsics.t_ego_to_cam
        H = self.intrinsics.K @ np.column_stack([R[:, 0], R[:, 1], t])
        return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)

    def forward_vanishing_point_uv(self) -> Tuple[float, float]:
        """Pixel coordinates (u_vp, v_vp) of the Ego-Forward (+X_ego) vanishing point."""
        d_fwd = self.extrinsics.forward_vector_in_cam
        uv, _ = self.intrinsics.cam_to_pixel(d_fwd)
        return float(uv[0]), float(uv[1])

    def horizon_segment_uv(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Horizon line endpoints ((0, v_left), (W, v_right)) in undistorted/pinhole pixel space."""
        u_up = self.extrinsics.up_vector_in_cam
        # Ray r = K^-1 [u, v, 1]^T satisfies u_up^T r = 0  => (u_up^T K^-1) [u, v, 1]^T = 0
        line_coeff = u_up @ self.intrinsics.K_inv  # [a, b, c] with a*u + b*v + c = 0
        a, b, c = float(line_coeff[0]), float(line_coeff[1]), float(line_coeff[2])
        if abs(b) < 1e-8:
            b = -1e-8
        v_left = -(a * 0.0 + c) / b
        v_right = -(a * float(self.intrinsics.width) + c) / b
        return (0.0, float(v_left)), (float(self.intrinsics.width), float(v_right))

    def yaw_from_vanishing_point_uv(self, uv_vp: Tuple[float, float]) -> float:
        """Compute yaw_left_deg implied by a forward road vanishing point pixel (u_vp, v_vp)
        given the current intrinsics, pitch_down_deg, and roll_deg.
        """
        ray_cam = self.intrinsics.pixel_to_ray(np.asarray(uv_vp, dtype=np.float64), normalize=True)
        roll = math.radians(self.extrinsics.roll_deg)
        pitch_down = math.radians(self.extrinsics.pitch_down_deg)
        # Undo Rz(roll) and Rx(-pitch_down): R_level = Rx(+pitch_down) @ Rz(-roll)
        r_level = _rot_x(pitch_down) @ _rot_z(-roll) @ ray_cam
        yaw_left_rad = math.atan2(float(r_level[0]), float(r_level[2]))
        return math.degrees(yaw_left_rad)

    def to_dict(self) -> Dict[str, Any]:
        H = self.ground_homography_bev_to_pinhole()
        vp = self.forward_vanishing_point_uv()
        h_left, h_right = self.horizon_segment_uv()
        return {
            "coordinate_convention": {
                "ego_frame": "ISO-8855 (+X forward, +Y left, +Z up, ground at Z=0)",
                "camera_frame": "OpenCV (+X right, +Y down, +Z forward)",
            },
            "intrinsics": {
                **asdict(self.intrinsics),
                "hfov_deg": round(self.intrinsics.hfov_deg, 3),
                "vfov_deg": round(self.intrinsics.vfov_deg, 3),
                "dfov_deg": round(self.intrinsics.dfov_deg, 3),
                "K": self.intrinsics.K.tolist(),
            },
            "extrinsics": {
                **asdict(self.extrinsics),
                "t_cam_in_ego_m": self.extrinsics.t_cam_in_ego.tolist(),
                "R_ego_to_cam": self.extrinsics.R_ego_to_cam.tolist(),
                "t_ego_to_cam": self.extrinsics.t_ego_to_cam.tolist(),
                "H_bev_to_pinhole": H.tolist(),
                "forward_vanishing_point_uv": [round(vp[0], 2), round(vp[1], 2)],
                "horizon_line_uv": [[round(h_left[0], 2), round(h_left[1], 2)], [round(h_right[0], 2), round(h_right[1], 2)]],
            },
            "diagnostics": asdict(self.diagnostics),
        }

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibrationResult":
        from dataclasses import fields as dc_fields

        intr_raw = data.get("intrinsics", {})
        intr_keys = {f.name for f in dc_fields(CameraIntrinsics)}
        intr = CameraIntrinsics(**{k: v for k, v in intr_raw.items() if k in intr_keys})

        extr_raw = data.get("extrinsics", {})
        extr_keys = {f.name for f in dc_fields(CameraExtrinsics)}
        extr = CameraExtrinsics(**{k: v for k, v in extr_raw.items() if k in extr_keys})

        diag_raw = data.get("diagnostics", {})
        diag_keys = {f.name for f in dc_fields(CalibrationDiagnostics)}
        diag = CalibrationDiagnostics(**{k: v for k, v in diag_raw.items() if k in diag_keys})

        return cls(intrinsics=intr, extrinsics=extr, diagnostics=diag)

    @classmethod
    def load_json(cls, path: str) -> "CalibrationResult":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

