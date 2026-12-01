"""Multi-Cue Single-Image Automotive Camera Auto-Calibration Engine.

Combines three complementary paradigms from recent computer vision research:
1. Deep Perspective & Gravity Optimization — GeoCalib (Veicht et al., ECCV 2024):
   Estimates camera intrinsics (fx, fy, FoV, radial/divisional distortion k1) and 3D
   gravity/up direction with parameter uncertainties.
2. Monocular Metric 3D Geometry & Surface Normals — MoGe-2 (Wang et al., CVPR 2025 / 2026):
   Predicts metric-scale 3D point clouds P(u,v) and surface normals N(u,v). Fitting a
   normal-filtered RANSAC + Huber-IRLS plane to the drivable road surface yields the
   metric camera mounting height h_cam and road-relative pitch & roll (handling road grade).
3. Road-Surface Vanishing Point & BEV Ego-Lane Geometry:
   Uses MoGe-2 surface normals to isolate road-plane markings (rejecting cars, curbs,
   crosswalk bars, and dashboard/hood edges), solves 1D horizon-constrained RANSAC for
   the forward vanishing point -> camera Yaw, and unprojects ego-lane boundaries to BEV
   to estimate camera lateral mounting offset t_y and ego-lane width W_lane.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import math
import warnings

import cv2
import numpy as np
import torch

from .camera_model import (
    CalibrationDiagnostics,
    CalibrationResult,
    CameraExtrinsics,
    CameraIntrinsics,
    DistortionModel,
)


@dataclass
class CalibratorConfig:
    """Configuration for AutoCameraCalibrator."""

    device: str = "auto"
    camera_model: DistortionModel = "pinhole"  # "pinhole", "simple_radial", "simple_divisional"
    moge_repo_id: str = "Ruicheng/moge-2-vits-normal"
    moge_infer_width: int = 640
    moge_num_tokens: int = 1200
    longitudinal_offset_m: float = 1.50  # Rear-axle / ego origin -> windshield camera (+X_ego)
    estimate_yaw_from_lanes: bool = True
    estimate_lateral_offset_from_lanes: bool = True
    lane_width_scale_prior_m: Optional[float] = None  # Set e.g. 3.6 to softly anchor scale to lane width
    min_road_depth_m: float = 2.8
    max_road_depth_m: float = 34.0
    road_normal_max_angle_deg: float = 16.0
    ransac_iterations: int = 280
    ransac_inlier_thresh_m: float = 0.065


@dataclass
class CalibrationArtifacts:
    """Intermediate maps useful for debugging and diagnostic visualization."""

    result: CalibrationResult
    depth_map_m: np.ndarray  # (H_orig, W_orig) metric depth in meters
    road_inlier_mask: np.ndarray  # (H_orig, W_orig) bool mask of RANSAC road plane inliers
    lane_segments: np.ndarray  # (M, 4) inlier longitudinal road line segments [x1, y1, x2, y2]
    all_road_segments: np.ndarray  # (K, 4) all candidate road line segments


@dataclass
class MultiFrameCalibrationReport:
    """Output of variable-N frame joint calibration + representative verification frame."""

    calibration: CalibrationResult
    representative_frame_bgr: np.ndarray
    representative_index: int
    representative_artifacts: CalibrationArtifacts
    per_frame_results: list[CalibrationResult]


def _weighted_median(values: list[float], weights: list[float]) -> float:
    """Compute bounded-weight interpolated median over 1D samples (robust to outlier frames)."""
    if len(values) == 0:
        raise ValueError("Empty values passed to _weighted_median")
    if len(values) == 1:
        return float(values[0])
    arr_v = np.asarray(values, dtype=np.float64)
    arr_w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-8)
    med_w = max(float(np.median(arr_w)), 1e-8)
    arr_w = np.clip(arr_w / med_w, 0.40, 1.80)
    order = np.argsort(arr_v)
    v_sorted = arr_v[order]
    w_sorted = arr_w[order]
    cum_w = np.cumsum(w_sorted)
    mid_w = cum_w - 0.5 * w_sorted
    return float(np.interp(0.5 * float(cum_w[-1]), mid_w, v_sorted))


def load_calibration_frames(
    image_paths: Optional[ list[Union[str, Path]] ] = None,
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
            # Fallback sequential read when container omits frame count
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

    # Ensure consistent (H, W) across all frames from the same camera
    h0, w0 = frames[0].shape[:2]
    normalized = [
        f if f.shape[:2] == (h0, w0) else cv2.resize(f, (w0, h0), interpolation=cv2.INTER_AREA)
        for f in frames
    ]
    return normalized, labels


class AutoCameraCalibrator:
    """Automatic single- or multi-frame camera intrinsic & extrinsic calibrator."""

    def __init__(self, config: Optional[CalibratorConfig] = None) -> None:
        self.config = config or CalibratorConfig()
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        self._geocalib_models: Dict[str, torch.nn.Module] = {}
        self._moge_model: Optional[torch.nn.Module] = None

    def _get_geocalib(self, weights: str) -> torch.nn.Module:
        if weights not in self._geocalib_models:
            from geocalib import GeoCalib

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = GeoCalib(weights=weights).to(self.device)
                model.eval()
            self._geocalib_models[weights] = model
        return self._geocalib_models[weights]

    def _get_moge(self) -> torch.nn.Module:
        if self._moge_model is None:
            from moge.model.v2 import MoGeModel

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = MoGeModel.from_pretrained(self.config.moge_repo_id).to(self.device)
                model.eval()
            self._moge_model = model
        return self._moge_model

    def calibrate_from_path(
        self,
        image_path: Union[str, Path],
        return_artifacts: bool = False,
    ) -> Union[CalibrationResult, CalibrationArtifacts]:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image at {image_path}")
        return self.calibrate(bgr, return_artifacts=return_artifacts)

    def calibrate_frames(
        self,
        frames_bgr: list[np.ndarray],
        camera_model: Optional[DistortionModel] = None,
        longitudinal_offset_m: Optional[float] = None,
        known_hfov_deg: Optional[float] = None,
        known_height_m: Optional[float] = None,
    ) -> MultiFrameCalibrationReport:
        """Infer locked camera parameters from a variable number of frames (N >= 1) and return
        the consensus calibration plus the clearest representative frame & artifacts for overlay preview.
        """
        if not frames_bgr:
            raise ValueError("frames_bgr must contain at least 1 image.")

        if len(frames_bgr) == 1:
            art = self.calibrate(
                frames_bgr[0],
                camera_model=camera_model,
                longitudinal_offset_m=longitudinal_offset_m,
                known_hfov_deg=known_hfov_deg,
                known_height_m=known_height_m,
                return_artifacts=True,
            )
            assert isinstance(art, CalibrationArtifacts)
            art.result.diagnostics.num_frames_used = 1
            art.result.diagnostics.representative_frame_index = 0
            return MultiFrameCalibrationReport(
                calibration=art.result,
                representative_frame_bgr=frames_bgr[0],
                representative_index=0,
                representative_artifacts=art,
                per_frame_results=[art.result],
            )

        import time

        cam_model = camera_model or self.config.camera_model
        lon_offset = (
            self.config.longitudinal_offset_m
            if longitudinal_offset_m is None
            else float(longitudinal_offset_m)
        )
        gc_weights = "pinhole" if cam_model == "pinhole" else "distorted"
        gc_model = self._get_geocalib(gc_weights)
        moge = self._get_moge()

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_total_start = time.perf_counter()

        h_orig, w_orig = frames_bgr[0].shape[:2]
        infer_w = min(self.config.moge_infer_width, w_orig)
        infer_h = max(int(round(h_orig * infer_w / w_orig)), 64)
        aspect_ratio = infer_w / infer_h
        diag_factor = (1.0 + aspect_ratio**2) ** 0.5
        use_fp16 = self.device.type == "cuda"

        from moge.utils.geometry_torch import recover_focal_shift
        try:
            import utils3d_moge as utils3d
        except ImportError:
            import utils3d

        # ------------------------------------------------------------------
        # Pass 1: Extract GeoCalib + MoGe-2 features once per frame -> Consensus Shared Intrinsics
        # ------------------------------------------------------------------
        t_s12_start = time.perf_counter()
        raw_cache = []
        hfov_cands: list[float] = []
        hfov_weights: list[float] = []
        aspect_fs: list[float] = []
        cxs: list[float] = []
        cys: list[float] = []
        k1s: list[float] = []
        k2s: list[float] = []

        for bgr in frames_bgr:
            if bgr.shape[:2] != (h_orig, w_orig):
                bgr = cv2.resize(bgr, (w_orig, h_orig), interpolation=cv2.INTER_AREA)
            rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img_gc = torch.from_numpy(rgb_orig).permute(2, 0, 1).float().div(255.0).to(self.device)
            priors = {}
            if known_hfov_deg is not None:
                f_p = (w_orig / 2.0) / math.tan(math.radians(known_hfov_deg) / 2.0)
                priors["focal"] = torch.tensor(f_p, dtype=torch.float32, device=self.device)

            with warnings.catch_warnings(), torch.no_grad():
                warnings.simplefilter("ignore")
                gc_out = gc_model.calibrate(img_gc, camera_model=cam_model, priors=priors if priors else None)

            gc_cam = gc_out["camera"]
            gc_grav = gc_out["gravity"]
            fx_gc = float(gc_cam.f[0, 0].cpu().item())
            fy_gc = float(gc_cam.f[0, 1].cpu().item())
            cx_gc = float(gc_cam.c[0, 0].cpu().item())
            cy_gc = float(gc_cam.c[0, 1].cpu().item())
            k1_gc, k2_gc = 0.0, 0.0
            if hasattr(gc_cam, "dist") and gc_cam.dist is not None and gc_cam.num_dist_params() > 0:
                dvals = gc_cam.dist[0, : gc_cam.num_dist_params()].cpu().numpy().tolist()
                if len(dvals) >= 1:
                    k1_gc = float(dvals[0])
                if len(dvals) >= 2:
                    k2_gc = float(dvals[1])

            up_gc = gc_grav.vec3d[0].cpu().numpy().astype(np.float64)
            up_gc /= max(np.linalg.norm(up_gc), 1e-12)
            vfov_std_deg = math.degrees(float(gc_out["vfov_uncertainty"][0].cpu().item()))
            hfov_gc_deg = math.degrees(2.0 * math.atan(w_orig / (2.0 * fx_gc)))

            rgb_small = (
                cv2.resize(rgb_orig, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
                if (infer_w != w_orig or infer_h != h_orig)
                else rgb_orig
            )
            t_moge = (
                torch.from_numpy(rgb_small).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(self.device)
            )
            with warnings.catch_warnings(), torch.inference_mode():
                warnings.simplefilter("ignore")
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=use_fp16 and moge.dtype != torch.float16,
                ):
                    raw_m = moge.forward(t_moge, num_tokens=self.config.moge_num_tokens)

                pts_aff = raw_m["points"].float().cpu()
                nrm_raw = raw_m["normal"].float().cpu()
                msk_bin = (raw_m["mask"].float() > 0.5).cpu()
                m_scale = raw_m["metric_scale"].float().cpu()

                focal_free, _ = recover_focal_shift(pts_aff, msk_bin)
                fx_norm_free = float((focal_free[0] / 2.0 * diag_factor / aspect_ratio).item())
                hfov_moge_deg = math.degrees(2.0 * math.atan(0.5 / max(fx_norm_free, 1e-6)))

            sigma_gc = max(vfov_std_deg * (w_orig / max(h_orig, 1)), 2.5)
            sigma_moge = 5.5
            w_gc = 1.0 / (sigma_gc * sigma_gc)
            w_mg = 1.0 / (sigma_moge * sigma_moge)
            hfov_i = float(known_hfov_deg) if known_hfov_deg is not None else (w_gc * hfov_gc_deg + w_mg * hfov_moge_deg) / (w_gc + w_mg)
            inv_var_i = w_gc + w_mg

            hfov_cands.append(hfov_i)
            hfov_weights.append(inv_var_i)
            aspect_fs.append(fy_gc / max(fx_gc, 1e-6))
            cxs.append(cx_gc)
            cys.append(cy_gc)
            k1s.append(k1_gc)
            k2s.append(k2_gc)

            raw_cache.append(
                {
                    "bgr": bgr,
                    "up_gc": up_gc,
                    "vfov_std_deg": vfov_std_deg,
                    "hfov_gc_deg": hfov_gc_deg,
                    "hfov_moge_deg": hfov_moge_deg,
                    "pts_aff": pts_aff,
                    "nrm_raw": nrm_raw,
                    "msk_bin": msk_bin,
                    "m_scale": m_scale,
                }
            )

        hfov_shared = (
            float(known_hfov_deg)
            if known_hfov_deg is not None
            else _weighted_median(hfov_cands, hfov_weights)
        )
        fx_shared = (w_orig / 2.0) / math.tan(math.radians(hfov_shared) / 2.0)
        fy_shared = fx_shared * _weighted_median(aspect_fs, hfov_weights)
        intrinsics_shared = CameraIntrinsics(
            width=w_orig,
            height=h_orig,
            fx=fx_shared,
            fy=fy_shared,
            cx=_weighted_median(cxs, hfov_weights),
            cy=_weighted_median(cys, hfov_weights),
            distortion_model=cam_model,
            k1=_weighted_median(k1s, hfov_weights),
            k2=_weighted_median(k2s, hfov_weights),
        )
        t_s12_end = time.perf_counter()

        # ------------------------------------------------------------------
        # Pass 2: Lock all N frames to shared intrinsics -> Road Plane + Lane Consensus
        # ------------------------------------------------------------------
        t_geo_start = time.perf_counter()
        focal_locked = torch.tensor(
            [aspect_ratio / diag_factor / math.tan(math.radians(hfov_shared) / 2.0)],
            dtype=torch.float32,
        )
        fx_n = focal_locked / 2.0 * diag_factor / aspect_ratio
        fy_n = focal_locked / 2.0 * diag_factor
        half_t = torch.tensor(0.5, dtype=torch.float32)
        K_norm_t = utils3d.pt.intrinsics_from_focal_center(fx_n, fy_n, half_t, half_t)

        per_frame_results: list[CalibrationResult] = []
        per_frame_artifacts: list[CalibrationArtifacts] = []
        heights_i: list[float] = []
        plane_weights_i: list[float] = []
        pitches_i: list[float] = []
        rolls_i: list[float] = []
        yaws_i: list[float] = []
        yaw_weights_i: list[float] = []
        lats_i: list[float] = []
        lat_weights_i: list[float] = []
        lane_widths_i: list[float] = []
        rep_scores: list[float] = []

        for item in raw_cache:
            pts_aff = item["pts_aff"]
            msk_bin = item["msk_bin"]
            m_scale = item["m_scale"]
            nrm_raw = item["nrm_raw"]
            up_gc = item["up_gc"]
            bgr = item["bgr"]

            with torch.inference_mode():
                _, shift_locked = recover_focal_shift(pts_aff, msk_bin, focal=focal_locked)
                z_shifted = pts_aff[..., 2] + shift_locked[:, None, None]
                msk_valid = msk_bin & (z_shifted > 0)
                depth_t = z_shifted * m_scale[:, None, None]
                pts_metric_t = utils3d.pt.depth_map_to_point_map(depth_t, intrinsics=K_norm_t)
                pts_metric_t = torch.where(msk_valid[..., None], pts_metric_t, torch.inf)
                depth_t = torch.where(msk_valid, depth_t, torch.inf)
                nrm_masked_t = torch.where(msk_valid[..., None], nrm_raw, torch.zeros_like(nrm_raw))

            pts_small = pts_metric_t[0].numpy().astype(np.float64)
            nrm_small = nrm_masked_t[0].numpy().astype(np.float64)
            dep_small = depth_t[0].numpy().astype(np.float64)
            msk_small = msk_valid[0].numpy().astype(bool)

            up_road, h_road_m, inlier_mask_small, plane_stats = self._fit_road_plane_ransac(
                pts_small=pts_small,
                nrm_small=nrm_small,
                dep_small=dep_small,
                msk_small=msk_small,
                up_prior=up_gc,
            )
            inlier_cnt = int(plane_stats["inlier_count"])
            inlier_strength = min(inlier_cnt / 2500.0, 1.0)
            w_road_up = 0.65 * inlier_strength
            up_fused = (1.0 - w_road_up) * up_gc + w_road_up * up_road
            up_fused /= max(np.linalg.norm(up_fused), 1e-12)

            if inlier_cnt >= 80:
                h_est = float(np.median(-(pts_small[inlier_mask_small] @ up_fused)))
            else:
                h_est = h_road_m
            h_i = float(known_height_m) if known_height_m is not None else float(np.clip(h_est, 0.65, 3.20))

            extr_i = CameraExtrinsics.from_up_and_yaw(
                up_in_cam=up_fused,
                height_m=h_i,
                yaw_left_deg=0.0,
                lateral_offset_m=0.0,
                longitudinal_offset_m=lon_offset,
            )
            diag_i = CalibrationDiagnostics(
                geocalib_hfov_deg=round(item["hfov_gc_deg"], 3),
                moge_hfov_deg=round(item["hfov_moge_deg"], 3),
                road_plane_inlier_count=inlier_cnt,
                road_plane_inlier_ratio=round(float(plane_stats["inlier_ratio"]), 4),
                road_plane_rmse_m=round(float(plane_stats["rmse_m"]), 4) if plane_stats["rmse_m"] is not None else None,
                road_height_raw_m=round(h_road_m, 4),
            )
            calib_i = CalibrationResult(intrinsics=intrinsics_shared, extrinsics=extr_i, diagnostics=diag_i)

            cos_up_small = np.sum(nrm_small * up_fused[None, None, :], axis=-1)
            flat_surface_small = (
                msk_small
                & np.isfinite(dep_small)
                & (dep_small >= 2.0)
                & (dep_small <= 60.0)
                & (cos_up_small >= math.cos(math.radians(22.0)))
            )
            flat_surface_orig = (
                cv2.resize(flat_surface_small.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
            )
            inlier_mask_orig = (
                cv2.resize(inlier_mask_small.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
            )
            depth_orig = cv2.resize(
                np.where(np.isfinite(dep_small), dep_small, 0.0).astype(np.float32),
                (w_orig, h_orig),
                interpolation=cv2.INTER_LINEAR,
            )
            depth_orig = np.where(depth_orig > 0.05, depth_orig, np.inf)

            all_segs, vp_segs, vp_uv, vp_conf = self._estimate_road_vanishing_point(
                image_bgr=bgr,
                calib=calib_i,
                flat_surface_mask=flat_surface_orig,
            )
            diag_i.vp_total_segments = int(len(all_segs))
            diag_i.vp_inlier_segments = int(len(vp_segs))
            diag_i.vp_confidence = round(float(vp_conf), 3)

            if self.config.estimate_yaw_from_lanes and vp_uv is not None and vp_conf > 0.15:
                raw_yaw = calib_i.yaw_from_vanishing_point_uv(vp_uv)
                calib_i.extrinsics.yaw_left_deg = float(np.clip(min(vp_conf, 0.88) * raw_yaw, -15.0, 15.0))

            if len(vp_segs) >= 2:
                lat_m, lw_m, yl_m, yr_m = self._estimate_ego_lane_lateral_offset(calib=calib_i, inlier_segments=vp_segs)
                if lw_m is not None:
                    diag_i.estimated_lane_width_m = round(lw_m, 3)
                    diag_i.left_lane_y_m = round(yl_m, 3) if yl_m is not None else None
                    diag_i.right_lane_y_m = round(yr_m, 3) if yr_m is not None else None
                    lane_widths_i.append(lw_m)
                    if self.config.estimate_lateral_offset_from_lanes and lat_m is not None:
                        calib_i.extrinsics.lateral_offset_m = float(np.clip(lat_m, -0.95, 0.95))
                    if (
                        known_height_m is None
                        and self.config.lane_width_scale_prior_m is not None
                        and 2.4 <= lw_m <= 5.2
                    ):
                        target_w = float(self.config.lane_width_scale_prior_m)
                        scale_ratio = float(np.clip(target_w / lw_m, 0.78, 1.28))
                        applied = 0.5 * 1.0 + 0.5 * scale_ratio
                        calib_i.extrinsics.height_m *= applied
                        calib_i.extrinsics.lateral_offset_m *= applied
                    if self.config.estimate_lateral_offset_from_lanes and lat_m is not None:
                        lats_i.append(calib_i.extrinsics.lateral_offset_m)
                        lat_weights_i.append(max(vp_conf, 0.2))

            rmse_val = float(plane_stats["rmse_m"]) if plane_stats["rmse_m"] is not None else 0.05
            pw = max(float(inlier_cnt), 20.0) / max(rmse_val, 0.01)
            heights_i.append(calib_i.extrinsics.height_m)
            plane_weights_i.append(pw)
            pitches_i.append(calib_i.extrinsics.pitch_down_deg)
            rolls_i.append(calib_i.extrinsics.roll_deg)
            yaws_i.append(calib_i.extrinsics.yaw_left_deg)
            yaw_weights_i.append(max(vp_conf, 0.12))

            plane_score = float(np.clip(inlier_cnt / 2500.0, 0.1, 1.0))
            rep_scores.append(0.65 * plane_score + 0.35 * vp_conf)

            per_frame_results.append(calib_i)
            per_frame_artifacts.append(
                CalibrationArtifacts(
                    result=calib_i,
                    depth_map_m=depth_orig,
                    road_inlier_mask=inlier_mask_orig,
                    lane_segments=vp_segs,
                    all_road_segments=all_segs,
                )
            )

        # Robust Consensus Aggregation across N frames
        h_final = _weighted_median(heights_i, plane_weights_i)
        pitch_final = _weighted_median(pitches_i, plane_weights_i)
        roll_final = _weighted_median(rolls_i, plane_weights_i)
        yaw_final = _weighted_median(yaws_i, yaw_weights_i)
        lat_final = _weighted_median(lats_i, lat_weights_i) if lats_i else 0.0

        extr_final = CameraExtrinsics(
            height_m=h_final,
            lateral_offset_m=lat_final,
            longitudinal_offset_m=lon_offset,
            pitch_down_deg=pitch_final,
            roll_deg=roll_final,
            yaw_left_deg=yaw_final,
        )

        best_idx = int(np.argmax(rep_scores))
        best_art = per_frame_artifacts[best_idx]
        t_total_end = time.perf_counter()

        diag_final = CalibrationDiagnostics(
            geocalib_hfov_deg=round(float(np.median([r["hfov_gc_deg"] for r in raw_cache])), 3),
            moge_hfov_deg=round(float(np.median([r["hfov_moge_deg"] for r in raw_cache])), 3),
            road_plane_inlier_count=best_art.result.diagnostics.road_plane_inlier_count,
            road_plane_inlier_ratio=best_art.result.diagnostics.road_plane_inlier_ratio,
            road_plane_rmse_m=best_art.result.diagnostics.road_plane_rmse_m,
            road_height_raw_m=round(h_final, 4),
            vp_inlier_segments=best_art.result.diagnostics.vp_inlier_segments,
            vp_total_segments=best_art.result.diagnostics.vp_total_segments,
            vp_confidence=best_art.result.diagnostics.vp_confidence,
            estimated_lane_width_m=round(float(np.median(lane_widths_i)), 3) if lane_widths_i else None,
            num_frames_used=len(frames_bgr),
            representative_frame_index=best_idx,
            frame_dispersion={
                "hfov_std_deg": round(float(np.std(hfov_cands)), 3),
                "height_std_m": round(float(np.std(heights_i)), 4),
                "pitch_std_deg": round(float(np.std(pitches_i)), 3),
                "roll_std_deg": round(float(np.std(rolls_i)), 3),
                "yaw_std_deg": round(float(np.std(yaws_i)), 3),
            },
            overall_confidence=round(min(float(np.mean(rep_scores)) + 0.12 * math.log2(len(frames_bgr)), 0.98), 3),
            timing_ms={
                "neural_pass_total_ms": round((t_s12_end - t_s12_start) * 1000.0, 2),
                "consensus_geometry_ms": round((t_total_end - t_geo_start) * 1000.0, 2),
                "total_ms": round((t_total_end - t_total_start) * 1000.0, 2),
                "per_frame_avg_ms": round((t_total_end - t_total_start) * 1000.0 / len(frames_bgr), 2),
            },
        )
        calib_final = CalibrationResult(
            intrinsics=intrinsics_shared,
            extrinsics=extr_final,
            diagnostics=diag_final,
        )
        diag_final.vanishing_point_uv = tuple(round(v, 2) for v in calib_final.forward_vanishing_point_uv())
        h_lr = calib_final.horizon_segment_uv()
        diag_final.horizon_uv_left_right = (
            (round(h_lr[0][0], 2), round(h_lr[0][1], 2)),
            (round(h_lr[1][0], 2), round(h_lr[1][1], 2)),
        )

        rep_art_final = CalibrationArtifacts(
            result=calib_final,
            depth_map_m=best_art.depth_map_m,
            road_inlier_mask=best_art.road_inlier_mask,
            lane_segments=best_art.lane_segments,
            all_road_segments=best_art.all_road_segments,
        )

        return MultiFrameCalibrationReport(
            calibration=calib_final,
            representative_frame_bgr=raw_cache[best_idx]["bgr"],
            representative_index=best_idx,
            representative_artifacts=rep_art_final,
            per_frame_results=per_frame_results,
        )

    def calibrate(
        self,
        image_bgr: np.ndarray,
        camera_model: Optional[DistortionModel] = None,
        longitudinal_offset_m: Optional[float] = None,
        known_hfov_deg: Optional[float] = None,
        known_height_m: Optional[float] = None,
        return_artifacts: bool = False,
    ) -> Union[CalibrationResult, CalibrationArtifacts]:
        """Infer full camera intrinsics + extrinsics from a single front-facing BGR image."""
        cam_model = camera_model or self.config.camera_model
        lon_offset = (
            self.config.longitudinal_offset_m
            if longitudinal_offset_m is None
            else float(longitudinal_offset_m)
        )
        def _sync_time() -> float:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            import time

            return time.perf_counter()

        # Pre-warm lazy model loading outside per-frame stage timers
        gc_weights = "pinhole" if cam_model == "pinhole" else "distorted"
        gc_model = self._get_geocalib(gc_weights)
        moge = self._get_moge()

        t_start = _sync_time()
        h_orig, w_orig = image_bgr.shape[:2]
        rgb_orig = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        diag = CalibrationDiagnostics()

        # ------------------------------------------------------------------
        # Stage 1: GeoCalib — Single-Image Intrinsics, Distortion & Gravity
        # ------------------------------------------------------------------
        t_s1 = _sync_time()
        img_tensor_gc = (
            torch.from_numpy(rgb_orig).permute(2, 0, 1).float().div(255.0).to(self.device)
        )
        priors = {}
        if known_hfov_deg is not None:
            f_prior = (w_orig / 2.0) / math.tan(math.radians(known_hfov_deg) / 2.0)
            priors["focal"] = torch.tensor(f_prior, dtype=torch.float32, device=self.device)

        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore")
            gc_out = gc_model.calibrate(
                img_tensor_gc,
                camera_model=cam_model,
                priors=priors if priors else None,
            )

        gc_cam = gc_out["camera"]
        gc_grav = gc_out["gravity"]

        fx_gc = float(gc_cam.f[0, 0].cpu().item())
        fy_gc = float(gc_cam.f[0, 1].cpu().item())
        cx_gc = float(gc_cam.c[0, 0].cpu().item())
        cy_gc = float(gc_cam.c[0, 1].cpu().item())
        k1_gc = 0.0
        k2_gc = 0.0
        if hasattr(gc_cam, "dist") and gc_cam.dist is not None and gc_cam.num_dist_params() > 0:
            dist_vals = gc_cam.dist[0, : gc_cam.num_dist_params()].cpu().numpy().tolist()
            if len(dist_vals) >= 1:
                k1_gc = float(dist_vals[0])
            if len(dist_vals) >= 2:
                k2_gc = float(dist_vals[1])

        up_gc = gc_grav.vec3d[0].cpu().numpy().astype(np.float64)
        up_gc /= max(np.linalg.norm(up_gc), 1e-12)

        roll_gc_deg = math.degrees(float(gc_grav.roll[0].cpu().item()))
        pitch_down_gc_deg = -math.degrees(float(gc_grav.pitch[0].cpu().item()))
        vfov_std_deg = math.degrees(float(gc_out["vfov_uncertainty"][0].cpu().item()))
        pitch_std_deg = math.degrees(float(gc_out["pitch_uncertainty"][0].cpu().item()))
        roll_std_deg = math.degrees(float(gc_out["roll_uncertainty"][0].cpu().item()))

        hfov_gc_deg = math.degrees(2.0 * math.atan(w_orig / (2.0 * fx_gc)))
        vfov_gc_deg = math.degrees(2.0 * math.atan(h_orig / (2.0 * fy_gc)))

        diag.geocalib_hfov_deg = round(hfov_gc_deg, 3)
        diag.geocalib_vfov_deg = round(vfov_gc_deg, 3)
        diag.geocalib_vfov_uncertainty_deg = round(vfov_std_deg, 3)
        diag.geocalib_pitch_down_deg = round(pitch_down_gc_deg, 3)
        diag.geocalib_pitch_uncertainty_deg = round(pitch_std_deg, 3)
        diag.geocalib_roll_deg = round(roll_gc_deg, 3)
        diag.geocalib_roll_uncertainty_deg = round(roll_std_deg, 3)
        t_s1_end = _sync_time()

        # ------------------------------------------------------------------
        # Stage 2: MoGe-2 — Single-Pass Metric 3D Geometry + FoV Fusion
        # ------------------------------------------------------------------
        t_s2 = _sync_time()
        infer_w = min(self.config.moge_infer_width, w_orig)
        infer_h = max(int(round(h_orig * infer_w / w_orig)), 64)
        rgb_small = (
            cv2.resize(rgb_orig, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
            if (infer_w != w_orig or infer_h != h_orig)
            else rgb_orig
        )
        t_moge = (
            torch.from_numpy(rgb_small)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div(255.0)
            .to(self.device)
        )
        use_fp16 = self.device.type == "cuda"

        from moge.utils.geometry_torch import recover_focal_shift
        try:
            import utils3d_moge as utils3d
        except ImportError:
            import utils3d

        with warnings.catch_warnings(), torch.inference_mode():
            warnings.simplefilter("ignore")
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=use_fp16 and moge.dtype != torch.float16,
            ):
                raw_moge = moge.forward(t_moge, num_tokens=self.config.moge_num_tokens)

            pts_aff = raw_moge["points"].float()
            nrm_raw = raw_moge["normal"].float()
            msk_bin = raw_moge["mask"].float() > 0.5
            m_scale = raw_moge["metric_scale"].float()
            aspect_ratio = infer_w / infer_h
            diag_factor = (1.0 + aspect_ratio**2) ** 0.5

            # 1) Recover MoGe-2 free focal estimate (< 1ms)
            focal_free, _ = recover_focal_shift(pts_aff, msk_bin)
            fx_norm_free = float((focal_free[0] / 2.0 * diag_factor / aspect_ratio).cpu().item())
            hfov_moge_deg = math.degrees(2.0 * math.atan(0.5 / max(fx_norm_free, 1e-6)))
            diag.moge_hfov_deg = round(hfov_moge_deg, 3)

            # 2) Uncertainty-aware FoV fusion between GeoCalib and MoGe-2
            if known_hfov_deg is not None:
                hfov_fused_deg = float(known_hfov_deg)
                diag.notes.append(f"Used user-supplied prior HFoV = {hfov_fused_deg:.2f} deg.")
            else:
                sigma_gc = max(vfov_std_deg * (w_orig / max(h_orig, 1)), 2.5)
                sigma_moge = 5.5
                w_gc = 1.0 / (sigma_gc * sigma_gc)
                w_mg = 1.0 / (sigma_moge * sigma_moge)
                hfov_fused_deg = (w_gc * hfov_gc_deg + w_mg * hfov_moge_deg) / (w_gc + w_mg)

            # 3) Lock focal to fused HFoV and recover exact metric depth & 3D point cloud (< 1ms)
            focal_locked = torch.tensor(
                [aspect_ratio / diag_factor / math.tan(math.radians(hfov_fused_deg) / 2.0)],
                device=pts_aff.device,
                dtype=pts_aff.dtype,
            )
            _, shift_locked = recover_focal_shift(pts_aff, msk_bin, focal=focal_locked)
            fx_n = focal_locked / 2.0 * diag_factor / aspect_ratio
            fy_n = focal_locked / 2.0 * diag_factor
            half_t = torch.tensor(0.5, device=pts_aff.device, dtype=pts_aff.dtype)
            K_norm_t = utils3d.pt.intrinsics_from_focal_center(fx_n, fy_n, half_t, half_t)

            z_shifted = pts_aff[..., 2] + shift_locked[:, None, None]
            msk_valid = msk_bin & (z_shifted > 0)
            depth_t = z_shifted * m_scale[:, None, None]
            pts_metric_t = utils3d.pt.depth_map_to_point_map(depth_t, intrinsics=K_norm_t)

            pts_metric_t = torch.where(msk_valid[..., None], pts_metric_t, torch.inf)
            depth_t = torch.where(msk_valid, depth_t, torch.inf)
            nrm_masked_t = torch.where(msk_valid[..., None], nrm_raw, torch.zeros_like(nrm_raw))

        pts_small = pts_metric_t[0].cpu().numpy().astype(np.float64)
        nrm_small = nrm_masked_t[0].cpu().numpy().astype(np.float64)
        dep_small = depth_t[0].cpu().numpy().astype(np.float64)
        msk_small = msk_valid[0].cpu().numpy().astype(bool)
        t_s2_end = _sync_time()

        # ------------------------------------------------------------------
        # Stage 2b: 3D Road-Plane MSAC + Huber IRLS Solver
        # ------------------------------------------------------------------
        t_plane = _sync_time()
        fx_fused = (w_orig / 2.0) / math.tan(math.radians(hfov_fused_deg) / 2.0)
        aspect_f = fy_gc / max(fx_gc, 1e-6)
        fy_fused = fx_fused * aspect_f

        intrinsics = CameraIntrinsics(
            width=w_orig,
            height=h_orig,
            fx=fx_fused,
            fy=fy_fused,
            cx=cx_gc,
            cy=cy_gc,
            distortion_model=cam_model,
            k1=k1_gc,
            k2=k2_gc,
        )

        up_road, h_road_m, inlier_mask_small, plane_stats = self._fit_road_plane_ransac(
            pts_small=pts_small,
            nrm_small=nrm_small,
            dep_small=dep_small,
            msk_small=msk_small,
            up_prior=up_gc,
        )

        diag.road_plane_inlier_count = int(plane_stats["inlier_count"])
        diag.road_plane_inlier_ratio = round(float(plane_stats["inlier_ratio"]), 4)
        diag.road_plane_rmse_m = (
            round(float(plane_stats["rmse_m"]), 4) if plane_stats["rmse_m"] is not None else None
        )
        diag.road_height_raw_m = round(float(h_road_m), 4)

        inlier_strength = min(plane_stats["inlier_count"] / 2500.0, 1.0)
        w_road_up = 0.65 * inlier_strength
        up_fused = (1.0 - w_road_up) * up_gc + w_road_up * up_road
        up_fused /= max(np.linalg.norm(up_fused), 1e-12)

        if plane_stats["inlier_count"] >= 80:
            inlier_pts = pts_small[inlier_mask_small]
            heights = -(inlier_pts @ up_fused)
            h_est = float(np.median(heights))
        else:
            h_est = h_road_m

        if known_height_m is not None:
            height_final_m = float(known_height_m)
            diag.notes.append(f"Used user-supplied camera height = {height_final_m:.2f}m.")
        else:
            height_final_m = float(np.clip(h_est, 0.65, 3.20))
            if abs(height_final_m - h_est) > 1e-3:
                diag.notes.append(
                    f"Clamped raw road height {h_est:.2f}m to plausible automotive bounds [{height_final_m:.2f}m]."
                )

        extrinsics = CameraExtrinsics.from_up_and_yaw(
            up_in_cam=up_fused,
            height_m=height_final_m,
            yaw_left_deg=0.0,
            lateral_offset_m=0.0,
            longitudinal_offset_m=lon_offset,
        )
        calib = CalibrationResult(intrinsics=intrinsics, extrinsics=extrinsics, diagnostics=diag)

        cos_up_small = np.sum(nrm_small * up_fused[None, None, :], axis=-1)
        flat_surface_small = (
            msk_small
            & np.isfinite(dep_small)
            & (dep_small >= 2.0)
            & (dep_small <= 60.0)
            & (cos_up_small >= math.cos(math.radians(22.0)))
        )
        flat_surface_orig = (
            cv2.resize(
                flat_surface_small.astype(np.uint8),
                (w_orig, h_orig),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        inlier_mask_orig = (
            cv2.resize(
                inlier_mask_small.astype(np.uint8),
                (w_orig, h_orig),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        depth_orig = cv2.resize(
            np.where(np.isfinite(dep_small), dep_small, 0.0).astype(np.float32),
            (w_orig, h_orig),
            interpolation=cv2.INTER_LINEAR,
        )
        depth_orig = np.where(depth_orig > 0.05, depth_orig, np.inf)
        t_plane_end = _sync_time()

        # ------------------------------------------------------------------
        # Stage 3: Road Lane Markings -> Forward Vanishing Point (Yaw) & Lateral Offset (t_y)
        # ------------------------------------------------------------------
        t_s3 = _sync_time()
        all_road_segs, vp_inlier_segs, vp_uv, vp_conf = self._estimate_road_vanishing_point(
            image_bgr=image_bgr,
            calib=calib,
            flat_surface_mask=flat_surface_orig,
        )
        diag.vp_total_segments = int(len(all_road_segs))
        diag.vp_inlier_segments = int(len(vp_inlier_segs))
        diag.vp_confidence = round(float(vp_conf), 3)

        if self.config.estimate_yaw_from_lanes and vp_uv is not None and vp_conf > 0.15:
            raw_yaw_deg = calib.yaw_from_vanishing_point_uv(vp_uv)
            shrink = min(vp_conf, 0.88)
            yaw_est_deg = float(np.clip(shrink * raw_yaw_deg, -15.0, 15.0))
            calib.extrinsics.yaw_left_deg = yaw_est_deg
            diag.vanishing_point_uv = (round(vp_uv[0], 2), round(vp_uv[1], 2))
        else:
            diag.vanishing_point_uv = tuple(round(v, 2) for v in calib.forward_vanishing_point_uv())

        if len(vp_inlier_segs) >= 2:
            lat_offset_m, lane_w_m, y_left_m, y_right_m = self._estimate_ego_lane_lateral_offset(
                calib=calib,
                inlier_segments=vp_inlier_segs,
            )
            if lane_w_m is not None:
                diag.estimated_lane_width_m = round(lane_w_m, 3)
                diag.left_lane_y_m = round(y_left_m, 3) if y_left_m is not None else None
                diag.right_lane_y_m = round(y_right_m, 3) if y_right_m is not None else None

                if self.config.estimate_lateral_offset_from_lanes and lat_offset_m is not None:
                    calib.extrinsics.lateral_offset_m = float(np.clip(lat_offset_m, -0.95, 0.95))

                if (
                    known_height_m is None
                    and self.config.lane_width_scale_prior_m is not None
                    and 2.4 <= lane_w_m <= 5.2
                ):
                    target_w = float(self.config.lane_width_scale_prior_m)
                    scale_ratio = float(np.clip(target_w / lane_w_m, 0.78, 1.28))
                    applied = 0.5 * 1.0 + 0.5 * scale_ratio
                    calib.extrinsics.height_m *= applied
                    calib.extrinsics.lateral_offset_m *= applied
                    diag.lane_scale_factor_applied = round(applied, 4)
        t_s3_end = _sync_time()

        h_lr = calib.horizon_segment_uv()
        diag.horizon_uv_left_right = (
            (round(h_lr[0][0], 2), round(h_lr[0][1], 2)),
            (round(h_lr[1][0], 2), round(h_lr[1][1], 2)),
        )

        fov_score = float(np.clip(1.0 - vfov_std_deg / 18.0, 0.25, 1.0))
        plane_score = float(np.clip(plane_stats["inlier_count"] / 1500.0, 0.2, 1.0))
        vp_score = max(float(vp_conf), 0.35)
        diag.overall_confidence = round(0.40 * fov_score + 0.40 * plane_score + 0.20 * vp_score, 3)

        t_end = _sync_time()
        diag.timing_ms = {
            "geocalib_ms": round((t_s1_end - t_s1) * 1000.0, 2),
            "moge_forward_ms": round((t_s2_end - t_s2) * 1000.0, 2),
            "road_plane_ransac_ms": round((t_plane_end - t_plane) * 1000.0, 2),
            "lane_vp_bev_ms": round((t_s3_end - t_s3) * 1000.0, 2),
            "total_ms": round((t_end - t_start) * 1000.0, 2),
        }

        if return_artifacts:
            return CalibrationArtifacts(
                result=calib,
                depth_map_m=depth_orig,
                road_inlier_mask=inlier_mask_orig,
                lane_segments=vp_inlier_segs,
                all_road_segments=all_road_segs,
            )
        return calib

    # ----------------------------------------------------------------------
    # Internal Geometric Solvers
    # ----------------------------------------------------------------------
    def _fit_road_plane_ransac(
        self,
        pts_small: np.ndarray,
        nrm_small: np.ndarray,
        dep_small: np.ndarray,
        msk_small: np.ndarray,
        up_prior: np.ndarray,
    ) -> Tuple[np.ndarray, float, np.ndarray, Dict[str, Optional[float]]]:
        """Fit plane n^T P + h = 0 (||n||=1, n_y < 0) to road surface 3D points."""
        h_s, w_s = dep_small.shape
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, h_s),
            np.linspace(0.0, 1.0, w_s),
            indexing="ij",
        )
        # Central road corridor trapezoid (excludes upper sky and extreme peripheral walls/pillars)
        half_span = 0.16 + 0.36 * np.clip((yy - 0.35) / 0.65, 0.0, 1.0)
        spatial_roi = (yy >= 0.42) & (yy <= 0.92) & (np.abs(xx - 0.5) <= half_span)

        cos_sim = np.sum(nrm_small * up_prior[None, None, :], axis=-1)
        min_cos = math.cos(math.radians(self.config.road_normal_max_angle_deg))

        finite_pts = np.all(np.isfinite(pts_small), axis=-1) & np.isfinite(dep_small)
        pts_safe = np.where(finite_pts[..., None], pts_small, 0.0)
        # Also require points to lie below camera optical center along -up_prior (h > 0.45m)
        proj_height = -(pts_safe @ up_prior)
        cand_mask = (
            msk_small
            & finite_pts
            & spatial_roi
            & (dep_small >= self.config.min_road_depth_m)
            & (dep_small <= self.config.max_road_depth_m)
            & (cos_sim >= min_cos)
            & (proj_height >= 0.50)
            & (proj_height <= 3.60)
        )

        cand_pts = pts_small[cand_mask]
        n_cand = cand_pts.shape[0]
        if n_cand < 60:
            # Fallback if road heavily occluded: relax ROI slightly
            cand_mask = (
                msk_small
                & finite_pts
                & (yy >= 0.45)
                & (dep_small >= 2.2)
                & (dep_small <= 40.0)
                & (cos_sim >= math.cos(math.radians(26.0)))
                & (proj_height >= 0.45)
                & (proj_height <= 3.80)
            )
            cand_pts = pts_small[cand_mask]
            n_cand = cand_pts.shape[0]

        if n_cand < 25:
            default_h = float(np.median(proj_height[finite_pts & (proj_height > 0.5)])) if np.any(finite_pts & (proj_height > 0.5)) else 1.35
            return (
                up_prior.copy(),
                float(np.clip(default_h, 0.8, 2.5)),
                cand_mask,
                {"inlier_count": n_cand, "inlier_ratio": 0.0, "rmse_m": None},
            )

        # Subsample up to 4000 candidate points deterministically for fast vectorized RANSAC
        rng = np.random.default_rng(42)
        if n_cand > 4000:
            sub_idx = rng.choice(n_cand, size=4000, replace=False)
            fit_pts = cand_pts[sub_idx]
        else:
            fit_pts = cand_pts

        m_fit = fit_pts.shape[0]
        thresh = self.config.ransac_inlier_thresh_m
        max_tilt_cos = math.cos(math.radians(18.0))

        best_inliers = None
        best_score = -1.0
        best_normal = up_prior.copy()
        best_h = float(np.median(-(fit_pts @ up_prior)))

        iters = self.config.ransac_iterations
        triplets = rng.integers(0, m_fit, size=(iters, 3))
        v1 = fit_pts[triplets[:, 1]] - fit_pts[triplets[:, 0]]
        v2 = fit_pts[triplets[:, 2]] - fit_pts[triplets[:, 0]]
        normals = np.cross(v1, v2)
        norms = np.linalg.norm(normals, axis=-1, keepdims=True)
        valid_tri = norms[:, 0] > 1e-4
        normals = normals[valid_tri] / norms[valid_tri]
        anchors = fit_pts[triplets[valid_tri, 0]]

        # Orient normals upward (-Y_cam)
        flip = normals[:, 1] > 0
        normals[flip] *= -1.0

        # Filter to plausible road normals near up_prior
        align = normals @ up_prior
        keep = align >= max_tilt_cos
        normals = normals[keep]
        anchors = anchors[keep]

        # Always include up_prior itself as candidate #0!
        normals = np.vstack([up_prior[None, :], normals])
        hs = np.concatenate(
            [
                [float(np.median(-(fit_pts @ up_prior)))],
                -np.sum(normals[1:] * anchors, axis=-1),
            ]
        )

        # Evaluate inliers in batches
        residuals = np.abs(normals @ fit_pts.T + hs[:, None])  # (K, m_fit)
        inlier_mat = residuals < thresh
        # Truncated MSAC score rewards both high inlier count and tight residual fit
        msac_scores = np.sum(np.maximum(0.0, 1.0 - (residuals / thresh) ** 2), axis=1)
        best_k = int(np.argmax(msac_scores))
        best_inliers = inlier_mat[best_k]
        best_normal = normals[best_k]
        best_h = float(hs[best_k])
        best_score = float(msac_scores[best_k])

        # Refine plane via weighted SVD (Huber IRLS, 3 iterations) on all candidate points
        res_all = cand_pts @ best_normal + best_h
        inliers_all = np.abs(res_all) < (thresh * 1.25)
        if np.count_nonzero(inliers_all) >= 30:
            pts_in = cand_pts[inliers_all]
            w = 1.0 / np.clip(pts_in[:, 2], 3.0, 35.0)  # Higher weight on nearer metric points
            for _ in range(3):
                w_norm = w / np.sum(w)
                centroid = np.sum(pts_in * w_norm[:, None], axis=0)
                centered = pts_in - centroid
                cov = (centered * w_norm[:, None]).T @ centered
                eigvals, eigvecs = np.linalg.eigh(cov)
                n_ref = eigvecs[:, 0]
                if n_ref[1] > 0:
                    n_ref = -n_ref
                if float(n_ref @ up_prior) >= max_tilt_cos:
                    best_normal = n_ref / max(np.linalg.norm(n_ref), 1e-12)
                    best_h = -float(best_normal @ centroid)
                r = np.abs(pts_in @ best_normal + best_h)
                huber_delta = 0.04
                huber_w = np.where(r <= huber_delta, 1.0, huber_delta / np.maximum(r, 1e-6))
                w = (1.0 / np.clip(pts_in[:, 2], 3.0, 35.0)) * huber_w

        # Build full-image inlier mask on small grid
        full_res = np.abs(pts_safe @ best_normal + best_h)
        inlier_mask_small = cand_mask & (full_res < thresh)
        inlier_count = int(np.count_nonzero(inlier_mask_small))
        inlier_ratio = inlier_count / max(n_cand, 1)
        rmse_m = (
            float(np.sqrt(np.mean(full_res[inlier_mask_small] ** 2)))
            if inlier_count > 0
            else None
        )

        return (
            best_normal,
            best_h,
            inlier_mask_small,
            {
                "inlier_count": inlier_count,
                "inlier_ratio": inlier_ratio,
                "rmse_m": rmse_m,
                "msac_score": best_score,
            },
        )

    def _estimate_road_vanishing_point(
        self,
        image_bgr: np.ndarray,
        calib: CalibrationResult,
        flat_surface_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[float, float]], float]:
        """Detect longitudinal road/lane line segments and solve Horizon-Constrained RANSAC VP."""
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # Enhance bright lane markings on asphalt via horizontal morphological top-hat
        kernel_w = max(int(round(w * 0.025)) | 1, 7)
        tophat = cv2.morphologyEx(
            gray,
            cv2.MORPH_TOPHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3)),
        )
        enhanced = cv2.addWeighted(gray, 0.75, tophat, 0.85, 0.0)

        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        raw_lines, _, _, _ = lsd.detect(enhanced)
        if raw_lines is None or len(raw_lines) == 0:
            return np.zeros((0, 4)), np.zeros((0, 4)), None, 0.0

        segs = raw_lines.reshape(-1, 4).astype(np.float64)
        (hu0, hv0), (hu1, hv1) = calib.horizon_segment_uv()
        # Horizon line equation: v_h(u) = hv0 + slope_h * u
        slope_h = (hv1 - hv0) / max(hu1 - hu0, 1e-6)

        min_len = max(math.hypot(w, h) * 0.022, 20.0)
        kept_segs = []
        vp_us = []
        weights = []

        for x1, y1, x2, y2 in segs:
            length = math.hypot(x2 - x1, y2 - y1)
            if length < min_len:
                continue

            dx = x2 - x1
            dy = y2 - y1
            # Reject horizontal lines (crosswalk bars, hood/wiper edges, bumpers) and near-vertical poles
            abs_slope = abs(dy) / (abs(dx) + 1e-6)
            if abs_slope < 0.20 or abs_slope > 7.5:
                continue

            # Sample 5 points along segment and verify they lie on the flat road surface (via MoGe-2 normals!)
            ts = np.linspace(0.15, 0.85, 5)
            xs = np.clip(np.round(x1 + ts * dx).astype(int), 0, w - 1)
            ys = np.clip(np.round(y1 + ts * dy).astype(int), 0, h - 1)

            # Must be below horizon + margin and above extreme bottom 6% border
            vh_mid = hv0 + slope_h * (0.5 * (x1 + x2))
            if min(y1, y2) < vh_mid + 0.03 * h or max(y1, y2) > 0.94 * h:
                continue

            flat_frac = float(np.mean(flat_surface_mask[ys, xs]))
            if flat_frac < 0.60:
                continue

            # Intersect line with horizon v = hv0 + slope_h * u:
            # y1 + (dy/dx)*(u - x1) = hv0 + slope_h * u
            m_seg = dy / dx
            denom = m_seg - slope_h
            if abs(denom) < 1e-5:
                continue
            u_int = (hv0 - y1 + m_seg * x1) / denom
            if not (0.34 * w <= u_int <= 0.66 * w):
                continue

            kept_segs.append([x1, y1, x2, y2])
            vp_us.append(u_int)
            weights.append(length)

        if len(kept_segs) == 0:
            return np.zeros((0, 4)), np.zeros((0, 4)), None, 0.0

        road_segs = np.asarray(kept_segs, dtype=np.float64)
        u_arr = np.asarray(vp_us, dtype=np.float64)
        w_arr = np.asarray(weights, dtype=np.float64)

        # 1D Horizon-Constrained RANSAC / Huber Mode Search over u_vp
        tol_px = max(0.026 * w, 22.0)
        candidates = np.concatenate([u_arr, [calib.intrinsics.cx]])
        best_u = calib.intrinsics.cx
        best_score = -1.0

        for u_cand in candidates:
            diff = np.abs(u_arr - u_cand)
            score = float(np.sum(w_arr * np.maximum(0.0, 1.0 - (diff / tol_px) ** 2)))
            # Zero-yaw mounting prior so unilateral curves/intersections don't spoof camera yaw
            prior_penalty = 0.35 * min_len * ((u_cand - calib.intrinsics.cx) / (0.15 * w)) ** 2
            score -= prior_penalty
            if score > best_score:
                best_score = score
                best_u = float(u_cand)

        inlier_idx = np.abs(u_arr - best_u) < tol_px
        inlier_segs = road_segs[inlier_idx]
        mid_xs = 0.5 * (inlier_segs[:, 0] + inlier_segs[:, 2]) if len(inlier_segs) > 0 else np.array([])
        has_bilateral = bool(np.any(mid_xs < 0.49 * w) and np.any(mid_xs > 0.51 * w))

        if np.count_nonzero(inlier_idx) >= 2 and has_bilateral:
            w_in = w_arr[inlier_idx]
            u_in = u_arr[inlier_idx]
            prior_w = 2.0 * min_len
            best_u = float((np.sum(w_in * u_in) + prior_w * calib.intrinsics.cx) / (np.sum(w_in) + prior_w))
            total_inlier_len = float(np.sum(w_in))
            conf = float(np.clip(total_inlier_len / max(0.55 * w, 1.0), 0.0, 1.0))
        else:
            # Unilateral segments (e.g. intersection cross-street or turn) -> keep optical forward prior
            best_u = float(0.25 * best_u + 0.75 * calib.intrinsics.cx)
            conf = 0.12

        best_v = float(hv0 + slope_h * best_u)
        return road_segs, inlier_segs, (best_u, best_v), conf

    def _estimate_ego_lane_lateral_offset(
        self,
        calib: CalibrationResult,
        inlier_segments: np.ndarray,
    ) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
        """Unproject inlier road line segments to BEV (with t_y = 0) to locate left/right ego-lane
        markings, returning (lateral_offset_m, lane_width_m, left_y_m, right_y_m).
        """
        saved_lat = calib.extrinsics.lateral_offset_m
        calib.extrinsics.lateral_offset_m = 0.0
        try:
            p0_uv = inlier_segments[:, :2]
            p1_uv = inlier_segments[:, 2:4]
            xyz0, val0 = calib.unproject_image_to_ground(p0_uv, z_ego=0.0)
            xyz1, val1 = calib.unproject_image_to_ground(p1_uv, z_ego=0.0)
        finally:
            calib.extrinsics.lateral_offset_m = saved_lat

        valid = val0 & val1
        if np.count_nonzero(valid) < 2:
            return None, None, None, None

        xyz0 = xyz0[valid]
        xyz1 = xyz1[valid]

        y_samples = []
        w_samples = []
        for a, b in zip(xyz0, xyz1):
            seg_len_m = float(np.linalg.norm(b[:2] - a[:2]))
            if seg_len_m < 0.8 or seg_len_m > 45.0:
                continue
            dx_m = abs(float(b[0] - a[0]))
            dy_m = abs(float(b[1] - a[1]))
            if dx_m < 0.6 or (dy_m / max(dx_m, 1e-6)) > 0.28:
                continue
            ts = np.linspace(0.0, 1.0, 7)
            pts = a[None, :2] + ts[:, None] * (b[:2] - a[:2])[None, :]
            in_x = (pts[:, 0] >= 4.0) & (pts[:, 0] <= 26.0) & (np.abs(pts[:, 1]) <= 4.2)
            if np.any(in_x):
                y_samples.extend(pts[in_x, 1].tolist())
                near_bonus = 1.0 / np.clip(pts[in_x, 0], 4.0, 26.0)
                w_samples.extend((seg_len_m * near_bonus).tolist())

        if len(y_samples) < 6:
            return None, None, None, None

        ys = np.asarray(y_samples, dtype=np.float64)
        ws = np.asarray(w_samples, dtype=np.float64)

        grid = np.linspace(-4.2, 4.2, 169)  # 5 cm resolution
        bandwidth = 0.20
        density = np.sum(
            ws[:, None] * np.exp(-0.5 * ((grid[None, :] - ys[:, None]) / bandwidth) ** 2),
            axis=0,
        )

        left_mask = (grid >= 1.15) & (grid <= 2.45)
        right_mask = (grid >= -2.45) & (grid <= -1.15)

        left_peak_val = float(np.max(density[left_mask]))
        right_peak_val = float(np.max(density[right_mask]))
        max_overall = max(left_peak_val, right_peak_val, 1e-9)

        y_left = (
            float(grid[left_mask][int(np.argmax(density[left_mask]))])
            if left_peak_val > 0.45 * max_overall
            else None
        )
        y_right = (
            float(grid[right_mask][int(np.argmax(density[right_mask]))])
            if right_peak_val > 0.45 * max_overall
            else None
        )

        if y_left is not None and y_right is not None:
            lane_w = y_left - y_right
            if 2.85 <= lane_w <= 4.35:
                # Bayesian shrinkage toward centered mount (0m) within typical windshield range
                raw_lat = -0.5 * (y_left + y_right)
                lat_offset = float(np.clip(0.60 * raw_lat, -0.38, 0.38))
                return lat_offset, lane_w, y_left, y_right

        return None, None, y_left, y_right
