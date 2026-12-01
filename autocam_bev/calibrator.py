"""Tri-Foundation Single- & Multi-Frame Automotive Camera Auto-Calibration Engine.

Combines four complementary paradigms from recent computer vision research:
1. Deep Perspective & Gravity Optimization — GeoCalib (Veicht et al., ECCV 2024):
   Estimates perspective intrinsics, radial/divisional distortion, and 3D gravity/up direction.
2. Dense Tangent Ray-Manifold Calibration — AnyCalib (Tirado-Garin & Civera, ICCV 2025):
   Predicts dense unit bearing ray fields via DINOv2 + ConvexTangentDecoder; extended here with
   uncropped aspect-preserving padding for panoramic automotive strips (W/H > 2.0) and closed-form
   Tikhonov-regularized joint multi-frame Kannala-Brandt / F-theta fitting.
3. Monocular Metric 3D Geometry & Surface Normals — MoGe-2 (Wang et al., CVPR 2025 / 2026):
   Predicts metric-scale 3D point clouds P(u,v) and surface normals N(u,v). Fitting a
   normal-filtered MSAC + Huber-IRLS plane to the drivable road surface yields the
   metric camera mounting height h_cam and road-relative pitch & roll (handling road grade).
4. Road-Surface Vanishing Point, Sequential FoE & BEV Ego-Lane Geometry:
   Uses MoGe-2 surface normals to isolate road-plane markings, solves 1D horizon-constrained
   RANSAC (+ straight-driving Essential-matrix FoE on sequences) for camera Yaw, and unprojects
   ego-lane boundaries to BEV to estimate camera lateral mounting offset t_y and lane width W_lane.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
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
    camera_model: DistortionModel = "pinhole"  # "pinhole", "simple_radial", "radial", "simple_divisional", "f_theta"
    principal_point_xy: Optional[Tuple[float, float]] = None  # Measured optical center (cx, cy) in pixels
    known_distortion: Optional[Tuple[float, ...]] = None  # Optional prior lens distortion (k1, [k2, k3, k4])
    use_anycalib: bool = True  # Enable AnyCalib (ICCV 2025) Tri-Foundation ray-manifold fusion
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


def _align_image_to_optical_center(
    bgr: np.ndarray, cx: float, cy: float
) -> Tuple[np.ndarray, int, int]:
    """Build a 1:1 pixel-scale image whose geometric center (w_sym/2, h_sym/2) coincides
    with the measured optical center (cx, cy), eliminating principal-point tilt bias in GeoCalib.
    """
    h, w = bgr.shape[:2]
    hw = int(math.floor(min(cx, w - cx)))
    hh = int(math.floor(min(cy, h - cy)))
    if 2 * hw >= int(0.52 * w) and 2 * hh >= int(0.52 * h) and hw >= 64 and hh >= 64:
        x0 = max(int(round(cx - hw)), 0)
        y0 = max(int(round(cy - hh)), 0)
        crop = bgr[y0 : y0 + 2 * hh, x0 : x0 + 2 * hw]
        return crop, crop.shape[1], crop.shape[0]

    # Extreme off-center fallback: pad symmetrically with edge replication so (cx, cy) is centered
    half_w = int(math.ceil(max(cx, w - cx)))
    half_h = int(math.ceil(max(cy, h - cy)))
    pad_l = max(int(round(half_w - cx)), 0)
    pad_r = max(2 * half_w - w - pad_l, 0)
    pad_t = max(int(round(half_h - cy)), 0)
    pad_b = max(2 * half_h - h - pad_t, 0)
    padded = cv2.copyMakeBorder(bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return padded, padded.shape[1], padded.shape[0]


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


def _fuse_foundation_hfov(
    width: int,
    height: int,
    hfov_gc_deg: float,
    hfov_moge_deg: float,
    hfov_ac_deg: Optional[float] = None,
) -> Tuple[float, float]:
    """Aspect-lever-arm & wide-angle physical inverse-variance FoV fusion across
    GeoCalib (ECCV 2024), MoGe-2 (CVPR 2025/2026), and AnyCalib (ICCV 2025).

    Returns (fused_hfov_deg, fused_precision_weight).
    """
    ar_wh = width / max(height, 1)
    panoramic_excess = max(ar_wh - 2.05, 0.0)
    wide_ref = hfov_ac_deg if hfov_ac_deg is not None else 0.5 * (hfov_gc_deg + hfov_moge_deg)
    wide_excess = max((wide_ref - 65.0) / 15.0, 0.0)

    sigma_gc = 4.0 + 12.0 * (panoramic_excess ** 1.5) + 3.4 * wide_excess
    sigma_mg = 6.2 + 2.0 * wide_excess
    w_gc = 1.0 / (sigma_gc * sigma_gc)
    w_mg = 1.0 / (sigma_mg * sigma_mg)

    if hfov_ac_deg is not None:
        sigma_ac = 3.8
        w_ac = 1.0 / (sigma_ac * sigma_ac)
        w_sum = w_gc + w_mg + w_ac
        fused = (w_gc * hfov_gc_deg + w_mg * hfov_moge_deg + w_ac * hfov_ac_deg) / w_sum
        return float(fused), float(w_sum)

    w_sum = w_gc + w_mg
    fused = (w_gc * hfov_gc_deg + w_mg * hfov_moge_deg) / w_sum
    return float(fused), float(w_sum)


class AutoCameraCalibrator:
    """Automatic single- or multi-frame camera intrinsic & extrinsic calibrator."""

    def __init__(self, config: Optional[CalibratorConfig] = None) -> None:
        self.config = config or CalibratorConfig()
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        self._geocalib_models: Dict[str, torch.nn.Module] = {}
        self._anycalib_models: Dict[str, Optional[torch.nn.Module]] = {}
        self._moge_model: Optional[torch.nn.Module] = None

    def _get_geocalib(self, weights: str) -> torch.nn.Module:
        if weights not in self._geocalib_models:
            if self.device.type == "cpu" and self._geocalib_models:
                import gc

                self._geocalib_models.clear()
                gc.collect()
            from geocalib import GeoCalib

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = GeoCalib(weights=weights).to(self.device)
                model.eval()
            self._geocalib_models[weights] = model
        return self._geocalib_models[weights]

    def _get_anycalib(self, model_id: str) -> Optional[torch.nn.Module]:
        if not self.config.use_anycalib:
            return None
        if model_id not in self._anycalib_models:
            if self.device.type == "cpu" and self._anycalib_models:
                import gc

                self._anycalib_models.clear()
                gc.collect()
            try:
                from anycalib import AnyCalib

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = AnyCalib(model_id=model_id).to(self.device)
                    model.eval()
                self._anycalib_models[model_id] = model
            except Exception:
                self._anycalib_models[model_id] = None
        return self._anycalib_models[model_id]

    def _get_moge(self) -> torch.nn.Module:
        if self._moge_model is None:
            from moge.model.v2 import MoGeModel

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = MoGeModel.from_pretrained(self.config.moge_repo_id).to(self.device)
                model.eval()
            self._moge_model = model
        return self._moge_model

    def _predict_uncropped_anycalib(
        self,
        frames_bgr: list[np.ndarray],
        cam_model: DistortionModel,
        cx_fixed: float,
        cy_fixed: float,
        known_k1: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Run AnyCalib (ICCV 2025) with uncropped aspect-preserving padding for panoramic/tall
        aspect ratios and fit either per-frame perspective rays or joint multi-frame Tikhonov F-theta.
        """
        model_id = "anycalib_pinhole" if cam_model == "pinhole" else "anycalib_gen"
        ac_model = self._get_anycalib(model_id)
        if ac_model is None or not frames_bgr:
            return None

        from anycalib.cameras import CameraFactory

        h, w = frames_bgr[0].shape[:2]
        ds_scale = min(896.0 / max(h, w, 1), 1.0)
        w_ds = max(int(round(w * ds_scale)), 64) if ds_scale < 1.0 else w
        h_ds = max(int(round(h * ds_scale)), 64) if ds_scale < 1.0 else h

        ar = h_ds / max(w_ds, 1)
        pad_t = pad_b = pad_l = pad_r = 0
        if ar < ac_model.AR_RANGE[0]:
            h_pad = int(math.ceil(w_ds * ac_model.AR_RANGE[0]))
            pad_t = (h_pad - h_ds) // 2
            pad_b = h_pad - h_ds - pad_t
        elif ar > ac_model.AR_RANGE[1]:
            w_pad = int(math.ceil(h_ds / ac_model.AR_RANGE[1]))
            pad_l = (w_pad - w_ds) // 2
            pad_r = w_pad - w_ds - pad_l

        batch_list = []
        for im in frames_bgr:
            if im.shape[:2] != (h_ds, w_ds):
                im = cv2.resize(im, (w_ds, h_ds), interpolation=cv2.INTER_AREA)
            if pad_t or pad_b or pad_l or pad_r:
                im = cv2.copyMakeBorder(im, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            batch_list.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0))
        batch_t = torch.stack(batch_list).to(self.device)

        hp, wp = batch_t.shape[-2:]
        target_ar = max(ac_model.AR_RANGE[0], min(hp / wp, ac_model.AR_RANGE[1]))
        target_size = ac_model.compute_target_size(ac_model.RESOLUTION, target_ar)
        im_r, scale_xy, shift_xy = ac_model.set_im_size(batch_t, target_size)

        with warnings.catch_warnings(), torch.inference_mode():
            warnings.simplefilter("ignore")
            feats = ac_model.backbone(im_r)
            ray_out = ac_model.head(ac_model.decoder(feats))
            b, _, ht, wt = im_r.shape
            rays_b = ray_out["rays"].permute(0, 2, 3, 1).reshape(b, ht * wt, 3)

            cam_pin = CameraFactory.create_from_id("simple_pinhole")
            grid_t = cam_pin.pixel_grid_coords(ht, wt, rays_b, 0.5).reshape(ht * wt, 2)
            grid_pad = (grid_t - shift_xy[None, :]) / scale_xy[None, :]
            u_orig_1 = (grid_pad[:, 0] - pad_l) * (w / float(w_ds))
            v_orig_1 = (grid_pad[:, 1] - pad_t) * (h / float(h_ds))
            grid_orig_1 = torch.stack([u_orig_1, v_orig_1], dim=-1)

            interior = (
                (u_orig_1 >= 0.025 * w)
                & (u_orig_1 <= 0.975 * w)
                & (v_orig_1 >= 0.035 * h)
                & (v_orig_1 <= 0.965 * h)
            )
            if int(interior.sum().item()) < 64:
                interior = (u_orig_1 >= 0.0) & (u_orig_1 <= float(w)) & (v_orig_1 >= 0.0) & (v_orig_1 <= float(h))

            if cam_model == "f_theta":
                uu_all = u_orig_1[interior].repeat(b).detach().cpu().numpy().astype(np.float64)
                vv_all = v_orig_1[interior].repeat(b).detach().cpu().numpy().astype(np.float64)
                rays_np = rays_b[:, interior, :].reshape(-1, 3).detach().cpu().numpy().astype(np.float64)

                r_px = np.hypot(uu_all - cx_fixed, vv_all - cy_fixed)
                r_xy = np.hypot(rays_np[:, 0], rays_np[:, 1])
                theta = np.arctan2(r_xy, rays_np[:, 2])
                keep_th = theta >= 0.035
                th_k = theta[keep_th]
                rp_k = r_px[keep_th]
                if len(th_k) < 32:
                    return None

                if known_k1 is not None:
                    eff_th = th_k * (1.0 + float(known_k1) * (th_k ** 2))
                    fx_ft = float(np.sum(eff_th * rp_k) / max(float(np.sum(eff_th * eff_th)), 1e-9))
                    k1_ft = float(known_k1)
                else:
                    # Closed-form Tikhonov-regularized Kannala-Brandt / F-theta fit:
                    # r_px = b0 * theta + b1 * theta^3 (prevents focal <-> cubic k1 collinearity)
                    t1 = th_k
                    t3 = th_k ** 3
                    a11 = float(np.sum(t1 * t1))
                    a12 = float(np.sum(t1 * t3))
                    a22 = float(np.sum(t3 * t3))
                    lam_ridge = 2.5 * a22
                    mat = np.array([[a11, a12], [a12, a22 + lam_ridge]], dtype=np.float64)
                    rhs = np.array([float(np.sum(t1 * rp_k)), float(np.sum(t3 * rp_k))], dtype=np.float64)
                    b0, b1 = np.linalg.solve(mat, rhs)
                    fx_ft = float(max(b0, 40.0))
                    k1_ft = float(np.clip(b1 / max(b0, 1e-6), -0.04, 0.04))

                intr_ft = CameraIntrinsics(w, h, fx_ft, fx_ft, cx_fixed, cy_fixed, "f_theta", k1=k1_ft)
                return {
                    "fx_ft": fx_ft,
                    "k1_ft": k1_ft,
                    "hfov_deg": intr_ft.hfov_deg,
                    "per_frame_hfov_deg": [intr_ft.hfov_deg] * b,
                }

            cxcy_t = torch.tensor([cx_fixed, cy_fixed], dtype=grid_orig_1.dtype, device=self.device)
            go_val = grid_orig_1[interior]
            hfovs: list[float] = []
            fxs: list[float] = []
            for bi in range(b):
                rays_val = rays_b[bi, interior, :]
                intr0, info = cam_pin.fit(go_val, rays_val, cxcy_t)
                if int(info) == 0 and bool(intr0.isfinite().all()):
                    intr_opt, c0, c1, _ = ac_model.calibrator.optimizer(
                        cam_pin, intr0, go_val, rays_val, None, True
                    )
                    intr_use = intr_opt if float(c1) < float(c0) else intr0
                    fx_i = max(float(intr_use[0].detach().cpu().item()), 40.0)
                else:
                    fx_i = float(w)
                fxs.append(fx_i)
                hfovs.append(math.degrees(2.0 * math.atan(w / (2.0 * fx_i))))

            return {
                "fx_list": fxs,
                "per_frame_hfov_deg": hfovs,
                "hfov_deg": float(np.median(hfovs)),
            }

    def _estimate_sequential_foe_yaw(
        self,
        frames_bgr: list[np.ndarray],
        calib_ref: CalibrationResult,
    ) -> Optional[float]:
        """Recover camera Yaw from straight-driving Focus of Expansion (Essential Matrix RANSAC
        on lens-undistorted unit rays) across genuine sequential video frames when available.
        """
        if len(frames_bgr) < 2:
            return None
        cv2.setRNGSeed(42)
        intr = calib_ref.intrinsics
        h, w = intr.height, intr.width
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[int(0.24 * h) : int(0.90 * h), int(0.05 * w) : int(0.95 * w)] = 255
        eye3 = np.eye(3, dtype=np.float64)
        ransac_th = 1.0 / max(intr.fx, 300.0)

        foe_yaws: list[float] = []
        foe_weights: list[float] = []
        for idx in range(min(len(frames_bgr) - 1, 6)):
            g1 = cv2.cvtColor(frames_bgr[idx], cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(frames_bgr[idx + 1], cv2.COLOR_BGR2GRAY)
            p1 = cv2.goodFeaturesToTrack(g1, maxCorners=600, qualityLevel=0.01, minDistance=12, mask=mask)
            if p1 is None or len(p1) < 120:
                continue
            p2, st1, _ = cv2.calcOpticalFlowPyrLK(g1, g2, p1, None, winSize=(21, 21), maxLevel=3)
            if p2 is None or st1 is None:
                continue
            p1_back, st2, _ = cv2.calcOpticalFlowPyrLK(g2, g1, p2, None, winSize=(21, 21), maxLevel=3)
            if p1_back is None or st2 is None:
                continue
            fb_err = np.linalg.norm((p1 - p1_back).reshape(-1, 2), axis=-1)
            disp = np.linalg.norm((p2 - p1).reshape(-1, 2), axis=-1)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 0.85) & (disp > 2.5) & (disp < 0.18 * w)
            if int(np.count_nonzero(ok)) < 110:
                continue

            uv1 = p1[ok].reshape(-1, 2)
            uv2 = p2[ok].reshape(-1, 2)

            # Verify genuine consecutive video frames via photometric intensity consistency
            x1_i = np.clip(np.round(uv1[:, 0]).astype(int), 0, w - 1)
            y1_i = np.clip(np.round(uv1[:, 1]).astype(int), 0, h - 1)
            x2_i = np.clip(np.round(uv2[:, 0]).astype(int), 0, w - 1)
            y2_i = np.clip(np.round(uv2[:, 1]).astype(int), 0, h - 1)
            med_photo_diff = float(np.median(np.abs(g1[y1_i, x1_i].astype(np.float32) - g2[y2_i, x2_i].astype(np.float32))))
            if med_photo_diff > 10.0:
                continue

            r1 = intr.pixel_to_ray(uv1, normalize=False)
            r2 = intr.pixel_to_ray(uv2, normalize=False)
            valid_z = (r1[:, 2] > 0.15) & (r2[:, 2] > 0.15)
            if int(np.count_nonzero(valid_z)) < 110:
                continue
            xy1 = (r1[valid_z, :2] / r1[valid_z, 2:3]).astype(np.float64)
            xy2 = (r2[valid_z, :2] / r2[valid_z, 2:3]).astype(np.float64)

            E, emask = cv2.findEssentialMat(xy1, xy2, eye3, method=cv2.RANSAC, prob=0.999, threshold=ransac_th)
            if E is None or E.shape != (3, 3) or emask is None:
                continue
            inlier_ratio = float(np.count_nonzero(emask)) / max(len(xy1), 1)
            if inlier_ratio < 0.68:
                continue
            inliers, R_rel, t_rel, _ = cv2.recoverPose(E, xy1, xy2, eye3, mask=emask)
            if int(inliers) < int(0.62 * len(xy1)):
                continue

            yaw_rate_deg = math.degrees(math.atan2(float(R_rel[0, 2]), float(R_rel[2, 2])))
            d_fwd = -t_rel.ravel().astype(np.float64)
            if d_fwd[2] < 0:
                d_fwd = -d_fwd
            d_fwd /= max(float(np.linalg.norm(d_fwd)), 1e-12)

            # Accept ONLY genuine straight-ahead ego translation (reject turning / scene jumps)
            if abs(yaw_rate_deg) < 0.30 and float(d_fwd[2]) > 0.975:
                uv_foe, _ = intr.cam_to_pixel(d_fwd)
                # Verify coherent radial outflow away from recovered FoE
                radial_vec = uv1[valid_z] - uv_foe[None, :]
                flow_vec = uv2[valid_z] - uv1[valid_z]
                rad_norm = np.linalg.norm(radial_vec, axis=-1)
                flw_norm = np.linalg.norm(flow_vec, axis=-1)
                cos_outflow = np.sum(radial_vec * flow_vec, axis=-1) / np.maximum(rad_norm * flw_norm, 1e-6)
                if float(np.mean(cos_outflow > 0.75)) < 0.70:
                    continue
                yaw_est = calib_ref.yaw_from_vanishing_point_uv((float(uv_foe[0]), float(uv_foe[1])))
                if abs(yaw_est) <= 8.0:
                    foe_yaws.append(float(yaw_est))
                    foe_weights.append(float(inliers))

        if not foe_yaws:
            return None
        return _weighted_median(foe_yaws, foe_weights)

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
        principal_point_xy: Optional[Tuple[float, float]] = None,
        known_distortion: Optional[Tuple[float, ...]] = None,
        longitudinal_offset_m: Optional[float] = None,
        known_hfov_deg: Optional[float] = None,
        known_height_m: Optional[float] = None,
        _force_multiframe_engine: bool = False,
    ) -> MultiFrameCalibrationReport:
        """Infer locked camera parameters from a variable number of frames (N >= 1), supporting
        measured optical center `principal_point_xy=(cx, cy)` and wide-angle `f_theta` lenses.
        """
        if not frames_bgr:
            raise ValueError("frames_bgr must contain at least 1 image.")

        cam_model = camera_model or self.config.camera_model
        pp_xy = principal_point_xy if principal_point_xy is not None else self.config.principal_point_xy
        dist_override = known_distortion if known_distortion is not None else self.config.known_distortion

        if (
            len(frames_bgr) == 1
            and not _force_multiframe_engine
            and cam_model != "f_theta"
            and pp_xy is None
            and dist_override is None
        ):
            art = self.calibrate(
                frames_bgr[0],
                camera_model=cam_model,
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

        lon_offset = (
            self.config.longitudinal_offset_m
            if longitudinal_offset_m is None
            else float(longitudinal_offset_m)
        )
        gc_weights = "pinhole" if cam_model == "pinhole" else "distorted"
        gc_cam_arg = "simple_divisional" if cam_model == "f_theta" else cam_model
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

        # Parse optional known distortion override (k1..k4)
        d_k1, d_k2, d_k3, d_k4 = 0.0, 0.0, 0.0, 0.0
        if dist_override is not None and len(dist_override) > 0:
            vals_d = [float(x) for x in dist_override]
            d_k1 = vals_d[0]
            d_k2 = vals_d[1] if len(vals_d) >= 2 else 0.0
            d_k3 = vals_d[2] if len(vals_d) >= 3 else 0.0
            d_k4 = vals_d[3] if len(vals_d) >= 4 else 0.0

        # ------------------------------------------------------------------
        # Pass 1a: Optical-Center-Aligned GeoCalib across all N frames
        # ------------------------------------------------------------------
        t_s12_start = time.perf_counter()
        gc_records = []
        fx_gc_list: list[float] = []
        gc_weights_list: list[float] = []
        aspect_fs: list[float] = []
        cxs: list[float] = []
        cys: list[float] = []
        k1s: list[float] = []
        k2s: list[float] = []

        for bgr in frames_bgr:
            if bgr.shape[:2] != (h_orig, w_orig):
                bgr = cv2.resize(bgr, (w_orig, h_orig), interpolation=cv2.INTER_AREA)

            if pp_xy is not None:
                bgr_gc, w_sym, h_sym = _align_image_to_optical_center(bgr, float(pp_xy[0]), float(pp_xy[1]))
            else:
                bgr_gc, w_sym, h_sym = bgr, w_orig, h_orig

            rgb_gc = cv2.cvtColor(bgr_gc, cv2.COLOR_BGR2RGB)
            img_gc = torch.from_numpy(rgb_gc).permute(2, 0, 1).float().div(255.0).to(self.device)

            priors = {}
            if known_hfov_deg is not None:
                prior_intr_tmp = CameraIntrinsics.from_fov(
                    width=w_orig,
                    height=h_orig,
                    hfov_deg=float(known_hfov_deg),
                    cx=float(pp_xy[0]) if pp_xy is not None else None,
                    cy=float(pp_xy[1]) if pp_xy is not None else None,
                    distortion_model=cam_model,
                    k1=d_k1,
                    k2=d_k2,
                    k3=d_k3,
                    k4=d_k4,
                )
                if cam_model == "f_theta":
                    ray_sym = prior_intr_tmp.pixel_to_ray(
                        np.array([prior_intr_tmp.cx + 0.45 * w_sym, prior_intr_tmp.cy]),
                        normalize=True,
                    )
                    tan_sym = max(abs(float(ray_sym[0])) / max(float(ray_sym[2]), 0.15), 1e-4)
                    f_p = (0.45 * w_sym) / tan_sym
                else:
                    f_p = prior_intr_tmp.fx
                priors["focal"] = torch.tensor(f_p, dtype=torch.float32, device=self.device)

            with warnings.catch_warnings(), torch.no_grad():
                warnings.simplefilter("ignore")
                gc_out = gc_model.calibrate(img_gc, camera_model=gc_cam_arg, priors=priors if priors else None)
                vfov_std_init = math.degrees(float(gc_out["vfov_uncertainty"][0].cpu().item()))
                if cam_model == "f_theta" and (vfov_std_init > 8.0 or (w_sym / max(h_sym, 1)) > 2.3):
                    # On narrow panoramic strips (w/h > 2.3), 2-DOF (f, k1) LM lacks vertical lever arm;
                    # use 1-DOF pinhole ray-angle estimation before F-theta mapping.
                    gc_pin = self._get_geocalib("pinhole")
                    gc_out = gc_pin.calibrate(img_gc, camera_model="pinhole", priors=priors if priors else None)

            gc_cam = gc_out["camera"]
            gc_grav = gc_out["gravity"]
            fx_raw = float(gc_cam.f[0, 0].cpu().item())
            fy_raw = float(gc_cam.f[0, 1].cpu().item())
            cx_raw = float(pp_xy[0]) if pp_xy is not None else float(gc_cam.c[0, 0].cpu().item())
            cy_raw = float(pp_xy[1]) if pp_xy is not None else float(gc_cam.c[0, 1].cpu().item())

            k1_raw, k2_raw = 0.0, 0.0
            if hasattr(gc_cam, "dist") and gc_cam.dist is not None and gc_cam.num_dist_params() > 0:
                dvals = gc_cam.dist[0, : gc_cam.num_dist_params()].cpu().numpy().tolist()
                if len(dvals) >= 1:
                    k1_raw = float(dvals[0])
                if len(dvals) >= 2:
                    k2_raw = float(dvals[1])

            if cam_model == "f_theta":
                # Convert GeoCalib's wide-angle divisional ray curve into F-theta (fx_ft, k1_ft)
                x_probe = 0.46 * w_sym
                rd_probe = x_probe / max(fx_raw, 1e-6)
                denom_div = max(1.0 + k1_raw * rd_probe * rd_probe, 0.25)
                theta_probe = math.atan(rd_probe / denom_div)
                if dist_override is not None:
                    k1_i, k2_i = d_k1, d_k2
                else:
                    # Pure equidistant F-theta corresponds to k1_div = -1/3; shrink deviation softly
                    k1_i = float(np.clip(-0.12 * (k1_raw + (1.0 / 3.0)), -0.035, 0.035))
                    k2_i = 0.0
                t2 = theta_probe * theta_probe
                t4 = t2 * t2
                theta_d_probe = theta_probe * (
                    1.0 + k1_i * t2 + k2_i * t4 + d_k3 * (t4 * t2) + d_k4 * (t4 * t4)
                )
                fx_gc = x_probe / max(theta_d_probe, 1e-6)
                fy_gc = fx_gc * (fy_raw / max(fx_raw, 1e-6))
            else:
                fx_gc, fy_gc = fx_raw, fy_raw
                k1_i = d_k1 if dist_override is not None else k1_raw
                k2_i = d_k2 if dist_override is not None else k2_raw

            up_gc = gc_grav.vec3d[0].cpu().numpy().astype(np.float64)
            up_gc /= max(np.linalg.norm(up_gc), 1e-12)
            vfov_std_deg = math.degrees(float(gc_out["vfov_uncertainty"][0].cpu().item()))
            sigma_gc = max(vfov_std_deg * (w_orig / max(h_orig, 1)), 2.5)
            w_gc = 1.0 / (sigma_gc * sigma_gc)

            intr_gc_tmp = CameraIntrinsics(
                width=w_orig,
                height=h_orig,
                fx=fx_gc,
                fy=fy_gc,
                cx=cx_raw,
                cy=cy_raw,
                distortion_model=cam_model,
                k1=k1_i,
                k2=k2_i,
                k3=d_k3,
                k4=d_k4,
            )

            fx_gc_list.append(fx_gc)
            gc_weights_list.append(w_gc)
            aspect_fs.append(fy_gc / max(fx_gc, 1e-6))
            cxs.append(cx_raw)
            cys.append(cy_raw)
            k1s.append(k1_i)
            k2s.append(k2_i)
            gc_records.append(
                {
                    "bgr": bgr,
                    "up_gc": up_gc,
                    "sigma_gc": sigma_gc,
                    "fx_gc": fx_gc,
                    "hfov_gc_deg": intr_gc_tmp.hfov_deg,
                }
            )

        # Preliminary consensus distortion & optical center -> enables undistorted MoGe-2 pass!
        cx_shared = float(pp_xy[0]) if pp_xy is not None else _weighted_median(cxs, gc_weights_list)
        cy_shared = float(pp_xy[1]) if pp_xy is not None else _weighted_median(cys, gc_weights_list)
        k1_gc_med = d_k1 if dist_override is not None else _weighted_median(k1s, gc_weights_list)
        k2_shared = d_k2 if dist_override is not None else _weighted_median(k2s, gc_weights_list)
        aspect_f_shared = _weighted_median(aspect_fs, gc_weights_list)
        fx_gc_med = _weighted_median(fx_gc_list, gc_weights_list)

        ac_res = None
        if known_hfov_deg is None and self.config.use_anycalib:
            ac_res = self._predict_uncropped_anycalib(
                [r["bgr"] for r in gc_records],
                cam_model=cam_model,
                cx_fixed=cx_shared,
                cy_fixed=cy_shared,
                known_k1=d_k1 if dist_override is not None else None,
            )

        if cam_model == "f_theta" and ac_res is not None:
            k1_shared = (
                d_k1
                if dist_override is not None
                else float(0.5 * k1_gc_med + 0.5 * float(ac_res["k1_ft"]))
            )
            fx_prelim = 0.55 * float(ac_res["fx_ft"]) + 0.45 * fx_gc_med
        else:
            k1_shared = k1_gc_med
            fx_prelim = fx_gc_med

        prelim_intr = CameraIntrinsics(
            width=w_orig,
            height=h_orig,
            fx=fx_prelim,
            fy=fx_prelim * aspect_f_shared,
            cx=cx_shared,
            cy=cy_shared,
            distortion_model=cam_model,
            k1=k1_shared,
            k2=k2_shared,
            k3=d_k3,
            k4=d_k4,
        )
        use_rect_pass = prelim_intr.needs_wide_or_center_rectification

        # ------------------------------------------------------------------
        # Pass 1b: Single-Pass MoGe-2 on Rectified Centered Pinhole -> Final Shared Intrinsics
        # ------------------------------------------------------------------
        raw_cache = []
        fx_fused_cands: list[float] = []
        fx_fused_weights: list[float] = []
        hfov_cands: list[float] = []

        for idx_f, rec in enumerate(gc_records):
            bgr = rec["bgr"]
            if use_rect_pass:
                work_bgr, rect_intr, valid_rect_orig = prelim_intr.rectify_image_to_centered_pinhole(
                    bgr, max_rect_hfov_deg=94.0
                )
            else:
                work_bgr = bgr
                rect_intr = prelim_intr
                valid_rect_orig = np.ones((h_orig, w_orig), dtype=bool)

            rgb_work = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
            rgb_small = (
                cv2.resize(rgb_work, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
                if (infer_w != w_orig or infer_h != h_orig)
                else rgb_work
            )
            valid_rect_small = (
                cv2.resize(valid_rect_orig.astype(np.uint8), (infer_w, infer_h), interpolation=cv2.INTER_NEAREST) > 0
                if (infer_w != w_orig or infer_h != h_orig)
                else valid_rect_orig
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
                msk_bin = (raw_m["mask"].float() > 0.5).cpu() & torch.from_numpy(valid_rect_small)[None, ...]
                m_scale = raw_m["metric_scale"].float().cpu()

                focal_free, shift_free = recover_focal_shift(pts_aff, msk_bin)
                fx_norm_free = float((focal_free[0] / 2.0 * diag_factor / aspect_ratio).item())
                fx_moge_work_px = max(fx_norm_free * w_orig, 20.0)

            # Multiplicative transfer from rectified pinhole focal back to original camera focal
            fx_moge_orig = (
                prelim_intr.fx * (fx_moge_work_px / max(rect_intr.fx, 1e-6))
                if use_rect_pass
                else fx_moge_work_px
            )
            intr_mg_tmp = CameraIntrinsics(
                width=w_orig,
                height=h_orig,
                fx=fx_moge_orig,
                fy=fx_moge_orig * aspect_f_shared,
                cx=cx_shared,
                cy=cy_shared,
                distortion_model=cam_model,
                k1=k1_shared,
                k2=k2_shared,
                k3=d_k3,
                k4=d_k4,
            )
            hfov_moge_deg = intr_mg_tmp.hfov_deg
            hfov_ac_i = ac_res["per_frame_hfov_deg"][idx_f] if ac_res is not None else None

            if known_hfov_deg is not None:
                hfov_i = float(known_hfov_deg)
                intr_i_tmp = CameraIntrinsics.from_fov(
                    width=w_orig,
                    height=h_orig,
                    hfov_deg=hfov_i,
                    cx=cx_shared,
                    cy=cy_shared,
                    distortion_model=cam_model,
                    k1=k1_shared,
                    k2=k2_shared,
                    k3=d_k3,
                    k4=d_k4,
                )
                fx_cand = intr_i_tmp.fx
                w_cand = 1.0
            elif cam_model == "f_theta":
                hfov_gcmg, w_cand = _fuse_foundation_hfov(
                    w_orig, h_orig, rec["hfov_gc_deg"], hfov_moge_deg, hfov_ac_deg=None
                )
                intr_gcmg_i = CameraIntrinsics.from_fov(
                    width=w_orig,
                    height=h_orig,
                    hfov_deg=hfov_gcmg,
                    cx=cx_shared,
                    cy=cy_shared,
                    distortion_model=cam_model,
                    k1=k1_shared,
                    k2=k2_shared,
                    k3=d_k3,
                    k4=d_k4,
                )
                if ac_res is not None:
                    fx_cand = 0.55 * float(ac_res["fx_ft"]) + 0.45 * intr_gcmg_i.fx
                else:
                    fx_cand = intr_gcmg_i.fx
                intr_i_tmp = CameraIntrinsics(
                    width=w_orig,
                    height=h_orig,
                    fx=fx_cand,
                    fy=fx_cand * aspect_f_shared,
                    cx=cx_shared,
                    cy=cy_shared,
                    distortion_model=cam_model,
                    k1=k1_shared,
                    k2=k2_shared,
                    k3=d_k3,
                    k4=d_k4,
                )
                hfov_i = intr_i_tmp.hfov_deg
            else:
                hfov_i, w_cand = _fuse_foundation_hfov(
                    w_orig, h_orig, rec["hfov_gc_deg"], hfov_moge_deg, hfov_ac_deg=hfov_ac_i
                )
                intr_i_tmp = CameraIntrinsics.from_fov(
                    width=w_orig,
                    height=h_orig,
                    hfov_deg=hfov_i,
                    cx=cx_shared,
                    cy=cy_shared,
                    distortion_model=cam_model,
                    k1=k1_shared,
                    k2=k2_shared,
                    k3=d_k3,
                    k4=d_k4,
                )
                fx_cand = intr_i_tmp.fx

            fx_fused_cands.append(fx_cand)
            fx_fused_weights.append(w_cand)
            hfov_cands.append(hfov_i)

            raw_cache.append(
                {
                    "bgr": bgr,
                    "work_bgr": work_bgr,
                    "rect_intr": rect_intr,
                    "up_gc": rec["up_gc"],
                    "hfov_gc_deg": rec["hfov_gc_deg"],
                    "hfov_moge_deg": hfov_moge_deg,
                    "hfov_ac_deg": hfov_ac_i,
                    "focal_free": focal_free,
                    "shift_free": shift_free,
                    "pts_aff": pts_aff,
                    "nrm_raw": nrm_raw,
                    "msk_bin": msk_bin,
                    "m_scale": m_scale,
                }
            )

        if known_hfov_deg is not None:
            intr_from_fov = CameraIntrinsics.from_fov(
                width=w_orig,
                height=h_orig,
                hfov_deg=float(known_hfov_deg),
                cx=cx_shared,
                cy=cy_shared,
                distortion_model=cam_model,
                k1=k1_shared,
                k2=k2_shared,
                k3=d_k3,
                k4=d_k4,
            )
            fx_shared = intr_from_fov.fx
        else:
            fx_shared = _weighted_median(fx_fused_cands, fx_fused_weights)

        intrinsics_shared = CameraIntrinsics(
            width=w_orig,
            height=h_orig,
            fx=fx_shared,
            fy=fx_shared * aspect_f_shared,
            cx=cx_shared,
            cy=cy_shared,
            distortion_model=cam_model,
            k1=k1_shared,
            k2=k2_shared,
            k3=d_k3,
            k4=d_k4,
        )
        t_s12_end = time.perf_counter()

        # ------------------------------------------------------------------
        # Pass 2: Lock all N frames to shared intrinsics -> Road Plane + Lane Consensus
        # ------------------------------------------------------------------
        t_geo_start = time.perf_counter()

        per_frame_results: list[CalibrationResult] = []
        per_frame_artifacts: list[CalibrationArtifacts] = []
        heights_i: list[float] = []
        plane_weights_i: list[float] = []
        pitches_i: list[float] = []
        rolls_i: list[float] = []
        yaws_i: list[float] = []
        yaw_weights_i: list[float] = []
        vp_confs_i: list[float] = []
        lats_i: list[float] = []
        lat_weights_i: list[float] = []
        lane_widths_i: list[float] = []
        rep_scores: list[float] = []

        for item in raw_cache:
            pts_aff = item["pts_aff"]
            msk_bin = item["msk_bin"]
            m_scale = item["m_scale"]
            nrm_raw = item["nrm_raw"]
            focal_free = item["focal_free"]
            shift_free = item["shift_free"]
            up_gc = item["up_gc"]
            work_bgr = item["work_bgr"]
            rect_intr = item["rect_intr"]

            if use_rect_pass:
                fx_work_locked = rect_intr.fx * (intrinsics_shared.fx / max(prelim_intr.fx, 1e-6))
                work_intr_locked = CameraIntrinsics(
                    width=w_orig,
                    height=h_orig,
                    fx=fx_work_locked,
                    fy=fx_work_locked * aspect_f_shared,
                    cx=w_orig / 2.0,
                    cy=h_orig / 2.0,
                    distortion_model="pinhole",
                )
            else:
                fx_work_locked = intrinsics_shared.fx
                work_intr_locked = intrinsics_shared

            hfov_work_deg = math.degrees(2.0 * math.atan(w_orig / (2.0 * fx_work_locked)))
            focal_locked = torch.tensor(
                [aspect_ratio / diag_factor / math.tan(math.radians(hfov_work_deg) / 2.0)],
                dtype=torch.float32,
            )
            fx_n = focal_locked / 2.0 * diag_factor / aspect_ratio
            fy_n = focal_locked / 2.0 * diag_factor
            half_t = torch.tensor(0.5, dtype=torch.float32)
            K_norm_t = utils3d.pt.intrinsics_from_focal_center(fx_n, fy_n, half_t, half_t)

            with torch.inference_mode():
                z_free = pts_aff[..., 2] + shift_free[:, None, None]
                msk_valid = msk_bin & (z_free > 0)
                focal_ratio = (focal_locked / torch.clamp(focal_free, min=1e-4))[:, None, None]
                depth_t = z_free * m_scale[:, None, None] * focal_ratio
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
                anycalib_hfov_deg=round(item["hfov_ac_deg"], 3) if item["hfov_ac_deg"] is not None else None,
                principal_point_source="measured_locked" if pp_xy is not None else "estimated",
                wide_angle_rectified_pass=use_rect_pass,
                road_plane_inlier_count=inlier_cnt,
                road_plane_inlier_ratio=round(float(plane_stats["inlier_ratio"]), 4),
                road_plane_rmse_m=round(float(plane_stats["rmse_m"]), 4) if plane_stats["rmse_m"] is not None else None,
                road_height_raw_m=round(h_road_m, 4),
            )
            # Use centered rectified pinhole for straight-line VP & BEV detection (R_rect = I_3!)
            calib_work_i = CalibrationResult(intrinsics=work_intr_locked, extrinsics=extr_i, diagnostics=diag_i)

            cos_up_small = np.sum(nrm_small * up_fused[None, None, :], axis=-1)
            flat_surface_small = (
                msk_small
                & np.isfinite(dep_small)
                & (dep_small >= 2.0)
                & (dep_small <= 60.0)
                & (cos_up_small >= math.cos(math.radians(22.0)))
            )
            flat_surface_work = (
                cv2.resize(flat_surface_small.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
            )
            inlier_mask_work = (
                cv2.resize(inlier_mask_small.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
            )
            depth_work = cv2.resize(
                np.where(np.isfinite(dep_small), dep_small, 0.0).astype(np.float32),
                (w_orig, h_orig),
                interpolation=cv2.INTER_LINEAR,
            )

            all_segs, vp_segs, vp_uv, vp_conf = self._estimate_road_vanishing_point(
                image_bgr=work_bgr,
                calib=calib_work_i,
                flat_surface_mask=flat_surface_work,
            )
            diag_i.vp_total_segments = int(len(all_segs))
            diag_i.vp_inlier_segments = int(len(vp_segs))
            diag_i.vp_confidence = round(float(vp_conf), 3)

            if self.config.estimate_yaw_from_lanes and vp_uv is not None and vp_conf > 0.15:
                raw_yaw = calib_work_i.yaw_from_vanishing_point_uv(vp_uv)
                extr_i.yaw_left_deg = float(np.clip(min(vp_conf, 0.88) * raw_yaw, -15.0, 15.0))

            if len(vp_segs) >= 2:
                lat_m, lw_m, yl_m, yr_m = self._estimate_ego_lane_lateral_offset(calib=calib_work_i, inlier_segments=vp_segs)
                if lw_m is not None:
                    diag_i.estimated_lane_width_m = round(lw_m, 3)
                    diag_i.left_lane_y_m = round(yl_m, 3) if yl_m is not None else None
                    diag_i.right_lane_y_m = round(yr_m, 3) if yr_m is not None else None
                    lane_widths_i.append(lw_m)
                    if self.config.estimate_lateral_offset_from_lanes and lat_m is not None:
                        extr_i.lateral_offset_m = float(np.clip(lat_m, -0.95, 0.95))
                    if (
                        known_height_m is None
                        and self.config.lane_width_scale_prior_m is not None
                        and 2.4 <= lw_m <= 5.2
                    ):
                        target_w = float(self.config.lane_width_scale_prior_m)
                        scale_ratio = float(np.clip(target_w / lw_m, 0.78, 1.28))
                        applied = 0.5 * 1.0 + 0.5 * scale_ratio
                        extr_i.height_m *= applied
                        extr_i.lateral_offset_m *= applied
                    if self.config.estimate_lateral_offset_from_lanes and lat_m is not None:
                        lats_i.append(extr_i.lateral_offset_m)
                        lat_weights_i.append(max(vp_conf, 0.2))

            calib_i = CalibrationResult(intrinsics=intrinsics_shared, extrinsics=extr_i, diagnostics=diag_i)

            if use_rect_pass:
                depth_orig = intrinsics_shared.remap_rectified_map_to_original(
                    depth_work, rect_intr, interpolation=cv2.INTER_LINEAR, border_value=0.0
                )
                inlier_mask_orig = (
                    intrinsics_shared.remap_rectified_map_to_original(
                        inlier_mask_work.astype(np.uint8), rect_intr, interpolation=cv2.INTER_NEAREST, border_value=0.0
                    )
                    > 0
                )
                if len(vp_segs) > 0:
                    p1_rays = rect_intr.pixel_to_ray(vp_segs[:, :2], normalize=True)
                    p2_rays = rect_intr.pixel_to_ray(vp_segs[:, 2:4], normalize=True)
                    p1_uv, _ = intrinsics_shared.cam_to_pixel(p1_rays)
                    p2_uv, _ = intrinsics_shared.cam_to_pixel(p2_rays)
                    vp_segs_orig = np.hstack([p1_uv, p2_uv])
                else:
                    vp_segs_orig = vp_segs
            else:
                depth_orig = depth_work
                inlier_mask_orig = inlier_mask_work
                vp_segs_orig = vp_segs

            depth_orig = np.where(depth_orig > 0.05, depth_orig, np.inf)

            rmse_val = float(plane_stats["rmse_m"]) if plane_stats["rmse_m"] is not None else 0.05
            pw = max(float(inlier_cnt), 20.0) / max(rmse_val, 0.01)
            heights_i.append(extr_i.height_m)
            plane_weights_i.append(pw)
            pitches_i.append(extr_i.pitch_down_deg)
            rolls_i.append(extr_i.roll_deg)
            yaws_i.append(extr_i.yaw_left_deg)
            yaw_weights_i.append(max(vp_conf, 0.12))
            vp_confs_i.append(float(vp_conf))

            plane_score = float(np.clip(inlier_cnt / 2500.0, 0.1, 1.0))
            rep_scores.append(0.65 * plane_score + 0.35 * vp_conf)

            per_frame_results.append(calib_i)
            per_frame_artifacts.append(
                CalibrationArtifacts(
                    result=calib_i,
                    depth_map_m=depth_orig,
                    road_inlier_mask=inlier_mask_orig,
                    lane_segments=vp_segs_orig,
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

        foe_yaw_opt: Optional[float] = None
        if self.config.estimate_yaw_from_lanes and len(raw_cache) >= 2:
            calib_foe_ref = CalibrationResult(intrinsics=intrinsics_shared, extrinsics=extr_final)
            foe_yaw_opt = self._estimate_sequential_foe_yaw([r["bgr"] for r in raw_cache], calib_foe_ref)
            if foe_yaw_opt is not None and float(np.median(vp_confs_i)) < 0.25:
                extr_final.yaw_left_deg = float(np.clip(0.45 * yaw_final + 0.55 * foe_yaw_opt, -15.0, 15.0))

        best_idx = int(np.argmax(rep_scores))
        best_art = per_frame_artifacts[best_idx]
        t_total_end = time.perf_counter()

        notes_final: list[str] = []
        if pp_xy is not None:
            notes_final.append(f"Locked measured optical center (cx={cx_shared:.2f}, cy={cy_shared:.2f}).")
        if cam_model == "f_theta":
            notes_final.append("Calibrated with F-theta lens model and centered-pinhole 3D road rectification.")
        if ac_res is not None:
            notes_final.append("Fused Tri-Foundation ray manifold (GeoCalib + AnyCalib ICCV 2025 + MoGe-2).")

        diag_final = CalibrationDiagnostics(
            geocalib_hfov_deg=round(float(np.median([r["hfov_gc_deg"] for r in raw_cache])), 3),
            moge_hfov_deg=round(float(np.median([r["hfov_moge_deg"] for r in raw_cache])), 3),
            anycalib_hfov_deg=round(float(ac_res["hfov_deg"]), 3) if ac_res is not None else None,
            sequential_foe_yaw_deg=round(foe_yaw_opt, 3) if foe_yaw_opt is not None else None,
            principal_point_source="measured_locked" if pp_xy is not None else "estimated",
            wide_angle_rectified_pass=use_rect_pass,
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
            overall_confidence=round(min(float(np.mean(rep_scores)) + 0.12 * math.log2(max(len(frames_bgr), 1)), 0.98), 3),
            timing_ms={
                "neural_pass_total_ms": round((t_s12_end - t_s12_start) * 1000.0, 2),
                "consensus_geometry_ms": round((t_total_end - t_geo_start) * 1000.0, 2),
                "total_ms": round((t_total_end - t_total_start) * 1000.0, 2),
                "per_frame_avg_ms": round((t_total_end - t_total_start) * 1000.0 / len(frames_bgr), 2),
            },
            notes=notes_final,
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
        principal_point_xy: Optional[Tuple[float, float]] = None,
        known_distortion: Optional[Tuple[float, ...]] = None,
        longitudinal_offset_m: Optional[float] = None,
        known_hfov_deg: Optional[float] = None,
        known_height_m: Optional[float] = None,
        return_artifacts: bool = False,
    ) -> Union[CalibrationResult, CalibrationArtifacts]:
        """Infer full camera intrinsics + extrinsics from a single front-facing BGR image."""
        cam_model = camera_model or self.config.camera_model
        pp_xy = principal_point_xy if principal_point_xy is not None else self.config.principal_point_xy
        dist_override = known_distortion if known_distortion is not None else self.config.known_distortion

        if cam_model == "f_theta" or pp_xy is not None or dist_override is not None:
            rep = self.calibrate_frames(
                [image_bgr],
                camera_model=cam_model,
                principal_point_xy=pp_xy,
                known_distortion=dist_override,
                longitudinal_offset_m=longitudinal_offset_m,
                known_hfov_deg=known_hfov_deg,
                known_height_m=known_height_m,
                _force_multiframe_engine=True,
            )
            return rep.representative_artifacts if return_artifacts else rep.calibration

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
        if known_hfov_deg is None and self.config.use_anycalib:
            self._get_anycalib("anycalib_pinhole" if cam_model == "pinhole" else "anycalib_gen")
        moge = self._get_moge()

        t_start = _sync_time()
        h_orig, w_orig = image_bgr.shape[:2]
        rgb_orig = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        diag = CalibrationDiagnostics()

        # ------------------------------------------------------------------
        # Stage 1a: GeoCalib — Single-Image Intrinsics, Distortion & Gravity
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
        # Stage 1b: AnyCalib (ICCV 2025) — Uncropped Dense Tangent Ray Field
        # ------------------------------------------------------------------
        t_ac = _sync_time()
        ac_res = None
        if known_hfov_deg is None and self.config.use_anycalib:
            ac_res = self._predict_uncropped_anycalib(
                [image_bgr],
                cam_model=cam_model,
                cx_fixed=cx_gc,
                cy_fixed=cy_gc,
            )
            if ac_res is not None:
                diag.anycalib_hfov_deg = round(float(ac_res["hfov_deg"]), 3)
        t_ac_end = _sync_time()

        # ------------------------------------------------------------------
        # Stage 2: MoGe-2 — Single-Pass Metric 3D Geometry + Tri-Foundation FoV Fusion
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

            # 1) Recover MoGe-2 free focal & affine shift estimate (< 1ms)
            focal_free, shift_free = recover_focal_shift(pts_aff, msk_bin)
            fx_norm_free = float((focal_free[0] / 2.0 * diag_factor / aspect_ratio).cpu().item())
            hfov_moge_deg = math.degrees(2.0 * math.atan(0.5 / max(fx_norm_free, 1e-6)))
            diag.moge_hfov_deg = round(hfov_moge_deg, 3)

            # 2) Aspect-lever-arm & wide-angle Tri-Foundation FoV fusion
            if known_hfov_deg is not None:
                hfov_fused_deg = float(known_hfov_deg)
                diag.notes.append(f"Used user-supplied prior HFoV = {hfov_fused_deg:.2f} deg.")
            else:
                hfov_fused_deg, _ = _fuse_foundation_hfov(
                    w_orig,
                    h_orig,
                    hfov_gc_deg,
                    hfov_moge_deg,
                    hfov_ac_deg=float(ac_res["hfov_deg"]) if ac_res is not None else None,
                )

            # 3) Lock focal to fused HFoV under dolly-zoom metric-size & horizon pixel invariance
            focal_locked = torch.tensor(
                [aspect_ratio / diag_factor / math.tan(math.radians(hfov_fused_deg) / 2.0)],
                device=pts_aff.device,
                dtype=pts_aff.dtype,
            )
            fx_n = focal_locked / 2.0 * diag_factor / aspect_ratio
            fy_n = focal_locked / 2.0 * diag_factor
            half_t = torch.tensor(0.5, device=pts_aff.device, dtype=pts_aff.dtype)
            K_norm_t = utils3d.pt.intrinsics_from_focal_center(fx_n, fy_n, half_t, half_t)

            z_free = pts_aff[..., 2] + shift_free[:, None, None]
            msk_valid = msk_bin & (z_free > 0)
            focal_ratio = (focal_locked / torch.clamp(focal_free, min=1e-4))[:, None, None]
            depth_t = z_free * m_scale[:, None, None] * focal_ratio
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
            "anycalib_ms": round((t_ac_end - t_ac) * 1000.0, 2),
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
        w_in = w_arr[inlier_idx]
        mid_xs = 0.5 * (inlier_segs[:, 0] + inlier_segs[:, 2]) if len(inlier_segs) > 0 else np.array([])
        cx_ref = calib.intrinsics.cx
        left_sup = float(np.sum(w_in[mid_xs < cx_ref - 0.06 * w])) if len(mid_xs) > 0 else 0.0
        right_sup = float(np.sum(w_in[mid_xs > cx_ref + 0.06 * w])) if len(mid_xs) > 0 else 0.0
        has_bilateral = (left_sup >= 1.2 * min_len) and (right_sup >= 1.2 * min_len)

        if np.count_nonzero(inlier_idx) >= 2 and has_bilateral:
            u_in = u_arr[inlier_idx]
            prior_w = 3.5 * min_len
            best_u = float((np.sum(w_in * u_in) + prior_w * cx_ref) / (np.sum(w_in) + prior_w))
            total_inlier_len = float(np.sum(w_in))
            conf = float(np.clip(total_inlier_len / max(0.55 * w, 1.0), 0.0, 1.0))
        else:
            # Unilateral segments (e.g. intersection cross-street or turn) -> keep optical forward prior
            best_u = float(0.20 * best_u + 0.80 * cx_ref)
            conf = 0.10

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
