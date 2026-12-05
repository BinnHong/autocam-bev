"""Infer perspective, gravity and lens priors for a sequence using GeoCalib."""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import cv2
import numpy as np
import torch

from ..camera_model import CameraIntrinsics, DistortionModel
from .evidence import _weighted_median
from .foundation import FoundationModels


@dataclass(frozen=True)
class PerspectiveFrame:
    bgr: np.ndarray
    up_gc: np.ndarray
    hfov_gc_deg: float


@dataclass(frozen=True)
class PerspectiveRig:
    frames: list[PerspectiveFrame]
    center: tuple[float, float]
    distortion: tuple[float, float, float, float]
    focal_aspect: float
    focal_x: float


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


def infer_perspective_rig(
    models: FoundationModels,
    geocalib: torch.nn.Module,
    frames_bgr: list[np.ndarray],
    *,
    cam_model: DistortionModel,
    pp_xy: tuple[float, float] | None,
    dist_override: tuple[float, ...] | None,
    known_hfov_deg: float | None,
) -> PerspectiveRig:
    """Compute per-frame gravity and robust aggregate intrinsics for the depth pass."""
    h_orig, w_orig = frames_bgr[0].shape[:2]
    gc_cam_arg = "simple_divisional" if cam_model == "f_theta" else cam_model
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
    gc_records: list[PerspectiveFrame] = []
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
        img_gc = torch.from_numpy(rgb_gc).permute(2, 0, 1).float().div(255.0).to(models.device)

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
            priors["focal"] = torch.tensor(f_p, dtype=torch.float32, device=models.device)

        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore")
            gc_out = geocalib.calibrate(img_gc, camera_model=gc_cam_arg, priors=priors if priors else None)
            vfov_std_init = math.degrees(float(gc_out["vfov_uncertainty"][0].cpu().item()))
            if cam_model == "f_theta" and (vfov_std_init > 8.0 or (w_sym / max(h_sym, 1)) > 2.3):
                # On narrow panoramic strips (w/h > 2.3), 2-DOF (f, k1) LM lacks vertical lever arm;
                # use 1-DOF pinhole ray-angle estimation before F-theta mapping.
                gc_pin = models.geocalib("pinhole")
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
            PerspectiveFrame(bgr=bgr, up_gc=up_gc, hfov_gc_deg=intr_gc_tmp.hfov_deg)
        )

    # Preliminary consensus distortion & optical center -> enables undistorted MoGe-2 pass!
    cx_shared = float(pp_xy[0]) if pp_xy is not None else _weighted_median(cxs, gc_weights_list)
    cy_shared = float(pp_xy[1]) if pp_xy is not None else _weighted_median(cys, gc_weights_list)
    k1_gc_med = d_k1 if dist_override is not None else _weighted_median(k1s, gc_weights_list)
    k2_shared = d_k2 if dist_override is not None else _weighted_median(k2s, gc_weights_list)
    aspect_f_shared = _weighted_median(aspect_fs, gc_weights_list)
    fx_gc_med = _weighted_median(fx_gc_list, gc_weights_list)

    return PerspectiveRig(
        frames=gc_records,
        center=(cx_shared, cy_shared),
        distortion=(k1_gc_med, k2_shared, d_k3, d_k4),
        focal_aspect=aspect_f_shared,
        focal_x=fx_gc_med,
    )
