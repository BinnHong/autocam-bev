"""Estimate shared rig intrinsics and retain per-frame metric-depth evidence."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from ..camera_model import CameraIntrinsics, DistortionModel
from .depth import AffineDepth, infer_affine_depth, inference_size
from .evidence import _fuse_foundation_hfov, _weighted_median, fuse_perspective_hfov
from .foundation import FoundationModels
from .perspective import infer_perspective_rig
from .types import CalibratorConfig


@dataclass
class FrameEvidence:
    bgr: np.ndarray
    work_bgr: np.ndarray
    rect_intr: CameraIntrinsics
    up_gc: np.ndarray
    hfov_gc_deg: float
    hfov_moge_deg: float
    hfov_ac_deg: Optional[float]
    depth: AffineDepth
    profile_used: bool


@dataclass
class RigEvidence:
    intrinsics: CameraIntrinsics
    preliminary_intrinsics: CameraIntrinsics
    frames: list[FrameEvidence]
    rectified: bool
    focal_aspect: float
    candidate_hfovs: list[float]
    anycalib_hfov_deg: Optional[float]
    started_at: float
    neural_elapsed_s: float


def infer_rig(
    config: CalibratorConfig,
    models: FoundationModels,
    frames_bgr: list[np.ndarray],
    *,
    cam_model: DistortionModel,
    pp_xy: Optional[Tuple[float, float]],
    dist_override: Optional[Tuple[float, ...]],
    known_hfov_deg: Optional[float],
) -> RigEvidence:
    """Run the neural models and lock one set of intrinsics for the sequence."""
    gc_weights = "pinhole" if cam_model == "pinhole" else "distorted"
    gc_model = models.geocalib(gc_weights)
    moge = models.moge(config)

    if models.device.type == "cuda":
        torch.cuda.synchronize(models.device)
    started_at = time.perf_counter()

    h_orig, w_orig = frames_bgr[0].shape[:2]
    infer_w, infer_h = inference_size(w_orig, h_orig, config.moge_infer_width)

    t_s12_start = time.perf_counter()
    perspective = infer_perspective_rig(
        models, gc_model, frames_bgr, cam_model=cam_model, pp_xy=pp_xy,
        dist_override=dist_override, known_hfov_deg=known_hfov_deg,
    )
    cx_shared, cy_shared = perspective.center
    k1_gc_med, k2_shared, d_k3, d_k4 = perspective.distortion
    d_k1 = k1_gc_med
    aspect_f_shared = perspective.focal_aspect
    fx_gc_med = perspective.focal_x

    ac_res = None
    if known_hfov_deg is None and config.use_anycalib:
        ac_res = models.predict_uncropped_anycalib(
            [frame.bgr for frame in perspective.frames],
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
    raw_cache: list[FrameEvidence] = []
    fx_fused_cands: list[float] = []
    fx_fused_weights: list[float] = []
    hfov_cands: list[float] = []

    for idx_f, rec in enumerate(perspective.frames):
        profile_used = False
        bgr = rec.bgr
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

        depth = infer_affine_depth(
            moge, rgb_small, models.device, config.moge_num_tokens,
            valid_pixels=valid_rect_small, to_cpu=True,
        )
        fx_moge_work_px = max(depth.normalized_focal_x * w_orig, 20.0)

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
                w_orig, h_orig, rec.hfov_gc_deg, hfov_moge_deg, hfov_ac_deg=None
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
            profile = config.fov_fusion_profile if cam_model == "pinhole" else None
            hfov_i, w_cand, profile_used = fuse_perspective_hfov(
                w_orig, h_orig, rec.hfov_gc_deg, hfov_moge_deg, hfov_ac_i, profile,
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
            FrameEvidence(
                bgr=bgr,
                work_bgr=work_bgr,
                rect_intr=rect_intr,
                up_gc=rec.up_gc,
                hfov_gc_deg=rec.hfov_gc_deg,
                hfov_moge_deg=hfov_moge_deg,
                hfov_ac_deg=hfov_ac_i,
                depth=depth,
                profile_used=profile_used,
            )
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

    return RigEvidence(
        intrinsics=intrinsics_shared,
        preliminary_intrinsics=prelim_intr,
        frames=raw_cache,
        rectified=use_rect_pass,
        focal_aspect=aspect_f_shared,
        candidate_hfovs=hfov_cands,
        anycalib_hfov_deg=float(ac_res["hfov_deg"]) if ac_res is not None else None,
        started_at=started_at,
        neural_elapsed_s=time.perf_counter() - t_s12_start,
    )
