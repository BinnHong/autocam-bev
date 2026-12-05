"""Single-image calibration with perspective, metric depth and lane evidence."""

from __future__ import annotations

import math
import time
from typing import Optional, Union
import warnings

import cv2
import numpy as np
import torch

from ..camera_model import CalibrationDiagnostics, CameraExtrinsics, CameraIntrinsics, CalibrationResult, DistortionModel
from .depth import infer_affine_depth, inference_size, reconstruct_metric_depth
from .evidence import _parameter_sources, fuse_perspective_hfov
from .foundation import FoundationModels
from .road import estimate_lane_offset, estimate_road_vanishing_point, fit_road_plane
from .types import CalibrationArtifacts, CalibratorConfig


def calibrate_image(
    config: CalibratorConfig,
    models: FoundationModels,
    image_bgr: np.ndarray,
    *,
    cam_model: DistortionModel,
    longitudinal_offset_m: Optional[float],
    known_hfov_deg: Optional[float],
    known_height_m: Optional[float],
    return_artifacts: bool,
) -> Union[CalibrationResult, CalibrationArtifacts]:
    """Estimate calibration from one image using the single-frame pipeline."""
    lon_offset = (
        config.longitudinal_offset_m
        if longitudinal_offset_m is None
        else float(longitudinal_offset_m)
    )

    def _sync_time() -> float:
        if models.device.type == "cuda":
            torch.cuda.synchronize(models.device)
        return time.perf_counter()

    # Pre-warm lazy model loading outside per-frame stage timers
    gc_weights = "pinhole" if cam_model == "pinhole" else "distorted"
    gc_model = models.geocalib(gc_weights)
    if known_hfov_deg is None and config.use_anycalib:
        models.anycalib("anycalib_pinhole" if cam_model == "pinhole" else "anycalib_gen", enabled=True)
    moge = models.moge(config)

    t_start = _sync_time()
    h_orig, w_orig = image_bgr.shape[:2]
    rgb_orig = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    diag = CalibrationDiagnostics()

    # ------------------------------------------------------------------
    # Stage 1a: GeoCalib — Single-Image Intrinsics, Distortion & Gravity
    # ------------------------------------------------------------------
    t_s1 = _sync_time()
    img_tensor_gc = (
        torch.from_numpy(rgb_orig).permute(2, 0, 1).float().div(255.0).to(models.device)
    )
    priors = {}
    if known_hfov_deg is not None:
        f_prior = (w_orig / 2.0) / math.tan(math.radians(known_hfov_deg) / 2.0)
        priors["focal"] = torch.tensor(f_prior, dtype=torch.float32, device=models.device)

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
    if known_hfov_deg is None and config.use_anycalib:
        ac_res = models.predict_uncropped_anycalib(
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
    infer_w, infer_h = inference_size(w_orig, h_orig, config.moge_infer_width)
    rgb_small = (
        cv2.resize(rgb_orig, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
        if (infer_w != w_orig or infer_h != h_orig)
        else rgb_orig
    )
    affine = infer_affine_depth(moge, rgb_small, models.device, config.moge_num_tokens)
    hfov_moge_deg = math.degrees(2.0 * math.atan(0.5 / max(affine.normalized_focal_x, 1e-6)))
    diag.moge_hfov_deg = round(hfov_moge_deg, 3)

    if known_hfov_deg is not None:
        hfov_fused_deg = float(known_hfov_deg)
        diag.notes.append(f"Used user-supplied prior HFoV = {hfov_fused_deg:.2f} deg.")
    else:
        profile = config.fov_fusion_profile if cam_model == "pinhole" else None
        hfov_fused_deg, _, learned = fuse_perspective_hfov(
            w_orig,
            h_orig,
            hfov_gc_deg,
            hfov_moge_deg,
            float(ac_res["hfov_deg"]) if ac_res is not None else None,
            profile,
        )
        if config.fov_fusion_profile is not None:
            diag.fov_fusion = "profile" if learned else "heuristic_fallback"

    metric = reconstruct_metric_depth(affine, hfov_fused_deg)
    pts_small, nrm_small = metric.points, metric.normals
    dep_small, msk_small = metric.depth, metric.valid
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

    up_road, h_road_m, inlier_mask_small, plane_stats = fit_road_plane(
        config,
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
    if plane_stats["rmse_m"] is not None:
        diag.road_plane_normal_cam = tuple(float(value) for value in up_road)
    diag.road_height_raw_m = round(float(h_road_m), 4)
    diag.parameter_sources = _parameter_sources(
        height_supplied=known_height_m is not None,
        offset_supplied=longitudinal_offset_m is not None,
        center_supplied=False,
        num_road_plane_fits=int(plane_stats["rmse_m"] is not None),
        num_frames=1,
        hfov_supplied=known_hfov_deg is not None,
    )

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
    all_road_segs, vp_inlier_segs, vp_uv, vp_conf = estimate_road_vanishing_point(
        image_bgr=image_bgr,
        calib=calib,
        flat_surface_mask=flat_surface_orig,
    )
    diag.vp_total_segments = int(len(all_road_segs))
    diag.vp_inlier_segments = int(len(vp_inlier_segs))
    diag.vp_confidence = round(float(vp_conf), 3)

    if config.estimate_yaw_from_lanes and vp_uv is not None and vp_conf > 0.15:
        raw_yaw_deg = calib.yaw_from_vanishing_point_uv(vp_uv)
        shrink = min(vp_conf, 0.88)
        yaw_est_deg = float(np.clip(shrink * raw_yaw_deg, -15.0, 15.0))
        calib.extrinsics.yaw_left_deg = yaw_est_deg
        diag.vanishing_point_uv = (round(vp_uv[0], 2), round(vp_uv[1], 2))
    else:
        diag.vanishing_point_uv = tuple(round(v, 2) for v in calib.forward_vanishing_point_uv())

    if len(vp_inlier_segs) >= 2:
        lat_offset_m, lane_w_m, y_left_m, y_right_m = estimate_lane_offset(
            calib=calib,
            inlier_segments=vp_inlier_segs,
        )
        if lane_w_m is not None:
            diag.estimated_lane_width_m = round(lane_w_m, 3)
            diag.left_lane_y_m = round(y_left_m, 3) if y_left_m is not None else None
            diag.right_lane_y_m = round(y_right_m, 3) if y_right_m is not None else None

            if config.estimate_lateral_offset_from_lanes and lat_offset_m is not None:
                calib.extrinsics.lateral_offset_m = float(np.clip(lat_offset_m, -0.95, 0.95))

            if (
                known_height_m is None
                and config.lane_width_scale_prior_m is not None
                and 2.4 <= lane_w_m <= 5.2
            ):
                target_w = float(config.lane_width_scale_prior_m)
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
