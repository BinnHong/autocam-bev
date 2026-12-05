"""Recover geometry and rendering artifacts for one frame of a rig."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from ..camera_model import CalibrationDiagnostics, CalibrationResult, CameraExtrinsics, CameraIntrinsics
from .depth import reconstruct_metric_depth
from .evidence import _parameter_sources
from .rig_models import FrameEvidence, RigEvidence
from .road import estimate_lane_offset, estimate_road_vanishing_point, fit_road_plane
from .types import CalibrationArtifacts, CalibratorConfig


@dataclass
class FrameGeometry:
    artifacts: CalibrationArtifacts
    plane_weight: float
    vp_confidence: float
    lane_width_m: Optional[float]
    lateral_observed: bool
    representative_score: float


def estimate_frame_geometry(
    config: CalibratorConfig,
    rig: RigEvidence,
    frame: FrameEvidence,
    *,
    center_supplied: bool,
    longitudinal_offset_m: Optional[float],
    known_height_m: Optional[float],
    hfov_supplied: bool,
) -> FrameGeometry:
    """Lift cached MoGe evidence with the rig focal length and infer road pose."""
    intrinsics_shared = rig.intrinsics
    w_orig, h_orig = intrinsics_shared.width, intrinsics_shared.height
    use_rect_pass = rig.rectified
    aspect_f_shared = rig.focal_aspect
    lon_offset = config.longitudinal_offset_m if longitudinal_offset_m is None else float(longitudinal_offset_m)
    up_gc = frame.up_gc
    work_bgr = frame.work_bgr
    rect_intr = frame.rect_intr

    if use_rect_pass:
        fx_work_locked = rect_intr.fx * (intrinsics_shared.fx / max(rig.preliminary_intrinsics.fx, 1e-6))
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
    metric = reconstruct_metric_depth(frame.depth, hfov_work_deg)
    pts_small, nrm_small = metric.points, metric.normals
    dep_small, msk_small = metric.depth, metric.valid

    up_road, h_road_m, inlier_mask_small, plane_stats = fit_road_plane(
        config,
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
        geocalib_hfov_deg=round(frame.hfov_gc_deg, 3),
        moge_hfov_deg=round(frame.hfov_moge_deg, 3),
        anycalib_hfov_deg=round(frame.hfov_ac_deg, 3) if frame.hfov_ac_deg is not None else None,
        principal_point_source="measured_locked" if center_supplied else "estimated",
        wide_angle_rectified_pass=use_rect_pass,
        road_plane_inlier_count=inlier_cnt,
        road_plane_inlier_ratio=round(float(plane_stats["inlier_ratio"]), 4),
        road_plane_rmse_m=round(float(plane_stats["rmse_m"]), 4) if plane_stats["rmse_m"] is not None else None,
        road_plane_normal_cam=tuple(float(value) for value in up_road) if plane_stats["rmse_m"] is not None else None,
        road_height_raw_m=round(h_road_m, 4),
        parameter_sources=_parameter_sources(
            height_supplied=known_height_m is not None,
            offset_supplied=longitudinal_offset_m is not None,
            center_supplied=center_supplied,
            num_road_plane_fits=int(plane_stats["rmse_m"] is not None),
            num_frames=1,
            hfov_supplied=hfov_supplied,
        ),
    )
    if config.fov_fusion_profile is not None and not hfov_supplied:
        diag_i.fov_fusion = "profile" if frame.profile_used else "heuristic_fallback"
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

    all_segs, vp_segs, vp_uv, vp_conf = estimate_road_vanishing_point(
        image_bgr=work_bgr,
        calib=calib_work_i,
        flat_surface_mask=flat_surface_work,
    )
    diag_i.vp_total_segments = int(len(all_segs))
    diag_i.vp_inlier_segments = int(len(vp_segs))
    diag_i.vp_confidence = round(float(vp_conf), 3)

    if config.estimate_yaw_from_lanes and vp_uv is not None and vp_conf > 0.15:
        raw_yaw = calib_work_i.yaw_from_vanishing_point_uv(vp_uv)
        extr_i.yaw_left_deg = float(np.clip(min(vp_conf, 0.88) * raw_yaw, -15.0, 15.0))

    lane_width = None
    lateral_observed = False
    if len(vp_segs) >= 2:
        lat_m, lw_m, yl_m, yr_m = estimate_lane_offset(calib=calib_work_i, inlier_segments=vp_segs)
        if lw_m is not None:
            diag_i.estimated_lane_width_m = round(lw_m, 3)
            diag_i.left_lane_y_m = round(yl_m, 3) if yl_m is not None else None
            diag_i.right_lane_y_m = round(yr_m, 3) if yr_m is not None else None
            lane_width = lw_m
            if config.estimate_lateral_offset_from_lanes and lat_m is not None:
                extr_i.lateral_offset_m = float(np.clip(lat_m, -0.95, 0.95))
            if (
                known_height_m is None
                and config.lane_width_scale_prior_m is not None
                and 2.4 <= lw_m <= 5.2
            ):
                target_w = float(config.lane_width_scale_prior_m)
                scale_ratio = float(np.clip(target_w / lw_m, 0.78, 1.28))
                applied = 0.5 * 1.0 + 0.5 * scale_ratio
                extr_i.height_m *= applied
                extr_i.lateral_offset_m *= applied
            if config.estimate_lateral_offset_from_lanes and lat_m is not None:
                lateral_observed = True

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

    plane_score = float(np.clip(inlier_cnt / 2500.0, 0.1, 1.0))
    return FrameGeometry(
        artifacts=CalibrationArtifacts(
            result=calib_i,
            depth_map_m=depth_orig,
            road_inlier_mask=inlier_mask_orig,
            lane_segments=vp_segs_orig,
            all_road_segments=all_segs,
        ),
        plane_weight=pw,
        vp_confidence=vp_conf,
        lane_width_m=lane_width,
        lateral_observed=lateral_observed,
        representative_score=0.65 * plane_score + 0.35 * vp_conf,
    )
