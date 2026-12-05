"""Estimate a shared rig calibration from per-frame geometry and motion."""

from __future__ import annotations

import math
import time
from typing import Optional, Tuple

import numpy as np

from ..camera_model import CalibrationDiagnostics, CalibrationResult, CameraExtrinsics, DistortionModel
from .evidence import _parameter_sources, _weighted_median
from .foundation import FoundationModels
from .motion import estimate_sequential_foe_yaw
from .rig_geometry import estimate_frame_geometry
from .rig_models import infer_rig
from .types import CalibrationArtifacts, CalibratorConfig, MultiFrameCalibrationReport


def calibrate_sequence(
    config: CalibratorConfig,
    models: FoundationModels,
    frames_bgr: list[np.ndarray],
    *,
    cam_model: DistortionModel,
    pp_xy: Optional[Tuple[float, float]],
    dist_override: Optional[Tuple[float, ...]],
    longitudinal_offset_m: Optional[float],
    known_hfov_deg: Optional[float],
    known_height_m: Optional[float],
) -> MultiFrameCalibrationReport:
    rig = infer_rig(
        config, models, frames_bgr, cam_model=cam_model, pp_xy=pp_xy,
        dist_override=dist_override, known_hfov_deg=known_hfov_deg,
    )
    t_geo_start = time.perf_counter()
    geometry = [
        estimate_frame_geometry(
            config, rig, frame, center_supplied=pp_xy is not None,
            longitudinal_offset_m=longitudinal_offset_m, known_height_m=known_height_m,
            hfov_supplied=known_hfov_deg is not None,
        )
        for frame in rig.frames
    ]
    per_frame_results = [frame.artifacts.result for frame in geometry]
    extrinsics = [result.extrinsics for result in per_frame_results]
    plane_weights_i = [frame.plane_weight for frame in geometry]
    heights_i = [extr.height_m for extr in extrinsics]
    pitches_i = [extr.pitch_down_deg for extr in extrinsics]
    rolls_i = [extr.roll_deg for extr in extrinsics]
    yaws_i = [extr.yaw_left_deg for extr in extrinsics]
    vp_confs_i = [frame.vp_confidence for frame in geometry]
    yaw_weights_i = [max(conf, 0.12) for conf in vp_confs_i]
    lats_i = [extr.lateral_offset_m for extr, frame in zip(extrinsics, geometry) if frame.lateral_observed]
    lat_weights_i = [max(frame.vp_confidence, 0.2) for frame in geometry if frame.lateral_observed]
    lane_widths_i = [frame.lane_width_m for frame in geometry if frame.lane_width_m is not None]
    rep_scores = [frame.representative_score for frame in geometry]
    intrinsics_shared = rig.intrinsics
    lon_offset = config.longitudinal_offset_m if longitudinal_offset_m is None else float(longitudinal_offset_m)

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
    if config.estimate_yaw_from_lanes and len(rig.frames) >= 2:
        calib_foe_ref = CalibrationResult(intrinsics=intrinsics_shared, extrinsics=extr_final)
        foe_yaw_opt = estimate_sequential_foe_yaw([frame.bgr for frame in rig.frames], calib_foe_ref)
        if foe_yaw_opt is not None and float(np.median(vp_confs_i)) < 0.25:
            extr_final.yaw_left_deg = float(np.clip(0.45 * yaw_final + 0.55 * foe_yaw_opt, -15.0, 15.0))

    best_idx = int(np.argmax(rep_scores))
    best_art = geometry[best_idx].artifacts
    t_total_end = time.perf_counter()

    notes_final: list[str] = []
    if pp_xy is not None:
        notes_final.append(f"Locked measured optical center (cx={intrinsics_shared.cx:.2f}, cy={intrinsics_shared.cy:.2f}).")
    if cam_model == "f_theta":
        notes_final.append("Calibrated with F-theta lens model and centered-pinhole 3D road rectification.")
    if rig.anycalib_hfov_deg is not None:
        notes_final.append("Fused Tri-Foundation ray manifold (GeoCalib + AnyCalib ICCV 2025 + MoGe-2).")

    diag_final = CalibrationDiagnostics(
        geocalib_hfov_deg=round(float(np.median([frame.hfov_gc_deg for frame in rig.frames])), 3),
        moge_hfov_deg=round(float(np.median([frame.hfov_moge_deg for frame in rig.frames])), 3),
        anycalib_hfov_deg=round(rig.anycalib_hfov_deg, 3) if rig.anycalib_hfov_deg is not None else None,
        sequential_foe_yaw_deg=round(foe_yaw_opt, 3) if foe_yaw_opt is not None else None,
        principal_point_source="measured_locked" if pp_xy is not None else "estimated",
        wide_angle_rectified_pass=rig.rectified,
        road_plane_inlier_count=best_art.result.diagnostics.road_plane_inlier_count,
        road_plane_inlier_ratio=best_art.result.diagnostics.road_plane_inlier_ratio,
        road_plane_rmse_m=best_art.result.diagnostics.road_plane_rmse_m,
        road_plane_normal_cam=best_art.result.diagnostics.road_plane_normal_cam,
        road_height_raw_m=round(h_final, 4),
        vp_inlier_segments=best_art.result.diagnostics.vp_inlier_segments,
        vp_total_segments=best_art.result.diagnostics.vp_total_segments,
        vp_confidence=best_art.result.diagnostics.vp_confidence,
        estimated_lane_width_m=round(float(np.median(lane_widths_i)), 3) if lane_widths_i else None,
        num_frames_used=len(frames_bgr),
        representative_frame_index=best_idx,
        frame_dispersion={
            "hfov_std_deg": round(float(np.std(rig.candidate_hfovs)), 3),
            "height_std_m": round(float(np.std(heights_i)), 4),
            "pitch_std_deg": round(float(np.std(pitches_i)), 3),
            "roll_std_deg": round(float(np.std(rolls_i)), 3),
            "yaw_std_deg": round(float(np.std(yaws_i)), 3),
        },
        overall_confidence=round(min(float(np.mean(rep_scores)) + 0.12 * math.log2(max(len(frames_bgr), 1)), 0.98), 3),
        timing_ms={
            "neural_pass_total_ms": round(rig.neural_elapsed_s * 1000.0, 2),
            "consensus_geometry_ms": round((t_total_end - t_geo_start) * 1000.0, 2),
            "total_ms": round((t_total_end - rig.started_at) * 1000.0, 2),
            "per_frame_avg_ms": round((t_total_end - rig.started_at) * 1000.0 / len(frames_bgr), 2),
        },
        notes=notes_final,
        parameter_sources=_parameter_sources(
            height_supplied=known_height_m is not None,
            offset_supplied=longitudinal_offset_m is not None,
            center_supplied=pp_xy is not None,
            num_road_plane_fits=sum(r.diagnostics.road_plane_rmse_m is not None for r in per_frame_results),
            num_frames=len(per_frame_results),
            hfov_supplied=known_hfov_deg is not None,
        ),
    )
    if config.fov_fusion_profile is not None and known_hfov_deg is None:
        profile_count = sum(frame.profile_used for frame in rig.frames)
        if profile_count == len(rig.frames):
            diag_final.fov_fusion = "profile"
        elif profile_count:
            diag_final.fov_fusion = "mixed_profile_and_heuristic"
        else:
            diag_final.fov_fusion = "heuristic_fallback"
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
        representative_frame_bgr=rig.frames[best_idx].bgr,
        representative_index=best_idx,
        representative_artifacts=rep_art_final,
        per_frame_results=per_frame_results,
    )
