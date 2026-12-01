"""AR Trajectory Overlay, Metric Ground Grid, and Bird's-Eye-View (IPM) Diagnostic Renderer."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import math
import cv2
import numpy as np

from .camera_model import CalibrationResult
from .trajectory import Trajectory2D


def render_trajectory_overlay(
    image_bgr: np.ndarray,
    calib: CalibrationResult,
    trajectories: Sequence[Trajectory2D],
    draw_ground_grid: bool = True,
    draw_horizon_and_vp: bool = True,
    draw_hud: bool = True,
    detected_lane_segments: Optional[np.ndarray] = None,
    scene_depth_m: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Overlay one or more 2D BEV (top-view) trajectories onto the front-facing camera image.

    Parameters
    ----------
    image_bgr : np.ndarray
        Input front-camera image (H, W, 3) in BGR uint8.
    calib : CalibrationResult
        Estimated or refined camera calibration (intrinsics + extrinsics).
    trajectories : Sequence[Trajectory2D]
        List of BEV trajectories in ISO-8855 Ego frame (+X forward, +Y left).
        Index 0 (or highest probability) is rendered as the primary ego driving carpet.
    scene_depth_m : Optional[np.ndarray]
        Optional metric depth map (H, W) in meters from MoGe-2. When provided, foreground
        objects closer than the ground plane (e.g. ego dashboard/hood/wipers and 3D vehicles)
        naturally occlude the ground grid and trajectory ribbon.
    """
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    scale = max(w / 1280.0, 0.65)

    if draw_ground_grid:
        _draw_metric_ground_grid(canvas, calib, scale=scale)

    if detected_lane_segments is not None and len(detected_lane_segments) > 0:
        lane_layer = canvas.copy()
        for seg in detected_lane_segments:
            x1, y1, x2, y2 = [int(round(v)) for v in seg[:4]]
            cv2.line(
                lane_layer,
                (x1, y1),
                (x2, y2),
                (60, 215, 255),
                max(int(round(2 * scale)), 1),
                cv2.LINE_AA,
            )
        cv2.addWeighted(lane_layer, 0.55, canvas, 0.45, 0.0, dst=canvas)

    if trajectories:
        # Sort so lower-probability alternatives render underneath the primary trajectory
        ordered = sorted(enumerate(trajectories), key=lambda kv: (kv[0] == 0, kv[1].probability))
        for orig_idx, traj in ordered:
            is_primary = orig_idx == 0
            if is_primary:
                _draw_primary_carpet(canvas, calib, traj, scale=scale, scene_depth_m=scene_depth_m)
            else:
                _draw_candidate_branch(canvas, calib, traj, branch_idx=orig_idx, scale=scale)

    if scene_depth_m is not None:
        _apply_foreground_occlusion_mask(canvas, image_bgr, calib, scene_depth_m)

    if draw_horizon_and_vp:
        _draw_horizon_and_vp(canvas, calib, scale=scale)

    if draw_hud:
        primary_trace = trajectories[0].reasoning_trace if trajectories else None
        _draw_calibration_hud(canvas, calib, primary_trace=primary_trace, scale=scale)

    return canvas


def _apply_foreground_occlusion_mask(
    canvas: np.ndarray,
    original_bgr: np.ndarray,
    calib: CalibrationResult,
    scene_depth_m: np.ndarray,
) -> None:
    """Restore foreground pixels (ego dashboard/hood/wipers & 3D vehicles standing above road)
    where scene_depth_m is substantially closer than theoretical ground-plane ray depth.
    """
    h, w = canvas.shape[:2]
    dep = (
        cv2.resize(scene_depth_m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        if scene_depth_m.shape[:2] != (h, w)
        else scene_depth_m.astype(np.float32)
    )
    # Distortion-aware ground-plane depth Z_ground(u, v) via exact ray-plane intersection
    u_up = calib.extrinsics.up_vector_in_cam
    gw, gh = min(w, 160), min(h, 96)
    uu_s, vv_s = np.meshgrid(
        np.linspace(0.0, float(w - 1), gw),
        np.linspace(0.0, float(h - 1), gh),
    )
    rays_s = calib.intrinsics.pixel_to_ray(np.stack([uu_s, vv_s], axis=-1), normalize=True)
    dot_up = np.sum(rays_s * u_up[None, None, :], axis=-1)
    below_s = (dot_up < -1e-4) & (rays_s[..., 2] > 1e-4)
    lam_s = np.where(below_s, -float(calib.extrinsics.height_m) / np.minimum(dot_up, -1e-4), np.inf)
    zg_s = np.where(below_s, lam_s * rays_s[..., 2], 1e6).astype(np.float32)
    z_ground = cv2.resize(zg_s, (w, h), interpolation=cv2.INTER_LINEAR)
    below_horizon = z_ground < 5e5

    # Pixel is foreground obstacle / ego interior hood if metric depth is significantly closer than ground
    fg_mask = (
        below_horizon
        & np.isfinite(dep)
        & (dep > 0.1)
        & (z_ground < 85.0)
        & (dep < (0.78 * z_ground - 0.35))
    )
    if not np.any(fg_mask):
        return
    alpha = cv2.GaussianBlur(fg_mask.astype(np.float32), (5, 5), 1.1)[..., None]
    blended = alpha * original_bgr.astype(np.float32) + (1.0 - alpha) * canvas.astype(np.float32)
    np.copyto(canvas, np.clip(blended, 0, 255).astype(np.uint8))


def _draw_metric_ground_grid(
    canvas: np.ndarray,
    calib: CalibrationResult,
    x_min: float = 4.0,
    x_max: float = 50.0,
    y_half_range: float = 5.4,
    scale: float = 1.0,
) -> None:
    """Draw subtle metric ground grid on Z_ego = 0 for visual verification of perspective."""
    h, w = canvas.shape[:2]
    grid_layer = canvas.copy()
    line_px = max(int(round(1.2 * scale)), 1)

    # Longitudinal lines (constant Y_ego every 1.8m -> half-lane & lane boundaries)
    xs = np.linspace(x_min, x_max, 60)
    for y_val in np.arange(-y_half_range, y_half_range + 1e-6, 1.8):
        xy = np.column_stack([xs, np.full_like(xs, y_val)])
        uv, _, valid = calib.project_bev_xy_to_image(xy, z_ego=0.0, min_depth_m=1.0)
        pts = _clip_polyline_to_frame(uv, valid, w, h)
        if len(pts) >= 2:
            is_center = abs(y_val) < 1e-3
            color = (180, 220, 255) if is_center else (190, 195, 200)
            cv2.polylines(grid_layer, [pts], False, color, line_px, cv2.LINE_AA)

    # Lateral distance rungs every 5m (5m, 10m, ..., 50m)
    ys = np.linspace(-y_half_range, y_half_range, 45)
    for x_val in range(5, int(x_max) + 1, 5):
        xy = np.column_stack([np.full_like(ys, float(x_val)), ys])
        uv, _, valid = calib.project_bev_xy_to_image(xy, z_ego=0.0, min_depth_m=1.0)
        pts = _clip_polyline_to_frame(uv, valid, w, h)
        if len(pts) >= 2:
            major = (x_val % 10 == 0)
            color = (170, 235, 210) if major else (175, 185, 185)
            cv2.polylines(grid_layer, [pts], False, color, line_px, cv2.LINE_AA)

    cv2.addWeighted(grid_layer, 0.24, canvas, 0.76, 0.0, dst=canvas)


def _draw_horizon_and_vp(canvas: np.ndarray, calib: CalibrationResult, scale: float = 1.0) -> None:
    h, w = canvas.shape[:2]
    h_curve = calib.horizon_curve_uv(num_points=73)
    if len(h_curve) >= 2:
        thick = max(int(round(1.5 * scale)), 1)
        for i in range(0, len(h_curve) - 1, 2):
            x0, y0 = h_curve[i]
            x1, y1 = h_curve[i + 1]
            if (-0.3 * w <= x0 <= 1.3 * w or -0.3 * w <= x1 <= 1.3 * w) and (
                -0.5 * h <= y0 <= 1.5 * h and -0.5 * h <= y1 <= 1.5 * h
            ):
                cv2.line(
                    canvas,
                    (int(round(x0)), int(round(y0))),
                    (int(round(x1)), int(round(y1))),
                    (90, 220, 255),
                    thick,
                    cv2.LINE_AA,
                )

    u_vp, v_vp = calib.forward_vanishing_point_uv()
    if -0.2 * w <= u_vp <= 1.2 * w and -0.2 * h <= v_vp <= 1.2 * h:
        cx, cy = int(round(u_vp)), int(round(v_vp))
        r = max(int(round(9 * scale)), 6)
        cv2.circle(canvas, (cx, cy), r, (30, 30, 30), max(int(round(3 * scale)), 2), cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), r, (60, 230, 255), max(int(round(1.8 * scale)), 1), cv2.LINE_AA)
        cv2.line(canvas, (cx - r - 5, cy), (cx + r + 5, cy), (60, 230, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy - r - 5), (cx, cy + r + 5), (60, 230, 255), 1, cv2.LINE_AA)
        _put_outlined_text(
            canvas,
            "VP (+X_ego)",
            (cx + r + 6, cy - 6),
            font_scale=0.45 * scale,
            color=(90, 235, 255),
        )


def _draw_candidate_branch(
    canvas: np.ndarray,
    calib: CalibrationResult,
    traj: Trajectory2D,
    branch_idx: int,
    scale: float = 1.0,
) -> None:
    h, w = canvas.shape[:2]
    dense = traj.densify(step_m=0.4)
    left_xy, right_xy = dense.corridor_boundaries(half_width_m=0.65)

    uv_c, _, val_c = calib.project_bev_xy_to_image(dense.xy, z_ego=0.0, min_depth_m=0.6)
    uv_l, _, val_l = calib.project_bev_xy_to_image(left_xy, z_ego=0.0, min_depth_m=0.6)
    uv_r, _, val_r = calib.project_bev_xy_to_image(right_xy, z_ego=0.0, min_depth_m=0.6)

    palette = [
        (255, 195, 65),  # Amber-blue in BGR -> warm sky/gold
        (140, 175, 255),  # Coral-orange in BGR
        (235, 210, 110),
    ]
    color = palette[(branch_idx - 1) % len(palette)]

    valid_band = val_l & val_r & (uv_l[:, 1] < h * 1.4) & (uv_r[:, 1] < h * 1.4)
    if np.count_nonzero(valid_band) >= 3:
        layer = canvas.copy()
        l_pts = np.round(uv_l[valid_band]).astype(np.int32)
        r_pts = np.round(uv_r[valid_band][::-1]).astype(np.int32)
        poly = np.vstack([l_pts, r_pts])
        cv2.fillPoly(layer, [poly], color, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.18, canvas, 0.82, 0.0, dst=canvas)

    pts_c = _clip_polyline_to_frame(uv_c, val_c, w, h)
    if len(pts_c) >= 2:
        # Dashed centerline for candidate
        for i in range(0, len(pts_c) - 1, 2):
            p0 = tuple(pts_c[i, 0])
            p1 = tuple(pts_c[min(i + 1, len(pts_c) - 1), 0])
            cv2.line(canvas, p0, p1, color, max(int(round(2.2 * scale)), 2), cv2.LINE_AA)

        tip = tuple(pts_c[-1, 0])
        cv2.circle(canvas, tip, max(int(round(4 * scale)), 3), color, -1, cv2.LINE_AA)
        tag = f"{traj.label} ({int(round(traj.probability * 100))}%)"
        _put_outlined_text(
            canvas,
            tag,
            (tip[0] + 6, tip[1] - 4),
            font_scale=0.42 * scale,
            color=color,
        )


def _draw_primary_carpet(
    canvas: np.ndarray,
    calib: CalibrationResult,
    traj: Trajectory2D,
    scale: float = 1.0,
    scene_depth_m: Optional[np.ndarray] = None,
) -> None:
    """Render perspective-correct AR driving carpet with wheel rails, centerline, and 1s ticks."""
    h, w = canvas.shape[:2]
    dense = traj.densify(step_m=0.30)
    left_xy, right_xy = dense.corridor_boundaries()

    uv_c, depth_c, val_c = calib.project_bev_xy_to_image(dense.xy, z_ego=0.0, min_depth_m=0.5)
    uv_l, _, val_l = calib.project_bev_xy_to_image(left_xy, z_ego=0.0, min_depth_m=0.5)
    uv_r, _, val_r = calib.project_bev_xy_to_image(right_xy, z_ego=0.0, min_depth_m=0.5)

    valid = val_c & val_l & val_r
    idx_valid = np.where(valid)[0]
    if len(idx_valid) < 2:
        return

    # Segment-by-segment depth-attenuated translucent driving carpet
    carpet_layer = canvas.copy()
    n_valid = len(idx_valid)
    for k in range(n_valid - 1):
        i0, i1 = idx_valid[k], idx_valid[k + 1]
        quad = np.array(
            [uv_l[i0], uv_l[i1], uv_r[i1], uv_r[i0]],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(quad)):
            continue
        # Skip extreme off-screen quads behind/beside wide camera
        if np.max(np.abs(quad)) > max(w, h) * 4:
            continue
        prog = k / max(n_valid - 1, 1)
        # Emerald-teal near -> Crisp cyan far (BGR)
        b = int(round(165 + 75 * prog))
        g = int(round(235 - 25 * prog))
        r = int(round(20 + 30 * prog))
        cv2.fillConvexPoly(carpet_layer, np.round(quad).astype(np.int32), (b, g, r), cv2.LINE_AA)

    cv2.addWeighted(carpet_layer, 0.36, canvas, 0.64, 0.0, dst=canvas)

    # Outer rail lines (wheel tracks) + center spine
    pts_l = _clip_polyline_to_frame(uv_l, val_l, w, h)
    pts_r = _clip_polyline_to_frame(uv_r, val_r, w, h)
    pts_c = _clip_polyline_to_frame(uv_c, val_c, w, h)

    rail_thick = max(int(round(3.0 * scale)), 2)
    spine_thick = max(int(round(2.0 * scale)), 1)
    if len(pts_l) >= 2:
        cv2.polylines(canvas, [pts_l], False, (20, 60, 15), rail_thick + 2, cv2.LINE_AA)
        cv2.polylines(canvas, [pts_l], False, (175, 255, 70), rail_thick, cv2.LINE_AA)
    if len(pts_r) >= 2:
        cv2.polylines(canvas, [pts_r], False, (20, 60, 15), rail_thick + 2, cv2.LINE_AA)
        cv2.polylines(canvas, [pts_r], False, (175, 255, 70), rail_thick, cv2.LINE_AA)
    if len(pts_c) >= 2:
        cv2.polylines(canvas, [pts_c], False, (245, 255, 225), spine_thick, cv2.LINE_AA)

    # Draw directional chevrons and non-overlapping timestamp markers along trajectory
    if traj.timestamps_s is not None and len(traj.timestamps_s) > 0:
        max_t = int(math.floor(float(traj.timestamps_s[-1]) + 1e-6))
        last_lbl_y = 1e9
        min_dy = max(int(round(19 * scale)), 14)
        for sec in range(1, max_t + 1):
            idx = int(np.argmin(np.abs(traj.timestamps_s - float(sec))))
            if abs(float(traj.timestamps_s[idx]) - float(sec)) > 0.25:
                continue
            pt_xy = traj.xy[idx]
            yaw = float(traj.yaw_rad[idx]) if traj.yaw_rad is not None else 0.0
            fwd = np.array([math.cos(yaw), math.sin(yaw)])
            lft = np.array([-math.sin(yaw), math.cos(yaw)])
            hw = traj.vehicle_width_m * 0.36
            chev_ego = np.array(
                [
                    pt_xy - 0.45 * fwd + hw * lft,
                    pt_xy + 0.35 * fwd,
                    pt_xy - 0.45 * fwd - hw * lft,
                ]
            )
            uv_ch, _, v_ch = calib.project_bev_xy_to_image(chev_ego, z_ego=0.0, min_depth_m=0.8)
            if np.all(v_ch):
                pts_ch = np.round(uv_ch).astype(np.int32).reshape(-1, 1, 2)
                if np.all((pts_ch[:, 0, 0] >= -50) & (pts_ch[:, 0, 0] <= w + 50)):
                    cv2.polylines(
                        canvas,
                        [pts_ch],
                        False,
                        (255, 255, 255),
                        max(int(round(2.0 * scale)), 1),
                        cv2.LINE_AA,
                    )
                    lbl_pt = np.round(uv_ch[2]).astype(int)
                    if (
                        10 <= lbl_pt[0] <= w - 95
                        and 20 <= lbl_pt[1] <= h - 15
                        and abs(float(lbl_pt[1]) - last_lbl_y) >= min_dy
                    ):
                        _put_outlined_text(
                            canvas,
                            f"{sec}s ({pt_xy[0]:.0f}m)",
                            (int(lbl_pt[0]) + 8, int(lbl_pt[1]) + 4),
                            font_scale=0.42 * scale,
                            color=(235, 255, 245),
                        )
                        last_lbl_y = float(lbl_pt[1])


def render_bev_topdown_panel(
    image_bgr: np.ndarray,
    calib: CalibrationResult,
    trajectories: Sequence[Trajectory2D],
    bev_width_px: int = 520,
    bev_height_px: int = 640,
    x_range_m: Tuple[float, float] = (1.5, 52.0),
    y_range_m: Tuple[float, float] = (-11.0, 11.0),
) -> np.ndarray:
    """Warp the front-camera road plane into a metric Top-View (IPM) canvas and overlay 2D (x, y) paths."""
    # Map each BEV pixel (col, row) -> metric Ego ground (X_fwd, Y_left, 0)
    # Row 0 = x_max (far ahead at top), Row H-1 = x_min (near vehicle at bottom)
    # Col 0 = y_max (+Y left), Col W-1 = y_min (-Y right)
    xs = np.linspace(x_range_m[1], x_range_m[0], bev_height_px)
    ys = np.linspace(y_range_m[1], y_range_m[0], bev_width_px)
    yy, xx = np.meshgrid(ys, xs)
    xyz_grid = np.stack([xx, yy, np.zeros_like(xx)], axis=-1)

    uv_grid, _, valid_grid = calib.project_ego_to_image(xyz_grid, min_depth_m=0.5)
    map_x = np.where(valid_grid, uv_grid[..., 0], -1.0).astype(np.float32)
    map_y = np.where(valid_grid, uv_grid[..., 1], -1.0).astype(np.float32)

    bev = cv2.remap(
        image_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(22, 26, 30),
    )

    def ego_to_bev_px(xy_pts: np.ndarray) -> np.ndarray:
        col = (y_range_m[1] - xy_pts[:, 1]) / (y_range_m[1] - y_range_m[0]) * (bev_width_px - 1)
        row = (x_range_m[1] - xy_pts[:, 0]) / (x_range_m[1] - x_range_m[0]) * (bev_height_px - 1)
        return np.round(np.column_stack([col, row])).astype(np.int32)

    # Metric polar/Cartesian grid lines
    grid_overlay = bev.copy()
    for x_m in range(5, int(x_range_m[1]) + 1, 5):
        r = int(round((x_range_m[1] - x_m) / (x_range_m[1] - x_range_m[0]) * (bev_height_px - 1)))
        if 0 <= r < bev_height_px:
            cv2.line(grid_overlay, (0, r), (bev_width_px - 1, r), (85, 95, 105), 1, cv2.LINE_AA)
            cv2.putText(
                grid_overlay,
                f"{x_m}m",
                (8, max(r - 4, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (170, 185, 195),
                1,
                cv2.LINE_AA,
            )
    for y_m in range(-9, 10, 3):
        c = int(round((y_range_m[1] - y_m) / (y_range_m[1] - y_range_m[0]) * (bev_width_px - 1)))
        if 0 <= c < bev_width_px:
            col_color = (115, 145, 145) if y_m == 0 else (70, 80, 88)
            cv2.line(grid_overlay, (c, 0), (c, bev_height_px - 1), col_color, 1, cv2.LINE_AA)
    cv2.addWeighted(grid_overlay, 0.45, bev, 0.55, 0.0, dst=bev)

    # Draw camera frustum edges on ground
    cam_xy = calib.extrinsics.t_cam_in_ego[:2][None, :]
    cam_px = tuple(ego_to_bev_px(cam_xy)[0])
    half_fov = math.radians(calib.intrinsics.hfov_deg * 0.5)
    yaw = math.radians(calib.extrinsics.yaw_left_deg)
    for sign in (-1.0, 1.0):
        ang = yaw + sign * half_fov
        far_xy = cam_xy + 60.0 * np.array([[math.cos(ang), math.sin(ang)]])
        far_px = tuple(ego_to_bev_px(far_xy)[0])
        cv2.line(bev, cam_px, far_px, (90, 210, 255), 1, cv2.LINE_AA)

    # Draw trajectories in BEV
    ordered = sorted(enumerate(trajectories), key=lambda kv: (kv[0] == 0, kv[1].probability))
    for orig_idx, traj in ordered:
        pts_px = ego_to_bev_px(traj.xy)
        if orig_idx == 0:
            left_xy, right_xy = traj.corridor_boundaries()
            poly = np.vstack([ego_to_bev_px(left_xy), ego_to_bev_px(right_xy)[::-1]])
            layer = bev.copy()
            cv2.fillPoly(layer, [poly], (175, 235, 45), cv2.LINE_AA)
            cv2.addWeighted(layer, 0.30, bev, 0.70, 0.0, dst=bev)
            cv2.polylines(bev, [pts_px.reshape(-1, 1, 2)], False, (185, 255, 90), 3, cv2.LINE_AA)
        else:
            cv2.polylines(bev, [pts_px.reshape(-1, 1, 2)], False, (255, 195, 70), 2, cv2.LINE_AA)

    # Draw Ego vehicle box at bottom
    ego_corners = np.array([[3.8, 0.92], [3.8, -0.92], [-1.0, -0.92], [-1.0, 0.92]])
    ego_poly = ego_to_bev_px(ego_corners)
    cv2.fillConvexPoly(bev, ego_poly, (235, 240, 245), cv2.LINE_AA)
    cv2.polylines(bev, [ego_poly.reshape(-1, 1, 2)], True, (40, 200, 160), 2, cv2.LINE_AA)

    _put_outlined_text(bev, "Top-View BEV (IPM + Alpamayo X,Y)", (12, 24), font_scale=0.52, color=(240, 250, 255))
    return bev


def render_diagnostic_composite(
    image_bgr: np.ndarray,
    calib: CalibrationResult,
    trajectories: Sequence[Trajectory2D],
    depth_map_m: Optional[np.ndarray] = None,
    road_inlier_mask: Optional[np.ndarray] = None,
    lane_segments: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Create a 2x2 diagnostic composite showing:
    [Top-Left]  Geometric Cues (Road plane inliers + Lane segments + Horizon + VP)
    [Top-Right] Metric Depth Map (MoGe-2) + Estimated Camera Height & Intrinsics
    [Bot-Left]  Clean AR Front-Camera Trajectory Overlay
    [Bot-Right] Metric Bird's-Eye-View (IPM) + Top-View Trajectory
    """
    h0, w0 = image_bgr.shape[:2]
    panel_w = 640
    panel_h = int(round(h0 * panel_w / w0))

    # 1. Cues panel
    cues = cv2.resize(image_bgr, (panel_w, panel_h))
    if road_inlier_mask is not None:
        m_resized = cv2.resize(road_inlier_mask.astype(np.uint8), (panel_w, panel_h), interpolation=cv2.INTER_NEAREST) > 0
        tint = cues.copy()
        tint[m_resized] = (140, 225, 60)
        cv2.addWeighted(tint, 0.30, cues, 0.70, 0.0, dst=cues)
    if lane_segments is not None and len(lane_segments) > 0:
        sx, sy = panel_w / w0, panel_h / h0
        for seg in lane_segments:
            p0 = (int(round(seg[0] * sx)), int(round(seg[1] * sy)))
            p1 = (int(round(seg[2] * sx)), int(round(seg[3] * sy)))
            cv2.line(cues, p0, p1, (45, 215, 255), 2, cv2.LINE_AA)
    (u1, v1), (u2, v2) = calib.horizon_segment_uv()
    sx, sy = panel_w / w0, panel_h / h0
    cv2.line(
        cues,
        (int(round(u1 * sx)), int(round(v1 * sy))),
        (int(round(u2 * sx)), int(round(v2 * sy))),
        (70, 230, 255),
        2,
        cv2.LINE_AA,
    )
    uvp, vvp = calib.forward_vanishing_point_uv()
    cv2.circle(cues, (int(round(uvp * sx)), int(round(vvp * sy))), 7, (60, 235, 255), 2, cv2.LINE_AA)
    _put_outlined_text(
        cues,
        "1. Visual Cues: Road RANSAC Inliers + Lane VP + Horizon",
        (12, 24),
        font_scale=0.50,
        color=(255, 255, 255),
    )

    # 2. Metric Depth panel
    if depth_map_m is not None:
        d_clean = np.where(np.isfinite(depth_map_m) & (depth_map_m > 0), depth_map_m, np.nan)
        inv_d = 1.0 / np.clip(d_clean, 1.5, 60.0)
        lo, hi = np.nanpercentile(inv_d, 2), np.nanpercentile(inv_d, 98)
        norm_d = np.clip((inv_d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        norm_d = np.nan_to_num(norm_d, nan=0.0)
        depth_vis = cv2.applyColorMap((norm_d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        depth_panel = cv2.resize(depth_vis, (panel_w, panel_h))
    else:
        depth_panel = np.full((panel_h, panel_w, 3), 30, dtype=np.uint8)
    _put_outlined_text(
        depth_panel,
        f"2. Metric 3D Geometry: h_cam={calib.extrinsics.height_m:.2f}m | HFoV={calib.intrinsics.hfov_deg:.1f} deg",
        (12, 24),
        font_scale=0.50,
        color=(255, 255, 255),
    )

    # 3. AR Front Overlay panel
    overlay_full = render_trajectory_overlay(
        image_bgr,
        calib,
        trajectories,
        draw_ground_grid=True,
        draw_horizon_and_vp=True,
        draw_hud=True,
        scene_depth_m=depth_map_m,
    )
    overlay_panel = cv2.resize(overlay_full, (panel_w, panel_h))
    _put_outlined_text(
        overlay_panel,
        "3. Projected E2E / Alpamayo Trajectory Overlay",
        (12, panel_h - 14),
        font_scale=0.50,
        color=(185, 255, 220),
    )

    # 4. BEV Top-Down panel fitted into (panel_w, panel_h)
    bev_raw = render_bev_topdown_panel(
        image_bgr,
        calib,
        trajectories,
        bev_width_px=panel_w,
        bev_height_px=panel_h,
    )

    top_row = np.hstack([cues, depth_panel])
    bot_row = np.hstack([overlay_panel, bev_raw])
    return np.vstack([top_row, bot_row])


def _draw_calibration_hud(
    canvas: np.ndarray,
    calib: CalibrationResult,
    primary_trace: Optional[str],
    scale: float = 1.0,
) -> None:
    h, w = canvas.shape[:2]
    pad = int(round(12 * scale))
    intr = calib.intrinsics
    extr = calib.extrinsics
    line1 = (
        f"AutoCalib [{intr.distortion_model}] | HFoV {intr.hfov_deg:.1f} deg  "
        f"f=({intr.fx:.0f},{intr.fy:.0f})px  c=({intr.cx:.0f},{intr.cy:.0f})  k1={intr.k1:+.3f}"
    )
    line2 = (
        f"Pose (ISO-8855) | Height {extr.height_m:.2f}m  Lat {extr.lateral_offset_m:+.2f}m  "
        f"Pitch {extr.pitch_down_deg:+.2f} deg  Roll {extr.roll_deg:+.2f} deg  Yaw {extr.yaw_left_deg:+.2f} deg"
    )
    short = (
        (primary_trace if len(primary_trace) <= 78 else primary_trace[:75] + "...")
        if primary_trace
        else None
    )

    fs_main = 0.43 * scale
    fs_sub = 0.40 * scale
    w1 = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, fs_main, 1)[0][0]
    w2 = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, fs_main, 1)[0][0]
    w3 = cv2.getTextSize(short, cv2.FONT_HERSHEY_SIMPLEX, fs_sub, 1)[0][0] if short else 0
    box_w = min(max(w1, w2, w3) + int(round(26 * scale)), w - 2 * pad)
    box_h = int(round((94 if short else 68) * scale))

    sub = canvas[pad : pad + box_h, pad : pad + box_w]
    dark = np.full_like(sub, (18, 22, 28))
    cv2.addWeighted(dark, 0.76, sub, 0.24, 0.0, dst=sub)
    cv2.rectangle(canvas, (pad, pad), (pad + box_w, pad + box_h), (85, 190, 165), 1, cv2.LINE_AA)

    _put_outlined_text(canvas, line1, (pad + 11, pad + int(round(24 * scale))), font_scale=fs_main, color=(235, 248, 255))
    _put_outlined_text(canvas, line2, (pad + 11, pad + int(round(48 * scale))), font_scale=fs_main, color=(155, 245, 205))
    if short:
        _put_outlined_text(
            canvas,
            short,
            (pad + 11, pad + int(round(73 * scale))),
            font_scale=fs_sub,
            color=(195, 215, 235),
        )


def _clip_polyline_to_frame(
    uv: np.ndarray, valid: np.ndarray, width: int, height: int
) -> np.ndarray:
    margin_x = width * 0.6
    margin_y = height * 0.6
    keep = (
        valid
        & (uv[:, 0] >= -margin_x)
        & (uv[:, 0] <= width + margin_x)
        & (uv[:, 1] >= -margin_y)
        & (uv[:, 1] <= height + margin_y)
    )
    if np.count_nonzero(keep) == 0:
        return np.zeros((0, 1, 2), dtype=np.int32)
    return np.round(uv[keep]).astype(np.int32).reshape(-1, 1, 2)


def _put_outlined_text(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float = 0.45,
    color: Tuple[int, int, int] = (255, 255, 255),
) -> None:
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 1), (1, 0)):
        cv2.putText(
            img,
            text,
            (x + dx, y + dy),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (10, 12, 16),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        img,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        1,
        cv2.LINE_AA,
    )
