"""Road-plane fitting and lane geometry in camera and ego coordinates."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ..camera_model import CalibrationResult
from .types import CalibratorConfig


def fit_road_plane(
    config: CalibratorConfig,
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
    min_cos = math.cos(math.radians(config.road_normal_max_angle_deg))

    finite_pts = np.all(np.isfinite(pts_small), axis=-1) & np.isfinite(dep_small)
    pts_safe = np.where(finite_pts[..., None], pts_small, 0.0)
    # Also require points to lie below camera optical center along -up_prior (h > 0.45m)
    proj_height = -(pts_safe @ up_prior)
    cand_mask = (
        msk_small
        & finite_pts
        & spatial_roi
        & (dep_small >= config.min_road_depth_m)
        & (dep_small <= config.max_road_depth_m)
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
    thresh = config.ransac_inlier_thresh_m
    max_tilt_cos = math.cos(math.radians(18.0))

    best_inliers = None
    best_score = -1.0
    best_normal = up_prior.copy()
    best_h = float(np.median(-(fit_pts @ up_prior)))

    iters = config.ransac_iterations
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


def estimate_road_vanishing_point(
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


def estimate_lane_offset(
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
