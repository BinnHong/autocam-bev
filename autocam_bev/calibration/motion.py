"""Estimate road-relative yaw from sequential feature tracks."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from ..camera_model import CalibrationResult
from .evidence import _weighted_median


def estimate_sequential_foe_yaw(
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
