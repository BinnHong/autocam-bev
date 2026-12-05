"""LiDAR-only road-plane reference used by the driving benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LidarPlaneFit:
    normal_cam: np.ndarray
    height_m: float
    candidate_count: int
    inlier_count: int
    inlier_rmse_m: float


def fit_lidar_road_plane(pts_cam: np.ndarray) -> LidarPlaneFit:
    """Fit RANSAC road plane n^T p + h = 0 (||n||=1, n_y < 0) to 3D LiDAR points in OpenCV cam coords."""
    roi = (
        np.all(np.isfinite(pts_cam), axis=-1)
        & (pts_cam[:, 2] >= 5.0)
        & (pts_cam[:, 2] <= 28.0)
        & (np.abs(pts_cam[:, 0]) <= 3.8)
        & (pts_cam[:, 1] >= 0.9)
        & (pts_cam[:, 1] <= 2.4)
    )
    cand = pts_cam[roi]
    rng = np.random.default_rng(0)
    m = cand.shape[0]
    if m < 3:
        raise ValueError("LiDAR frame has fewer than three candidate road points.")
    tri = rng.integers(0, m, size=(400, 3))
    v1 = cand[tri[:, 1]] - cand[tri[:, 0]]
    v2 = cand[tri[:, 2]] - cand[tri[:, 0]]
    nrm = np.cross(v1, v2)
    norms = np.linalg.norm(nrm, axis=-1, keepdims=True)
    ok = norms[:, 0] > 1e-5
    nrm = nrm[ok] / norms[ok]
    anc = cand[tri[ok, 0]]
    nrm[nrm[:, 1] > 0] *= -1.0
    keep = -nrm[:, 1] > 0.94  # Within ~20 deg of vertical
    nrm = nrm[keep]
    anc = anc[keep]
    if not len(nrm):
        raise ValueError("LiDAR frame has no near-horizontal plane candidates.")
    hs = -np.sum(nrm * anc, axis=-1)
    res = np.abs(nrm @ cand.T + hs[:, None])
    scores = np.sum(np.maximum(0.0, 1.0 - (res / 0.05) ** 2), axis=1)
    best_k = int(np.argmax(scores))
    inliers = res[best_k] < 0.06
    pts_in = cand[inliers]
    if len(pts_in) < 3:
        raise ValueError("LiDAR road plane has fewer than three inliers.")
    centroid = pts_in.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_in - centroid, full_matrices=False)
    n_ref = vt[-1]
    if n_ref[1] > 0:
        n_ref = -n_ref
    h_ref = -float(n_ref @ centroid)
    residuals = pts_in @ n_ref + h_ref
    return LidarPlaneFit(n_ref, h_ref, m, len(pts_in), float(np.sqrt(np.mean(residuals**2))))
