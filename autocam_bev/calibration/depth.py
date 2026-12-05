"""Shared MoGe-2 inference and metric point reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
import torch


@dataclass(frozen=True)
class AffineDepth:
    points: torch.Tensor
    normals: torch.Tensor
    mask: torch.Tensor
    metric_scale: torch.Tensor
    focal: torch.Tensor
    affine_shift: torch.Tensor
    aspect: float

    @property
    def normalized_focal_x(self) -> float:
        diagonal = (1.0 + self.aspect**2) ** 0.5
        return float((self.focal[0] / 2.0 * diagonal / self.aspect).item())


@dataclass(frozen=True)
class MetricDepth:
    points: np.ndarray
    normals: np.ndarray
    depth: np.ndarray
    valid: np.ndarray


def inference_size(width: int, height: int, maximum_width: int) -> tuple[int, int]:
    infer_w = min(maximum_width, width)
    infer_h = max(int(round(height * infer_w / width)), 64)
    return infer_w, infer_h


@torch.inference_mode()
def infer_affine_depth(
    model: torch.nn.Module,
    rgb: np.ndarray,
    device: torch.device,
    num_tokens: int,
    *,
    valid_pixels: np.ndarray | None = None,
    to_cpu: bool = False,
) -> AffineDepth:
    from moge.utils.geometry_torch import recover_focal_shift

    img = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)
    with warnings.catch_warnings(), torch.autocast(
        device_type=device.type, dtype=torch.float16,
        enabled=device.type == "cuda" and model.dtype != torch.float16,
    ):
        warnings.simplefilter("ignore")
        raw = model.forward(img, num_tokens=num_tokens)
    points = raw["points"].float()
    normals = raw["normal"].float()
    mask = raw["mask"].float() > 0.5
    scale = raw["metric_scale"].float()
    if to_cpu:
        points, normals, mask, scale = points.cpu(), normals.cpu(), mask.cpu(), scale.cpu()
    if valid_pixels is not None:
        mask = mask & torch.as_tensor(valid_pixels, device=mask.device)[None, ...]
    focal, shift = recover_focal_shift(points, mask)
    return AffineDepth(points, normals, mask, scale, focal, shift, rgb.shape[1] / rgb.shape[0])


@torch.inference_mode()
def reconstruct_metric_depth(affine: AffineDepth, hfov_deg: float) -> MetricDepth:
    """Reconstruct centered rays with the locked focal and metric depth scale."""
    try:
        import utils3d_moge as utils3d
    except ImportError:
        import utils3d

    aspect = affine.aspect
    diagonal = (1.0 + aspect**2) ** 0.5
    focal = torch.tensor(
        [aspect / diagonal / math.tan(math.radians(hfov_deg) / 2.0)],
        device=affine.points.device,
        dtype=affine.points.dtype,
    )
    fx = focal / 2.0 * diagonal / aspect
    fy = focal / 2.0 * diagonal
    half = torch.tensor(0.5, device=affine.points.device, dtype=affine.points.dtype)
    intrinsics = utils3d.pt.intrinsics_from_focal_center(fx, fy, half, half)

    free_depth = affine.points[..., 2] + affine.affine_shift[:, None, None]
    valid = affine.mask & (free_depth > 0)
    focal_ratio = (focal / torch.clamp(affine.focal, min=1e-4))[:, None, None]
    depth = free_depth * affine.metric_scale[:, None, None] * focal_ratio
    points = utils3d.pt.depth_map_to_point_map(depth, intrinsics=intrinsics)
    points = torch.where(valid[..., None], points, torch.inf)
    depth = torch.where(valid, depth, torch.inf)
    normals = torch.where(valid[..., None], affine.normals, torch.zeros_like(affine.normals))
    return MetricDepth(
        points[0].cpu().numpy().astype(np.float64),
        normals[0].cpu().numpy().astype(np.float64),
        depth[0].cpu().numpy().astype(np.float64),
        valid[0].cpu().numpy().astype(bool),
    )
