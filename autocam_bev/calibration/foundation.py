"""Lazy foundation model loading and AnyCalib ray-field inference."""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch

from ..camera_model import CameraIntrinsics, DistortionModel
from .types import CalibratorConfig


class FoundationModels:
    """Own the neural-model caches for one calibrator and device."""

    def __init__(self, device: str) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self._geocalib_models: Dict[str, torch.nn.Module] = {}
        self._anycalib_models: Dict[str, Optional[torch.nn.Module]] = {}
        self._moge_model: Optional[torch.nn.Module] = None

    def geocalib(self, weights: str) -> torch.nn.Module:
        if weights not in self._geocalib_models:
            if self.device.type == "cpu" and self._geocalib_models:
                import gc

                self._geocalib_models.clear()
                gc.collect()
            from geocalib import GeoCalib

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = GeoCalib(weights=weights).to(self.device)
                model.eval()
            self._geocalib_models[weights] = model
        return self._geocalib_models[weights]

    def anycalib(self, model_id: str, *, enabled: bool) -> Optional[torch.nn.Module]:
        if not enabled:
            return None
        if model_id not in self._anycalib_models:
            if self.device.type == "cpu" and self._anycalib_models:
                import gc

                self._anycalib_models.clear()
                gc.collect()
            try:
                from anycalib import AnyCalib

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = AnyCalib(model_id=model_id).to(self.device)
                    model.eval()
                self._anycalib_models[model_id] = model
            except Exception:
                self._anycalib_models[model_id] = None
        return self._anycalib_models[model_id]

    def moge(self, config: CalibratorConfig) -> torch.nn.Module:
        if self._moge_model is None:
            from moge.model.v2 import MoGeModel

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kwargs = {"revision": config.moge_revision} if config.moge_revision else {}
                model = MoGeModel.from_pretrained(config.moge_repo_id, **kwargs).to(self.device)
                model.eval()
            self._moge_model = model
        return self._moge_model

    def predict_uncropped_anycalib(
        self,
        frames_bgr: list[np.ndarray],
        cam_model: DistortionModel,
        cx_fixed: float,
        cy_fixed: float,
        known_k1: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Run AnyCalib (ICCV 2025) with uncropped aspect-preserving padding for panoramic/tall
        aspect ratios and fit either per-frame perspective rays or joint multi-frame Tikhonov F-theta.
        """
        model_id = "anycalib_pinhole" if cam_model == "pinhole" else "anycalib_gen"
        ac_model = self.anycalib(model_id, enabled=True)
        if ac_model is None or not frames_bgr:
            return None

        from anycalib.cameras import CameraFactory

        h, w = frames_bgr[0].shape[:2]
        ds_scale = min(896.0 / max(h, w, 1), 1.0)
        w_ds = max(int(round(w * ds_scale)), 64) if ds_scale < 1.0 else w
        h_ds = max(int(round(h * ds_scale)), 64) if ds_scale < 1.0 else h

        ar = h_ds / max(w_ds, 1)
        pad_t = pad_b = pad_l = pad_r = 0
        if ar < ac_model.AR_RANGE[0]:
            h_pad = int(math.ceil(w_ds * ac_model.AR_RANGE[0]))
            pad_t = (h_pad - h_ds) // 2
            pad_b = h_pad - h_ds - pad_t
        elif ar > ac_model.AR_RANGE[1]:
            w_pad = int(math.ceil(h_ds / ac_model.AR_RANGE[1]))
            pad_l = (w_pad - w_ds) // 2
            pad_r = w_pad - w_ds - pad_l

        batch_list = []
        for im in frames_bgr:
            if im.shape[:2] != (h_ds, w_ds):
                im = cv2.resize(im, (w_ds, h_ds), interpolation=cv2.INTER_AREA)
            if pad_t or pad_b or pad_l or pad_r:
                im = cv2.copyMakeBorder(im, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            batch_list.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0))
        batch_t = torch.stack(batch_list).to(self.device)

        hp, wp = batch_t.shape[-2:]
        target_ar = max(ac_model.AR_RANGE[0], min(hp / wp, ac_model.AR_RANGE[1]))
        target_size = ac_model.compute_target_size(ac_model.RESOLUTION, target_ar)
        im_r, scale_xy, shift_xy = ac_model.set_im_size(batch_t, target_size)

        with warnings.catch_warnings(), torch.inference_mode():
            warnings.simplefilter("ignore")
            feats = ac_model.backbone(im_r)
            ray_out = ac_model.head(ac_model.decoder(feats))
            b, _, ht, wt = im_r.shape
            rays_b = ray_out["rays"].permute(0, 2, 3, 1).reshape(b, ht * wt, 3)

            cam_pin = CameraFactory.create_from_id("simple_pinhole")
            grid_t = cam_pin.pixel_grid_coords(ht, wt, rays_b, 0.5).reshape(ht * wt, 2)
            grid_pad = (grid_t - shift_xy[None, :]) / scale_xy[None, :]
            u_orig_1 = (grid_pad[:, 0] - pad_l) * (w / float(w_ds))
            v_orig_1 = (grid_pad[:, 1] - pad_t) * (h / float(h_ds))
            grid_orig_1 = torch.stack([u_orig_1, v_orig_1], dim=-1)

            interior = (
                (u_orig_1 >= 0.025 * w)
                & (u_orig_1 <= 0.975 * w)
                & (v_orig_1 >= 0.035 * h)
                & (v_orig_1 <= 0.965 * h)
            )
            if int(interior.sum().item()) < 64:
                interior = (u_orig_1 >= 0.0) & (u_orig_1 <= float(w)) & (v_orig_1 >= 0.0) & (v_orig_1 <= float(h))

            if cam_model == "f_theta":
                uu_all = u_orig_1[interior].repeat(b).detach().cpu().numpy().astype(np.float64)
                vv_all = v_orig_1[interior].repeat(b).detach().cpu().numpy().astype(np.float64)
                rays_np = rays_b[:, interior, :].reshape(-1, 3).detach().cpu().numpy().astype(np.float64)

                r_px = np.hypot(uu_all - cx_fixed, vv_all - cy_fixed)
                r_xy = np.hypot(rays_np[:, 0], rays_np[:, 1])
                theta = np.arctan2(r_xy, rays_np[:, 2])
                keep_th = theta >= 0.035
                th_k = theta[keep_th]
                rp_k = r_px[keep_th]
                if len(th_k) < 32:
                    return None

                if known_k1 is not None:
                    eff_th = th_k * (1.0 + float(known_k1) * (th_k ** 2))
                    fx_ft = float(np.sum(eff_th * rp_k) / max(float(np.sum(eff_th * eff_th)), 1e-9))
                    k1_ft = float(known_k1)
                else:
                    # Closed-form Tikhonov-regularized Kannala-Brandt / F-theta fit:
                    # r_px = b0 * theta + b1 * theta^3 (prevents focal <-> cubic k1 collinearity)
                    t1 = th_k
                    t3 = th_k ** 3
                    a11 = float(np.sum(t1 * t1))
                    a12 = float(np.sum(t1 * t3))
                    a22 = float(np.sum(t3 * t3))
                    lam_ridge = 2.5 * a22
                    mat = np.array([[a11, a12], [a12, a22 + lam_ridge]], dtype=np.float64)
                    rhs = np.array([float(np.sum(t1 * rp_k)), float(np.sum(t3 * rp_k))], dtype=np.float64)
                    b0, b1 = np.linalg.solve(mat, rhs)
                    fx_ft = float(max(b0, 40.0))
                    k1_ft = float(np.clip(b1 / max(b0, 1e-6), -0.04, 0.04))

                intr_ft = CameraIntrinsics(w, h, fx_ft, fx_ft, cx_fixed, cy_fixed, "f_theta", k1=k1_ft)
                return {
                    "fx_ft": fx_ft,
                    "k1_ft": k1_ft,
                    "hfov_deg": intr_ft.hfov_deg,
                    "per_frame_hfov_deg": [intr_ft.hfov_deg] * b,
                }

            cxcy_t = torch.tensor([cx_fixed, cy_fixed], dtype=grid_orig_1.dtype, device=self.device)
            go_val = grid_orig_1[interior]
            hfovs: list[float] = []
            fxs: list[float] = []
            for bi in range(b):
                rays_val = rays_b[bi, interior, :]
                intr0, info = cam_pin.fit(go_val, rays_val, cxcy_t)
                if int(info) == 0 and bool(intr0.isfinite().all()):
                    intr_opt, c0, c1, _ = ac_model.calibrator.optimizer(
                        cam_pin, intr0, go_val, rays_val, None, True
                    )
                    intr_use = intr_opt if float(c1) < float(c0) else intr0
                    fx_i = max(float(intr_use[0].detach().cpu().item()), 40.0)
                else:
                    fx_i = float(w)
                fxs.append(fx_i)
                hfovs.append(math.degrees(2.0 * math.atan(w / (2.0 * fx_i))))

            return {
                "fx_list": fxs,
                "per_frame_hfov_deg": hfovs,
                "hfov_deg": float(np.median(hfovs)),
            }
