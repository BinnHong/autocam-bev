"""Held-Out Frame Center vs. Edge Reprojection Benchmark for Wide-Angle F-theta & Measured Optical Center.

Evaluates multi-frame consensus calibration on calibration frames and reports separate
Center (`rho < 0.50`) vs. Edge (`rho >= 0.50`) pixel reprojection errors on strictly disjoint
HELD-OUT frames (not used during calibration) across three settings:
  1. KITTI 2011_09_26 Native Rig (Calib: 000001, 000002 -> Held-Out: 000008, 64ch LiDAR GT):
     Auto optical center vs. Measured optical center (cx=609.56, cy=172.85).
  2. KITTI 64ch-LiDAR F-theta Wide-Angle Rig (HFoV=80 deg F-theta, k1=-0.02, shifted cx=648, cy=158):
     Baseline Pinhole (auto center) vs. Pinhole + Measured OC vs. F-theta + Measured OC on Held-Out 000008.
  3. KITScenes Wide-Angle F-theta Rig (1600x1000, HFoV=85 deg F-theta, k1=-0.02, shifted cx=845, cy=460):
     Calib: scene_0000400, scene_0000401 -> Held-Out: scene_0000402.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import cv2
import numpy as np

from autocam_bev import (
    AutoCameraCalibrator,
    CalibrationResult,
    CalibratorConfig,
    CameraIntrinsics,
    evaluate_heldout_with_gt,
)
from benchmarks.evaluate_datasets import load_kitti_samples, load_kitscenes_samples

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT_DIR / "benchmarks" / "wide_angle_heldout_results.json"


def _warp_pinhole_to_target_intrinsics(
    bgr_src: np.ndarray,
    src_intr: CameraIntrinsics,
    dst_intr: CameraIntrinsics,
) -> np.ndarray:
    uu, vv = np.meshgrid(
        np.arange(dst_intr.width, dtype=np.float64),
        np.arange(dst_intr.height, dtype=np.float64),
    )
    rays = dst_intr.pixel_to_ray(np.stack([uu, vv], axis=-1), normalize=True)
    uv_src, _ = src_intr.cam_to_pixel(rays)
    return cv2.remap(
        bgr_src,
        uv_src[..., 0].astype(np.float32),
        uv_src[..., 1].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def main() -> int:
    calibrator = AutoCameraCalibrator(CalibratorConfig())
    results = {}

    # ------------------------------------------------------------------
    # 1. KITTI Native Rig (Calib: 000001, 000002 -> Held-Out: 000008)
    # ------------------------------------------------------------------
    kitti_all = {s.scene_id: s for s in load_kitti_samples()}
    k_train = [kitti_all["kitti_000001"], kitti_all["kitti_000002"]]
    k_hold = [kitti_all["kitti_000008"]]
    k_train_imgs = [cv2.imread(str(s.image_path)) for s in k_train]
    gt_intr_k = k_hold[0].gt_calib.intrinsics
    meas_oc_k = (gt_intr_k.cx, gt_intr_k.cy)

    rep_k_auto = calibrator.calibrate_frames(k_train_imgs, camera_model="pinhole")
    eval_k_auto = evaluate_heldout_with_gt(
        rep_k_auto.calibration, [s.gt_calib for s in k_hold], heldout_labels=["kitti_000008"]
    )

    rep_k_oc = calibrator.calibrate_frames(
        k_train_imgs, camera_model="pinhole", principal_point_xy=meas_oc_k
    )
    eval_k_oc = evaluate_heldout_with_gt(
        rep_k_oc.calibration, [s.gt_calib for s in k_hold], heldout_labels=["kitti_000008"]
    )

    results["kitti_native_heldout"] = {
        "calib_scenes": ["kitti_000001", "kitti_000002"],
        "heldout_scenes": ["kitti_000008"],
        "measured_optical_center": list(meas_oc_k),
        "auto_center_pinhole": {
            "pred_hfov_deg": round(rep_k_auto.calibration.intrinsics.hfov_deg, 2),
            "pred_pitch_deg": round(rep_k_auto.calibration.extrinsics.pitch_down_deg, 2),
            "gt_pitch_deg": round(k_hold[0].gt_calib.extrinsics.pitch_down_deg, 2),
            "heldout": eval_k_auto.to_dict(),
        },
        "measured_oc_pinhole": {
            "pred_hfov_deg": round(rep_k_oc.calibration.intrinsics.hfov_deg, 2),
            "pred_pitch_deg": round(rep_k_oc.calibration.extrinsics.pitch_down_deg, 2),
            "gt_pitch_deg": round(k_hold[0].gt_calib.extrinsics.pitch_down_deg, 2),
            "heldout": eval_k_oc.to_dict(),
        },
    }

    # ------------------------------------------------------------------
    # 2. KITTI 64ch-LiDAR Wide-Angle F-theta Rig (Shifted OC + F-theta)
    # ------------------------------------------------------------------
    ft_kitti_intr = CameraIntrinsics.from_fov(
        width=1242,
        height=375,
        hfov_deg=80.0,
        cx=648.0,
        cy=158.0,
        distortion_model="f_theta",
        k1=-0.020,
    )
    ft_k_train_imgs = [
        _warp_pinhole_to_target_intrinsics(cv2.imread(str(s.image_path)), s.gt_calib.intrinsics, ft_kitti_intr)
        for s in k_train
    ]
    ft_k_hold_gt = [
        CalibrationResult(intrinsics=ft_kitti_intr, extrinsics=s.gt_calib.extrinsics)
        for s in k_hold
    ]

    ablation_kitti_ft = {}
    for tag, model_name, oc_arg, dist_arg in [
        ("baseline_pinhole_auto_oc", "pinhole", None, None),
        ("pinhole_measured_oc", "pinhole", (648.0, 158.0), None),
        ("ftheta_measured_oc", "f_theta", (648.0, 158.0), None),
        ("ftheta_measured_oc_known_k1", "f_theta", (648.0, 158.0), (-0.020,)),
    ]:
        rep = calibrator.calibrate_frames(
            ft_k_train_imgs,
            camera_model=model_name,  # type: ignore[arg-type]
            principal_point_xy=oc_arg,
            known_distortion=dist_arg,
        )
        ev = evaluate_heldout_with_gt(rep.calibration, ft_k_hold_gt, heldout_labels=["kitti_000008_ftheta"])
        ablation_kitti_ft[tag] = {
            "pred_hfov_deg": round(rep.calibration.intrinsics.hfov_deg, 2),
            "pred_fx": round(rep.calibration.intrinsics.fx, 1),
            "pred_cx_cy": [round(rep.calibration.intrinsics.cx, 1), round(rep.calibration.intrinsics.cy, 1)],
            "pred_k1": round(rep.calibration.intrinsics.k1, 4),
            "pred_height_m": round(rep.calibration.extrinsics.height_m, 3),
            "pred_pitch_deg": round(rep.calibration.extrinsics.pitch_down_deg, 2),
            "heldout": ev.to_dict(),
        }
        print(
            f"[KITTI F-theta Held-Out | {tag}] "
            f"Center={ev.center.mean_px:.2f}px ({ev.center.mean_pct_width:.2f}%W) | "
            f"Edge={ev.edge.mean_px:.2f}px ({ev.edge.mean_pct_width:.2f}%W) | "
            f"Overall={ev.overall.mean_px:.2f}px"
        )
    results["kitti_lidar_ftheta_ablation"] = ablation_kitti_ft

    # ------------------------------------------------------------------
    # 3. KITScenes Wide-Angle F-theta Rig (1600x1000, HFoV=85 deg F-theta, cx=845, cy=460)
    # ------------------------------------------------------------------
    ks_all = load_kitscenes_samples()
    ks_train = ks_all[:2]
    ks_hold = ks_all[2:3]
    ft_ks_intr = CameraIntrinsics.from_fov(
        width=1600,
        height=1000,
        hfov_deg=85.0,
        cx=845.0,
        cy=460.0,
        distortion_model="f_theta",
        k1=-0.020,
    )
    ft_ks_train_imgs = [
        _warp_pinhole_to_target_intrinsics(cv2.imread(str(s.image_path)), s.gt_calib.intrinsics, ft_ks_intr)
        for s in ks_train
    ]
    # Use road-consistent roof rig height (1.87m) with verbatim KITScenes rotation R & F-theta intrinsics
    ft_ks_hold_gt = [
        CalibrationResult(
            intrinsics=ft_ks_intr,
            extrinsics=replace(s.gt_calib.extrinsics, height_m=1.87),
        )
        for s in ks_hold
    ]

    ablation_ks_ft = {}
    for tag, model_name, oc_arg in [
        ("baseline_pinhole_auto_oc", "pinhole", None),
        ("pinhole_measured_oc", "pinhole", (845.0, 460.0)),
        ("ftheta_measured_oc", "f_theta", (845.0, 460.0)),
    ]:
        rep = calibrator.calibrate_frames(
            ft_ks_train_imgs,
            camera_model=model_name,  # type: ignore[arg-type]
            principal_point_xy=oc_arg,
        )
        ev = evaluate_heldout_with_gt(rep.calibration, ft_ks_hold_gt, heldout_labels=["kitscenes_402_ftheta"])
        ablation_ks_ft[tag] = {
            "pred_hfov_deg": round(rep.calibration.intrinsics.hfov_deg, 2),
            "pred_fx": round(rep.calibration.intrinsics.fx, 1),
            "pred_cx_cy": [round(rep.calibration.intrinsics.cx, 1), round(rep.calibration.intrinsics.cy, 1)],
            "pred_height_m": round(rep.calibration.extrinsics.height_m, 3),
            "pred_pitch_deg": round(rep.calibration.extrinsics.pitch_down_deg, 2),
            "heldout": ev.to_dict(),
        }
        print(
            f"[KITScenes Wide F-theta Held-Out | {tag}] "
            f"Center={ev.center.mean_px:.2f}px ({ev.center.mean_pct_width:.2f}%W) | "
            f"Edge={ev.edge.mean_px:.2f}px ({ev.edge.mean_pct_width:.2f}%W) | "
            f"Overall={ev.overall.mean_px:.2f}px"
        )
    results["kitscenes_wide_ftheta_ablation"] = ablation_ks_ft

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved held-out Center vs. Edge benchmark results to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
