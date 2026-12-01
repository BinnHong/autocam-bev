"""Quantitative Calibration Accuracy & Hardware Latency Benchmark across 4 Real-World AV Datasets.

Evaluates AutoCam-BEV zero-shot single-image calibration against surveyed Ground-Truth
camera intrinsics (K, FoV) and extrinsics (height h_cam, Pitch, Roll, Yaw, BEV trajectory
pixel reprojection error) on 12 real autonomous driving scenes across 4 camera rigs:
  1. Cityscapes (4 German cities: Aachen, Cologne, Dusseldorf, Hamburg — 2048x1024, HFoV ~48.6 deg)
  2. nuScenes v1.0-mini (Singapore urban CAM_FRONT — 1600x900, HFoV ~64.6 deg)
  3. KITTI Vision Benchmark (4 Karlsruhe scenes: 000000, 000001, 000002, 000008 — 1242x375, HFoV ~81.5 deg)
  4. KITScenes-LongTail (3 Karlsruhe/TUM scenes with real expert BEV trajectories — 1920x1244, HFoV ~87.2 deg)

Also profiles warm stage-by-stage CPU/GPU execution latency across Fast / Balanced / High-Precision
operating presets and per-frame trajectory overlay throughput (FPS).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import pickle
import platform
import subprocess
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from autocam_bev.camera_model import (
    CalibrationResult,
    CameraExtrinsics,
    CameraIntrinsics,
)
from autocam_bev.calibrator import AutoCameraCalibrator, CalibratorConfig
from autocam_bev.overlay import render_trajectory_overlay
from autocam_bev.trajectory import Trajectory2D, make_demo_alpamayo_trajectories


ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "third_party" / "benchmark_cache"
OUT_JSON = ROOT_DIR / "benchmarks" / "benchmark_results.json"
OUT_VIS = ROOT_DIR / "outputs" / "benchmark_gt_vs_pred.jpg"


@dataclass
class GroundTruthSample:
    dataset: str
    scene_id: str
    image_path: Path
    gt_calib: CalibrationResult
    eval_trajectory_xy: np.ndarray  # (N, 2) in ISO-8855 [X_fwd, Y_left]


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, str(dest))
    return dest


def _fit_lidar_ground_plane_cam(pts_cam: np.ndarray) -> Tuple[np.ndarray, float]:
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
    hs = -np.sum(nrm * anc, axis=-1)
    res = np.abs(nrm @ cand.T + hs[:, None])
    scores = np.sum(np.maximum(0.0, 1.0 - (res / 0.05) ** 2), axis=1)
    best_k = int(np.argmax(scores))
    inliers = res[best_k] < 0.06
    pts_in = cand[inliers]
    centroid = pts_in.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_in - centroid, full_matrices=False)
    n_ref = vt[-1]
    if n_ref[1] > 0:
        n_ref = -n_ref
    h_ref = -float(n_ref @ centroid)
    return n_ref, h_ref


def _default_eval_traj(lon_offset_m: float) -> np.ndarray:
    """Standard 25-point ego centerline trajectory from X = lon+4m to lon+34m."""
    xs = np.linspace(lon_offset_m + 4.0, lon_offset_m + 34.0, 25)
    ys = np.zeros_like(xs)
    return np.column_stack([xs, ys])


def load_cityscapes_samples() -> List[GroundTruthSample]:
    base = "https://raw.githubusercontent.com/sakaridis/fog_simulation-SFSU_synthetic/master/data/demos"
    stems = [
        "aachen_000001_000019",
        "cologne_000088_000019",
        "dusseldorf_000020_000019",
        "hamburg_000000_046078",
    ]
    out: List[GroundTruthSample] = []
    for s in stems:
        img_p = _download(f"{base}/leftImg8bit/{s}_leftImg8bit.png", CACHE_DIR / "cityscapes" / f"{s}.png")
        cam_p = _download(f"{base}/camera/{s}_camera.json", CACHE_DIR / "cityscapes" / f"{s}_camera.json")
        meta = json.loads(cam_p.read_text())
        intr_d = meta["intrinsic"]
        extr_d = meta["extrinsic"]
        intr = CameraIntrinsics(
            width=2048,
            height=1024,
            fx=float(intr_d["fx"]),
            fy=float(intr_d["fy"]),
            cx=float(intr_d["u0"]),
            cy=float(intr_d["v0"]),
        )
        extr = CameraExtrinsics(
            height_m=float(extr_d["z"]),
            lateral_offset_m=float(extr_d["y"]),
            longitudinal_offset_m=float(extr_d["x"]),
            pitch_down_deg=math.degrees(float(extr_d["pitch"])),
            roll_deg=math.degrees(float(extr_d["roll"])),
            yaw_left_deg=math.degrees(float(extr_d["yaw"])),
        )
        out.append(
            GroundTruthSample(
                dataset="Cityscapes",
                scene_id=s.split("_")[0].title(),
                image_path=img_p,
                gt_calib=CalibrationResult(intrinsics=intr, extrinsics=extr),
                eval_trajectory_xy=_default_eval_traj(extr.longitudinal_offset_m),
            )
        )
    return out


def load_nuscenes_samples() -> List[GroundTruthSample]:
    base = "https://raw.githubusercontent.com/open-mmlab/mmdetection3d/main/demo/data/nuscenes"
    img_name = "n015-2018-07-24-11-22-45+0800__CAM_FRONT__1532402927612460.jpg"
    img_p = _download(
        f"{base}/{img_name.replace('+', '%2B')}",
        CACHE_DIR / "nuscenes" / img_name,
    )
    pkl_p = _download(
        f"{base}/n015-2018-07-24-11-22-45%2B0800.pkl",
        CACHE_DIR / "nuscenes" / "info.pkl",
    )
    info = pickle.loads(pkl_p.read_bytes())["data_list"][0]["images"]["CAM_FRONT"]
    K = np.asarray(info["cam2img"], dtype=np.float64)
    cam2ego = np.asarray(info["cam2ego"], dtype=np.float64)
    R_ego_to_cam = cam2ego[:3, :3].T
    t_cam_in_ego = cam2ego[:3, 3]

    intr = CameraIntrinsics(
        width=1600,
        height=900,
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
    )
    up_cam = R_ego_to_cam[:, 2]
    extr = CameraExtrinsics.from_up_and_yaw(
        up_in_cam=up_cam,
        height_m=float(t_cam_in_ego[2]),
        yaw_left_deg=0.0,
        lateral_offset_m=float(t_cam_in_ego[1]),
        longitudinal_offset_m=float(t_cam_in_ego[0]),
    )
    # Recover exact yaw from R_ego_to_cam forward column
    calib_tmp = CalibrationResult(intrinsics=intr, extrinsics=extr)
    d_fwd = R_ego_to_cam[:, 0]
    uv_vp, _ = intr.cam_to_pixel(d_fwd)
    extr.yaw_left_deg = calib_tmp.yaw_from_vanishing_point_uv((float(uv_vp[0]), float(uv_vp[1])))

    return [
        GroundTruthSample(
            dataset="nuScenes",
            scene_id="n015-CAM_FRONT",
            image_path=img_p,
            gt_calib=CalibrationResult(intrinsics=intr, extrinsics=extr),
            eval_trajectory_xy=_default_eval_traj(extr.longitudinal_offset_m),
        )
    ]


def _parse_kitti_calib(text: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    vals: Dict[str, np.ndarray] = {}
    for line in text.strip().splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        nums = [float(x) for x in rest.strip().split()]
        if nums:
            vals[k.strip()] = np.asarray(nums, dtype=np.float64)
    P2 = vals["P2"].reshape(3, 4)
    R0 = np.eye(4)
    r0_key = "R0_rect" if "R0_rect" in vals else "R_rect_00"
    R0[:3, :3] = vals[r0_key].reshape(3, 3)
    Tr = np.eye(4)
    tr_key = "Tr_velo_to_cam" if "Tr_velo_to_cam" in vals else "Tr_velo_cam"
    Tr[:3, :4] = vals[tr_key].reshape(3, 4)
    return P2, R0, Tr


def load_kitti_samples() -> List[GroundTruthSample]:
    sources = [
        (
            "000000",
            "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training/image_2/000000.png",
            "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training/calib/000000.txt",
            "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training/velodyne/000000.bin",
        ),
        (
            "000001",
            "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training/image_2/000001.png",
            "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training/calib/000001.txt",
            "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training/velodyne/000001.bin",
        ),
        (
            "000002",
            "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training/image_2/000002.png",
            "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training/calib/000002.txt",
            "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training/velodyne/000002.bin",
        ),
        (
            "000008",
            "https://raw.githubusercontent.com/open-mmlab/mmdetection3d/main/demo/data/kitti/000008.png",
            "https://raw.githubusercontent.com/open-mmlab/mmdetection3d/main/demo/data/kitti/000008.pkl",
            "https://raw.githubusercontent.com/open-mmlab/mmdetection3d/main/demo/data/kitti/000008.bin",
        ),
    ]
    out: List[GroundTruthSample] = []
    for sid, u_img, u_cal, u_vel in sources:
        img_p = _download(u_img, CACHE_DIR / "kitti" / f"{sid}.png")
        ext = ".pkl" if u_cal.endswith(".pkl") else ".txt"
        cal_p = _download(u_cal, CACHE_DIR / "kitti" / f"{sid}{ext}")
        vel_p = _download(u_vel, CACHE_DIR / "kitti" / f"{sid}.bin")

        bgr = cv2.imread(str(img_p))
        h, w = bgr.shape[:2]
        velo = np.fromfile(str(vel_p), dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        velo_h = np.hstack([velo, np.ones((velo.shape[0], 1))])

        if ext == ".pkl":
            cam_d = pickle.loads(cal_p.read_bytes())["data_list"][0]["images"]["CAM2"]
            P2 = np.asarray(cam_d["cam2img"], dtype=np.float64)[:3, :4]
            l2c = np.asarray(cam_d["lidar2cam"], dtype=np.float64)
            K = P2[:, :3]
            t_rect2 = np.linalg.inv(K) @ P2[:, 3]
            pts_cam2 = (l2c @ velo_h.T).T[:, :3] + t_rect2[None, :]
            rot_velo_to_cam = l2c[:3, :3]
        else:
            P2, R0, Tr = _parse_kitti_calib(cal_p.read_text())
            K = P2[:, :3]
            t_rect2 = np.linalg.inv(K) @ P2[:, 3]
            pts_cam0 = (R0 @ Tr @ velo_h.T).T[:, :3]
            pts_cam2 = pts_cam0 + t_rect2[None, :]
            rot_velo_to_cam = R0[:3, :3] @ Tr[:3, :3]

        up_cam2, h_gt = _fit_lidar_ground_plane_cam(pts_cam2)
        intr = CameraIntrinsics(
            width=w,
            height=h,
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
        )
        extr = CameraExtrinsics.from_up_and_yaw(
            up_in_cam=up_cam2,
            height_m=h_gt,
            yaw_left_deg=0.0,
            lateral_offset_m=0.06,  # Left color camera P2 is 6cm left of reference cam0
            longitudinal_offset_m=1.50,
        )
        # Forward vehicle direction (+X_velo) in rectified cam2 frame
        fwd_cam = rot_velo_to_cam @ np.array([1.0, 0.0, 0.0])
        fwd_cam = fwd_cam - float(fwd_cam @ up_cam2) * up_cam2
        uv_vp, _ = intr.cam_to_pixel(fwd_cam)
        calib_tmp = CalibrationResult(intrinsics=intr, extrinsics=extr)
        extr.yaw_left_deg = calib_tmp.yaw_from_vanishing_point_uv((float(uv_vp[0]), float(uv_vp[1])))

        out.append(
            GroundTruthSample(
                dataset="KITTI",
                scene_id=f"kitti_{sid}",
                image_path=img_p,
                gt_calib=CalibrationResult(intrinsics=intr, extrinsics=extr),
                eval_trajectory_xy=_default_eval_traj(extr.longitudinal_offset_m),
            )
        )
    return out


def load_kitscenes_samples() -> List[GroundTruthSample]:
    meta_p = Path(hf_hub_download("Voxel51/KITScenes-LongTail", "metadata.json", repo_type="dataset"))
    samps_p = Path(hf_hub_download("Voxel51/KITScenes-LongTail", "samples.json", repo_type="dataset"))
    meta = json.loads(meta_p.read_text())
    samps = json.loads(samps_p.read_text())["samples"]

    cam_p = meta["info"]["camera_parameters"]["front"]
    K_nat = np.asarray(cam_p["K"], dtype=np.float64)
    R = np.asarray(cam_p["R"], dtype=np.float64)
    t = np.asarray(cam_p["t"], dtype=np.float64)

    # Verified native frame size (3504 x 2272) -> video size (1920 x 1244)
    w_vid, h_vid = 1920, 1244
    sx, sy = w_vid / 3504.0, h_vid / 2272.0
    intr = CameraIntrinsics(
        width=w_vid,
        height=h_vid,
        fx=float(K_nat[0, 0] * sx),
        fy=float(K_nat[1, 1] * sy),
        cx=float(K_nat[0, 2] * sx),
        cy=float(K_nat[1, 2] * sy),
    )
    # In KITScenes, ego origin has ground at z = -1.6m; shift origin vertically by -1.6m onto ground Z=0!
    t_cam_in_lidar = -R.T @ t
    h_gt = float(1.60 + t_cam_in_lidar[2])
    up_cam = R[:, 2]
    extr = CameraExtrinsics.from_up_and_yaw(
        up_in_cam=up_cam,
        height_m=h_gt,
        yaw_left_deg=0.0,
        lateral_offset_m=float(t_cam_in_lidar[1]),
        longitudinal_offset_m=float(t_cam_in_lidar[0]),
    )
    calib_tmp = CalibrationResult(intrinsics=intr, extrinsics=extr)
    uv_vp, _ = intr.cam_to_pixel(R[:, 0])
    extr.yaw_left_deg = calib_tmp.yaw_from_vanishing_point_uv((float(uv_vp[0]), float(uv_vp[1])))

    front_train = [
        s for s in samps
        if s.get("camera") == "front" and len(s.get("trajectory_bev", {}).get("expert_like", [])) > 0
    ]
    out: List[GroundTruthSample] = []
    for s in front_train:
        mp4_rel = s["filepath"]
        mp4_local = Path(hf_hub_download("Voxel51/KITScenes-LongTail", mp4_rel, repo_type="dataset"))
        now_frame = int(s.get("now_frame", 21))
        img_out = CACHE_DIR / "kitscenes" / f"scenario_{s['scenario_id']}_f{now_frame}.png"
        img_out.parent.mkdir(parents=True, exist_ok=True)
        if not img_out.exists():
            cap = cv2.VideoCapture(str(mp4_local))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(now_frame - 1, 0))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                continue
            cv2.imwrite(str(img_out), frame)

        traj_xy = np.asarray(s["trajectory_bev"]["expert_like"], dtype=np.float64)
        # Keep waypoints in reliable visible range X >= 3.0m
        traj_xy = traj_xy[traj_xy[:, 0] >= 3.0]
        out.append(
            GroundTruthSample(
                dataset="KITScenes",
                scene_id=f"scene_{s['scenario_id']}",
                image_path=img_out,
                gt_calib=CalibrationResult(
                    intrinsics=intr,
                    extrinsics=CameraExtrinsics(**asdict(extr)),
                ),
                eval_trajectory_xy=traj_xy,
            )
        )
    return out


def compute_traj_reproj_error(
    gt_calib: CalibrationResult,
    pred_calib: CalibrationResult,
    traj_xy: np.ndarray,
) -> Tuple[float, float]:
    """Compute mean pixel error and % image-width error when projecting 2D BEV trajectory."""
    # Match trajectory reference longitudinal origin (since t_x is vehicle-reference convention, not visual)
    eval_pred = CalibrationResult(
        intrinsics=pred_calib.intrinsics,
        extrinsics=CameraExtrinsics(
            height_m=pred_calib.extrinsics.height_m,
            lateral_offset_m=pred_calib.extrinsics.lateral_offset_m,
            longitudinal_offset_m=gt_calib.extrinsics.longitudinal_offset_m,
            pitch_down_deg=pred_calib.extrinsics.pitch_down_deg,
            roll_deg=pred_calib.extrinsics.roll_deg,
            yaw_left_deg=pred_calib.extrinsics.yaw_left_deg,
        ),
    )
    uv_gt, _, val_gt = gt_calib.project_bev_xy_to_image(traj_xy, z_ego=0.0, min_depth_m=2.0)
    uv_pr, _, val_pr = eval_pred.project_bev_xy_to_image(traj_xy, z_ego=0.0, min_depth_m=2.0)
    w, h = gt_calib.intrinsics.width, gt_calib.intrinsics.height
    in_frame = (
        val_gt
        & val_pr
        & (uv_gt[:, 0] >= 0)
        & (uv_gt[:, 0] < w)
        & (uv_gt[:, 1] >= 0)
        & (uv_gt[:, 1] < h)
    )
    if np.count_nonzero(in_frame) == 0:
        return float("nan"), float("nan")
    dists = np.linalg.norm(uv_gt[in_frame] - uv_pr[in_frame], axis=-1)
    mean_px = float(np.mean(dists))
    pct_w = mean_px / w * 100.0
    return mean_px, pct_w


def get_hardware_specs() -> Dict[str, Any]:
    cpu_model = platform.processor() or "Unknown CPU"
    try:
        lscpu = subprocess.check_output(["lscpu"], text=True)
        for line in lscpu.splitlines():
            if "Model name:" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    mem_gib = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_gib = round(int(line.split()[1]) / (1024 * 1024), 2)
                break
    except Exception:
        pass
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_model": cpu_model,
        "logical_cpus": int(torch.get_num_threads()) if not hasattr(subprocess, "os") else int(subprocess.os.cpu_count() or 1),
        "torch_threads": int(torch.get_num_threads()),
        "ram_gib": mem_gib,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU-only execution)",
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
    }


def profile_latency() -> Dict[str, Any]:
    sample_img = cv2.imread(str(ROOT_DIR / "samples" / "highway_dashcam.jpg"))
    presets = [
        ("Fast", 512, 600, False),
        ("Balanced (Default)", 640, 1200, True),
        ("High-Precision", 800, 1800, True),
    ]
    results: Dict[str, Any] = {}
    for label, inf_w, n_tok, use_ac in presets:
        cal = AutoCameraCalibrator(
            CalibratorConfig(moge_infer_width=inf_w, moge_num_tokens=n_tok, use_anycalib=use_ac)
        )
        # Warmup run (loads weights & JIT caches)
        art = cal.calibrate(sample_img, return_artifacts=True)
        runs = []
        for _ in range(2):
            res = cal.calibrate(sample_img, return_artifacts=False)
            runs.append(res.diagnostics.timing_ms)

        keys = [
            "geocalib_ms",
            "anycalib_ms",
            "moge_forward_ms",
            "road_plane_ransac_ms",
            "lane_vp_bev_ms",
            "total_ms",
        ]
        summary = {
            k: round(float(np.mean([r.get(k, 0.0) for r in runs])), 1)
            for k in keys
        }
        summary["total_std_ms"] = round(float(np.std([r["total_ms"] for r in runs])), 1)
        summary["moge_infer_width"] = inf_w
        summary["moge_num_tokens"] = n_tok
        summary["use_anycalib"] = use_ac
        results[label] = summary
        del cal
        import gc

        gc.collect()

    # Profile Stage 4 per-frame projection & overlay rendering speed (post-calibration steady state!)
    cal_default = AutoCameraCalibrator(CalibratorConfig())
    art = cal_default.calibrate(sample_img, return_artifacts=True)
    trajs = make_demo_alpamayo_trajectories("straight")
    xy_64 = trajs[0].xy

    t0 = time.perf_counter()
    for _ in range(500):
        art.result.project_bev_xy_to_image(xy_64, z_ego=0.0)
    proj_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

    t1 = time.perf_counter()
    for _ in range(20):
        render_trajectory_overlay(sample_img, art.result, trajs, draw_ground_grid=False, scene_depth_m=None)
    render_light_ms = (time.perf_counter() - t1) * 1000.0 / 20.0

    t2 = time.perf_counter()
    for _ in range(10):
        render_trajectory_overlay(sample_img, art.result, trajs, draw_ground_grid=True, scene_depth_m=art.depth_map_m)
    render_full_ms = (time.perf_counter() - t2) * 1000.0 / 10.0

    results["per_frame_steady_state"] = {
        "pure_64pt_projection_ms": round(proj_ms, 4),
        "pure_64pt_projection_fps": round(1000.0 / max(proj_ms, 1e-6), 0),
        "ar_carpet_overlay_ms": round(render_light_ms, 2),
        "ar_carpet_overlay_fps": round(1000.0 / max(render_light_ms, 1e-6), 1),
        "ar_carpet_plus_grid_and_3d_occlusion_ms": round(render_full_ms, 2),
        "ar_carpet_plus_grid_and_3d_occlusion_fps": round(1000.0 / max(render_full_ms, 1e-6), 1),
    }
    return results


def render_gt_vs_pred_panel(
    samples_and_preds: List[Tuple[GroundTruthSample, CalibrationResult]]
) -> None:
    """Render a 2x2 visual comparison of Ground-Truth Trajectory (Gold Dashed) vs AutoCam-BEV (Green Carpet)
    across 1 representative scene from each of the 4 datasets!
    """
    picked: Dict[str, Tuple[GroundTruthSample, CalibrationResult]] = {}
    for s, p in samples_and_preds:
        if s.dataset not in picked:
            picked[s.dataset] = (s, p)

    tiles = []
    target_w, target_h = 640, 360
    for ds_name in ["Cityscapes", "nuScenes", "KITTI", "KITScenes"]:
        if ds_name not in picked:
            continue
        s, pred = picked[ds_name]
        bgr = cv2.imread(str(s.image_path))
        eval_pred = CalibrationResult(
            intrinsics=pred.intrinsics,
            extrinsics=CameraExtrinsics(
                height_m=pred.extrinsics.height_m,
                lateral_offset_m=pred.extrinsics.lateral_offset_m,
                longitudinal_offset_m=s.gt_calib.extrinsics.longitudinal_offset_m,
                pitch_down_deg=pred.extrinsics.pitch_down_deg,
                roll_deg=pred.extrinsics.roll_deg,
                yaw_left_deg=pred.extrinsics.yaw_left_deg,
            ),
        )
        traj = Trajectory2D(xy=s.eval_trajectory_xy, label="Ego BEV")
        vis = render_trajectory_overlay(
            bgr,
            eval_pred,
            [traj],
            draw_ground_grid=False,
            draw_horizon_and_vp=True,
            draw_hud=False,
        )
        # Overlay Ground-Truth left/right/center trajectory lines in bright Gold/White for direct visual comparison!
        left_gt, right_gt = traj.densify(0.35).corridor_boundaries()
        for pts_xy, thick in [(traj.densify(0.35).xy, 3), (left_gt, 2), (right_gt, 2)]:
            uv_gt, _, val_gt = s.gt_calib.project_bev_xy_to_image(pts_xy, z_ego=0.0, min_depth_m=1.5)
            uv_valid = np.round(uv_gt[val_gt]).astype(np.int32)
            for i in range(0, len(uv_valid) - 1, 2):
                cv2.line(vis, tuple(uv_valid[i]), tuple(uv_valid[i + 1]), (0, 215, 255), thick, cv2.LINE_AA)

        tile = cv2.resize(vis, (target_w, target_h), interpolation=cv2.INTER_AREA)
        err_px, err_pct = compute_traj_reproj_error(s.gt_calib, pred, s.eval_trajectory_xy)
        hdr = (
            f"{ds_name} ({s.scene_id}) | HFoV GT {s.gt_calib.intrinsics.hfov_deg:.1f} vs Pred {pred.intrinsics.hfov_deg:.1f} deg"
        )
        sub = (
            f"h_cam GT {s.gt_calib.extrinsics.height_m:.2f}m vs Pred {pred.extrinsics.height_m:.2f}m | "
            f"Pitch Err {abs(pred.extrinsics.pitch_down_deg - s.gt_calib.extrinsics.pitch_down_deg):.2f} deg | "
            f"BEV Reproj Err {err_px:.1f}px ({err_pct:.2f}%W)"
        )
        cv2.rectangle(tile, (8, 8), (632, 58), (16, 20, 26), -1)
        cv2.rectangle(tile, (8, 8), (632, 58), (70, 200, 165), 1)
        cv2.putText(tile, hdr, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 248, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, sub, (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 240, 200), 1, cv2.LINE_AA)
        cv2.putText(
            tile,
            "Green Carpet = Zero-Shot AutoCam-BEV  |  Gold Dashed = Ground-Truth Calibration",
            (14, target_h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (80, 225, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    if len(tiles) == 4:
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        OUT_VIS.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT_VIS), grid, [cv2.IMWRITE_JPEG_QUALITY, 93])


def main() -> None:
    print("Loading 4 real-world calibrated autonomous driving datasets...")
    samples: List[GroundTruthSample] = []
    samples.extend(load_cityscapes_samples())
    samples.extend(load_nuscenes_samples())
    samples.extend(load_kitti_samples())
    samples.extend(load_kitscenes_samples())
    print(f"Loaded {len(samples)} calibrated scenes across 4 datasets.")

    calibrator = AutoCameraCalibrator(CalibratorConfig())
    per_scene: List[Dict[str, Any]] = []
    vis_pairs: List[Tuple[GroundTruthSample, CalibrationResult]] = []

    import gc

    for idx, s in enumerate(samples, 1):
        bgr = cv2.imread(str(s.image_path))
        # Note: Cityscapes frames have a prominent shiny ego hood ornament in the bottom 20%;
        # AutoCameraCalibrator runs completely zero-shot with identical default config on all datasets!
        pred = calibrator.calibrate(bgr, camera_model="pinhole", return_artifacts=False)
        vis_pairs.append((s, pred))
        gc.collect()

        # Construct GeoCalib-Only + Fixed Prior (h=1.50m, yaw=0, lat=0) baseline from Stage 1 diagnostics
        gc_hfov = pred.diagnostics.geocalib_hfov_deg or pred.intrinsics.hfov_deg
        base_intr = CameraIntrinsics.from_fov(
            width=s.gt_calib.intrinsics.width,
            height=s.gt_calib.intrinsics.height,
            hfov_deg=gc_hfov,
        )
        base_extr = CameraExtrinsics(
            height_m=1.50,
            lateral_offset_m=0.0,
            longitudinal_offset_m=s.gt_calib.extrinsics.longitudinal_offset_m,
            pitch_down_deg=pred.diagnostics.geocalib_pitch_down_deg or 0.0,
            roll_deg=pred.diagnostics.geocalib_roll_deg or 0.0,
            yaw_left_deg=0.0,
        )
        base_calib = CalibrationResult(intrinsics=base_intr, extrinsics=base_extr)

        gt_i, gt_e = s.gt_calib.intrinsics, s.gt_calib.extrinsics
        pr_i, pr_e = pred.intrinsics, pred.extrinsics

        reproj_px, reproj_pct_w = compute_traj_reproj_error(s.gt_calib, pred, s.eval_trajectory_xy)
        base_px, base_pct_w = compute_traj_reproj_error(s.gt_calib, base_calib, s.eval_trajectory_xy)

        rec = {
            "dataset": s.dataset,
            "scene_id": s.scene_id,
            "resolution": f"{gt_i.width}x{gt_i.height}",
            "gt_hfov_deg": round(gt_i.hfov_deg, 2),
            "pred_hfov_deg": round(pr_i.hfov_deg, 2),
            "hfov_abs_err_deg": round(abs(pr_i.hfov_deg - gt_i.hfov_deg), 2),
            "focal_rel_err_pct": round(abs(pr_i.fx - gt_i.fx) / gt_i.fx * 100.0, 2),
            "gt_height_m": round(gt_e.height_m, 3),
            "pred_height_m": round(pr_e.height_m, 3),
            "height_abs_err_m": round(abs(pr_e.height_m - gt_e.height_m), 3),
            "height_rel_err_pct": round(abs(pr_e.height_m - gt_e.height_m) / gt_e.height_m * 100.0, 2),
            "gt_pitch_deg": round(gt_e.pitch_down_deg, 2),
            "pred_pitch_deg": round(pr_e.pitch_down_deg, 2),
            "pitch_abs_err_deg": round(abs(pr_e.pitch_down_deg - gt_e.pitch_down_deg), 2),
            "gt_roll_deg": round(gt_e.roll_deg, 2),
            "pred_roll_deg": round(pr_e.roll_deg, 2),
            "roll_abs_err_deg": round(abs(pr_e.roll_deg - gt_e.roll_deg), 2),
            "gt_yaw_deg": round(gt_e.yaw_left_deg, 2),
            "pred_yaw_deg": round(pr_e.yaw_left_deg, 2),
            "yaw_abs_err_deg": round(abs(pr_e.yaw_left_deg - gt_e.yaw_left_deg), 2),
            "bev_traj_reproj_err_px": round(reproj_px, 2),
            "bev_traj_reproj_err_pct_w": round(reproj_pct_w, 2),
            "baseline_geocalib_only_reproj_px": round(base_px, 2),
            "baseline_geocalib_only_reproj_pct_w": round(base_pct_w, 2),
            "timing_ms": pred.diagnostics.timing_ms,
        }
        per_scene.append(rec)
        print(
            f"[{idx:02d}/{len(samples)}] {s.dataset:10s} {s.scene_id:15s} | "
            f"HFoV: {gt_i.hfov_deg:5.1f} -> {pr_i.hfov_deg:5.1f} (err {rec['hfov_abs_err_deg']:4.2f} deg) | "
            f"h_cam: {gt_e.height_m:4.2f} -> {pr_e.height_m:4.2f}m (err {rec['height_abs_err_m']:4.3f}m) | "
            f"Pitch err: {rec['pitch_abs_err_deg']:4.2f} deg | "
            f"Reproj: {reproj_px:5.1f}px ({reproj_pct_w:4.2f}%W)"
        )

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, float]:
        metric_keys = [
            "hfov_abs_err_deg",
            "focal_rel_err_pct",
            "height_abs_err_m",
            "height_rel_err_pct",
            "pitch_abs_err_deg",
            "roll_abs_err_deg",
            "yaw_abs_err_deg",
            "bev_traj_reproj_err_px",
            "bev_traj_reproj_err_pct_w",
            "baseline_geocalib_only_reproj_px",
            "baseline_geocalib_only_reproj_pct_w",
        ]
        return {
            "num_scenes": len(rows),
            **{k: round(float(np.nanmean([r[k] for r in rows])), 2) for k in metric_keys},
        }

    by_dataset = {}
    for ds in ["Cityscapes", "nuScenes", "KITTI", "KITScenes"]:
        ds_rows = [r for r in per_scene if r["dataset"] == ds]
        if ds_rows:
            by_dataset[ds] = _agg(ds_rows)

    overall = _agg(per_scene)
    surveyed_rows = [r for r in per_scene if r["dataset"] in ("Cityscapes", "nuScenes", "KITTI")]
    surveyed_summary = _agg(surveyed_rows)
    render_gt_vs_pred_panel(vis_pairs)
    del calibrator
    gc.collect()

    hw = get_hardware_specs()
    import sys

    if "--reuse-latency" in sys.argv and OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text())
        latency = prev.get("latency_profile") or profile_latency()
    else:
        print("\nProfiling runtime latency across presets...")
        latency = profile_latency()

    report = {
        "hardware": hw,
        "latency_profile": latency,
        "surveyed_gt_3datasets_metrics": surveyed_summary,
        "overall_metrics": overall,
        "by_dataset": by_dataset,
        "per_scene": per_scene,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== OVERALL BENCHMARK SUMMARY ===")
    print(
        json.dumps(
            {
                "surveyed_gt_3datasets": surveyed_summary,
                "overall_all_4datasets": overall,
                "by_dataset": by_dataset,
                "latency": latency,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
