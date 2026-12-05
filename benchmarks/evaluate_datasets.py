"""Single-image calibration and hardware latency benchmark across four driving datasets.

Compares camera estimates against each dataset's available calibration references.
Trajectory reprojection compares two camera models, using the same synthetic centerline
or dataset-supplied BEV path for both. It does not score observed image correspondences.
  1. Cityscapes (4 German cities: Aachen, Cologne, Dusseldorf, Hamburg — 2048x1024, HFoV ~48.6 deg)
  2. nuScenes v1.0-mini (Singapore urban CAM_FRONT — 1600x900, HFoV ~64.6 deg)
  3. KITTI Vision Benchmark (4 Karlsruhe scenes: 000000, 000001, 000002, 000008 — 1242x375, HFoV ~81.5 deg)
  4. KITScenes-LongTail (3 Karlsruhe/TUM scenes with real expert BEV trajectories — 1920x1244, HFoV ~87.2 deg)

Also profiles warm stage-by-stage CPU/GPU execution latency across Fast / Balanced / High-Precision
operating presets and per-frame trajectory overlay throughput (FPS).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import pickle
import platform
import random
import subprocess
from tempfile import NamedTemporaryFile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache

from autocam_bev.camera_model import (
    CalibrationResult,
    CameraExtrinsics,
    CameraIntrinsics,
)
from autocam_bev.calibrator import AutoCameraCalibrator, CalibratorConfig
from autocam_bev.evaluation import evaluate_heldout_with_gt
from autocam_bev.json_io import write_json
from autocam_bev.overlay import render_trajectory_overlay
from autocam_bev.trajectory import Trajectory2D, make_demo_alpamayo_trajectories

if __package__:
    from .lidar_reference import fit_lidar_road_plane
else:
    from lidar_reference import fit_lidar_road_plane


ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "third_party" / "benchmark_cache"
OUT_JSON = ROOT_DIR / "benchmarks" / "results" / "benchmark_results.json"
REFERENCE_MANIFEST = Path(__file__).with_name("gt_manifest.json")
MOGE_BENCHMARK_REVISION = "26b477f41595707c5db6770294c0d1721e8ed4ed"
BENCHMARK_SEED = 0


@dataclass
class GroundTruthSample:
    dataset: str
    scene_id: str
    image_path: Path
    gt_calib: CalibrationResult
    eval_trajectory_xy: np.ndarray  # (N, 2) in ISO-8855 [X_fwd, Y_left]
    trajectory_source: str = "synthetic_centerline"


def _download(url: str, dest: Path) -> Path:
    dest = dest.parent / hashlib.sha256(url.encode()).hexdigest()[:16] / dest.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}-", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            urllib.request.urlretrieve(url, str(tmp_path))
            tmp_path.replace(dest)
        finally:
            tmp_path.unlink(missing_ok=True)
    return dest


def read_reference_manifest() -> Dict[str, Any]:
    return json.loads(REFERENCE_MANIFEST.read_text(encoding="utf-8"))


def seed_benchmark() -> None:
    """Reset model sampling before each accuracy run to control repeated and paired comparisons."""
    random.seed(BENCHMARK_SEED)
    np.random.seed(BENCHMARK_SEED)
    torch.manual_seed(BENCHMARK_SEED)
    cv2.setRNGSeed(BENCHMARK_SEED)


def benchmark_runtime(config: CalibratorConfig) -> Dict[str, Any]:
    checkouts = {}
    for name in ("AutoCam-BEV", "GeoCalib", "AnyCalib", "MoGe"):
        directory = ROOT_DIR if name == "AutoCam-BEV" else ROOT_DIR / "third_party" / name
        if not (directory / ".git").exists():
            continue
        sha = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(directory), "status", "--porcelain"], text=True
        )
        checkouts[name] = {"commit": sha, "has_local_changes": bool(changes.strip())}

    packages = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "opencv-python-headless", "huggingface-hub",
                 "geocalib", "anycalib", "moge", "utils3d-moge"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    hub = Path(torch.hub.get_dir())
    checkpoints = {f"GeoCalib/{path.name}": path for path in (hub / "geocalib").glob("*.tar")}
    checkpoints.update({f"AnyCalib/{path.name}": path for path in (hub / "anycalib").glob("*.pt")})
    moge_path = try_to_load_from_cache(config.moge_repo_id, "model.pt", revision=config.moge_revision)
    if isinstance(moge_path, str):
        checkpoints["MoGe/model.pt"] = Path(moge_path)
    hashes = {}
    for name, path in checkpoints.items():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    return {
        "seed": BENCHMARK_SEED,
        "config": asdict(config),
        "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(),
        "checkouts": checkouts,
        "packages": packages,
        "cached_checkpoint_sha256": hashes,
    }


def write_benchmark_report(path: Path, report: Dict[str, Any]) -> None:
    write_json(path, report)


def _default_eval_traj(lon_offset_m: float) -> np.ndarray:
    """Standard 25-point ego centerline trajectory from X = lon+4m to lon+34m."""
    xs = np.linspace(lon_offset_m + 4.0, lon_offset_m + 34.0, 25)
    ys = np.zeros_like(xs)
    return np.column_stack([xs, ys])


def load_cityscapes_samples() -> List[GroundTruthSample]:
    base = read_reference_manifest()["datasets"]["Cityscapes"]["source"]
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
    base = read_reference_manifest()["datasets"]["nuScenes"]["source"]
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
    source_info = read_reference_manifest()["datasets"]["KITTI"]
    text_base = source_info["source"]
    demo_base = source_info["heldout_source"]
    sources = [
        (sid, f"{text_base}/image_2/{sid}.png", f"{text_base}/calib/{sid}.txt", f"{text_base}/velodyne/{sid}.bin")
        for sid in ("000000", "000001", "000002")
    ] + [("000008", f"{demo_base}/000008.png", f"{demo_base}/000008.pkl", f"{demo_base}/000008.bin")]
    out: List[GroundTruthSample] = []
    for sid, u_img, u_cal, u_vel in sources:
        img_p = _download(u_img, CACHE_DIR / "kitti" / f"{sid}.png")
        ext = ".pkl" if u_cal.endswith(".pkl") else ".txt"
        cal_p = _download(u_cal, CACHE_DIR / "kitti" / f"{sid}{ext}")
        vel_p = _download(u_vel, CACHE_DIR / "kitti" / f"{sid}.bin")

        bgr = cv2.imread(str(img_p))
        if bgr is None:
            raise ValueError(f"Could not decode KITTI image {img_p}.")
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

        plane = fit_lidar_road_plane(pts_cam2)
        up_cam2, h_gt = plane.normal_cam, plane.height_m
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
            lateral_offset_m=source_info["offset_priors_m"]["lateral"],
            longitudinal_offset_m=source_info["offset_priors_m"]["longitudinal"],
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
    source = read_reference_manifest()["datasets"]["KITScenes"]
    repo_id, revision = source["source"], source["revision"]
    meta_p = Path(hf_hub_download(repo_id, "metadata.json", repo_type="dataset", revision=revision))
    samps_p = Path(hf_hub_download(repo_id, "samples.json", repo_type="dataset", revision=revision))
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
    h_gt = float(source["assumed_lidar_height_m"] + t_cam_in_lidar[2])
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

    scene_ids = ("0000400", "0000401", "0000402")
    front_samples = {
        str(s["scenario_id"]).zfill(7): s
        for s in samps
        if s.get("camera") == "front" and s.get("trajectory_bev", {}).get("expert_like")
    }
    out: List[GroundTruthSample] = []
    for scene_id in scene_ids:
        if scene_id not in front_samples:
            raise ValueError(f"KITScenes is missing front-camera trajectory for scene {scene_id}.")
        s = front_samples[scene_id]
        mp4_rel = s["filepath"]
        now_frame = int(s.get("now_frame", 21))
        img_out = CACHE_DIR / "kitscenes" / revision / f"scenario_{scene_id}_f{now_frame}.png"
        img_out.parent.mkdir(parents=True, exist_ok=True)
        if not img_out.exists():
            mp4_local = Path(hf_hub_download(repo_id, mp4_rel, repo_type="dataset", revision=revision))
            cap = cv2.VideoCapture(str(mp4_local))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(now_frame - 1, 0))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                raise ValueError(f"Could not read KITScenes scene {scene_id}, frame {now_frame}.")
            if not cv2.imwrite(str(img_out), frame):
                raise OSError(f"Could not write KITScenes frame to {img_out}.")

        traj_xy = np.asarray(s["trajectory_bev"]["expert_like"], dtype=np.float64)
        # Keep waypoints in reliable visible range X >= 3.0m
        traj_xy = traj_xy[traj_xy[:, 0] >= 3.0]
        out.append(
            GroundTruthSample(
                dataset="KITScenes",
                scene_id=f"scene_{scene_id}",
                image_path=img_out,
                gt_calib=CalibrationResult(
                    intrinsics=intr,
                    extrinsics=CameraExtrinsics(**asdict(extr)),
                ),
                eval_trajectory_xy=traj_xy,
                trajectory_source="dataset_expert_like_bev_trajectory",
            )
        )
    return out


def compute_trajectory_metrics(
    gt_calib: CalibrationResult,
    pred_calib: CalibrationResult,
    traj_xy: np.ndarray,
    *,
    align_longitudinal_origin: bool = False,
) -> Dict[str, Any]:
    """Compare two projections of the same flat-ground waypoints and report inverse BEV error."""
    report = evaluate_heldout_with_gt(
        pred_calib,
        [gt_calib],
        eval_points_ego_list=[traj_xy],
        align_longitudinal_origin=align_longitudinal_origin,
        min_depth_m=2.0,
    )
    eval_pred = pred_calib
    if align_longitudinal_origin:
        eval_pred = replace(
            pred_calib,
            extrinsics=replace(pred_calib.extrinsics, longitudinal_offset_m=gt_calib.extrinsics.longitudinal_offset_m),
        )
    uv_gt, _, val_gt = gt_calib.project_bev_xy_to_image(traj_xy, z_ego=0.0, min_depth_m=2.0)
    w, h = report.image_size
    uv_gt *= (w / gt_calib.intrinsics.width, h / gt_calib.intrinsics.height)
    reference = (
        val_gt & (uv_gt[:, 0] >= 2) & (uv_gt[:, 0] < w - 2)
        & (uv_gt[:, 1] >= 2) & (uv_gt[:, 1] < h - 2)
    )
    backprojected, valid = eval_pred.unproject_image_to_ground(uv_gt[reference])
    valid &= np.isfinite(backprojected).all(axis=1)
    dists = np.linalg.norm(backprojected[valid, :2] - traj_xy[reference][valid], axis=-1)
    payload = report.to_dict()
    payload["bev_backprojection"] = {
        "reference_points": int(np.count_nonzero(reference)),
        "valid_points": len(dists),
        "mean_m": round(float(np.mean(dists)), 3) if len(dists) else None,
        "p95_m": round(float(np.percentile(dists, 95)), 3) if len(dists) else None,
        "max_m": round(float(np.max(dists)), 3) if len(dists) else None,
    }
    return payload


def compute_traj_reproj_error(
    gt_calib: CalibrationResult,
    pred_calib: CalibrationResult,
    traj_xy: np.ndarray,
    *,
    align_longitudinal_origin: bool = False,
) -> Tuple[float, float]:
    """Return mean pixel and percentage-of-width errors for existing benchmark callers."""
    overall = compute_trajectory_metrics(
        gt_calib, pred_calib, traj_xy, align_longitudinal_origin=align_longitudinal_origin
    )["overall"]
    mean_px = overall["mean_px"]
    if mean_px is None:
        return math.nan, math.nan
    return mean_px, overall["mean_pct_width"]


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
            CalibratorConfig(
                moge_infer_width=inf_w, moge_num_tokens=n_tok, use_anycalib=use_ac,
                moge_revision=MOGE_BENCHMARK_REVISION,
            )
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
    cal_default = AutoCameraCalibrator(CalibratorConfig(moge_revision=MOGE_BENCHMARK_REVISION))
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
    samples_and_preds: List[Tuple[GroundTruthSample, CalibrationResult, Dict[str, Any]]],
    out_path: Path,
) -> None:
    """Render a 2x2 visual comparison of Ground-Truth Trajectory (Gold Dashed) vs AutoCam-BEV (Green Carpet)
    across 1 representative scene from each of the 4 datasets!
    """
    picked = {}
    for s, p, metrics in samples_and_preds:
        if s.dataset not in picked:
            picked[s.dataset] = (s, p, metrics)

    tiles = []
    target_w, target_h = 640, 360
    for ds_name in ["Cityscapes", "nuScenes", "KITTI", "KITScenes"]:
        if ds_name not in picked:
            continue
        s, pred, metrics = picked[ds_name]
        bgr = cv2.imread(str(s.image_path))
        traj = Trajectory2D(xy=s.eval_trajectory_xy, label="Ego BEV")
        vis = render_trajectory_overlay(
            bgr,
            pred,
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
        err_px = metrics["overall"]["mean_px"]
        reprojection = f"{err_px:.1f}px" if err_px is not None else "N/A"
        hdr = (
            f"{ds_name} ({s.scene_id}) | HFoV GT {s.gt_calib.intrinsics.hfov_deg:.1f} vs Pred {pred.intrinsics.hfov_deg:.1f} deg"
        )
        sub = (
            f"h_cam GT {s.gt_calib.extrinsics.height_m:.2f}m vs Pred {pred.extrinsics.height_m:.2f}m | "
            f"Pitch Err {abs(pred.extrinsics.pitch_down_deg - s.gt_calib.extrinsics.pitch_down_deg):.2f} deg | "
            f"BEV Reproj Err {reprojection}"
        )
        cv2.rectangle(tile, (8, 8), (632, 58), (16, 20, 26), -1)
        cv2.rectangle(tile, (8, 8), (632, 58), (70, 200, 165), 1)
        cv2.putText(tile, hdr, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 248, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, sub, (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 240, 200), 1, cv2.LINE_AA)
        cv2.putText(
            tile,
            "Green Carpet = AutoCam-BEV  |  Gold Dashed = Reference Projection",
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
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 93]):
            raise OSError(f"Could not write benchmark comparison to {out_path}.")


def _summarize_scenes(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    evaluated = [row for row in rows if row["status"] == "evaluated"]
    projections = [row["prediction"]["coverage"] for row in evaluated]
    reference_points = sum(coverage["reference_points"] for coverage in projections)
    valid_projections = sum(coverage["valid_projections"] for coverage in projections)
    projection_failures = sum(coverage["failed_frames"] for coverage in projections)
    no_reference = sum(coverage["frames_without_reference"] for coverage in projections)
    failures = len(rows) - len(evaluated)
    errors = [
        row["prediction"]["overall"]["mean_px"]
        for row in evaluated
        if row["prediction"]["overall"]["mean_px"] is not None
    ]
    parameter_metrics = (
        "hfov_abs_error_deg", "focal_relative_error", "height_abs_error_m",
        "pitch_abs_error_deg", "roll_abs_error_deg", "yaw_abs_error_deg",
    )
    ablation_deltas = []
    for row in evaluated:
        dual = row.get("geocalib_plus_moge", {})
        tri_error = row["prediction"]["overall"]["mean_px"]
        if dual.get("status") == "evaluated" and row["anycalib_used"] and tri_error is not None:
            dual_error = dual["metrics"]["overall"]["mean_px"]
            if dual_error is not None:
                ablation_deltas.append(tri_error - dual_error)
    return {
        "num_scenes": len(rows),
        "inference_failures": failures,
        "frames_without_reference": no_reference,
        "projection_failures": projection_failures,
        "failure_rate": (failures + projection_failures) / (len(rows) - no_reference)
        if len(rows) > no_reference else None,
        "reference_points_after_inference": reference_points,
        "valid_projections": valid_projections,
        "valid_projection_rate": valid_projections / reference_points if reference_points else None,
        "mean_scene_reprojection_px": round(float(np.mean(errors)), 3) if errors else None,
        "scenes_with_reprojection_error": len(errors),
        "mean_parameter_errors": {
            name: round(float(np.mean([row["calibration"][name] for row in evaluated])), 3) if evaluated else None
            for name in parameter_metrics
        },
        "anycalib_ablation_pairs": len(ablation_deltas),
        "mean_full_minus_dual_px": round(float(np.mean(ablation_deltas)), 3) if ablation_deltas else None,
    }


def _evaluate_scene(
    sample: GroundTruthSample, pred: CalibrationResult, config: CalibratorConfig
) -> Dict[str, Any]:
    gt = sample.gt_calib
    gt_i, gt_e = gt.intrinsics, gt.extrinsics
    pr_i, pr_e = pred.intrinsics, pred.extrinsics
    diag = pred.diagnostics
    baseline = None
    if diag.geocalib_hfov_deg is not None:
        baseline = CalibrationResult(
            intrinsics=CameraIntrinsics.from_fov(
                width=pr_i.width, height=pr_i.height, hfov_deg=diag.geocalib_hfov_deg
            ),
            extrinsics=CameraExtrinsics(
                height_m=1.50,
                longitudinal_offset_m=config.longitudinal_offset_m,
                pitch_down_deg=diag.geocalib_pitch_down_deg or 0.0,
                roll_deg=diag.geocalib_roll_deg or 0.0,
            ),
        )
    return {
        "dataset": sample.dataset,
        "scene_id": sample.scene_id,
        "status": "evaluated",
        "trajectory_source": sample.trajectory_source,
        "anycalib_used": diag.anycalib_hfov_deg is not None,
        "foundation_hfov_deg": {
            "geocalib": diag.geocalib_hfov_deg,
            "moge": diag.moge_hfov_deg,
            "anycalib": diag.anycalib_hfov_deg,
        },
        "predicted_parameter_sources": diag.parameter_sources,
        "calibration": {
            "reference_hfov_deg": gt_i.hfov_deg,
            "predicted_hfov_deg": pr_i.hfov_deg,
            "hfov_abs_error_deg": abs(pr_i.hfov_deg - gt_i.hfov_deg),
            "focal_relative_error": abs(pr_i.fx - gt_i.fx) / gt_i.fx,
            "height_abs_error_m": abs(pr_e.height_m - gt_e.height_m),
            "pitch_abs_error_deg": abs(pr_e.pitch_down_deg - gt_e.pitch_down_deg),
            "roll_abs_error_deg": abs(pr_e.roll_deg - gt_e.roll_deg),
            "yaw_abs_error_deg": abs(pr_e.yaw_left_deg - gt_e.yaw_left_deg),
            "reference_intrinsics": asdict(gt_i),
            "predicted_intrinsics": asdict(pr_i),
            "reference_extrinsics": asdict(gt_e),
            "predicted_extrinsics": asdict(pr_e),
        },
        "prediction": compute_trajectory_metrics(gt, pred, sample.eval_trajectory_xy),
        "prediction_given_reference_longitudinal_origin": compute_trajectory_metrics(
            gt, pred, sample.eval_trajectory_xy, align_longitudinal_origin=True
        ),
        "geocalib_with_fixed_priors": (
            {"status": "evaluated", "metrics": compute_trajectory_metrics(gt, baseline, sample.eval_trajectory_xy)}
            if baseline is not None else {"status": "unavailable"}
        ),
        "timing_ms": diag.timing_ms,
    }


def main() -> int:
    import gc

    loaders = {
        "cityscapes": load_cityscapes_samples,
        "nuscenes": load_nuscenes_samples,
        "kitti": load_kitti_samples,
        "kitscenes": load_kitscenes_samples,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=loaders, action="append", help="Repeat to select multiple datasets.")
    parser.add_argument("--output", type=Path, default=OUT_JSON, help="Destination for the version 2 report.")
    parser.add_argument("--visualization", type=Path, help="Write a comparison panel when all four datasets succeed.")
    parser.add_argument(
        "--ablate-anycalib", action="store_true",
        help="Repeat the same calibration with AnyCalib disabled for a paired comparison.",
    )
    latency_group = parser.add_mutually_exclusive_group()
    latency_group.add_argument("--skip-latency", action="store_true")
    latency_group.add_argument("--reuse-latency", action="store_true", help="Reuse the profile in --output.")
    args = parser.parse_args()

    selected = dict.fromkeys(args.dataset or loaders)
    samples = [sample for name in selected for sample in loaders[name]()]
    if not samples:
        raise ValueError("No benchmark samples were loaded.")

    config = CalibratorConfig(moge_revision=MOGE_BENCHMARK_REVISION)
    dual_config = replace(config, use_anycalib=False) if args.ablate_anycalib else None
    calibrator = AutoCameraCalibrator(config)
    per_scene = []
    vis_pairs = []

    for sample in samples:
        print(f"[{sample.dataset}] {sample.scene_id}", flush=True)
        try:
            bgr = cv2.imread(str(sample.image_path))
            if bgr is None:
                raise ValueError(f"Could not decode image {sample.image_path.name}.")
            seed_benchmark()
            pred = calibrator.calibrate(bgr, camera_model="pinhole", return_artifacts=False)
        except (ValueError, RuntimeError, cv2.error) as exc:
            per_scene.append({
                "dataset": sample.dataset,
                "scene_id": sample.scene_id,
                "status": "inference_failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue

        row = _evaluate_scene(sample, pred, config)
        per_scene.append(row)
        if args.visualization is not None:
            vis_pairs.append((sample, pred, row["prediction"]))
        gc.collect()

    del calibrator
    gc.collect()
    if dual_config is not None:
        dual_calibrator = AutoCameraCalibrator(dual_config)
        for sample, row in zip(samples, per_scene):
            if row["status"] != "evaluated":
                continue
            print(f"[{sample.dataset}] {sample.scene_id} without AnyCalib", flush=True)
            try:
                image = cv2.imread(str(sample.image_path))
                if image is None:
                    raise ValueError(f"Could not decode image {sample.image_path.name}.")
                seed_benchmark()
                dual = dual_calibrator.calibrate(image, camera_model="pinhole", return_artifacts=False)
            except (ValueError, RuntimeError, cv2.error) as exc:
                row["geocalib_plus_moge"] = {"status": "inference_failed", "error": f"{type(exc).__name__}: {exc}"}
                continue
            row["geocalib_plus_moge"] = {
                "status": "evaluated",
                "metrics": compute_trajectory_metrics(sample.gt_calib, dual, sample.eval_trajectory_xy),
            }
        del dual_calibrator
        gc.collect()

    hardware = get_hardware_specs()
    if args.visualization is not None:
        render_gt_vs_pred_panel(vis_pairs, args.visualization)

    summary = _summarize_scenes(per_scene)
    latency = None
    latency_source = None
    if args.reuse_latency and args.output.exists():
        latency = json.loads(args.output.read_text()).get("latency_profile")
        if latency is not None:
            latency_source = "previous_report"
    if not args.skip_latency and latency is None and summary["inference_failures"] < len(per_scene):
        latency = profile_latency()
        latency_source = "current_run"

    datasets = dict.fromkeys(row["dataset"] for row in per_scene)
    report = {
        "schema_version": 2,
        "evaluation_type": "trajectory_projection_against_reference_calibration",
        "reference_manifest": read_reference_manifest(),
        "runtime": benchmark_runtime(config),
        "ablation_config": asdict(dual_config) if dual_config is not None else None,
        "hardware": hardware,
        "latency_profile": latency,
        "latency_source": latency_source,
        "overall_metrics": summary,
        "by_dataset": {
            name: _summarize_scenes([row for row in per_scene if row["dataset"] == name])
            for name in datasets
        },
        "per_scene": per_scene,
    }
    write_benchmark_report(args.output, report)
    print(json.dumps(summary, indent=2))
    print(f"Saved trajectory benchmark to {args.output}")
    return int(summary["inference_failures"] == len(per_scene))


if __name__ == "__main__":
    raise SystemExit(main())
