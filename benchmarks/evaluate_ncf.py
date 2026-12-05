"""Evaluate a local native NCF clip against published lens calibration and LiDAR."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autocam_bev import AutoCameraCalibrator, CalibratorConfig, CalibrationResult, CameraExtrinsics
from autocam_bev.calibration.road_tracking import RoadObservation, RoadPoseTracker
from autocam_bev.json_io import write_json
from benchmarks.evaluate_datasets import (
    MOGE_BENCHMARK_REVISION,
    benchmark_runtime,
    seed_benchmark,
)
from benchmarks.lidar_reference import fit_lidar_road_plane
from benchmarks.ncf_data import NativeClip, lidar_at_camera_time
from benchmarks.ncf_reference import NativeFThetaReference, score_rays


def evaluate_optics(clip: NativeClip, reference: NativeFThetaReference, sweeps: list[int], config: CalibratorConfig) -> dict:
    images, timings = clip.load_images(sweeps)
    calibrator = AutoCameraCalibrator(config)
    variants = [
        ("pinhole_auto_center", "pinhole", None),
        ("ftheta_auto_center", "f_theta", None),
        ("ftheta_measured_center", "f_theta", reference.center),
    ]
    results = {}
    for name, camera_model, center in variants:
        print(f"Evaluating {name}", flush=True)
        seed_benchmark()
        estimate = calibrator.calibrate_frames(images, camera_model=camera_model, principal_point_xy=center)
        camera = estimate.calibration
        results[name] = {
            "estimated_intrinsics": asdict(camera.intrinsics),
            "estimated_hfov_deg": camera.intrinsics.hfov_deg,
            "optical_center_prior": center,
            "anycalib_used": camera.diagnostics.anycalib_hfov_deg is not None,
            "angular_error": score_rays(reference, camera.intrinsics),
        }
    converter = reference.approximate_intrinsics()
    return {
        "method": "angular_agreement_against_the_published_native_lens_ray_model",
        "frames": [asdict(frame) for frame in timings],
        "reference_hfov_deg": reference.horizontal_fov_deg,
        "reference_principal_point": reference.center,
        "reference_conversion_error": score_rays(reference, converter),
        "variants": results,
    }


def _mounting(clip: NativeClip, reference: NativeFThetaReference) -> CalibrationResult:
    intrinsics = reference.approximate_intrinsics()
    rotation = clip.rig_from_camera[:3, :3].T
    translation = clip.rig_from_camera[:3, 3]
    extrinsics = CameraExtrinsics.from_up_and_yaw(
        rotation[:, 2], height_m=float(translation[2]), yaw_left_deg=0.0,
        lateral_offset_m=float(translation[1]), longitudinal_offset_m=float(translation[0]),
    )
    mounting = CalibrationResult(intrinsics, extrinsics)
    forward_uv, _ = intrinsics.cam_to_pixel(rotation[:, 0])
    extrinsics.yaw_left_deg = mounting.yaw_from_vanishing_point_uv(tuple(forward_uv))
    return mounting


def _angle_errors(rows: list[dict], estimate_key: str) -> dict:
    pairs = [
        (row[estimate_key], row["lidar_pose_deg"]) for row in rows
        if row[estimate_key] is not None and row["lidar_pose_deg"] is not None
    ]
    if not pairs:
        return {"matched_frames": 0, "pitch_mae_deg": None, "roll_mae_deg": None}
    errors = np.abs(np.array([pair[0] for pair in pairs]) - np.array([pair[1] for pair in pairs]))
    return {
        "matched_frames": len(pairs),
        "pitch_mae_deg": float(np.mean(errors[:, 0])),
        "roll_mae_deg": float(np.mean(errors[:, 1])),
    }


def evaluate_road(clip: NativeClip, reference: NativeFThetaReference, sweeps: list[int], config: CalibratorConfig) -> dict:
    images, timings = clip.load_images(sweeps)
    if any(a.camera_us >= b.camera_us for a, b in zip(timings, timings[1:])):
        raise ValueError("Road evaluation requires strictly increasing camera timestamps.")
    clip.check_lidar_times(timings)
    mounting = _mounting(clip, reference)
    intrinsic = mounting.intrinsics
    print(f"Estimating road planes from {len(images)} native frames", flush=True)
    seed_benchmark()
    frames = AutoCameraCalibrator(config).calibrate_frames(
        images, camera_model="f_theta",
        known_hfov_deg=intrinsic.hfov_deg, principal_point_xy=reference.center,
        known_distortion=(intrinsic.k1, intrinsic.k2, intrinsic.k3, intrinsic.k4),
        longitudinal_offset_m=mounting.extrinsics.longitudinal_offset_m,
    ).per_frame_results
    tracker = RoadPoseTracker(mounting)
    poses = clip.ego_poses()
    results = []
    for timing, frame in zip(timings, frames, strict=True):
        observation = RoadObservation.from_calibrated_frame((timing.camera_us - timings[0].camera_us) / 1e6, frame)
        tracked = tracker.update(observation)
        raw = None
        if observation.normal_cam is not None:
            pose = CameraExtrinsics.from_up_and_yaw(observation.normal_cam, height_m=1.0, yaw_left_deg=0.0)
            raw = [pose.pitch_down_deg, pose.roll_deg]
        lidar = None
        lidar_fit = None
        lidar_failure = None
        xyz = lidar_at_camera_time(clip, timing, poses)
        try:
            plane = fit_lidar_road_plane(xyz)
            pose = CameraExtrinsics.from_up_and_yaw(plane.normal_cam, height_m=plane.height_m, yaw_left_deg=0.0)
            lidar = [pose.pitch_down_deg, pose.roll_deg]
            lidar_fit = {**asdict(plane), "normal_cam": plane.normal_cam.tolist()}
        except (ValueError, np.linalg.LinAlgError) as exc:
            lidar_failure = str(exc)
        results.append({
            **asdict(timing),
            "camera_minus_lidar_us": timing.camera_us - timing.lidar_us,
            "camera_road_observation": asdict(observation),
            "tracked": asdict(tracked),
            "raw_pose_deg": raw,
            "tracked_pose_deg": [tracked.pitch_down_deg, tracked.roll_deg],
            "mounting_pose_deg": [mounting.extrinsics.pitch_down_deg, mounting.extrinsics.roll_deg],
            "lidar_pose_deg": lidar,
            "lidar_fit": lidar_fit,
            "lidar_failure": lidar_failure,
        })

    # Compare all methods on the exact subset with a raw camera and LiDAR plane.
    paired = [row for row in results if row["raw_pose_deg"] is not None and row["lidar_pose_deg"] is not None]
    lidar_angles = np.asarray([row["lidar_pose_deg"] for row in results if row["lidar_pose_deg"] is not None])
    return {
        "method": "road_attitude_against_lidar_plane_at_camera_timestamp",
        "camera_priors": asdict(intrinsic),
        "timestamp_alignment": "sweep-centre cloud transformed at interpolated camera exposure pose",
        "point_level_deskew": False,
        "rolling_shutter_correction": False,
        "filter": asdict(tracker.config),
        "lidar_angle_span_deg": np.ptp(lidar_angles, axis=0).tolist() if len(lidar_angles) else None,
        "frames": results,
        "paired_angle_errors": {
            key: _angle_errors(paired, f"{key}_pose_deg") for key in ("raw", "tracked", "mounting")
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-dir", type=Path, required=True, help="Path to an NCF-format local capture.")
    parser.add_argument("--case", choices=("optics", "road"), required=True)
    parser.add_argument("--camera", default="camera_front_wide_120fov")
    parser.add_argument("--source-revision", help="Dataset release or commit for local input provenance.")
    parser.add_argument("--sweeps", type=int, nargs="+", required=True, help="Capture timestep IDs in ascending order.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.sweeps) < 2 or min(args.sweeps) < 0 or args.sweeps != sorted(set(args.sweeps)):
        parser.error("Supply at least two distinct nonnegative sweep IDs in increasing order.")
    clip = NativeClip(args.clip_dir, args.camera)
    reference = NativeFThetaReference(clip.camera_model)
    config = CalibratorConfig(moge_revision=MOGE_BENCHMARK_REVISION, use_anycalib=args.case == "optics")
    evaluate = evaluate_optics if args.case == "optics" else evaluate_road
    result = evaluate(clip, reference, args.sweeps, config)
    report = {
        "schema_version": 1,
        "clip_uuid": clip.provenance.get("clip_uuid"),
        "dataset_revision": args.source_revision,
        "input_sha256": clip.input_hashes(args.sweeps if args.case == "road" else None),
        "camera": args.camera,
        "case": args.case,
        "runtime": benchmark_runtime(config),
        "result": result,
    }
    report["runtime"]["packages"]["pyarrow"] = version("pyarrow")
    write_json(args.output, report)
    print(f"Saved native NCF {args.case} benchmark to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
