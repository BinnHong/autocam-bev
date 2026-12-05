"""Compare native KITTI and synthetic F-theta variants on disjoint held-out scenes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from autocam_bev import AutoCameraCalibrator, CalibratorConfig, CameraIntrinsics, evaluate_heldout_with_gt
from autocam_bev.camera_model import DistortionModel
from autocam_bev.evaluation import make_wide_ground_eval_grid
from benchmarks.evaluate_datasets import (
    MOGE_BENCHMARK_REVISION,
    ROOT_DIR,
    GroundTruthSample,
    benchmark_runtime,
    load_kitti_samples,
    load_kitscenes_samples,
    read_reference_manifest,
    seed_benchmark,
    write_benchmark_report,
)

OUT_JSON = ROOT_DIR / "benchmarks" / "results" / "wide_angle_heldout_results.json"


@dataclass(frozen=True)
class Variant:
    name: str
    camera_model: DistortionModel
    principal_point: tuple[float, float] | None = None
    distortion: tuple[float, ...] | None = None


def _read_image(sample: GroundTruthSample) -> np.ndarray:
    image = cv2.imread(str(sample.image_path))
    if image is None:
        raise ValueError(f"Could not read image for {sample.scene_id}: {sample.image_path}")
    intr = sample.gt_calib.intrinsics
    if image.shape[:2] != (intr.height, intr.width):
        raise ValueError(f"{sample.scene_id}: image dimensions differ from its reference calibration.")
    return image


def _warp_to_synthetic_intrinsics(
    image: np.ndarray, src: CameraIntrinsics, dst: CameraIntrinsics
) -> tuple[np.ndarray, float]:
    uu, vv = np.meshgrid(np.arange(dst.width), np.arange(dst.height))
    rays = dst.pixel_to_ray(np.stack([uu, vv], axis=-1), normalize=True)
    uv, depth = src.cam_to_pixel(rays)
    visible = (
        (depth > 0) & (uv[..., 0] >= 0) & (uv[..., 0] <= src.width - 1)
        & (uv[..., 1] >= 0) & (uv[..., 1] <= src.height - 1)
    )
    maps = np.where(visible[..., None], uv, -1.0).astype(np.float32)
    warped = cv2.remap(image, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, float(np.mean(visible))


def _make_variants(
    optical_center: tuple[float, float], *, synthetic: bool, with_known_distortion: bool
) -> list[Variant]:
    variants = [
        Variant("pinhole_auto_center", "pinhole"),
        Variant("pinhole_fixed_center", "pinhole", optical_center),
    ]
    if synthetic:
        variants.append(Variant("ftheta_fixed_center", "f_theta", optical_center))
    if with_known_distortion:
        variants.append(Variant("ftheta_fixed_center_known_k1", "f_theta", optical_center, (-0.020,)))
    return variants


def _evaluate_case(
    calibrator: AutoCameraCalibrator,
    calibration_samples: list[GroundTruthSample],
    heldout_samples: list[GroundTruthSample],
    *,
    synthetic_intrinsics: CameraIntrinsics | None = None,
    with_known_distortion: bool = False,
    sensitivity_height_m: float | None = None,
) -> dict:
    training_ids = [sample.scene_id for sample in calibration_samples]
    heldout_ids = [sample.scene_id for sample in heldout_samples]
    if not training_ids or not heldout_ids or set(training_ids) & set(heldout_ids):
        raise ValueError("Calibration and held-out scene IDs must form two nonempty, disjoint sets.")

    images = [_read_image(sample) for sample in calibration_samples]
    references = [sample.gt_calib for sample in heldout_samples]
    grid_points = None
    source_support = []
    if synthetic_intrinsics is not None:
        warped = [
            _warp_to_synthetic_intrinsics(img, sample.gt_calib.intrinsics, synthetic_intrinsics)
            for img, sample in zip(images, calibration_samples)
        ]
        images = [img for img, _ in warped]
        source_support = [ratio for _, ratio in warped]
        references = [replace(ref, intrinsics=synthetic_intrinsics) for ref in references]
        grid_points = []
        for sample, ref in zip(heldout_samples, references):
            grid = make_wide_ground_eval_grid(ref.extrinsics.longitudinal_offset_m, ref.intrinsics.hfov_deg)
            uv, _, valid = sample.gt_calib.project_ego_to_image(grid, min_depth_m=1.2)
            src = sample.gt_calib.intrinsics
            supported = (
                valid & (uv[:, 0] >= 0) & (uv[:, 0] <= src.width - 1)
                & (uv[:, 1] >= 0) & (uv[:, 1] <= src.height - 1)
            )
            grid_points.append(grid[supported])

    # Fixed-center variants use rig metadata available on the calibration side of the split.
    priors = synthetic_intrinsics or calibration_samples[0].gt_calib.intrinsics
    variants = _make_variants(
        (priors.cx, priors.cy),
        synthetic=synthetic_intrinsics is not None,
        with_known_distortion=with_known_distortion,
    )
    runs = {}
    for variant in variants:
        print(f"  {variant.name}", flush=True)
        try:
            seed_benchmark()
            result = calibrator.calibrate_frames(
                images,
                camera_model=variant.camera_model,
                principal_point_xy=variant.principal_point,
                known_distortion=variant.distortion,
            ).calibration
        except (ValueError, RuntimeError, cv2.error) as exc:
            runs[variant.name] = {"status": "inference_failed", "error": f"{type(exc).__name__}: {exc}"}
            continue

        evaluation = evaluate_heldout_with_gt(
            result, references, heldout_labels=heldout_ids,
            eval_points_ego_list=grid_points, align_longitudinal_origin=False,
        )
        run = {
            "status": "evaluated",
            "requested_priors": asdict(variant),
            "pred_hfov_deg": result.intrinsics.hfov_deg,
            "pred_k1": result.intrinsics.k1,
            "pred_extrinsics": asdict(result.extrinsics),
            "anycalib_used": result.diagnostics.anycalib_hfov_deg is not None,
            "predicted_parameter_sources": result.diagnostics.parameter_sources,
            "heldout": evaluation.to_dict(),
        }
        if sensitivity_height_m is not None:
            alternative = [
                replace(ref, extrinsics=replace(ref.extrinsics, height_m=sensitivity_height_m))
                for ref in references
            ]
            run["height_sensitivity"] = evaluate_heldout_with_gt(
                result, alternative, heldout_labels=heldout_ids,
                eval_points_ego_list=grid_points, align_longitudinal_origin=False,
            ).to_dict()
        runs[variant.name] = run

    failures = sum(run["status"] == "inference_failed" for run in runs.values())
    return {
        "evaluation_type": "synthetic_ground_grid_projected_by_reference_calibration",
        "calibration_scenes": training_ids,
        "heldout_scenes": heldout_ids,
        "camera_input": "synthetic_f_theta_warp" if synthetic_intrinsics is not None else "native",
        "calibration_principal_point_source": "synthetic_intrinsics" if synthetic_intrinsics else training_ids[0],
        "source_image_coverage_by_calibration_scene": dict(zip(training_ids, source_support)),
        "heldout_reference_extrinsics": {label: asdict(ref.extrinsics) for label, ref in zip(heldout_ids, references)},
        "height_sensitivity_m": sensitivity_height_m,
        "variant_inference_failures": failures,
        "variant_inference_failure_rate": failures / len(variants),
        "variants": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--dataset", choices=("kitti", "kitscenes"), action="append")
    selection.add_argument("--case", choices=("kitti_native", "kitti_synthetic", "kitscenes_synthetic"), action="append")
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    parser.add_argument("--kitscenes-height-sensitivity-m", type=float)
    args = parser.parse_args()
    sensitivity = args.kitscenes_height_sensitivity_m
    if sensitivity is not None and (not np.isfinite(sensitivity) or sensitivity <= 0):
        parser.error("--kitscenes-height-sensitivity-m must be finite and positive.")

    datasets = args.dataset or ["kitti", "kitscenes"]
    selected = args.case or [
        case for dataset, case in (
            ("kitti", "kitti_native"),
            ("kitti", "kitti_synthetic"),
            ("kitscenes", "kitscenes_synthetic"),
        )
        if dataset in datasets
    ]
    config = CalibratorConfig(moge_revision=MOGE_BENCHMARK_REVISION)
    calibrator = AutoCameraCalibrator(config)
    results = {}
    if "kitti_native" in selected or "kitti_synthetic" in selected:
        samples = {sample.scene_id: sample for sample in load_kitti_samples()}
        k_train = [samples["kitti_000001"], samples["kitti_000002"]]
        k_hold = [samples["kitti_000008"]]
    if "kitti_native" in selected:
        print("KITTI native", flush=True)
        results["kitti_native_heldout"] = _evaluate_case(calibrator, k_train, k_hold)
    if "kitti_synthetic" in selected:
        print("KITTI synthetic F-theta", flush=True)
        results["kitti_synthetic_ftheta"] = _evaluate_case(
            calibrator, k_train, k_hold,
            synthetic_intrinsics=CameraIntrinsics.from_fov(
                width=1242, height=375, hfov_deg=80.0, cx=648.0, cy=158.0, distortion_model="f_theta", k1=-0.020,
            ),
            with_known_distortion=True,
        )
    if "kitscenes_synthetic" in selected:
        print("KITScenes synthetic F-theta", flush=True)
        samples = {sample.scene_id: sample for sample in load_kitscenes_samples()}
        results["kitscenes_synthetic_ftheta"] = _evaluate_case(
            calibrator, [samples["scene_0000400"], samples["scene_0000401"]], [samples["scene_0000402"]],
            synthetic_intrinsics=CameraIntrinsics.from_fov(
                width=1600, height=1000, hfov_deg=85.0, cx=845.0, cy=460.0, distortion_model="f_theta", k1=-0.020,
            ),
            sensitivity_height_m=sensitivity,
        )

    write_benchmark_report(args.output, {
        "schema_version": 2,
        "reference_manifest": read_reference_manifest(),
        "runtime": benchmark_runtime(config),
        "cases": results,
    })
    print(f"Saved held-out benchmark to {args.output}")
    return int(all(case["variant_inference_failure_rate"] == 1 for case in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
