"""Evaluate joint rig refinement against held-out ACFR camera–LiDAR board measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import scipy

from autocam_bev import CalibrationResult
from autocam_bev.calibration.observations import ObservedFrame
from autocam_bev.calibration.parameters import SUPPORTED_PARAMETERS, perturb_calibration, pixel_jacobian
from autocam_bev.calibration.refinement import refine_camera_rig
from autocam_bev.evaluation import evaluate_observed_correspondences
from autocam_bev.json_io import write_json
from benchmarks.acfr_observations import LIDAR_HEIGHT_ABOVE_ORIGIN_M, anchor_calibration, load_acfr_captures

_ACFR_REVISION = "ecda574ed902913fbc2ae50f92ad3356f318431c"
_PRIOR_ERRORS = {
    "log_focal_scale": float(np.log(1.08)),
    "height_m": 0.08,
    "pitch_down_deg": 2.0,
    "roll_deg": -1.0,
    "yaw_left_deg": 2.0,
}


def _score_case(initial: CalibrationResult, fit: list[ObservedFrame], heldout: list[ObservedFrame]) -> dict:
    result = refine_camera_rig(initial, fit)
    evaluations = {
        name: {"before": evaluate_observed_correspondences(initial, group).to_dict(),
               "after": evaluate_observed_correspondences(result.calibration, group).to_dict()}
        for name, group in (("fit", fit), ("heldout", heldout))
    }
    conditional_std = None
    if result.covariance is not None:
        covariance = result.covariance
        xyz = np.vstack([frame.points_ego for frame in heldout])
        jacobian = pixel_jacobian(result.calibration, xyz, covariance.parameters)
        variance = np.einsum("nik,kl,nil->n", jacobian, covariance.matrix, jacobian)
        conditional_std = np.sqrt(np.maximum(variance, 0)).tolist()
    return {
        "joint_refinement": result.diagnostics,
        "evaluations": evaluations,
        "heldout_parameter_only_rms_uncertainty_px_by_frame": conditional_std,
    }


def _observations_payload(frames: list[ObservedFrame]) -> dict:
    return {"frames": [
        {"frame": frame.frame_id, "points_ego": frame.points_ego.tolist(), "uv_gt": frame.pixels.tolist()}
        for frame in frames
    ]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True, help="ACFR data/vlp directory with poses.csv and images/.")
    parser.add_argument("--source-revision", default=_ACFR_REVISION, help="ACFR release or commit for provenance.")
    parser.add_argument("--output", type=Path, required=True, help="Destination of the benchmark report.")
    parser.add_argument("--export-cli-inputs", type=Path, help="Optional directory for reproducing the fit with autocam-bev-refine.")
    args = parser.parse_args()
    cv2.setNumThreads(1)

    captures, image_size, hashes = load_acfr_captures(args.captures)
    anchors = [capture for capture in captures if capture.pose_id % 5 == 1]
    fit = [capture.correspondence() for capture in captures if capture.pose_id % 5 in (2, 3, 4)]
    heldout = [capture.correspondence() for capture in captures if capture.pose_id % 5 == 0]
    init, imageboard_rmse = anchor_calibration(anchors, image_size)
    stress = perturb_calibration(init, SUPPORTED_PARAMETERS, [_PRIOR_ERRORS[name] for name in SUPPORTED_PARAMETERS])
    scores = {name: _score_case(camera, fit, heldout) for name, camera in (("anchor", init), ("perturbed", stress))}
    if args.export_cli_inputs is not None:
        destination = args.export_cli_inputs
        write_json(destination / "initial.json", init.to_dict())
        write_json(destination / "perturbed_initial.json", stress.to_dict())
        write_json(destination / "fit_observations.json", _observations_payload(fit))
        write_json(destination / "heldout_observations.json", _observations_payload(heldout))
    report = {
        "schema_version": 1,
        "source_revision": args.source_revision,
        "packages": {"numpy": np.__version__, "opencv": cv2.__version__, "scipy": scipy.__version__},
        "input_sha256": hashes,
        "reference": "lidar_board_geometric_centre_matched_to_detected_middle_checkerboard_corner",
        "virtual_origin_below_lidar_m": LIDAR_HEIGHT_ABOVE_ORIGIN_M,
        "anchor_frame_ids": [frame.pose_id for frame in anchors],
        "fit_frame_ids": [frame.frame_id for frame in fit],
        "heldout_frame_ids": [frame.frame_id for frame in heldout],
        "anchor_camera_only_checkerboard_rmse_px": imageboard_rmse,
        "anchor_hfov_deg": init.intrinsics.hfov_deg,
        "perturbations": _PRIOR_ERRORS,
        "cases": scores,
    }
    write_json(args.output, report)
    print(f"Saved ACFR refinement benchmark to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
