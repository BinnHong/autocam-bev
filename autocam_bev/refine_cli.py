"""Offline rig refinement, held-out validation and trajectory sensitivity."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from numpy.linalg import LinAlgError

from .calibration.observations import load_observed_frames
from .calibration.parameters import SUPPORTED_PARAMETERS
from .calibration.refinement import refine_camera_rig
from .calibration.uncertainty import ParameterCovariance, project_bev_with_uncertainty
from .camera_model import CalibrationResult
from .evaluation import evaluate_observed_correspondences
from .json_io import write_json
from .trajectory import load_trajectories


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True, help="Starting calibration JSON.")
    parser.add_argument("--observations", type=Path, required=True, help="Fitting frames with observed 3D–2D pairs.")
    parser.add_argument("--eval-observations", type=Path, help="Disjoint observations used only for scoring.")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the calibration and diagnostics.")
    parser.add_argument("--parameters", choices=SUPPORTED_PARAMETERS, nargs="+", help="Parameters allowed to change.")
    parser.add_argument("--loss-scale-px", type=float, default=3.0, help="Pixel scale of the robust reprojection loss.")
    parser.add_argument("--trajectory", type=Path, help="BEV trajectory file in ISO-8855 coordinates.")
    parser.add_argument("--covariance", type=Path, help="Optional supplied covariance for trajectory uncertainty.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        initial = CalibrationResult.load_json(str(args.calibration))
        fit_frames = load_observed_frames(args.observations)
        eval_frames = load_observed_frames(args.eval_observations) if args.eval_observations else []
        overlap = {frame.frame_id for frame in fit_frames} & {frame.frame_id for frame in eval_frames}
        if overlap:
            raise ValueError(f"Fitting and held-out frames overlap: {', '.join(sorted(overlap))}.")

        result = refine_camera_rig(initial, fit_frames, parameters=args.parameters, loss_scale_px=args.loss_scale_px)
        report = dict(result.diagnostics)
        if eval_frames:
            report["heldout"] = {
                "before": evaluate_observed_correspondences(initial, eval_frames).to_dict(),
                "after": evaluate_observed_correspondences(result.calibration, eval_frames).to_dict(),
            }
        covariance = result.covariance
        if args.covariance:
            covariance = ParameterCovariance.from_dict(json.loads(args.covariance.read_text(encoding="utf-8")))
        if args.trajectory:
            if covariance is None:
                report["trajectory_uncertainty"] = {"status": "covariance_unavailable"}
            else:
                report["trajectory_uncertainty"] = [
                    {
                        "label": trajectory.label,
                        **project_bev_with_uncertainty(result.calibration, trajectory.xy, covariance),
                    }
                    for trajectory in load_trajectories(args.trajectory)
                ]
        updated = replace(result.calibration, diagnostics=replace(result.calibration.diagnostics, joint_refinement=report))
        write_json(args.output, updated.to_dict())
    except (OSError, ValueError, KeyError, LinAlgError) as exc:
        print(f"Could not refine camera calibration: {exc}", file=sys.stderr)
        return 1

    print(f"Joint refinement {report['status']}. Saved {args.output}")
    return 0 if report["status"] == "refined" else 2


if __name__ == "__main__":
    raise SystemExit(main())
