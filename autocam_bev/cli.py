"""Command-line interface for variable-frame camera auto-calibration, F-theta/optical-center support,
and held-out Center vs. Edge reprojection error evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import cv2

from .calibration.fusion import FoVFusionProfile
from .calibrator import (
    AutoCameraCalibrator,
    CalibratorConfig,
    load_calibration_frames,
)
from .evaluation import (
    evaluate_heldout_correspondences_json,
    evaluate_heldout_frames_self_supervised,
    split_calibration_and_heldout_frames,
)
from .overlay import (
    render_bev_topdown_panel,
    render_diagnostic_composite,
    render_trajectory_overlay,
)
from .trajectory import load_trajectories, make_demo_alpamayo_trajectories


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autocam-bev",
        description=(
            "Accept 1..N front-facing frames (images, folder, or video), infer locked camera "
            "intrinsics & extrinsics (including measured optical center and F-theta wide-angle lens model), "
            "report Center vs. Edge reprojection error on held-out frames, and generate an example overlay."
        ),
    )
    parser.add_argument(
        "--image",
        "-i",
        nargs="+",
        default=None,
        help="One or more front-camera image paths (e.g. -i f1.jpg f2.jpg f3.jpg).",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Directory containing sequential front-camera frames.",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Front-camera video file (.mp4, .mov, .avi) to sample frames from.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=6,
        help="Maximum number of calibration frames sampled from folder/video/list (default: 6).",
    )
    parser.add_argument(
        "--camera-model",
        default="pinhole",
        choices=["pinhole", "simple_radial", "radial", "simple_divisional", "f_theta"],
        help="Camera projection / lens model (use 'f_theta' for wide-angle equidistant / F-theta lenses).",
    )
    parser.add_argument(
        "--optical-center",
        nargs=2,
        type=float,
        metavar=("CX", "CY"),
        default=None,
        help="Measured optical center (cx, cy) in pixels to lock during multi-frame calibration.",
    )
    parser.add_argument(
        "--known-distortion",
        nargs="+",
        type=float,
        default=None,
        help="Optional measured distortion coefficients (k1 [k2 k3 k4]) for radial or f_theta lens.",
    )
    parser.add_argument(
        "--eval-image",
        nargs="+",
        default=None,
        help="Held-out frame image path(s) NOT used in calibration, for Center vs. Edge reprojection evaluation.",
    )
    parser.add_argument(
        "--eval-dir",
        default=None,
        help="Directory of held-out frames NOT used in calibration.",
    )
    parser.add_argument(
        "--holdout-frames",
        type=int,
        default=0,
        help="Automatically hold out M frames from the input sequence/video (excluded from calibration) for validation.",
    )
    parser.add_argument(
        "--eval-gt-json",
        default=None,
        help="Optional Ground-Truth calibration or 3D-2D correspondences JSON for exact held-out Center vs. Edge error.",
    )
    parser.add_argument(
        "--center-radius-ratio",
        type=float,
        default=0.50,
        help="Normalized half-diagonal radius boundary separating Center (< ratio) and Edge (>= ratio) regions (default: 0.50).",
    )
    parser.add_argument(
        "--trajectory",
        "-t",
        default=None,
        help="Path to 2D BEV trajectory file (.json, .csv, .npy). If omitted, uses --preset.",
    )
    parser.add_argument(
        "--preset",
        default="multimodal_highway",
        choices=[
            "straight",
            "lane_change_left",
            "lane_change_right",
            "gentle_left_curve",
            "gentle_right_curve",
            "multimodal_highway",
            "multimodal_urban_curve",
        ],
        help="Verification Alpamayo trajectory preset when --trajectory is not supplied.",
    )
    parser.add_argument(
        "--coord-convention",
        default="iso8855_x_fwd_y_left",
        choices=["iso8855_x_fwd_y_left", "x_right_y_fwd"],
        help="Coordinate convention of input trajectory file.",
    )
    parser.add_argument(
        "--longitudinal-offset",
        type=float,
        help="Longitudinal distance (m) from trajectory origin to camera (+X_ego, default prior: 1.50 m).",
    )
    parser.add_argument(
        "--known-hfov",
        type=float,
        default=None,
        help="Optional prior horizontal FoV (deg) if camera lens spec is known.",
    )
    parser.add_argument(
        "--fov-profile", type=Path,
        help="Optional empirical FoV fusion profile for pinhole calibration.",
    )
    parser.add_argument(
        "--known-height",
        type=float,
        default=None,
        help="Optional known camera mounting height above road (m).",
    )
    parser.add_argument(
        "--lane-width-prior",
        type=float,
        default=None,
        help="Optional standard lane width (e.g., 3.6 m) to softly refine metric scale.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default="outputs",
        help="Directory to write locked calibration JSON and example overlay image.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Filename prefix for outputs (defaults to input file/folder/video stem).",
    )
    parser.add_argument(
        "--save-diagnostics",
        action="store_true",
        help="Also save IPM top-view (<prefix>_bev_topview.jpg) and 2x2 diagnostic composite (<prefix>_diagnostic_2x2.jpg).",
    )
    parser.add_argument(
        "--speed-preset",
        default="balanced",
        choices=["fast", "balanced", "high"],
        help="Speed/accuracy preset for MoGe-2 3D geometry (fast=512px/600tok, balanced=640px/1200tok, high=800px/1800tok).",
    )
    parser.add_argument("--no-grid", action="store_true", help="Disable metric ground grid on example overlay.")
    parser.add_argument("--no-hud", action="store_true", help="Disable calibration HUD box on example overlay.")
    return parser


def _resolve_prefix(args: argparse.Namespace, n_calib: int) -> str:
    if args.output_prefix:
        return str(args.output_prefix)
    if args.video:
        return Path(args.video).stem
    if args.image_dir:
        return Path(args.image_dir).resolve().name
    if args.image:
        first_stem = Path(args.image[0]).stem
        return first_stem if n_calib == 1 else f"{first_stem}_consensus{n_calib}f"
    return "camera"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.image and not args.image_dir and not args.video:
        parser.error("Provide at least one input source: --image (-i), --image-dir, or --video.")

    total_sample_cap = args.max_frames + max(int(args.holdout_frames), 0) if args.max_frames > 0 else 0
    try:
        all_frames_bgr, all_labels = load_calibration_frames(
            image_paths=args.image,
            image_dir=args.image_dir,
            video_path=args.video,
            max_frames=total_sample_cap,
        )
        if args.holdout_frames > 0:
            frames_bgr, frame_labels, eval_frames_bgr, eval_labels = split_calibration_and_heldout_frames(
                all_frames_bgr, all_labels, holdout_count=args.holdout_frames
            )
        else:
            frames_bgr, frame_labels = all_frames_bgr, all_labels
            eval_frames_bgr, eval_labels = [], []

        if args.eval_image or args.eval_dir:
            ext_f, ext_l = load_calibration_frames(
                image_paths=args.eval_image,
                image_dir=args.eval_dir,
                max_frames=12,
            )
            eval_frames_bgr.extend(ext_f)
            eval_labels.extend(ext_l)
    except Exception as exc:
        print(f"Error loading input/held-out frames: {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preset_map = {
        "fast": (512, 600),
        "balanced": (640, 1200),
        "high": (800, 1800),
    }
    inf_w, n_tok = preset_map[args.speed_preset]

    pp_xy = (float(args.optical_center[0]), float(args.optical_center[1])) if args.optical_center else None
    dist_tuple = tuple(float(x) for x in args.known_distortion) if args.known_distortion else None
    profile = None
    if args.fov_profile:
        if args.camera_model != "pinhole":
            parser.error("--fov-profile requires --camera-model pinhole.")
        try:
            raw_profile = json.loads(args.fov_profile.read_text(encoding="utf-8"))
            profile = FoVFusionProfile.from_dict(raw_profile.get("profile", raw_profile))
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            print(f"Error loading FoV profile: {exc}", file=sys.stderr)
            return 1

    cfg = CalibratorConfig(
        camera_model=args.camera_model,
        principal_point_xy=pp_xy,
        known_distortion=dist_tuple,
        use_anycalib=(args.speed_preset != "fast"),
        moge_infer_width=inf_w,
        moge_num_tokens=n_tok,
        lane_width_scale_prior_m=args.lane_width_prior,
        fov_fusion_profile=profile,
    )
    calibrator = AutoCameraCalibrator(cfg)

    t0 = time.perf_counter()
    report = calibrator.calibrate_frames(
        frames_bgr,
        camera_model=args.camera_model,
        principal_point_xy=pp_xy,
        known_distortion=dist_tuple,
        longitudinal_offset_m=args.longitudinal_offset,
        known_hfov_deg=args.known_hfov,
        known_height_m=args.known_height,
    )
    dt_s = time.perf_counter() - t0

    calib = report.calibration
    rep_bgr = report.representative_frame_bgr
    rep_art = report.representative_artifacts
    rep_label = frame_labels[report.representative_index]

    # Evaluate Center vs. Edge reprojection error on held-out frames if provided
    heldout_report = None
    if args.eval_gt_json:
        heldout_report = evaluate_heldout_correspondences_json(
            calib,
            args.eval_gt_json,
            center_radius_ratio=args.center_radius_ratio,
        )
    elif eval_frames_bgr:
        heldout_report = evaluate_heldout_frames_self_supervised(
            calib,
            eval_frames_bgr,
            heldout_labels=eval_labels,
            center_radius_ratio=args.center_radius_ratio,
        )

    if heldout_report is not None:
        calib.diagnostics.heldout_reprojection = heldout_report.to_dict()

    if args.trajectory:
        trajs = load_trajectories(args.trajectory, coord_convention=args.coord_convention)
    else:
        trajs = make_demo_alpamayo_trajectories(preset=args.preset)

    prefix = _resolve_prefix(args, len(frames_bgr))
    json_path = out_dir / f"{prefix}_calibration.json"
    overlay_path = out_dir / f"{prefix}_example_overlay.jpg"

    calib.save_json(str(json_path))

    overlay_img = render_trajectory_overlay(
        rep_bgr,
        calib,
        trajs,
        draw_ground_grid=not args.no_grid,
        draw_horizon_and_vp=True,
        draw_hud=not args.no_hud,
        scene_depth_m=rep_art.depth_map_m,
    )
    cv2.imwrite(str(overlay_path), overlay_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

    saved_paths = [json_path, overlay_path]
    if args.save_diagnostics:
        bev_path = out_dir / f"{prefix}_bev_topview.jpg"
        diag_path = out_dir / f"{prefix}_diagnostic_2x2.jpg"
        bev_img = render_bev_topdown_panel(rep_bgr, calib, trajs)
        cv2.imwrite(str(bev_path), bev_img, [cv2.IMWRITE_JPEG_QUALITY, 94])
        diag_img = render_diagnostic_composite(
            rep_bgr,
            calib,
            trajs,
            depth_map_m=rep_art.depth_map_m,
            road_inlier_mask=rep_art.road_inlier_mask,
            lane_segments=rep_art.lane_segments,
        )
        cv2.imwrite(str(diag_path), diag_img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        saved_paths.extend([bev_path, diag_path])

    intr = calib.intrinsics
    extr = calib.extrinsics
    diag = calib.diagnostics
    tm = diag.timing_ms
    n_used = diag.num_frames_used

    print(
        f"=== Auto-Calibration Complete ({n_used} calib frame{'s' if n_used > 1 else ''} | "
        f"{dt_s:.2f}s wall | {tm.get('total_ms', 0):.0f}ms warm inference on {calibrator.device}) ==="
    )
    print(f"  Representative  : [{report.representative_index + 1}/{n_used}] {rep_label}")
    if n_used > 1 and diag.frame_dispersion:
        dp = diag.frame_dispersion
        print(
            f"  Frame Dispersion: std(HFoV)={dp.get('hfov_std_deg', 0):.2f} deg | "
            f"std(h)={dp.get('height_std_m', 0):.3f}m | "
            f"std(Pitch)={dp.get('pitch_std_deg', 0):.2f} deg | "
            f"std(Yaw)={dp.get('yaw_std_deg', 0):.2f} deg"
        )
    print(
        f"  Lens & Center   : {intr.width}x{intr.height} | model={intr.distortion_model} (k1={intr.k1:+.4f}) | "
        f"cx={intr.cx:.1f}, cy={intr.cy:.1f} [{diag.principal_point_source}]"
    )
    print(f"  Intrinsics      : fx={intr.fx:.1f}px, fy={intr.fy:.1f}px, HFoV={intr.hfov_deg:.2f} deg, VFoV={intr.vfov_deg:.2f} deg")
    print(f"  Mounting Pose   : Height={extr.height_m:.3f}m, Lateral={extr.lateral_offset_m:+.3f}m, Longitudinal={extr.longitudinal_offset_m:+.2f}m")
    print(f"  Orientation     : Pitch(down)={extr.pitch_down_deg:+.2f} deg, Roll={extr.roll_deg:+.2f} deg, Yaw(left)={extr.yaw_left_deg:+.2f} deg")
    if diag.estimated_lane_width_m is not None:
        print(f"  Ego-Lane BEV    : Width={diag.estimated_lane_width_m:.2f}m")
    if heldout_report is not None:
        for line in heldout_report.format_summary_lines():
            print(line)
    print(f"  Confidence      : {diag.overall_confidence:.2f} (Road RANSAC inliers={diag.road_plane_inlier_count}, RMSE={diag.road_plane_rmse_m}m)")
    print("  Saved Outputs   :")
    for p in saved_paths:
        print(f"    - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
