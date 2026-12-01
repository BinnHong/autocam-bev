"""Command-line interface for single-image camera auto-calibration and E2E BEV trajectory overlay."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import cv2

from .calibrator import AutoCameraCalibrator, CalibratorConfig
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
            "Infer camera intrinsics (FoV, focal, distortion) & extrinsics (height, pitch, roll, "
            "yaw, lateral offset) from a single front-facing photo and overlay 2D BEV (Alpamayo/E2E) trajectories."
        ),
    )
    parser.add_argument("--image", "-i", required=True, help="Path to input front-camera image.")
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
        help="Demo Alpamayo trajectory preset when --trajectory is not supplied.",
    )
    parser.add_argument(
        "--coord-convention",
        default="iso8855_x_fwd_y_left",
        choices=["iso8855_x_fwd_y_left", "x_right_y_fwd"],
        help="Coordinate convention of input trajectory file.",
    )
    parser.add_argument(
        "--camera-model",
        default="pinhole",
        choices=["pinhole", "simple_radial", "simple_divisional"],
        help="Camera projection / lens distortion model.",
    )
    parser.add_argument(
        "--longitudinal-offset",
        type=float,
        default=1.50,
        help="Longitudinal distance (m) from trajectory origin (e.g. rear axle) to camera (+X_ego).",
    )
    parser.add_argument(
        "--known-hfov",
        type=float,
        default=None,
        help="Optional prior horizontal FoV (deg) if camera lens spec is known.",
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
        help="Directory to write calibration JSON, overlay image, BEV top-view, and 2x2 diagnostics.",
    )
    parser.add_argument(
        "--speed-preset",
        default="balanced",
        choices=["fast", "balanced", "high"],
        help="Speed/accuracy trade-off preset for MoGe-2 3D geometry (fast=512px/600tok, balanced=640px/1200tok, high=800px/1800tok).",
    )
    parser.add_argument("--no-grid", action="store_true", help="Disable metric ground grid on overlay.")
    parser.add_argument("--no-hud", action="store_true", help="Disable calibration HUD box on overlay.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    img_path = Path(args.image)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"Error: Unable to read image {img_path}", file=sys.stderr)
        return 1

    preset_map = {
        "fast": (512, 600),
        "balanced": (640, 1200),
        "high": (800, 1800),
    }
    inf_w, n_tok = preset_map[args.speed_preset]

    cfg = CalibratorConfig(
        camera_model=args.camera_model,
        moge_infer_width=inf_w,
        moge_num_tokens=n_tok,
        longitudinal_offset_m=args.longitudinal_offset,
        lane_width_scale_prior_m=args.lane_width_prior,
    )
    calibrator = AutoCameraCalibrator(cfg)

    t0 = time.perf_counter()
    artifacts = calibrator.calibrate(
        bgr,
        camera_model=args.camera_model,
        longitudinal_offset_m=args.longitudinal_offset,
        known_hfov_deg=args.known_hfov,
        known_height_m=args.known_height,
        return_artifacts=True,
    )
    dt_s = time.perf_counter() - t0
    calib = artifacts.result

    if args.trajectory:
        trajs = load_trajectories(args.trajectory, coord_convention=args.coord_convention)
    else:
        trajs = make_demo_alpamayo_trajectories(preset=args.preset)

    stem = img_path.stem
    json_path = out_dir / f"{stem}_calibration.json"
    overlay_path = out_dir / f"{stem}_overlay.jpg"
    bev_path = out_dir / f"{stem}_bev_topview.jpg"
    diag_path = out_dir / f"{stem}_diagnostic_2x2.jpg"

    calib.save_json(str(json_path))

    overlay_img = render_trajectory_overlay(
        bgr,
        calib,
        trajs,
        draw_ground_grid=not args.no_grid,
        draw_horizon_and_vp=True,
        draw_hud=not args.no_hud,
        scene_depth_m=artifacts.depth_map_m,
    )
    cv2.imwrite(str(overlay_path), overlay_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

    bev_img = render_bev_topdown_panel(bgr, calib, trajs)
    cv2.imwrite(str(bev_path), bev_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

    diag_img = render_diagnostic_composite(
        bgr,
        calib,
        trajs,
        depth_map_m=artifacts.depth_map_m,
        road_inlier_mask=artifacts.road_inlier_mask,
        lane_segments=artifacts.lane_segments,
    )
    cv2.imwrite(str(diag_path), diag_img, [cv2.IMWRITE_JPEG_QUALITY, 93])

    intr = calib.intrinsics
    extr = calib.extrinsics
    diag = calib.diagnostics
    tm = diag.timing_ms
    print(f"=== Auto-Calibration Complete ({dt_s:.2f}s wall incl. model init | {tm.get('total_ms', 0):.0f}ms warm inference on {calibrator.device}) ===")
    if tm:
        print(
            f"  Stage Latency   : GeoCalib={tm.get('geocalib_ms', 0):.0f}ms | "
            f"MoGe-2={tm.get('moge_forward_ms', 0):.0f}ms | "
            f"RoadRANSAC={tm.get('road_plane_ransac_ms', 0):.0f}ms | "
            f"LaneVP+BEV={tm.get('lane_vp_bev_ms', 0):.0f}ms"
        )
    print(f"  Image Size      : {intr.width} x {intr.height} ({intr.distortion_model}, k1={intr.k1:+.4f})")
    print(f"  Intrinsics      : fx={intr.fx:.1f}px, fy={intr.fy:.1f}px, HFoV={intr.hfov_deg:.2f} deg, VFoV={intr.vfov_deg:.2f} deg")
    print(f"  Mounting Pose   : Height={extr.height_m:.3f}m, Lateral={extr.lateral_offset_m:+.3f}m, Longitudinal={extr.longitudinal_offset_m:+.2f}m")
    print(f"  Orientation     : Pitch(down)={extr.pitch_down_deg:+.2f} deg, Roll={extr.roll_deg:+.2f} deg, Yaw(left)={extr.yaw_left_deg:+.2f} deg")
    if diag.estimated_lane_width_m is not None:
        print(f"  Ego-Lane BEV    : Width={diag.estimated_lane_width_m:.2f}m (Left={diag.left_lane_y_m:+.2f}m, Right={diag.right_lane_y_m:+.2f}m)")
    print(f"  Confidence      : {diag.overall_confidence:.2f} (Road RANSAC inliers={diag.road_plane_inlier_count}, RMSE={diag.road_plane_rmse_m}m)")
    print(f"  Saved Outputs   :\n    - {json_path}\n    - {overlay_path}\n    - {bev_path}\n    - {diag_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
