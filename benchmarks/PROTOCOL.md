# AutoCam-BEV benchmark protocol

Version 2 writes fresh reports under `benchmarks/results/`. The results committed alongside the scripts and the corresponding README tables are v0.3 snapshots. Compare runs made with the same protocol, source revisions and calibration priors.

## Run the benchmarks

```sh
bash setup_env.sh
.venv/bin/python -m benchmarks.evaluate_datasets --skip-latency
.venv/bin/python -m benchmarks.evaluate_wide_angle_heldout
```

Repeat `--dataset` to select a subset. The held-out command can also run individual scenarios through `--case`. Use `--output PATH` for a separate report. The trajectory command accepts `--visualization PATH` to render a panel when a successful scene is available from each dataset. Run `.venv/bin/python -m pytest -m 'not model_integration'` for the validation suite that runs in CI. Run the full suite with foundation model sources and checkpoints installed.

Pass `--ablate-anycalib` to repeat the trajectory run with AnyCalib disabled. Both runs use the same inputs, MoGe settings and evaluation priors. The paired mean difference uses scenes with scores for both runs and a successful AnyCalib estimate in the full run.

The v0.4 reference run covered 12 scenes across the four datasets. Of 284 eligible reference points, 282 had valid predictions. For the 12 paired scenes, the mean of the per-scene trajectory reprojection errors was 43.124 px with AnyCalib and 50.797 px with AnyCalib disabled.

Both accuracy scripts reset the Python, NumPy, OpenCV and PyTorch random seeds before each inference. Reports record the seed, thread counts, model checkout revisions, package versions and hashes of locally cached checkpoints. Compare scores with the same dependencies, device and thread settings.

The native NCF evaluation measures camera ray agreement and time-aligned LiDAR road attitude in a physical wide-angle rig. The calibration guide describes the local capture inputs, pilot results and repeatable commands. [Native wide-angle and road evaluation](../docs/CALIBRATION.md#validate-a-physical-wide-angle-camera-and-road-pose)

The ACFR evaluation uses separate board placements to initialize, refine and score one camera–LiDAR rig. It pairs pixels detected in the original images with published LiDAR board centres. [Measured-correspondence validation](../docs/CALIBRATION.md#validate-joint-refinement-on-measured-camera-and-lidar-pairs)

The NCF trajectory replay measures position and heading errors against recorded future ego poses at the same timestamps as the forecast. It accepts a saved Alpamayo response and can run a constant-velocity baseline. [Future-motion scoring](../docs/CALIBRATION.md#score-an-alpamayo-response-against-recorded-future-motion)

## References and comparisons

The [reference manifest](gt_manifest.json) lists the source revisions, measurement methods and assumptions for each dataset. Cityscapes and the nuScenes example provide calibration metadata. The KITTI height and road orientation come from a plane fitted to Velodyne points. Its vehicle-origin offsets are benchmark priors. KITScenes provides the camera transform and an expert-like path. The KITScenes road height prior uses 1.60 m for the LiDAR origin above the road. Its resulting camera height is approximate.

- **Trajectory reprojection** projects the same waypoints through the reference camera and the unchanged prediction. Cityscapes, nuScenes and KITTI use a generated flat-road centerline. KITScenes uses its provided path.
- **Conditional trajectory reprojection** supplies the reference longitudinal offset to a copy of the prediction. The report records this condition separately. The GeoCalib baseline uses the same configured longitudinal prior as AutoCam-BEV and a fixed 1.50 m height.
- **Center and edge validation** compares predicted and reference projections of a generated road grid. KITTI frames `000001` and `000002` are calibration inputs, and `000008` is held out. KITScenes uses scenes `0000400` and `0000401` for calibration and `0000402` for evaluation. Native fixed-center runs use principal point metadata from the calibration split.
- **Synthetic F-theta cases** warp existing source images to a prescribed camera model. Pixels outside the source field of view are filled with black. The report records the fraction of supported pixels for the calibration images. The evaluation grid is restricted to the source field of view before scoring. This measures performance on synthetic image warps. Real wide-angle validation requires images from a physical lens and independent reference data.
- **KITScenes height sensitivity** is optional. Pass `--kitscenes-height-sensitivity-m 1.87` to evaluate the same predictions with that alternative height. The primary report always uses the dataset-derived reference and records its extrinsics.
- **Observed 3D–2D pairs** can be evaluated through the CLI with `--eval-gt-json`. Supply image coordinates from an independent measurement process and 3D points in the vehicle coordinate frame. Keep the image resolution consistent with the calibration. An example input follows.

```json
{
  "frames": [
    {
      "frame": "heldout_000008",
      "points_ego": [[8.2, 0.4, 0.0], [15.0, -1.2, 0.0]],
      "uv_gt": [[513.0, 412.0], [657.0, 355.0]]
    }
  ]
}
```

The example illustrates the schema. The points are illustrative.

The CLI also accepts a reference calibration JSON in place of observed pairs. That input generates synthetic points and uses the historical longitudinal-alignment default. The report identifies both properties.

## Denominators and statistics

Eligibility is determined by the reference before inspecting the prediction. Model-projected points must be in front of the reference camera and inside the image with a two-pixel margin. Observed 3D–2D pairs require finite 3D points and observed pixels inside the image.

- **Valid projection rate** divides finite predictions at sufficient positive depth by eligible reference points. Invalid predictions remain in the denominator. A frame with eligible points and zero valid projections counts as a projection failure. Frames without eligible points are counted separately.
- **In-frame prediction rate** uses the same denominator. Finite off-image predictions still contribute their pixel error.
- **Reprojection error** reports mean, median, RMSE, P95 and maximum on valid pairs. Empty groups serialize to JSON `null`. Scene averages state how many scenes contributed. Single-frame inference failures are recorded separately.
- **BEV backprojection error** uses the reference pixel and the predicted camera to recover a ground-plane position. It reports error in metres together with the number of valid intersections. This measures agreement with the reference camera and the supplied flat-ground path.
- **Self-supervised contour residuals** measure fit consistency. The contour counts expose how many candidates reach scoring and how many the 45 px median-residual gate discards.

Use independent rigs or sequences for statistical confidence intervals. Grid points from one frame share the same calibration and model errors. Treating them as independent would overstate precision.

## Geometry and observability

Ego coordinates use ISO-8855 with X forward, Y left and Z up. The camera frame uses OpenCV axes with X right, Y down and Z forward. An ego point projects from `R_ego_to_cam @ (point_ego - t_cam_in_ego)`. The pinhole and radial implementations are checked against OpenCV `projectPoints`, and the F-theta polynomial is checked against `fisheye.projectPoints` within the forward hemisphere.

Scaling both scene points and camera translation by the same factor leaves an image projection invariant. Absolute height therefore depends on metric depth, an external measurement or another scale constraint. Road-relative yaw and lateral position depend on usable lane or motion evidence. Longitudinal position relative to the vehicle origin comes from the configured prior or caller input. A solver can improve consistency only for parameters supported by the available observations.

New calibrations record the sources of height, longitudinal offset and principal point under `diagnostics.parameter_sources`. The longitudinal offset remains a prior. The height source distinguishes a supplied value, a metric-depth plane estimate and a fallback. Multiframe results identify when only some frames produced a road-plane fit.
