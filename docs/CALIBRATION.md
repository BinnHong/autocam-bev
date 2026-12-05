# Calibration stages after v0.4

`autocam_bev.calibrator` exposes the existing Python interface. The `calibration` package handles input frames, foundation model caching, perspective inference, metric depth reconstruction, road and lane geometry, and single-frame or sequence consensus. The joint refiner, covariance propagation and temporal road tracker have their own modules and entry points.

## Refine a rig with measured correspondences

Start with a JSON from `autocam-bev`. Prepare two or more fitting frames with unique IDs and paired metric ego coordinates and observed pixels. Use ISO-8855 ego coordinates for the corresponding frame. All pixels must use the calibration image resolution.

```json
{
  "frames": [
    {"frame": "rig-a-frame-010", "points_ego": [[8.2, 0.4, 0.1]], "uv_gt": [[513.0, 412.0]]},
    {"frame": "rig-a-frame-040", "points_ego": [[15.0, -1.2, 0.2]], "uv_gt": [[657.0, 355.0]]}
  ]
}
```

Use enough spatially distributed correspondences to observe the fitted parameters. The example illustrates the schema.

```sh
autocam-bev-refine --calibration initial.json \
  --observations measured_fit.json --eval-observations measured_holdout.json \
  --trajectory trajectory.json --output refined.json
```

The solver uses a robust pixel reprojection loss and one shared camera for the fitting frames. It can adjust a common focal scale, height, pitch, roll and yaw. The principal point, lens distortion and planar mounting offsets stay fixed. Saved user-supplied height or FoV stays locked. Use `--parameters` to select a smaller set. The report includes the local search bounds, initial and final scaled Jacobian rank, singular values and fit error. Rejected fits retain the input parameters and write their status to the output with exit code 2. Invalid inputs use exit code 1. The optional holdout is scored before and after refinement and must have disjoint frame IDs.

The optional trajectory output propagates the local fit covariance to each waypoint in pixel units. It is conditional on the input correspondences, residual model and linearization. It omits covariance for active-bound solutions. To use independently measured parameter covariance, pass `--covariance` with a JSON such as `{"parameters":["pitch_down_deg"],"matrix":[[0.25]],"source":"measured_repeatability"}`. Angles use degrees, height uses metres and focal perturbation is a natural-log scale factor. Invalid projections are represented by `null` waypoints.

### Validate joint refinement on measured camera and LiDAR pairs

The ACFR VLP-16 release contains 40 images and LiDAR measurements of a board placed at different positions and angles. The benchmark detects the middle inner chessboard corner in each original image and pairs it with the corresponding LiDAR board centre from `poses.csv`. This pairing approximates the alignment of the printed pattern centre and the physical board centre. It uses one point per placement and a coordinate origin 1.5 m below the LiDAR, so the fitted height expresses a vertical translation relative to that origin. [Pinned ACFR release](https://github.com/acfr/cam_lidar_calibration/tree/ecda574ed902913fbc2ae50f92ad3356f318431c/data/vlp)

Eight anchor poses estimate the F-theta lens and starting extrinsics. Twenty-four separate poses fit a shared focal scale, vertical translation, pitch, roll and yaw. The remaining eight poses supply the held-out reprojection scores. The partition assigns capture IDs with remainders 1, 2–4 and 0 after division by 5 to anchoring, fitting and evaluation, respectively. The stress case adds fixed offsets to the anchor focal scale and pose before running the same fit.

```sh
git clone --branch calib-v2 --single-branch https://github.com/acfr/cam_lidar_calibration.git third_party/acfr-cam-lidar
git -C third_party/acfr-cam-lidar checkout --detach ecda574ed902913fbc2ae50f92ad3356f318431c
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m benchmarks.evaluate_acfr_refinement \
  --captures third_party/acfr-cam-lidar/data/vlp \
  --output benchmarks/results/acfr_measured_refinement.json \
  --export-cli-inputs benchmarks/results/acfr_refine_inputs
.venv/bin/autocam-bev-refine \
  --calibration benchmarks/results/acfr_refine_inputs/initial.json \
  --observations benchmarks/results/acfr_refine_inputs/fit_observations.json \
  --eval-observations benchmarks/results/acfr_refine_inputs/heldout_observations.json \
  --output benchmarks/results/acfr_refined.json
```

| Starting calibration | Held-out RMSE before | Held-out RMSE after |
| --- | ---: | ---: |
| Anchor calibration | 13.68 px | 5.44 px |
| Perturbed anchor calibration | 71.42 px | 5.44 px |

Both fits achieved rank 5 and projected all eight held-out points. The installed CLI reproduced both held-out evaluations, and repeating the benchmark produced a byte-identical report. The local parameter covariance projected to 0.98–2.07 px RMS position sensitivity on the held-out points. This quantity is conditional on the correspondence and parameter model. The 5.44 px observed error also reflects the quality of the 3D–2D matches and camera model. The results cover one stationary rig and a single board-placement session.

## Learn and evaluate a perspective FoV profile

FoV profiles estimate model biases and correlated errors from labeled examples. The fit uses a regularized covariance and nonnegative weights. Prepare training and evaluation JSON files with distinct rig IDs. Each sample contains a rig ID, reference FoV, image size and model estimates.

```json
{
  "samples": [
    {
      "rig_id": "rig-a",
      "reference_hfov_deg": 72.0,
      "image_size": [1920, 1080],
      "model_hfov_deg": {"geocalib": 74.0, "moge": 71.0, "anycalib": 73.0}
    }
  ]
}
```

```sh
autocam-bev-fit-fov --training fit_fov.json --evaluation heldout_fov.json --output fov_profile.json
autocam-bev -i frame.jpg --fov-profile fov_profile.json
```

The fitter reports the profile and heuristic errors on the same evaluation samples. A profile is optional and applies to the pinhole pipeline. Check its independent evaluation before using it. Calibration JSON records profile use and fallback.

The dataset-group pilot uses the model estimates exported by the trajectory benchmark. Across 12 scenes with one dataset held out per fold, the mean absolute FoV error was 11.57° for the learned profile and 4.26° for the existing heuristic. The heuristic remains the default. Rebuild this comparison with the following commands.

```sh
python -m benchmarks.evaluate_datasets --skip-latency --output benchmarks/results/fov_foundation_samples.json
python -m benchmarks.evaluate_fov_profiles --benchmark-results benchmarks/results/fov_foundation_samples.json
```

## Track road-relative attitude offline

The existing calibration pipeline records the fitted camera-frame road normal and fit quality when a road-plane fit succeeds. Python callers can construct observations from `MultiFrameCalibrationReport.per_frame_results` with `RoadObservation.from_calibrated_frame(timestamp_s, frame)`. Use the frame capture timestamps in ascending order.

```json
{
  "frames": [
    {"timestamp_s": 0.0, "normal_cam": [0.0, -0.9994, 0.0349], "inlier_count": 250, "rmse_m": 0.04},
    {"timestamp_s": 0.1, "normal_cam": [0.0, -0.9986, 0.0523], "inlier_count": 260, "rmse_m": 0.04}
  ]
}
```

```sh
autocam-bev-track-road --calibration mounting.json --observations road_planes.json --output road_pose.json
```

The tracker applies a time-based filter, uses fit quality and angular changes to reject unstable observations, and reports when it holds or falls back to the mounting attitude. The output describes attitude relative to the road plane. Grade, suspension movement and mounting changes can contribute to the same signal.

## Validate a physical wide-angle camera and road pose

Evaluate the estimated lens on native images using an independently measured pixel-to-ray mapping. Compare variants on the same valid image region and report ray coverage alongside angular errors. For road attitude, align the LiDAR sweep with the camera exposure using recorded ego poses. Fit the LiDAR road plane independently, then compare per-frame camera estimates, tracked attitude and the fixed mounting estimate on the same frame pairs.

Use captures you are authorized to evaluate. Publish input files, calibration metadata, overlays and scores only if the applicable terms permit release. NVIDIA's dataset agreement includes related benchmark results and performance data in its confidentiality terms. [NVIDIA dataset agreement, §3](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/blob/main/README.md#nvidia-autonomous-vehicle-dataset-license-agreement)

## Load an Alpamayo NIM trajectory response

Pass a saved canonical trajectory response directly to the existing overlay command.

```sh
autocam-bev -i frame_at_prediction_time.jpg --trajectory alpamayo-response.json
```

The adapter reads the 64 predicted XYZ positions and corresponding 3×3 rotations per candidate. It preserves waypoint timing and vehicle heading through resampling. The BEV uses the horizontal components in the ego frame at prediction time. Use an image and camera calibration that share the same capture time and ego origin. Candidate display weights are uniform. [NVIDIA response format](https://docs.nvidia.com/nim/alpamayo/tasks)

### Prepare a request from a synchronized capture

Create a capture manifest with the following fields. Use one clock for all timestamps. Camera paths are absolute or relative to the manifest directory.

| Field | Value |
| --- | --- |
| `prediction_timestamp_us` | Integer prediction timestamp in microseconds. |
| `cameras` | Ordered list of objects with `name` and `frames`. Use an Alpamayo driving-camera name such as `front_wide` or `camera_front_wide_120fov`. |
| `cameras[].frames` | Same frame count for each camera. Each frame has `timestamp_us` and `path`, in chronological capture order. Use JPEG, PNG, WebP or BMP of identical dimensions. |
| `ego_poses` | Chronological list of objects with `timestamp_us`, `xyz_world_m` and `rotation_world_from_ego`. The translation has three entries in metres. The 3×3 rotation maps the ISO-8855 vehicle axes into the world frame. |

Place the frames approximately 0.1 s apart and end at the prediction time. The default camera tolerance is 20 ms from each expected slot, with all frames captured at or before the prediction timestamp. Supply poses covering the full 1.5 s history. The builder interpolates translation linearly and rotation with spherical interpolation, using a default maximum interpolation gap of 200 ms. The output contains 16 poses at 0.1 s intervals ending at the origin with identity rotation. Use `--max-frame-skew-us` and `--max-pose-gap-us` to set tolerances for your capture. [NVIDIA input conventions](https://docs.nvidia.com/nim/alpamayo/preparing-inputs)

```sh
autocam-bev-prepare-nim --capture capture.json --output request.json
```

### Submit a prepared request to NIM

Use the local request or a canonical request created with NVIDIA's payload builder. The image used for the overlay and its calibration must share the prediction time and ego origin. [NVIDIA quickstart](https://docs.nvidia.com/nim/alpamayo/quickstart-guide#run-an-http-trajectory-request)

```sh
autocam-bev-query-nim --endpoint "$NIM_URL/v1/infer" \
  --request request.json --output alpamayo-response.json
autocam-bev -i frame_at_prediction_time.jpg --trajectory alpamayo-response.json
```

For a server requiring a bearer token, use `--token-env NAME` with the name of the environment variable holding the token. The client sends a single request, validates the returned trajectory and writes the response with its original metadata. Automated tests cover request preparation and validation, response decoding and rendering. A loopback server returning simulated trajectories exercised the installed commands from capture preparation through overlay generation. The HTTP client check also verified redirect handling. A live Alpamayo deployment is needed to verify inference and prediction behavior. [NVIDIA inference API](https://docs.nvidia.com/nim/alpamayo/api-reference/inference/infer)

### Score an Alpamayo response against recorded future motion

The score requires a saved NIM response and a reference JSON with `prediction_timestamp_us` and `ego_poses` in the capture-manifest format. Use the prediction timestamp of the original request. Supply measured poses covering that timestamp and the full forecast horizon. The evaluator interpolates the poses into the vehicle frame at prediction time and uses the future sample times declared by the response. The default maximum interpolation gap is 200 ms, configurable with `--max-pose-gap-us`.

The report gives each candidate's mean planar displacement error (ADE), final planar displacement error (FDE), mean absolute heading error and final heading error. The minimum ADE and FDE each carry the winning candidate index, counted from 1 in response order. Heading error uses the shortest difference between angles. Reported digests identify the exact response and reference files.

```sh
autocam-bev-evaluate-nim --response alpamayo-response.json \
  --reference measured-future.json --output trajectory-scores.json
```
