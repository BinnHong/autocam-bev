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

The NCF benchmark accepts a local capture directory containing the unrectified video, native lens metadata, and camera timestamps. The road case also reads the ego poses, LiDAR timestamps and the selected LiDAR sweeps. Keep the original capture files in local storage under their dataset terms. The report stores a hash for every input used by the selected case. [NCF capture source](https://huggingface.co/datasets/JocelynW/NCF) · [NVIDIA FTheta model](https://docs.nvidia.com/nurec/ncore/reference/apis/data.v3.html)

After `bash setup_env.sh`, install the optional Parquet reader with `uv pip install --python .venv/bin/python pyarrow==26.0.1` or `.venv/bin/pip install pyarrow==26.0.1`. These commands reproduce the two pilot cases with locally available model weights and NCF files.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
revision=59fe7cebb007af9f1ad315270846e1ce3c8dc2bd
clip_dir=/path/to/clips/NCF-01__e9d14055
.venv/bin/python -m benchmarks.evaluate_ncf --clip-dir "$clip_dir" \
  --source-revision "$revision" --case optics --sweeps 10 30 \
  --output benchmarks/results/ncf_native_optics.json
.venv/bin/python -m benchmarks.evaluate_ncf --clip-dir "$clip_dir" \
  --source-revision "$revision" --case road --sweeps 50 51 52 53 54 55 56 57 \
  --output benchmarks/results/ncf_road_pose.json
```

The optics case compared 14,400 native pixels with the incidence rays from the published pixel-distance polynomial. The reference horizontal FoV was 119.68°. Pinhole and F-theta with automatic calibration had mean ray errors of 19.43° and 17.43°. F-theta with the measured optical centre and automatically estimated FoV had a 4.96° mean ray error and estimated 103.88° horizontal FoV.

The road case used the published optics as a prior to estimate per-frame camera road normals. The LiDAR reference fits a plane independently in a forward road region after aligning each sweep centre with the camera exposure time using interpolated ego poses. The exposure and sweep times were 12.8–13.2 ms apart, and the LiDAR planes had 1.55–1.70 cm inlier RMSE. On the same eight camera and LiDAR pairs, raw pitch/roll MAE was 0.69°/0.72°, filtered MAE was 0.33°/0.89°, and the fixed mounting MAE was 0.40°/1.15°. The temporal filter reduced pitch error and increased roll error relative to the raw observations. This pilot covers one rig, and the LiDAR road comparison spans 0.7 seconds. The reference uses one pose per LiDAR sweep and one per image, so point-level LiDAR deskew and rolling-shutter correction are outside this comparison. Both cases returned identical scores on repeat runs in the same environment.

### Check larger attitude changes and more native clips

Select two disjoint 16-frame windows from NCF-01 using recorded rig attitudes before running camera inference or fitting any LiDAR planes. Exclude the original pilot frames, select the greatest pitch excursion first, and then select the greatest roll excursion from the remaining windows. The selected sweeps are 100–115 for pitch and 65–80 for roll. The recorded rig angles used for selection are world-relative. The evaluation still scores road-relative angles against LiDAR.

```bash
.venv/bin/python -m benchmarks.select_ncf_motion --clip-dir "$clip_dir" \
  --exclude-sweeps 50 51 52 53 54 55 56 57 --output benchmarks/results/ncf_motion_windows.json
.venv/bin/python -m benchmarks.evaluate_ncf --clip-dir "$clip_dir" \
  --source-revision "$revision" --case road --sweeps $(seq 100 115) \
  --output benchmarks/results/ncf_pitch_window.json
.venv/bin/python -m benchmarks.evaluate_ncf --clip-dir "$clip_dir" \
  --source-revision "$revision" --case road --sweeps $(seq 65 80) \
  --output benchmarks/results/ncf_roll_window.json
```

Each additional window spans 1.5 seconds. All 32 frames had camera observations and LiDAR fits, and the tracker accepted all observations with its default thresholds. The LiDAR pitch and roll ranges reached 2.03° and 3.97° in the corresponding selected windows. Errors are pitch / roll mean absolute error in degrees on paired frames.

| NCF-01 window | Raw camera plane | Tracked camera plane | Fixed mounting |
| --- | ---: | ---: | ---: |
| Larger pitch, sweeps 100–115 | 0.78 / 1.00 | 0.63 / 0.59 | 0.79 / 0.48 |
| Larger roll, sweeps 65–80 | 0.88 / 0.55 | 0.78 / 0.74 | 0.40 / 1.48 |

Filtering reduced pitch error against raw observations in both windows. It reduced roll error in the pitch-selected window and increased it in the roll-selected window. GeoCalib emitted one maximum-iterations warning in the pitch-selected run, which still produced 16 paired road planes. These windows extend the observed motion range within the same capture and still use the published lens calibration as a prior.

For the additional optics checks, use the captures at the low and high ends of the published `camera_front_wide_120fov` horizontal FoV range in this dataset revision, choosing the lower clip ID for identical references. Keep the original sweep IDs and model settings for all three clips.

```bash
clips_dir=$(dirname "$clip_dir")
.venv/bin/python -m benchmarks.evaluate_ncf --clip-dir "$clips_dir/NCF-02__02805273" \
  --source-revision "$revision" --case optics --sweeps 10 30 \
  --output benchmarks/results/ncf_02_optics.json
.venv/bin/python -m benchmarks.evaluate_ncf --clip-dir "$clips_dir/NCF-07__03d21f72" \
  --source-revision "$revision" --case optics --sweeps 10 30 \
  --output benchmarks/results/ncf_07_optics.json
```

| Native clip | Reference horizontal FoV | Pinhole ray error | Automatic F-theta ray error | F-theta ray error with measured centre |
| --- | ---: | ---: | ---: | ---: |
| NCF-01 | 119.68° | 19.43° | 17.43° | 4.96° |
| NCF-02 | 119.14° | 16.16° | 13.51° | 1.46° |
| NCF-07 | 120.05° | 16.59° | 12.66° | 1.90° |

Each optics cell is a mean angular error over 14,400 reference rays. The measured-centre runs still estimated FoV from the images and returned 103.88°, 114.32° and 113.87° respectively. The motion-window selection and NCF-07 optics report were each byte-identical across two runs in the same environment. The three captures cover the NCF front-wide camera family around 120°. Other lens types, orientations and road conditions need their own validation.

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

The local NCF replay exercises request preparation on four native 1920×1080 front-wide frames from sweeps 77–80. It checks that the request preserves the extracted JPEG bytes and compares all 16 transformed poses with homogeneous matrix composition. Camera timestamps matched the expected frame slots within 8 µs. Two runs produced identical reports and request hashes. The benchmark keeps the numeric verification report by default. Use `--request-output` to save the request locally.

```sh
.venv/bin/python -m benchmarks.verify_nim_capture --clip-dir "$clip_dir" \
  --source-revision "$revision" --sweeps 77 78 79 80 \
  --output benchmarks/results/ncf_alpamayo_input.json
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

The NCF replay can export a matched request and reference for sweep 80. The first command below prepares the camera frames and ego history. The second writes the reference and scores a baseline with velocity estimated from the two past samples at −0.6 s and −0.1 s and heading held at its prediction-time value.

```sh
.venv/bin/python -m benchmarks.verify_nim_capture --clip-dir "$clip_dir" \
  --source-revision "$revision" --sweeps 77 78 79 80 \
  --output benchmarks/results/ncf_alpamayo_input.json \
  --request-output benchmarks/results/ncf_alpamayo_request.json
.venv/bin/python -m benchmarks.evaluate_ncf_trajectory --clip-dir "$clip_dir" \
  --source-revision "$revision" --sweeps 80 \
  --reference-output benchmarks/results/ncf_measured_future.json \
  --output benchmarks/results/ncf_trajectory_sweep80_baseline.json
```

To reproduce the three-start baseline, run `benchmarks.evaluate_ncf_trajectory` with `--sweeps 30 80 120` and omit `--reference-output`. Across the three query times in this clip, the baseline ADE was 12.95–16.05 m and the FDE was 33.79–34.79 m over 6.4 seconds. These scores use recorded future motions from one clip. The live model can be scored against the same reference after its response is available.
