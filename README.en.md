# AutoCam-BEV: Wide-Angle F-theta & Variable-Frame (1..N / Video) Auto-Calibration & E2E (Alpamayo) 2D BEV Trajectory Overlay

<div align="center">

[![한국어](https://img.shields.io/badge/Language-한국어_(Korean)-64748b?style=for-the-badge)](README.md)
[![English](https://img.shields.io/badge/Language-English-2563eb?style=for-the-badge)](README.en.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10b981?style=for-the-badge)](LICENSE)

**🌐 Language Toggle**: **[🇰🇷 한국어로 읽기 (Korean)](README.md)** | **[🇺🇸 English (Current)](README.en.md)**

</div>

Given a single image or a variable sequence of `1..N` frames (or driving video) from a forward-facing automotive camera (dashcam, standard ADAS camera, or wide-angle rig), **AutoCam-BEV** automatically infers and locks **camera intrinsics** — horizontal/vertical FoV, focal lengths $f_x$ and $f_y$, **locked measured optical center** $(c_x, c_y)$, and radial, divisional, or **equidistant/polynomial F-theta distortion** $k_1 \dots k_4$ — together with **ground-referenced extrinsics** — mounting height $h_{\text{cam}}$, Pitch, Roll, ego-axis Yaw, and lateral lane-center offset $t_y$ — into `calibration.json`. It also **separately reports Center vs. Edge 3D-to-2D reprojection errors on held-out frames not used during calibration**, and renders **NVIDIA Alpamayo** 2D bird's-eye-view (BEV) trajectory verification overlays (`_example_overlay.jpg`).

## Implementation and validation since v0.4

| Roadmap stage | Implementation and validation |
| --- | --- |
| v0.4 evaluation protocol | Reports preserve reference calibrations and count valid projections. Across 12 scenes in four datasets, 282 of 284 reference points projected successfully, and mean scene-level trajectory reprojection error was 43.12 px. [Benchmark protocol](benchmarks/PROTOCOL.md) |
| v0.5 joint refinement | `autocam-bev-refine` checks observability and supports propagating fit covariance into pixel projections. Reprojection RMSE fell from 13.68 px to 5.44 px on eight held-out placements with one stationary ACFR rig. [Measured-correspondence validation](docs/CALIBRATION.md#validate-joint-refinement-on-measured-camera-and-lidar-pairs) |
| v0.6 wide-angle validation and road tracking | Across three physical captures near 120°, mean ray error was 12.66–17.43° with automatic F-theta calibration and 1.46–4.96° with the measured optical centre. Against LiDAR, the filter reduced pitch error in both additional driving windows, and roll error varied by window. [Wide-angle and road-pose validation](docs/CALIBRATION.md#validate-a-physical-wide-angle-camera-and-road-pose) |
| v1.0 Alpamayo integration | Prepares NIM requests, reads responses, renders BEV overlays, and scores paths against recorded motion. The workflow was verified with a simulated server and recorded driving data. Live inference and prediction evaluation require access to a NIM server. [Alpamayo integration and validation](docs/CALIBRATION.md#load-an-alpamayo-nim-trajectory-response) |

`autocam_bev.calibrator` provides the public Python interface. The `autocam_bev/calibration/` package handles model inference, geometry, single-frame and sequence calibration, and refinement. [Calibration guide](docs/CALIBRATION.md)

---

## 1. Related Work & Tri-Foundation Architecture

Projecting 2D BEV trajectory coordinates `(x, y)` onto image pixels `(u, v)` from uncalibrated driving footage requires both the intrinsic model $K$ (plus wide-angle distortion parameters) and metric ground-referenced extrinsics $h_{\text{cam}}$, Pitch, Roll, Yaw, and $t_y$. Because any single network exhibits systematic biases across extreme aspect ratios, wide-angle lenses, or metric scale, **AutoCam-BEV** fuses **three complementary SOTA geometric foundation models (`GeoCalib` + `AnyCalib` + `MoGe-2`) with bilateral ego-corridor vanishing-point and optical-flow solvers**.

| Stage / Module | Upstream Research / Open Source | Estimated Parameters | Limitations Alone & Role in AutoCam-BEV |
| :--- | :--- | :--- | :--- |
| **Perspective Fields + Gravity Optimization** | **GeoCalib** (ECCV 2024, `cvg/GeoCalib`)<br>PerspectiveFields (CVPR 2023) | Narrow/standard FoV, radial/divisional distortion $k_1$, gravity up-vector (Pitch, Roll) | Biased on panoramic aspect ratios (`W/H > 2.0`) and wide-angle (`> 80°`) rigs due to limited vertical leverage → **Stage 1a: High-precision narrow/standard FoV anchor and gravity up-vector prior** |
| **Dense Tangent Ray-Manifold Calibration** | **AnyCalib** (ICCV 2025, `javrtg/AnyCalib`) | `DINOv2` + `ConvexTangentDecoder` per-pixel unit ray field (`Unit3`) & non-pinhole fitting | Default preprocessing crops 40% horizontal width on `W/H > 2.0` panoramas, and unconstrained F-theta fitting suffers from $f$ vs. $k_1$ collinearity → **Stage 1b: Lossless aspect-preserving padding + multi-frame Tikhonov-regularized F-theta solver** |
| **Metric 3D Pointmap + Surface Normals** | **MoGe-2** (CVPR 2025/2026, `microsoft/MoGe`) | Metric 3D pointmap `P(u,v)` in meters, surface normals `N(u,v)`, free focal estimate | Substituting an externally fused focal length into affine depth recovery shifts metric camera height → **Stage 2: Focal-ratio Dolly-Zoom depth scaling + MSAC/Huber-IRLS road-plane fitting for metric $h_{\text{cam}}$ and horizon-invariant Pitch/Roll** |
| **Bilateral Ego-Corridor VP & Sequential FoE** | Horizon-Constrained VP + Essential-Matrix FoE + IPM Lane KDE | Forward vanishing point / straight-driving Focus of Expansion (FoE) → **Yaw**, BEV lane KDE → **lateral offset** $t_y$ | Single-sided curves or intersection markings can induce spurious Yaw → **Stage 3: Requires bilateral ego-corridor support (`±0.06W`) and sequential optical-flow FoE consistency** |
| **E2E Autonomous Driving Trajectory Format** | **NVIDIA Alpamayo-R1 / Alpamayo-2** (`PhysicalAI-AV`) | 6.4s (10Hz, 64-step) trajectories `(x_i, y_i, yaw_i)` in ISO-8855 ego frame (`+X` fwd, `+Y` left, `+Z` up) | **Stage 4: Multi-modal CoC candidate rollouts, 1.85m ego-width driving carpet, time/distance markers, 3D vehicle occlusion, and IPM top-down BEV** |

---

## 2. Coordinate Conventions & Mathematical Formulation

1. **Ego-Vehicle / Alpamayo BEV Frame (ISO 8855)**
   - `+X_ego`: forward driving direction (m), `+Y_ego`: leftward direction (m), `+Z_ego`: upward road normal (m, ground plane at `Z_ego = 0`).
   - Camera optical center in the ego frame, with longitudinal offset $t_x$ (default `1.50m`), lateral offset $t_y$, and mounting height $h_{\text{cam}}$ above the road:

```math
\mathbf{t}_{\text{cam}}^{\text{ego}} = \begin{bmatrix} t_x \\ t_y \\ h_{\text{cam}} \end{bmatrix}
```

2. **Ego-to-OpenCV Camera Rotation Matrix** (`SO(3)`)

```math
R_{\text{ego}\to\text{cam}} = R_z(\phi_{\text{roll}})\, R_x(-\alpha_{\text{pitch\_down}})\, R_y(-\psi_{\text{yaw\_left}})\, R_0
```

```math
R_0 = \begin{bmatrix} 0 & -1 & 0 \\ 0 & 0 & -1 \\ 1 & 0 & 0 \end{bmatrix}
```

3. **2D BEV Trajectory Point `(x_i, y_i, 0)` to Image Pixel `(u_i, v_i)` Projection**

```math
\mathbf{p}_{\text{cam}, i} = R_{\text{ego}\to\text{cam}} \left( \begin{bmatrix} x_i \\ y_i \\ 0 \end{bmatrix} - \mathbf{t}_{\text{cam}}^{\text{ego}} \right)
```

```math
\begin{bmatrix} u_i \\ v_i \end{bmatrix} = \pi_{K, k_1}(\mathbf{p}_{\text{cam}, i})
```

4. **Wide-Angle F-theta Lens Model (`--camera-model f_theta`) & Locked Optical Center `(cx, cy)`**
   - For off-axis radius $R = \sqrt{X_c^2 + Y_c^2}$ and incidence angle $\theta = \mathrm{atan2}(R, Z_c)$, AutoCam-BEV supports equidistant/polynomial F-theta projection (pure equidistant $r_{\text{px}} = f\theta$ when $k_1 = \dots = k_4 = 0$ ) with an optional locked measured principal point $(c_x, c_y)$:

```math
\theta_d(\theta) = \theta\left(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8\right)
```

```math
u = f_x\,\theta_d\frac{X_c}{R} + c_x, \qquad v = f_y\,\theta_d\frac{Y_c}{R} + c_y, \qquad R = \sqrt{X_c^2 + Y_c^2}
```

5. **Tikhonov-Regularized F-theta Ray Fitting & Dolly-Zoom Metric Scale Invariance**
   - Given pixel radii $r_p = \sqrt{(u - c_x)^2 + (v - c_y)^2}$ around the optical center $(c_x, c_y)$ and `AnyCalib` unit-ray incidence angles $\theta_p$, a closed-form Tikhonov-regularized solver estimates $\beta_0 = f_\theta$ and $\beta_1 = f_\theta k_1$ without cubic collinearity drift. When locking the fused focal length $f_{\text{fused}}$ relative to `MoGe-2`'s free focal estimate $f_{\text{free}}$, **Dolly-Zoom depth scaling** preserves both metric road height $h_{\text{cam}}$ and pixel horizon alignment:

```math
\min_{\beta_0, \beta_1} \sum_{p} \left(r_p - \beta_0\theta_p - \beta_1\theta_p^3\right)^2 + \lambda_{\text{reg}}\beta_1^2
```

```math
Z_{\text{metric}}(u,v) = m_{\text{scale}}\left(Z_{\text{aff}}(u,v) + s_{\text{free}}\right)\frac{f_{\text{fused}}}{f_{\text{free}}}
```

---

## 3. Quantitative Zero-Shot Calibration Benchmark

The tables and figures below are **v0.3 snapshots**. Those runs supplied the reference longitudinal offset during trajectory reprojection and used a 1.87 m reference height in the synthetic KITScenes wide-angle case. The current protocol reports strict and conditional trajectory metrics separately and preserves the dataset-derived KITScenes reference height. [Benchmark protocol](benchmarks/PROTOCOL.md)

Without dataset-specific fine-tuning or per-rig hyperparameters (**single shared default configuration**, `pinhole`, Zero-Shot), we evaluate parameter accuracy and **BEV trajectory pixel reprojection error** across **4 public autonomous-driving benchmarks with sensor calibration ground truth (12 real driving scenes spanning `48.6° – 87.2°` HFoV and `1.18m – 1.70m` mounting height)**.

- **Baseline (`GeoCalib-Only + Fixed Prior`)**: Uses SOTA single-image `GeoCalib` for FoV and gravity (Pitch/Roll), paired with a fixed canonical automotive mounting prior (`h = 1.50m`, `Yaw = 0°`, `t_y = 0m`).
- **Proposed (`AutoCam-BEV` Tri-Foundation)**: Fuses `GeoCalib` + lossless uncropped `AnyCalib` (ICCV 2025) + `MoGe-2` Dolly-Zoom metric road-plane RANSAC + bilateral ego-corridor horizon VP & BEV lane refinement.

### 3.1 Mean Calibration & BEV Trajectory Reprojection Error by Dataset

| Dataset (Resolution / GT HFoV / GT Height Source) | Scenes | \|ΔHFoV\| (°) | Focal Rel. Error (%) | \|Δh_cam\| (m) | \|ΔPitch\| (°) | \|ΔRoll\| (°) | \|ΔYaw\| (°) | GeoCalib-Only Reproj. Error (px / %W) | **AutoCam-BEV Reproj. Error (px / %W)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cityscapes** (`2048×1024`, GT `48.7°`, `1.21m` measured) | 4 | **5.47°** | **10.93%** | **0.17 m** | **0.24°** | 0.72° | 1.70° | 92.43 px (4.51%W) | **25.73 px (1.26%W)** |
| **nuScenes** (`1600×900`, GT `64.6°`, `1.51m` measured) | 1 | **4.00°** | **7.31%** | **0.23 m** | 1.23° | **0.16°** | 2.08° | 53.94 px (3.37%W) | **25.71 px (1.61%W)** |
| **KITTI** (`1242×375`, GT `81.5°`, `1.65m` 64ch LiDAR plane) | 4 | **1.73°** | **2.97%** | **0.21 m** | **0.83°** | **0.55°** | **0.56°** | 17.76 px (1.44%W) | **14.34 px (1.16%W)** |
| **Mean Across 3 Measured / LiDAR-GT Datasets** | **9** | **3.64°** | **6.99%** | **0.20 m** (13.8%) | **0.61°** | **0.58°** | **1.23°** | 54.97 px (3.02%W) | **20.66 px (1.25%W, -62.4%↓)** |
| **KITScenes-LongTail** (`1920×1244`, GT `87.2°`, expert BEV path)* | 3 | **6.03°** | **11.18%** | 0.46 m* | **0.39°** | 1.12° | **1.12°** | 48.13 px (2.51%W)* | 77.04 px (4.01%W)* |
| **Overall Mean Across All 4 Datasets** | **12** | **4.24°** | **8.04%** | **0.26 m** | **0.56°** | **0.71°** | **1.20°** | 53.26 px (2.89%W) | **34.76 px (1.94%W, -34.7%↓)** |

> **\*Note on `KITScenes-LongTail` Ground Height**: `Voxel51/KITScenes-LongTail` provides verbatim calibration matrices $K$ and $R$, whereas the road elevation (`ground_z = -1.6m` → `h_cam = 1.415m`) is documented in the dataset card as an approximate visual estimate. On this roof-tower sensor rig, `AutoCam-BEV`'s inferred `h_cam ≈ 1.87m` and wide-angle fused FoV (`~81.1°`) align the curved left-turn trajectory directly onto the physical lane center (bottom-right panel below).

![4-Dataset GT vs Zero-Shot AutoCam-BEV Comparison](outputs/benchmark_gt_vs_pred.jpg)

<sub><i>Qualitative benchmark visualization across non-commercial research datasets: Cityscapes (Cordts et al., CVPR 2016), nuScenes (Caesar et al., CVPR 2020, CC BY-NC-SA 4.0), KITTI (Geiger et al., CVPR 2012, CC BY-NC-SA 3.0), and KITScenes-LongTail (<a href="https://kitscenes.com">kitscenes.com</a>, CC BY-NC 4.0).</i></sub>

<details>
<summary><b>Expand Per-Scene Results Across All 12 Benchmark Scenes</b></summary>

| Dataset | Scene ID | Resolution | GT HFoV | Pred HFoV | GT h_cam | Pred h_cam | \|ΔPitch\| | \|ΔRoll\| | \|ΔYaw\| | BEV Reproj. Error (px / %W) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cityscapes | Aachen | `2048×1024` | 48.67° | 60.33° | 1.220 m | 1.467 m | **0.26°** | 0.77° | 2.79° | **13.6 px (0.66%W)** |
| Cityscapes | Cologne | `2048×1024` | 48.67° | 54.14° | 1.220 m | **1.231 m** | **0.16°** | **0.01°** | 2.27° | **10.9 px (0.53%W)** |
| Cityscapes | Dusseldorf | `2048×1024` | 48.67° | 52.93° | 1.220 m | 1.480 m | **0.18°** | 1.29° | 1.12° | 46.0 px (2.24%W) |
| Cityscapes | Hamburg | `2048×1024` | 48.59° | **49.05°** | 1.180 m | 1.350 m | 0.35° | 0.79° | **0.60°** | 32.5 px (1.59%W) |
| nuScenes | n015-CAM_FRONT | `1600×900` | 64.56° | 68.55° | 1.511 m | 1.744 m | 1.23° | **0.16°** | 2.08° | **25.7 px (1.61%W)** |
| KITTI | kitti_000000 | `1224×370` | 81.75° | **82.16°** | 1.696 m | 1.399 m | 0.65° | 0.43° | **0.09°** | 18.1 px (1.48%W) |
| KITTI | kitti_000001 | `1242×375` | 81.43° | 85.44° | 1.653 m | 1.449 m | 0.90° | 0.47° | 2.07° | **12.5 px (1.01%W)** |
| KITTI | kitti_000002 | `1242×375` | 81.43° | **80.46°** | 1.552 m | 1.397 m | 0.40° | 0.97° | **0.04°** | **10.6 px (0.85%W)** |
| KITTI | kitti_000008 | `1242×375` | 81.43° | **82.96°** | 1.695 m | 1.492 m | 1.36° | 0.32° | **0.03°** | **16.2 px (1.31%W)** |
| KITScenes | scene_0000400 | `1920×1244` | 87.16° | 82.24° | 1.415 m* | 1.854 m | **0.17°** | 1.42° | **0.12°** | 95.3 px (4.96%W)* |
| KITScenes | scene_0000401 | `1920×1244` | 87.16° | 80.91° | 1.415 m* | 1.898 m | 0.63° | 1.02° | 0.98° | 76.9 px (4.00%W)* |
| KITScenes | scene_0000402 | `1920×1244` | 87.16° | 80.25° | 1.415 m* | 1.884 m | 0.37° | 0.91° | 2.26° | 58.9 px (3.07%W)* |

</details>

Reproduce the 4-dataset benchmark and latency profile:
```bash
.venv/bin/python -m benchmarks.evaluate_datasets
```

### 3.2 Wide-Angle F-theta & Measured Optical Center Multi-Frame Calibration — Held-Out Center vs. Edge Ablation

On **held-out frames strictly excluded from calibration**, we separately measure 3D-to-2D pixel reprojection error in the **image Center** with normalized radius $\rho(u,v) < 0.50$ relative to the half-diagonal $R_{\text{half}} = \frac{1}{2}\sqrt{W^2 + H^2}$, and in the **image Edge / Periphery** where $\rho(u,v) \ge 0.50$.

| Evaluation Scenario (Calib Frames → Held-Out Frame) | Calibration Configuration | **Held-Out Center Error** | **Held-Out Edge Error** | **Held-Out Overall Error** | Edge / Center Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Wide-Angle F-theta Rig** (`1600×1000`, `HFoV 85°`, asymmetric center `845, 460`)<br>Calib 2 frames (`400, 401`) → **Held-out `402`** | `pinhole` + auto center (default) | 87.70 px (5.48%W) | 210.83 px (13.18%W) | 144.43 px (9.03%W) | 2.40× |
| 〃 | `pinhole` + **locked measured center** | 25.00 px (1.56%W, **-71.5%↓**) | 119.72 px (7.48%W) | 68.64 px (4.29%W) | 4.79× |
| 〃 | **`f_theta` + locked measured center** | **24.72 px (1.54%W, -71.8%↓)** | **31.25 px (1.95%W, -85.2%↓)** | **27.73 px (1.73%W, -80.8%↓)** | **1.26×** |
| **KITTI 64ch-LiDAR Wide F-theta Rig** (`1242×375`, `HFoV 80°`, center `648, 158`)<br>Calib 2 frames (`000001, 000002`) → **Held-out `000008`** | `pinhole` + auto center | 31.66 px (2.55%W) | 57.11 px (4.60%W) | 44.70 px (3.60%W) | 1.80× |
| 〃 | **`f_theta` + locked measured center** (unknown $k_1$ ) | **27.53 px (2.22%W)** | **32.95 px (2.65%W, -42.3%↓)** | **30.30 px (2.44%W, -32.2%↓)** | **1.20×** |
| 〃 | **`f_theta` + locked center + distortion prior** (`k1=-0.02`) | **15.05 px (1.21%W, -52.5%↓)** | **25.69 px (2.07%W, -55.0%↓)** | **20.50 px (1.65%W, -54.1%↓)** | **1.71×** |
| **KITTI 64ch-LiDAR Native Rig** (`1242×375`, asymmetric center `609.6, 172.9`)<br>Calib 2 frames (`000001, 000002`) → **Held-out `000008`** | `pinhole` + auto center | 12.33 px (0.99%W) | 27.15 px (2.19%W) | 18.86 px (1.52%W) | 2.20× |
| 〃 | **`pinhole` + locked measured center** | **9.28 px (0.75%W, -24.7%↓)** | **22.55 px (1.82%W, -16.9%↓)** | **15.13 px (1.22%W, -19.8%↓)** | **2.43×** |

> **Key Takeaways**:
> 1. **Locked Measured Optical Center `(cx, cy)` + Uncropped `AnyCalib` Fusion**: Locking asymmetric principal points and fusing lossless padded ray fields reduces held-out Center reprojection error down to **`0.75%W – 1.54%W` (`9.28 px – 24.72 px`)**.
> 2. **Tikhonov-Regularized `f_theta` Multi-Frame Calibration**: Locking the optical center while keeping a `pinhole` model leaves peripheral $\tan\theta$ divergence intact (`4.79×` Edge/Center ratio), whereas **combining the `f_theta` lens model with Tikhonov ray fitting slashes held-out Edge error from `210.83 px → 31.25 px (-85.2%↓, 1.95%W)`** and flattens the Edge/Center ratio to **`1.26×`**.

Run the held-out center and edge evaluation with the current protocol.
```bash
.venv/bin/python -m benchmarks.evaluate_wide_angle_heldout
```

---

## 4. Runtime Latency & Hardware Profile

### 4.1 Benchmark Hardware Environment
- **CPU**: `Intel(R) Xeon(R) CPU @ 2.30GHz` (**2 vCPUs** / 2 PyTorch threads, AVX2)
- **RAM / OS**: `7.77 GiB RAM`, `Linux 6.18 x86_64 (Ubuntu 24.04)`
- **GPU**: **None (`CPU-only` execution profile)** — `Python 3.12.16`, `PyTorch 2.15.0+cpu`
- **Input Test Resolution**: `1376 × 768` RGB

> **Real-Time Deployment Architecture**: Because an automotive camera's lens intrinsics, mounting height, and orientation remain fixed across a drive, **Stages 1–3 auto-calibration run once at startup (or asynchronously in the background)**, while per-frame E2E (Alpamayo) 2D BEV trajectories (**Stage 4**) are projected at thousands of FPS using the locked calibration. Choose `--speed-preset fast` (`7.63s`, lightweight 2-model mode) for rapid initialization or `balanced` (default 3-model fusion) for maximum accuracy.

### 4.2 [One-Shot Initialization] Single-Frame Auto-Calibration Stage Breakdown (2-Core CPU Warm)

| Speed Preset (`--speed-preset`) | Stage 1a: GeoCalib | Stage 1b: AnyCalib (`vitl14`) | Stage 2a: MoGe-2 (`vits`) | Stage 2b: 3D Road RANSAC | Stage 3: Lane VP + BEV | **Total Warm Latency (2-Core CPU)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fast`** (`512px`, `600` tok, 2-model light) | 5,410 ms | — (`off`) | 1,971 ms | 52 ms | 198 ms | **7.63 s** (±0.23 s) |
| **`balanced`** (`640px`, `1200` tok, **3-model default**) | 6,568 ms | 5,182 ms | 5,732 ms | 64 ms | 208 ms | **17.75 s** (±0.28 s) |
| **`high`** (`800px`, `1800` tok, 3-model high-res) | 5,380 ms | 4,904 ms | 10,150 ms | 77 ms | 160 ms | **20.67 s** (±1.57 s) |

> *Note: On CUDA-capable NVIDIA GPUs (e.g., RTX 3090 / 4090, FP16), `setup_env.sh` automatically installs CUDA PyTorch and enables FP16 inference, accelerating combined 3-model (`GeoCalib` + `AnyCalib` + `MoGe-2`) initialization to a few hundred milliseconds.*

### 4.3 [Per-Frame Real-Time] Post-Calibration 2D Trajectory Projection & Overlay Throughput (2-Core CPU)

| Real-Time Stage (`1376 × 768`, 64-step Alpamayo Trajectory) | Latency (ms) | Throughput (FPS) |
| :--- | :---: | :---: |
| **Pure 2D BEV → Image Pixel Coordinate Projection** (`project_bev_xy_to_image`, 64 pts) | **0.105 ms** | **9,573 FPS** |
| **AR Driving Carpet + Ego-Width Rails + Time Markers Overlay** (`render_trajectory_overlay`) | **36.96 ms** | **27.1 FPS** |
| **Full AR Carpet + Metric Ground Grid + 3D Lead-Vehicle Occlusion Blending** | **99.21 ms** | **10.1 FPS** |

---

## 5. Repository Structure

```text
autocam-bev/
├── autocam_bev/
│   ├── camera_model.py        # Pinhole / Radial / Divisional / F-theta projection, unprojection & center rectification
│   ├── calibrator.py          # Public calibration interface
│   ├── calibration/          # Model inference, geometry, sequence consensus, joint refinement and road tracking
│   ├── integrations/         # Alpamayo NIM requests, responses and trajectory scoring
│   ├── evaluation.py          # Held-out frame Center vs. Edge 3D->2D reprojection error evaluator
│   ├── trajectory.py          # Alpamayo (x,y,yaw) / (accel,curvature) rollout & multi-modal trajectory loader
│   ├── overlay.py             # Curved F-theta horizon, 3D depth-occluded AR carpet, IPM top-view & 2x2 diagnostics
│   ├── cli.py                 # CLI (--camera-model f_theta, --optical-center, --eval-image, --holdout-frames)
│   └── webapp.py              # FastAPI Web Studio (F-theta / optical center / held-out Center vs. Edge dashboard)
├── benchmarks/
│   ├── evaluate_datasets.py           # Cityscapes / nuScenes / KITTI / KITScenes zero-shot benchmark
│   ├── evaluate_wide_angle_heldout.py # Wide-angle F-theta & locked center multi-frame -> held-out Center/Edge ablation
│   ├── evaluate_acfr_refinement.py    # Joint refinement on measured camera–LiDAR correspondences
│   ├── evaluate_ncf.py                # Physical wide-angle optics and time-aligned LiDAR attitude
│   ├── evaluate_ncf_trajectory.py     # NIM responses and constant-velocity baseline against recorded ego motion
│   ├── PROTOCOL.md                    # Reference data, metrics and reproduction
│   └── results/                      # Reports generated by benchmark commands
├── samples/                   # 3 sample forward-facing driving scenes
├── outputs/                   # Inferred calibration JSONs, overlays, BEV top-views & benchmark comparison panel
├── tests/                     # Unit & integration tests for F-theta inverse, optical center lock & held-out evaluation
├── README.md                  # Korean documentation (with top language toggle)
├── README.en.md               # English documentation (with top language toggle)
├── LICENSE                    # Repository source code license (Apache License 2.0)
└── THIRD_PARTY_NOTICES.md     # Licenses & required attributions for foundation models, weights, packages & datasets
```

---

## 6. Installation & Quick Start

### 0) Clone & One-Click Environment Setup (Auto-Detects GPU vs. CPU)
```bash
git clone https://github.com/BinnHong/autocam-bev.git
cd autocam-bev
bash setup_env.sh
```
> `setup_env.sh` automatically checks `nvidia-smi` to install either CUDA or CPU PyTorch, and clones/links `AnyCalib`, `GeoCalib`, and `MoGe-2` under `third_party/`.

### 1) CLI Usage — Variable-Frame Consensus + Wide-Angle F-theta / Optical Center + Held-Out Error Report

Because camera intrinsics and mounting pose remain constant across consecutive driving frames, the pipeline **aggregates `1..N` frames via confidence-weighted median consensus into a locked `_calibration.json`**, **reports separate Center and Edge reprojection errors on held-out frames** (`--eval-image` or `--holdout-frames`), and renders a verification overlay (`_example_overlay.jpg`).

```bash
# (A) Multi-frame F-theta + measured optical center (cx, cy) + held-out Center/Edge error report
.venv/bin/autocam-bev \
  -i calib_01.jpg calib_02.jpg calib_03.jpg \
  --eval-image heldout_04.jpg heldout_05.jpg \
  --camera-model f_theta \
  --optical-center 974.5 542.0 \
  --output-prefix wide_front_cam \
  --output-dir outputs

# (B) Video (.mp4) input with automatic split into 6 calibration frames + 2 held-out evaluation frames
.venv/bin/autocam-bev \
  --video driving_clip.mp4 \
  --max-frames 6 \
  --holdout-frames 2 \
  --camera-model f_theta \
  --optical-center 974.5 542.0 \
  --output-dir outputs

# (C) Quick single-image (N=1) demo
.venv/bin/autocam-bev \
  -i samples/highway_dashcam.jpg \
  --preset multimodal_highway \
  --output-dir outputs
```
> If ground-truth calibration or 3D-2D correspondences are available, pass `--eval-gt-json gt_heldout.json` to compute exact 3D-to-2D Center (`rho < 0.50`) and Edge (`rho >= 0.50`) pixel reprojection errors in both console output and `diagnostics.heldout_reprojection` inside `_calibration.json`.

### 2) Python API Example (F-theta + Locked Optical Center & Held-Out Evaluation)
```python
import cv2
import numpy as np
from autocam_bev import (
    AutoCameraCalibrator,
    CalibrationResult,
    Trajectory2D,
    evaluate_heldout_frames_self_supervised,
    evaluate_heldout_with_gt,
    load_calibration_frames,
    render_trajectory_overlay,
    split_calibration_and_heldout_frames,
)

# [Step 1: One-Time Initialization] Load frames -> split into calibration vs. held-out validation frames
all_frames, all_labels = load_calibration_frames(image_paths=["f1.jpg", "f2.jpg", "f3.jpg", "f4.jpg"])
calib_frames, _, heldout_frames, heldout_labels = split_calibration_and_heldout_frames(
    all_frames, all_labels, holdout_count=1
)

calibrator = AutoCameraCalibrator()
report = calibrator.calibrate_frames(
    calib_frames,
    camera_model="f_theta",             # Equidistant / polynomial wide-angle F-theta lens model
    principal_point_xy=(974.5, 542.0),  # Lock measured optical center (cx, cy) in pixels
)

# Evaluate separate Center vs. Edge reprojection error on held-out frames excluded from calibration
heldout_eval = evaluate_heldout_frames_self_supervised(
    report.calibration, heldout_frames, heldout_labels=heldout_labels
)
print("Held-out Center error (px):", heldout_eval.center.mean_px)
print("Held-out Edge error (px):", heldout_eval.edge.mean_px)

report.calibration.diagnostics.heldout_reprojection = heldout_eval.to_dict()
report.calibration.save_json("calibration.json")

# [Step 2: Per-Frame Real-Time Loop] Project trajectories using the locked calibration (~9,500+ FPS)
locked_calib = CalibrationResult.load_json("calibration.json")
xy_bev = np.column_stack([np.linspace(3.0, 55.0, 64), np.zeros(64)])
uv_pixels, depth_m, valid_mask = locked_calib.project_bev_xy_to_image(xy_bev)
```

### 3) Launch Interactive FastAPI Web Studio
```bash
.venv/bin/uvicorn autocam_bev.webapp:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser to interactively select the **F-theta lens model**, lock a **measured optical center `(cx, cy)`**, inspect **held-out Center vs. Edge reprojection errors**, adjust 60fps curved projection sliders, and export `_calibration.json` + overlay images.

---

## 7. Sample Inference Gallery

| Highway Dashcam Multi-Modal Candidate Overlay (`pinhole`) | 2x2 Geometric Diagnostic Sheet (Road RANSAC + Depth + Overlay + IPM BEV) |
| :---: | :---: |
| ![Highway Overlay](outputs/highway_dashcam_overlay.jpg) | ![Highway Diagnostic](outputs/highway_dashcam_diagnostic_2x2.jpg) |
| **Urban Intersection Left-Lane-Change Overlay (`simple_radial`)** | **Dense Urban Traffic 2x2 Diagnostics & 3D Lead-Vehicle Occlusion** |
| ![Urban Overlay](outputs/urban_av_cam_overlay.jpg) | ![Traffic Diagnostic](outputs/traffic_street_diagnostic_2x2.jpg) |

---

## 8. License & Third-Party Notices

The `autocam_bev/` source code in this repository is distributed under the **[Apache License 2.0](LICENSE)**.  
Detailed license terms and required attribution notices for upstream foundation models, pretrained checkpoints, Python runtime dependencies, and optional benchmark datasets are documented in **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.

| Category | Components | License | Commercial Use | Key Compliance Requirements |
| :--- | :--- | :--- | :---: | :--- |
| **Repository Code** | `autocam_bev/*`, `setup_env.sh`, `tests/*` | **[Apache-2.0](LICENSE)** | **Yes** | Retain copyright/license notices and state file modifications |
| **Foundation Models (Code)** | `GeoCalib`, `AnyCalib`, `DINOv2` (`Apache-2.0`) / `MoGe-2`, `utils3d-moge` (`MIT`) | **Apache-2.0 / MIT** | **Yes** | Permissive licenses (no `GPL`/`AGPL` copyleft); retain upstream copyright notices |
| **Foundation Models (Weights)** | `GeoCalib` (**CC BY 4.0**), `AnyCalib` (**Apache-2.0**), `MoGe-2` (**MIT**) | **CC BY 4.0 / Apache-2.0 / MIT** | **Yes** | **When using or redistributing `GeoCalib` weights, credit `ETH Zurich` and link to `CC BY 4.0`** |
| **Python Runtime Stack** | `PyTorch`, `OpenCV`, `SciPy`, `NumPy`, `Kornia`, `FastAPI`, etc. | **BSD-3-Clause / Apache-2.0 / MIT** | **Yes** | Standard permissive open-source notices |
| **Benchmark Datasets** | `Cityscapes`, `nuScenes`, `KITTI`, `KITScenes-LongTail` *(eval scripts only)* | **Non-Commercial (`NC`)** | **No** | Used solely for `benchmarks/` evaluation; exclude NC benchmark media from commercial distributions |

---

## 9. Acknowledgements & References

- **GeoCalib**: A. Veicht, P.-E. Sarlin, P. Lindenberger, and M. Pollefeys, *"GeoCalib: Learning Single-image Calibration with Geometric Optimization"*, ECCV 2024 (`https://github.com/cvg/GeoCalib`).
- **AnyCalib**: J. Tirado-Garín and J. Civera, *"AnyCalib: On-Manifold Learning for Model-Agnostic Single-View Camera Calibration"*, ICCV 2025 (`https://github.com/javrtg/AnyCalib`).
- **MoGe / MoGe-2**: R. Wang et al., *"MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details"*, CVPR / arXiv 2025 (`https://github.com/microsoft/MoGe`).
- **Benchmark Datasets**: Cityscapes (*Cordts et al., CVPR 2016*, `https://www.cityscapes-dataset.com`), nuScenes (*Caesar et al., CVPR 2020*, `https://www.nuscenes.org`), KITTI (*Geiger et al., CVPR 2012*, `https://www.cvlibs.net/datasets/kitti/`), and KITScenes-LongTail (*KIT-MRT*, `https://kitscenes.com`).
