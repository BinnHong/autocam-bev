# AutoCam-BEV: 가변 프레임(1~N장 / 영상) 자동 카메라 캘리브레이션 & E2E (Alpamayo) 2D 경로 오버레이 시스템

단 한 장 또는 연속된 여러 장(`1~N`장 가변 프레임 / 주행 영상)의 전방 차량 카메라(블랙박스, 자율주행 전방 광각/표준 카메라) 입력으로부터 **고정된 카메라 내부 파라미터**(화각 FoV, 초점거리 $f_x$, $f_y$, 렌즈 왜곡 $k_1$) 및 **외부 설치 파라미터**(설치 높이 $h_{\text{cam}}$, 상하 Pitch, 좌우 Roll, 주행축 대비 Yaw, 차선 중심 대비 횡방향 설치 오프셋 $t_y$)를 자동으로 추론·합의하여 `calibration.json`으로 출력하고, **NVIDIA Alpamayo** 등 End-to-End 자율주행 모델이 생성하는 **2차원 탑뷰(BEV) 경로** `(x_i, y_i, yaw_i)`를 대표 프레임 위에 정밀 투영한 **검증용 예시 오버레이 사진(`_example_overlay.jpg`)** 을 생성하는 파이프라인입니다.

---

## 1. 관련 연구 및 오픈소스 서치 요약

단일 주행 이미지에서 **BEV `(x, y)` → 이미지 `(u, v)` 투영**을 수행하려면 내부 행렬 $K$(및 왜곡 계수)와 지면 기준 외적 파라미터 4종($h_{\text{cam}}$, Pitch, Roll, Yaw, $t_y$)이 모두 필요합니다. 단일 네트워크만으로는 이 중 일부만 복원 가능하므로 최신 SOTA 오픈소스 3종을 기하학적으로 결합했습니다.

| 구분 | 연구 / 오픈소스 | 추정 가능 파라미터 | 한계점 및 본 시스템에서의 역할 |
| :--- | :--- | :--- | :--- |
| **단일 영상 내부 파라미터 + 중력 추정** | **GeoCalib** (ECCV 2024, `cvg/GeoCalib`)<br>PerspectiveFields (CVPR 2023)<br>AnyCalib (ICCV 2025) | 수평/수직 화각(FoV), 초점거리 ($f_x$, $f_y$), 방사/어안 왜곡($k_1$), 중력 벡터(Pitch, Roll) 및 불확실성 | 절대 스케일(카메라 지상고 $h_{\text{cam}}$)과 주행 방향 Yaw, 차선 내 횡오프셋($t_y$)은 추정 불가 → **Stage 1: 초기 $K$, $k_1$ 및 중력 기반 Up-vector 사전분포 제공** |
| **단일 영상 절대 스케일 3D 복원 + 법선 추정** | **MoGe-2** (CVPR 2025/2026, `microsoft/MoGe`)<br>UniDepthV2 / Depth Any Camera | 미터(m) 단위의 3D 포인트맵 `P(u,v)`, 표면 법선 `N(u,v)`, 정규화 초점거리 | 차량 좌표계 정렬(Yaw, $t_y$) 부재 → **Stage 2: 단일 패스 법선 필터링 + MSAC/Huber-IRLS 3D 노면 평면 피팅으로 지상고 $h_{\text{cam}}$ 및 경사로 반영 노면 Pitch/Roll 추출 + 전경 차폐 깊이 마스크 제공** |
| **차선 소실점(FVP) 및 BEV 차선 기하** | SmartDashCam / Horizon-Constrained VP / IPM Lane KDE | 전방 소실점 → 카메라 **Yaw**, 좌우 주행차선 BEV 투영 → **횡방향 오프셋 $t_y$** 및 차선폭 $W_{\text{lane}}$ | 단독 사용 시 초점거리/스케일 모호성 발생 → **Stage 3: MoGe-2 노면 법선으로 비노면 선분(차량/건물/횡단보도) 제거 후 좌·우 양측 수렴 지평선 구속 RANSAC으로 Yaw 및 $t_y$ 정밀 보정** |
| **E2E 자율주행 경로 표현** | **NVIDIA Alpamayo-R1 / Alpamayo-2** (`PhysicalAI-AV`) | ISO-8855 자차 좌표계(`+X` 전방, `+Y` 좌측, `+Z` 상방) 상의 6.4초(10Hz, 64스텝) 경로 `(x_i, y_i, yaw_i)` 또는 가속도·곡률 시퀀스 `(a_i, k_i)` | **Stage 4: 다중 후보 경로(Multi-Modal CoC), 차폭(1.85m) 주행 카펫, 시간/거리 마커, 역투영 탑뷰(IPM) 동시 시각화** |

---

## 2. 좌표계 및 수학적 정식화

1. **자차 / Alpamayo BEV 좌표계 (ISO 8855)**
   - `+X_ego`: 전방 주행 방향 (m), `+Y_ego`: 좌측 방향 (m), `+Z_ego`: 노면 수직 상방 (m, 지면 `Z_ego = 0`).
   - 자차 좌표계 내 카메라 광학 중심 위치 ($t_x$: 후륜축/원점 대비 전방 거리 기본 `1.50m`, $t_y$: 차선/차량 중심 대비 좌측 오프셋, $h_{\text{cam}}$: 노면 대비 설치 높이):

```math
\mathbf{t}_{\text{cam}}^{\text{ego}} = \begin{bmatrix} t_x \\ t_y \\ h_{\text{cam}} \end{bmatrix}
```

2. **자차 → OpenCV 카메라 회전 행렬** ($SO(3)$)

```math
R_{\text{ego}\to\text{cam}} = R_z(\phi_{\text{roll}})\, R_x(-\alpha_{\text{pitch\_down}})\, R_y(-\psi_{\text{yaw\_left}})\, R_0, \qquad R_0 = \begin{bmatrix} 0 & -1 & 0 \\ 0 & 0 & -1 \\ 1 & 0 & 0 \end{bmatrix}
```

3. **2D BEV 경로점 `(x_i, y_i, 0)` → 이미지 픽셀 `(u_i, v_i)` 투영**

```math
\mathbf{p}_{\text{cam}, i} = R_{\text{ego}\to\text{cam}} \left( \begin{bmatrix} x_i \\ y_i \\ 0 \end{bmatrix} - \mathbf{t}_{\text{cam}}^{\text{ego}} \right), \qquad \begin{bmatrix} u_i \\ v_i \end{bmatrix} = \pi_{K, k_1}(\mathbf{p}_{\text{cam}, i})
```

---

## 3. 공개 캘리브레이션 데이터셋 기반 정량 성능 검증 (Zero-Shot Benchmark)

사전 학습이나 데이터셋별 튜닝 없이 **동일한 기본 설정(`pinhole`, Zero-Shot)** 으로 실제 차량 센서 캘리브레이션 Ground-Truth가 공개된 **4개 자율주행 벤치마크(총 12개 실주행 씬, 수평 화각 `48.6° ~ 87.2°`, 설치 높이 `1.18m ~ 1.70m`)** 에서 추론 정확도 및 **BEV 경로 오버레이 픽셀 재투영 오차(Reprojection Error)** 를 측정했습니다.

- **비교 베이스라인 (`GeoCalib-Only + Fixed Prior`)**: 단일 영상 캘리브레이션 SOTA인 `GeoCalib`으로 화각·중력(Pitch/Roll)만 추론하고, 미지 스케일인 높이는 고정 사전값(`h = 1.50m`, `Yaw = 0°`, `t_y = 0m`)을 사용한 경우
- **제안 파이프라인 (`AutoCam-BEV`)**: `GeoCalib` + `MoGe-2` 노면 MSAC/Huber-IRLS 높이·법선 추론 + 노면 법선 마스킹 지평선 소실점/BEV 차선 보정 결합

### 3.1 데이터셋별 평균 추론 오차 및 BEV 경로 재투영 오차

| 데이터셋 (해상도 / GT 화각 / GT 높이 출처) | 씬 수 | \|ΔHFoV\| (°) | 초점거리 상대오차 (%) | \|Δh_cam\| (m) | \|ΔPitch\| (°) | \|ΔRoll\| (°) | \|ΔYaw\| (°) | GeoCalib 단독 경로 오차 (px / %W) | **AutoCam-BEV 경로 오차 (px / %W)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cityscapes** (`2048×1024`, GT `48.7°`, `1.21m` 실측) | 4 | 10.56° | 19.69% | **0.17 m** | **0.33°** | 0.71° | 1.84° | 93.15 px (4.55%W) | **27.07 px (1.32%W)** |
| **nuScenes** (`1600×900`, GT `64.6°`, `1.51m` 실측) | 1 | **2.86°** | **5.32%** | **0.23 m** | 1.21° | **0.14°** | 2.19° | 56.34 px (3.52%W) | **28.87 px (1.80%W)** |
| **KITTI** (`1242×375`, GT `81.5°`, `1.65m` 64ch LiDAR 평면) | 4 | **6.61°** | 10.90% | **0.22 m** | **0.80°** | **0.55°** | **0.72°** | 17.71 px (1.43%W) | **16.08 px (1.30%W)** |
| **실측/LiDAR GT 3개 데이터셋 종합 평균** | **9** | **7.95°** | **14.19%** | **0.20 m** (13.7%) | **0.64°** | **0.57°** | **1.38°** | 55.53 px (3.05%W) | **22.39 px (1.37%W, -59.7%↓)** |
| **KITScenes-LongTail** (`1920×1244`, GT `87.2°`, 실제 전문가 BEV 경로)* | 3 | 11.58° | 22.78% | 0.47 m* | **0.38°** | 1.13° | **1.10°** | 47.09 px (2.45%W)* | 105.95 px (5.52%W)* |
| **전체 4개 데이터셋 통합 평균** | **12** | **8.86°** | **16.34%** | **0.26 m** | **0.57°** | **0.71°** | **1.31°** | 53.42 px (2.90%W) | **43.28 px (2.40%W)** |

> **\*주석 (`KITScenes-LongTail` 지상고 관련)**: `Voxel51/KITScenes-LongTail` 데이터셋은 카메라 내부 행렬 $K$와 회전 행렬 $R$은 캘리브레이션 원문(`verbatim_from_dataset`)을 제공하나, 지면 높이(`ground_z = -1.6m` → `h_cam = 1.415m`)는 데이터셋 카드에 명시된 추정치(`visual estimate`)입니다. 실제 촬영 차량(지붕 루프 타워 센서 리그)에서 `AutoCam-BEV`가 추론한 `h_cam ≈ 1.86m`를 적용하면 아래 비교 이미지 우측 하단처럼 좌회전 교차로 실제 차선 중앙에 경로가 훨씬 정확히 안착합니다.

![4개 공개 데이터셋 GT vs Zero-Shot 추론 비교](outputs/benchmark_gt_vs_pred.jpg)

<details>
<summary><b>전체 12개 벤치마크 씬 개별 측정 결과 펼치기</b></summary>

| Dataset | Scene ID | 해상도 | GT HFoV | Pred HFoV | GT h_cam | Pred h_cam | \|ΔPitch\| | \|ΔRoll\| | \|ΔYaw\| | BEV 경로 오차 (px / %W) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cityscapes | Aachen | `2048×1024` | 48.70° | 67.89° | 1.220 m | 1.459 m | 0.60° | 0.76° | 3.10° | 30.6 px (1.50%W) |
| Cityscapes | Cologne | `2048×1024` | 48.70° | 56.12° | 1.220 m | 1.239 m | **0.01°** | **0.01°** | 1.84° | **16.8 px (0.82%W)** |
| Cityscapes | Dusseldorf | `2048×1024` | 48.70° | 60.01° | 1.220 m | 1.477 m | 0.54° | 1.28° | 1.38° | 43.2 px (2.11%W) |
| Cityscapes | Hamburg | `2048×1024` | 48.59° | 52.89° | 1.180 m | 1.340 m | 0.18° | 0.78° | 1.03° | **17.6 px (0.86%W)** |
| nuScenes | n015-CAM_FRONT | `1600×900` | 64.56° | 67.42° | 1.511 m | 1.745 m | 1.21° | 0.14° | 2.19° | 28.9 px (1.80%W) |
| KITTI | kitti_000000 | `1224×370` | 81.76° | 77.61° | 1.696 m | 1.393 m | 0.45° | 0.45° | 0.67° | **13.2 px (1.08%W)** |
| KITTI | kitti_000001 | `1242×375` | 81.43° | 94.69° | 1.653 m | 1.439 m | 0.98° | 0.44° | 1.51° | 21.3 px (1.72%W) |
| KITTI | kitti_000002 | `1242×375` | 81.43° | 86.10° | 1.552 m | 1.410 m | 0.36° | 0.97° | **0.02°** | **11.0 px (0.89%W)** |
| KITTI | kitti_000008 | `1242×375` | 81.43° | 85.80° | 1.695 m | 1.487 m | 1.42° | 0.32° | 0.69° | 18.8 px (1.51%W) |
| KITScenes | scene_0000400 | `1920×1244` | 87.16° | 77.48° | 1.415 m* | 1.855 m | **0.17°** | 1.44° | **0.40°** | 144.3 px (7.52%W)* |
| KITScenes | scene_0000401 | `1920×1244` | 87.16° | 74.33° | 1.415 m* | 1.901 m | 0.60° | 1.02° | 1.85° | 108.9 px (5.67%W)* |
| KITScenes | scene_0000402 | `1920×1244` | 87.16° | 74.93° | 1.415 m* | 1.884 m | 0.38° | 0.89° | 1.05° | 64.7 px (3.37%W)* |

</details>

벤치마크 및 속도 프로파일링 재현 명령어:
```bash
.venv/bin/python benchmarks/evaluate_datasets.py
```

---

## 4. 연산 속도 및 측정 하드웨어 사양 (Latency Profile)

### 4.1 벤치마크 측정 하드웨어 환경
- **CPU**: `Intel(R) Xeon(R) CPU @ 2.30GHz` (**2 vCPUs** / 2 PyTorch threads, AVX2)
- **RAM / OS**: `7.77 GiB RAM`, `Linux 6.18 x86_64 (Ubuntu 24.04)`
- **GPU**: **없음 (`CPU-only` 실행 측정치)** — `Python 3.12.16`, `PyTorch 2.15.0+cpu`
- **입력 테스트 해상도**: `1376 × 768` RGB

> **실시간 운용 핵심 구조**: 차량에 장착된 카메라의 화각·높이·설치 각도는 고정되어 있으므로, **Stage 1~3 자동 캘리브레이션은 최초 1회(또는 백그라운드 저주파 보정)** 만 수행하고, 매 프레임 생성되는 E2E(Alpamayo) 2D 경로 오버레이(**Stage 4**)는 추론된 행렬로 즉시 투영합니다.

### 4.2 [1회성 / 초기화] 단일 이미지 자동 캘리브레이션 단계별 소요 시간 (2-Core CPU Warm 기준)

| 속도 프리셋 (`--speed-preset`) | Stage 1: GeoCalib | Stage 2a: MoGe-2 (`vits`) | Stage 2b: 3D 노면 RANSAC | Stage 3: 차선 VP + BEV | **총 추론 시간 (2-Core CPU)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`fast`** (`512px`, `600` tokens) | 4,957 ms | 2,094 ms | 42 ms | 170 ms | **7.26 s** (±0.32 s) |
| **`balanced`** (`640px`, `1200` tokens, 기본값) | 5,173 ms | 4,800 ms | 61 ms | 164 ms | **10.20 s** (±0.42 s) |
| **`high`** (`800px`, `1800` tokens) | 4,507 ms | 8,342 ms | 72 ms | 169 ms | **13.09 s** (±0.05 s) |

> *참고: CUDA 지원 NVIDIA GPU(예: RTX 3090 / 4090, FP16) 환경에서는 `setup_env.sh`가 자동으로 CUDA PyTorch 및 FP16 추론을 활성화하며, Stage 1(`GeoCalib`) + Stage 2(`MoGe-2 vits-normal`, 35M params) 합산 추론이 수십~수백 ms 단위로 가속됩니다.*

### 4.3 [매 프레임 실시간] 캘리브레이션 완료 후 2D 경로 투영 및 렌더링 속도 (2-Core CPU 기준)

| 실시간 처리 단계 (`1376 × 768`, 64-step Alpamayo 경로 기준) | 연산 지연 시간 (ms) | 처리량 (FPS) |
| :--- | :---: | :---: |
| **순수 2D BEV → 이미지 픽셀 좌표 투영** (`project_bev_xy_to_image`, 64개 점) | **0.075 ms** | **13,388 FPS** |
| **AR 주행 카펫 + 차폭 레일 + 시간 마커 오버레이 렌더링** (`render_trajectory_overlay`) | **16.83 ms** | **59.4 FPS** |
| **AR 주행 카펫 + 노면 미터 그리드 + 3D 전경 차폐 블렌딩 포함 전체 렌더링** | **67.36 ms** | **14.8 FPS** |

---

## 5. 디렉토리 구조

```text
autocam-bev/
├── autocam_bev/
│   ├── camera_model.py        # CameraIntrinsics, CameraExtrinsics, ISO-8855 <-> OpenCV 투영/역투영/호모그래피
│   ├── calibrator.py          # GeoCalib + MoGe-2 단일 패스 노면 RANSAC + 양측 수렴 차선 VP/BEV 추론 엔진
│   ├── trajectory.py          # Alpamayo (x,y,yaw) / (accel,curvature) 롤아웃 및 다중 경로 로더
│   ├── overlay.py             # 3D 깊이 차폐 AR 주행 카펫, 거리 그리드, IPM 탑뷰, 2x2 진단 시트 렌더러
│   ├── cli.py                 # 커맨드라인 인터페이스 (autocam-bev, --speed-preset 지원)
│   └── webapp.py              # FastAPI 기반 웹 스튜디오 (60fps 실시간 파라미터 슬라이더 & REST API)
├── benchmarks/
│   ├── evaluate_datasets.py   # Cityscapes / nuScenes / KITTI / KITScenes 정량 평가 및 속도 프로파일러
│   └── benchmark_results.json # 12개 실주행 씬 및 프리셋별 지연 시간 측정 원시 데이터
├── samples/                   # 테스트용 전방 주행 영상 샘플 3종
├── outputs/                   # 추론된 JSON 캘리브레이션, 오버레이, 탑뷰 BEV, 벤치마크 비교 이미지
└── tests/                     # 기하 역투영 정합성, 소실점 Yaw 복원, Alpamayo 롤아웃, E2E 추론 테스트
```

---

## 6. 로컬 PC 설치 및 빠른 실행 방법

### 0) 저장소 클론 및 원클릭 환경 세팅 (GPU / CPU 자동 감지)
```bash
git clone https://github.com/BinnHong/autocam-bev.git
cd autocam-bev
bash setup_env.sh
```
> `setup_env.sh`가 NVIDIA GPU(`nvidia-smi`) 유무를 자동 감지하여 CUDA 또는 CPU용 PyTorch를 설치하고, `third_party/` 하위에 `GeoCalib` 및 `MoGe-2`를 클론·연동합니다.

### 1) CLI 실행 — 가변 프레임(1~N장 / 폴더 / 영상) → 파라미터 JSON + 예시 사진 생성

연속 프레임 주행 입력에서 카메라의 내부·외부 설치 파라미터는 변하지 않으므로, 파이프라인은 **가변 개수의 프레임을 받아 가중 중앙값 합의(Weighted-Median Consensus)로 고정 파라미터(`_calibration.json`)를 산출**하고, 노면·차선 가시성이 가장 높은 대표 프레임에 **검증용 예시 오버레이 사진(`_example_overlay.jpg`)** 1장을 생성한 뒤 종료합니다.

```bash
# (A) 단일 이미지(N=1) 입력
.venv/bin/autocam-bev \
  -i samples/highway_dashcam.jpg \
  --preset multimodal_highway \
  --output-dir outputs

# (B) 가변 다중 프레임(N장) 입력 -> 이상치 프레임 제거 및 공유 화각/자세 합의
.venv/bin/autocam-bev \
  -i frame_001.jpg frame_002.jpg frame_003.jpg frame_004.jpg \
  --output-prefix my_front_cam \
  --output-dir outputs

# (C) 주행 영상(.mp4) 또는 프레임 폴더 입력 (--max-frames 개수만큼 균등 자동 샘플링)
.venv/bin/autocam-bev \
  --video driving_clip.mp4 \
  --max-frames 6 \
  --speed-preset balanced \
  --output-dir outputs
```
> IPM 탑뷰(`_bev_topview.jpg`) 및 2x2 기하 진단 시트(`_diagnostic_2x2.jpg`)까지 함께 저장하려면 `--save-diagnostics` 플래그를 추가합니다.

### 2) Python API 사용 예시 (N-프레임 파라미터 추론 후 실시간 루프 재사용)
```python
import cv2
import numpy as np
from autocam_bev import (
    AutoCameraCalibrator,
    CalibrationResult,
    Trajectory2D,
    load_calibration_frames,
    render_trajectory_overlay,
)

# [1단계: 최초 1회] 1~N장 이미지 또는 영상에서 고정 캘리브레이션 추론 및 예시 사진 저장
frames_bgr, _ = load_calibration_frames(
    image_paths=["samples/highway_dashcam.jpg"],  # 또는 video_path="clip.mp4", max_frames=6
)
calibrator = AutoCameraCalibrator()
report = calibrator.calibrate_frames(frames_bgr)

report.calibration.save_json("calibration.json")
xy_bev = np.column_stack([np.linspace(3.0, 55.0, 64), np.zeros(64)])
traj = Trajectory2D(xy=xy_bev, label="alpamayo_pred")

example_img = render_trajectory_overlay(
    report.representative_frame_bgr,
    report.calibration,
    [traj],
    scene_depth_m=report.representative_artifacts.depth_map_m,
)
cv2.imwrite("example_overlay.jpg", example_img)

# [2단계: 매 프레임 실시간 주행 루프] 저장된 고정 파라미터만 로드하여 고속 투영 (0.075ms / 13,388 FPS)
locked_calib = CalibrationResult.load_json("calibration.json")
uv_pixels, depth_m, valid_mask = locked_calib.project_bev_xy_to_image(xy_bev)
```

### 3) FastAPI 인터랙티브 웹 스튜디오 실행
```bash
.venv/bin/uvicorn autocam_bev.webapp:app --host 127.0.0.1 --port 8000
```
브라우저에서 `http://127.0.0.1:8000` 접속 시 **1~N장 다중 사진 또는 `.mp4` 주행 영상 업로드**, 다중 프레임 합의 캘리브레이션, 60fps 파라미터 슬라이더 미세조정, `camera_calibration.json` 및 `example_overlay.jpg` 즉시 다운로드를 사용할 수 있습니다.

---

## 7. 샘플 추론 결과 미리보기

| 고속도로 블랙박스 다중 후보 경로 오버레이 | 2x2 기하 진단 시트 (노면 RANSAC + 깊이 + 오버레이 + IPM 탑뷰) |
| :---: | :---: |
| ![Highway Overlay](outputs/highway_dashcam_overlay.jpg) | ![Highway Diagnostic](outputs/highway_dashcam_diagnostic_2x2.jpg) |
| **도심 교차로 좌차선 변경 오버레이 (`simple_radial`)** | **밀집 정체 도심 구간 2x2 진단 및 선행차 3D 차폐** |
| ![Urban Overlay](outputs/urban_av_cam_overlay.jpg) | ![Traffic Diagnostic](outputs/traffic_street_diagnostic_2x2.jpg) |
