# AutoCam-BEV: 광각 F-theta & 가변 프레임(1~N장 / 영상) 자동 카메라 캘리브레이션 & E2E (Alpamayo) 2D 경로 오버레이 시스템

단 한 장 또는 연속된 여러 장(`1~N`장 가변 프레임 / 주행 영상)의 전방 차량 카메라(블랙박스, 자율주행 전방 광각/표준 카메라) 입력으로부터 **고정된 카메라 내부 파라미터**(화각 FoV, 초점거리 $f_x$, $f_y$, **실측 광학 중심 $(c_x, c_y)$ 고정**, 방사·나눗셈·**F-theta 등거리/다항식 왜곡** $k_1 \dots k_4$) 및 **외부 설치 파라미터**(설치 높이 $h_{\text{cam}}$, 상하 Pitch, 좌우 Roll, 주행축 대비 Yaw, 차선 중심 대비 횡방향 설치 오프셋 $t_y$)를 자동으로 추론·합의하여 `calibration.json`으로 출력하고, **보정에 쓰지 않은(Held-out) 프레임에서 화면 중앙(Center)과 가장자리(Edge)의 재투영 오차를 분리 보고**한 뒤 **NVIDIA Alpamayo** 2차원 탑뷰(BEV) 경로 검증용 예시 사진(`_example_overlay.jpg`)을 생성합니다.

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

4. **광각 F-theta 렌즈 모델 (`--camera-model f_theta`) 및 실측 광학 중심 `(c_x, c_y)` 정식화**
   - 입사각 $\theta = \operatorname{atan2}(\sqrt{X_c^2 + Y_c^2},\, Z_c)$ 에 대해 등거리/다항식 F-theta 투영($k_1 = \dots = k_4 = 0$ 일 때 순수 등거리 $r_{\text{px}} = f\theta$) 및 실측 광학 중심 $(c_x, c_y)$ 고정 보정을 지원합니다:

```math
\theta_d(\theta) = \theta\left(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8\right), \qquad u = f_x\,\theta_d\frac{X_c}{\sqrt{X_c^2 + Y_c^2}} + c_x, \qquad v = f_y\,\theta_d\frac{Y_c}{\sqrt{X_c^2 + Y_c^2}} + c_y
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

### 3.2 광각 F-theta & 실측 광학 중심 다중 프레임 보정 — 미사용(Held-out) 프레임 중앙 vs 가장자리 오차 검증

보정에 사용한 프레임과 **완전히 분리된 미사용 검증 프레임(Held-out frame)** 위에서 화면 대각 반경 절반($R_{\text{half}} = \frac{1}{2}\sqrt{W^2 + H^2}$) 대비 정규화 반경 $\rho(u,v) < 0.50$ 인 **화면 중앙(Center)** 과 $\rho(u,v) \ge 0.50$ 인 **화면 가장자리(Edge / Periphery)** 의 3D→2D 재투영 오차를 각각 측정한 절제 실험(Ablation) 결과입니다.

| 검증 시나리오 (보정 프레임 → 미사용 검증 프레임) | 보정 설정 | **미사용 중앙 오차 (Center)** | **미사용 가장자리 오차 (Edge)** | **전체 평균 오차 (Overall)** | 가장자리/중앙 비율 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **광각 F-theta 리그** (`1600×1000`, `HFoV 85°`, 비대칭 광학중심 `845, 460`)<br>보정 2장(`400, 401`) → **미사용 `402`** | `pinhole` + 자동 광학중심 (기본) | 115.55 px (7.22%W) | 210.56 px (13.16%W) | 159.32 px (9.96%W) | 1.82× |
| 〃 | `pinhole` + **실측 광학중심 고정** | 58.12 px (3.63%W, **-49.7%↓**) | 256.92 px (16.06%W) | 149.70 px (9.36%W) | 4.42× |
| 〃 | **`f_theta` + 실측 광학중심 고정** | **46.34 px (2.90%W, -59.9%↓)** | **60.09 px (3.76%W, -71.5%↓)** | **52.67 px (3.29%W, -66.9%↓)** | **1.30×** |
| **KITTI 64ch-LiDAR 실측 리그** (`1242×375`, 비대칭 광학중심 `609.6, 172.9`)<br>보정 2장(`000001, 000002`) → **미사용 `000008`** | `pinhole` + 자동 광학중심 | 20.34 px (1.64%W) | 68.10 px (5.48%W) | 41.40 px (3.33%W) | 3.35× |
| 〃 | **`pinhole` + 실측 광학중심 고정** | **13.67 px (1.10%W, -32.8%↓)** | **38.28 px (3.08%W, -43.8%↓)** | **24.52 px (1.97%W, -40.8%↓)** | **2.80×** |

> **핵심 분석**:
> 1. **실측 광학 중심 `(cx, cy)` 지정 효과**: 센서 크롭이나 렌즈 조립 편차로 광학 중심이 영상 중앙(`W/2, H/2`)에서 벗어난 카메라에서 실측 광학 중심을 고정 정렬하면 화면 중앙 오차가 **33% ~ 50% 즉시 감소**합니다.
> 2. **F-theta 모델 결합 효과**: 실측 광학 중심만 지정하고 `pinhole`을 유지하면 주변부에서 $\tan\theta$ 발산으로 인해 가장자리/중앙 오차 비율이 `4.42×`까지 치솟지만, **`f_theta` 렌즈 모델과 정류(Rectification) 보정을 함께 적용하면 미사용 프레임의 가장자리 오차가 `210.56 px → 60.09 px (-71.5%↓)`로 급감**하며 가장자리/중앙 비율이 **`1.30×`** 로 균일해집니다.

미사용 프레임 중앙/가장자리 벤치마크 재현 명령어:
```bash
PYTHONPATH=. .venv/bin/python benchmarks/evaluate_wide_angle_heldout.py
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
│   ├── camera_model.py        # Pinhole / Radial / Divisional / F-theta 렌즈 투영·역투영 및 광학 중심 정류 기하
│   ├── calibrator.py          # 실측 광학 중심 정렬 + F-theta 정류 + GeoCalib/MoGe-2 다중 프레임 합의 엔진
│   ├── evaluation.py          # 보정 미사용(Held-out) 프레임 화면 중앙(Center) vs 가장자리(Edge) 재투영 오차 평가기
│   ├── trajectory.py          # Alpamayo (x,y,yaw) / (accel,curvature) 롤아웃 및 다중 경로 로더
│   ├── overlay.py             # F-theta 곡면 수평선, 3D 깊이 차폐 AR 주행 카펫, IPM 탑뷰, 2x2 진단 렌더러
│   ├── cli.py                 # 커맨드라인 인터페이스 (--camera-model f_theta, --optical-center, --eval-image 지원)
│   └── webapp.py              # FastAPI 웹 스튜디오 (F-theta / 광학 중심 / 미사용 프레임 중앙·가장자리 오차 대시보드)
├── benchmarks/
│   ├── evaluate_datasets.py           # Cityscapes / nuScenes / KITTI / KITScenes 단일 프레임 정량 벤치마크
│   ├── evaluate_wide_angle_heldout.py # 광각 F-theta & 실측 광학 중심 다중 프레임 보정 -> 미사용 프레임 중앙/가장자리 평가
│   ├── benchmark_results.json         # 12개 실주행 씬 및 프리셋별 지연 시간 원시 데이터
│   └── wide_angle_heldout_results.json# 미사용(Held-out) 프레임 중앙 vs 가장자리 절제 실험(Ablation) 결과
├── samples/                   # 테스트용 전방 주행 영상 샘플 3종
├── outputs/                   # 추론된 JSON 캘리브레이션, 오버레이, 탑뷰 BEV, 벤치마크 비교 이미지
└── tests/                     # F-theta 역투영 정합성, 광학 중심 고정, 미사용 프레임 중앙/가장자리 오차 테스트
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

### 1) CLI 실행 — 가변 프레임 보정 + 광각 F-theta / 실측 광학 중심 + 미사용 프레임 오차 보고

연속 프레임 주행 입력에서 카메라의 내부·외부 설치 파라미터는 변하지 않으므로, 파이프라인은 **가변 개수의 프레임을 받아 가중 중앙값 합의로 고정 파라미터(`_calibration.json`)를 산출**하고, 보정에 쓰지 않은 프레임(`--eval-image` 또는 `--holdout-frames`)이 주어지면 **화면 중앙(Center)과 가장자리(Edge)의 재투영 오차를 각각 측정·보고**한 뒤 대표 프레임 **검증용 예시 사진(`_example_overlay.jpg`)** 을 생성합니다.

```bash
# (A) 광각 F-theta 렌즈 + 실측 광학 중심(cx, cy) 다중 프레임 보정 + 미사용(Held-out) 프레임 중앙/가장자리 오차 보고
.venv/bin/autocam-bev \
  -i calib_01.jpg calib_02.jpg calib_03.jpg \
  --eval-image heldout_04.jpg heldout_05.jpg \
  --camera-model f_theta \
  --optical-center 974.5 542.0 \
  --output-prefix wide_front_cam \
  --output-dir outputs

# (B) 주행 영상(.mp4) 입력 시 보정 프레임(6장)과 미사용 검증 프레임(2장) 자동 분리 평가
.venv/bin/autocam-bev \
  --video driving_clip.mp4 \
  --max-frames 6 \
  --holdout-frames 2 \
  --camera-model f_theta \
  --optical-center 974.5 542.0 \
  --output-dir outputs

# (C) 표준 단일 이미지(N=1) 빠른 실행
.venv/bin/autocam-bev \
  -i samples/highway_dashcam.jpg \
  --preset multimodal_highway \
  --output-dir outputs
```
> Ground-Truth 캘리브레이션 또는 3D-2D 대응점 JSON이 있는 경우 `--eval-gt-json gt_heldout.json`을 넘기면 절대 3D→2D 픽셀 재투영 오차를 중앙(`rho < 0.50`) / 가장자리(`rho >= 0.50`)별로 계산해 콘솔과 `_calibration.json` 내 `diagnostics.heldout_reprojection`에 기록합니다.

### 2) Python API 사용 예시 (F-theta + 실측 광학 중심 보정 및 미사용 프레임 평가)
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

# [1단계: 최초 1회] 다중 프레임 로드 -> 보정용 / 검증용(미사용) 프레임 분리
all_frames, all_labels = load_calibration_frames(image_paths=["f1.jpg", "f2.jpg", "f3.jpg", "f4.jpg"])
calib_frames, _, heldout_frames, heldout_labels = split_calibration_and_heldout_frames(
    all_frames, all_labels, holdout_count=1
)

calibrator = AutoCameraCalibrator()
report = calibrator.calibrate_frames(
    calib_frames,
    camera_model="f_theta",             # 광각 등거리/다항식 F-theta 렌즈 모델
    principal_point_xy=(974.5, 542.0),  # 실측 광학 중심 (cx, cy) 픽셀 좌표 고정
)

# 보정에 쓰지 않은 프레임에서 화면 중앙(Center) vs 가장자리(Edge) 재투영 오차 각각 계산
heldout_eval = evaluate_heldout_frames_self_supervised(
    report.calibration, heldout_frames, heldout_labels=heldout_labels
)
print("중앙 재투영 오차(px):", heldout_eval.center.mean_px)
print("가장자리 재투영 오차(px):", heldout_eval.edge.mean_px)

report.calibration.diagnostics.heldout_reprojection = heldout_eval.to_dict()
report.calibration.save_json("calibration.json")

# [2단계: 매 프레임 실시간 주행 루프] 저장된 고정 F-theta 파라미터만 로드하여 고속 투영
locked_calib = CalibrationResult.load_json("calibration.json")
xy_bev = np.column_stack([np.linspace(3.0, 55.0, 64), np.zeros(64)])
uv_pixels, depth_m, valid_mask = locked_calib.project_bev_xy_to_image(xy_bev)
```

### 3) FastAPI 인터랙티브 웹 스튜디오 실행
```bash
.venv/bin/uvicorn autocam_bev.webapp:app --host 127.0.0.1 --port 8000
```
브라우저에서 `http://127.0.0.1:8000` 접속 시 **F-theta 렌즈 모델 선택**, **실측 광학 중심 `(cx, cy)` 지정**, **보정 미사용(Held-out) 프레임 중앙/가장자리 오차 측정**, 60fps 실시간 곡면 투영 슬라이더 및 JSON/예시 사진 저장을 바로 사용할 수 있습니다.

---

## 7. 샘플 추론 결과 미리보기

| 고속도로 블랙박스 다중 후보 경로 오버레이 | 2x2 기하 진단 시트 (노면 RANSAC + 깊이 + 오버레이 + IPM 탑뷰) |
| :---: | :---: |
| ![Highway Overlay](outputs/highway_dashcam_overlay.jpg) | ![Highway Diagnostic](outputs/highway_dashcam_diagnostic_2x2.jpg) |
| **도심 교차로 좌차선 변경 오버레이 (`simple_radial`)** | **밀집 정체 도심 구간 2x2 진단 및 선행차 3D 차폐** |
| ![Urban Overlay](outputs/urban_av_cam_overlay.jpg) | ![Traffic Diagnostic](outputs/traffic_street_diagnostic_2x2.jpg) |
