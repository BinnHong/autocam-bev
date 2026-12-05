# AutoCam-BEV: 광각 F-theta & 가변 프레임(1~N장 / 영상) 자동 카메라 캘리브레이션 & E2E (Alpamayo) 2D 경로 오버레이 시스템

<div align="center">

[![한국어](https://img.shields.io/badge/Language-한국어_(Korean)-2563eb?style=for-the-badge)](README.md)
[![English](https://img.shields.io/badge/Language-English-64748b?style=for-the-badge)](README.en.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10b981?style=for-the-badge)](LICENSE)

**🌐 문서 언어 전환 (Language Toggle)**: **[🇰🇷 한국어 (현재 문서)](README.md)** | **[🇺🇸 Read in English](README.en.md)**

</div>

단 한 장 또는 연속된 여러 장(`1~N`장 가변 프레임 / 주행 영상)의 전방 차량 카메라(블랙박스, 자율주행 전방 광각/표준 카메라) 입력으로부터 **고정된 카메라 내부 파라미터**(화각 FoV, 초점거리 $f_x$, $f_y$, **실측 광학 중심 $(c_x, c_y)$ 고정**, 방사·나눗셈·**F-theta 등거리/다항식 왜곡** $k_1 \dots k_4$ ) 및 **외부 설치 파라미터**(설치 높이 $h_{\text{cam}}$, 상하 Pitch, 좌우 Roll, 주행축 대비 Yaw, 차선 중심 대비 횡방향 설치 오프셋 $t_y$ )를 자동으로 추론·합의하여 `calibration.json`으로 출력하고, **보정에 쓰지 않은(Held-out) 프레임에서 화면 중앙(Center)과 가장자리(Edge)의 재투영 오차를 분리 보고**한 뒤 **NVIDIA Alpamayo** 2차원 탑뷰(BEV) 경로 검증용 예시 사진(`_example_overlay.jpg`)을 생성합니다.

## v0.4 이후 구현과 검증

| 로드맵 | 구현 및 검증 범위 |
| --- | --- |
| v0.4 평가 프로토콜 | 기준 캘리브레이션과 유효 투영률을 기록합니다. 4개 데이터셋의 12개 장면에서 기준점 284개 중 282개를 투영했고, 장면별 평균 경로 재투영 오차의 평균은 43.12 px였습니다. [평가 프로토콜](benchmarks/PROTOCOL.md) |
| v0.5 공동 최적화 | `autocam-bev-refine`으로 관측 가능성을 확인하고 피팅 공분산을 투영에 전달합니다. ACFR 고정 리그의 홀드아웃 8장에서 재투영 RMSE는 13.68 px에서 5.44 px로 줄었습니다. [실측 대응점 검증](docs/CALIBRATION.md#validate-joint-refinement-on-measured-camera-and-lidar-pairs) |
| v0.6 광각 및 자세 추적 | 약 120°인 실제 영상 3개에서 자동 F-theta의 평균 시선 오차는 12.66–17.43°, 실측 광학 중심을 입력했을 때는 1.46–4.96°였습니다. LiDAR 비교에서 자세 필터는 두 주행 구간의 피치 오차를 줄였고, 롤 오차의 변화는 구간에 따라 달랐습니다. [광각 및 도로 자세 검증](docs/CALIBRATION.md#validate-a-physical-wide-angle-camera-and-road-pose) |
| v1.0 Alpamayo 연동 | NIM 요청 생성, 응답 처리, BEV 오버레이, 실측 경로 채점을 구현했습니다. 모의 서버와 주행 기록으로 검증했으며, 실제 모델 추론과 성능 평가는 접근 가능한 NIM 서버가 필요합니다. [Alpamayo 연동과 검증](docs/CALIBRATION.md#load-an-alpamayo-nim-trajectory-response) |

`autocam_bev.calibrator`가 공개 Python 진입점을 제공하며, 모델 추론, 기하 추정, 단일·다중 프레임 처리와 최적화는 `autocam_bev/calibration/`에서 담당합니다. [설치 및 실행](#6-로컬-pc-설치-및-빠른-실행-방법)

---

## 1. 관련 연구 및 오픈소스 서치 요약

단일 주행 이미지 또는 가변 프레임에서 **BEV `(x, y)` → 이미지 `(u, v)` 투영**을 수행하려면 내부 행렬 $K$ (및 광각 왜곡 계수)와 지면 기준 외적 파라미터( $h_{\text{cam}}$, Pitch, Roll, Yaw, $t_y$ )가 모두 필요합니다. 단일 네트워크만으로는 화각·스케일·광각 왜곡 편향이 남기 때문에 **상보적 특성을 가진 최신 SOTA 기하 기반 모델 3종(`GeoCalib` + `AnyCalib` + `MoGe-2`)과 차선/광류 기하 솔버**를 결합했습니다.

| 구분 | 연구 / 오픈소스 | 추정 가능 파라미터 | 한계점 및 본 시스템에서의 역할 |
| :--- | :--- | :--- | :--- |
| **원근 선분 + 중력장 최적화** | **GeoCalib** (ECCV 2024, `cvg/GeoCalib`)<br>PerspectiveFields (CVPR 2023) | 협각·표준 수평/수직 화각(FoV), 방사/나눗셈 왜곡 $(k_1)$, 중력 벡터(Pitch, Roll) | 파노라마 종횡비(`W/H > 2.0`) 및 초광각(`> 80°`)에서 수직 지렛대 부족으로 편향 발생 → **Stage 1a: 협각/표준 화각 정밀 앵커 및 중력 Up-vector 사전분포 제공** |
| **조밀 탄젠트 광선 다양체 보정** | **AnyCalib** (ICCV 2025, `javrtg/AnyCalib`) | `DINOv2` + `ConvexTangentDecoder` 기반 픽셀별 단위 광선장(`Unit3`) 및 비핀홀 카메라 피팅 | 기본 전처리 시 파노라마(`W/H > 2.0`) 좌우 40% 크롭 및 무제약 F-theta $(f, k_1)$ 공선성 발생 → **Stage 1b: 무손실 종횡비 보존 패딩 + 다중 프레임 Tikhonov 정규화 F-theta 해법으로 광각/파노라마 화각 오차 대폭 저감** |
| **절대 스케일 3D 복원 + 법선 추정** | **MoGe-2** (CVPR 2025/2026, `microsoft/MoGe`) | 미터(m) 단위의 3D 포인트맵 `P(u,v)`, 표면 법선 `N(u,v)`, 정규화 초점거리 | 외부 융합 초점거리 대입 시 아핀 깊이 이동(`shift`)이 미터 지상고를 왜곡 → **Stage 2: 초점 비율 보존형 Dolly-Zoom 깊이 스케일링 + MSAC/Huber-IRLS 노면 평면 피팅으로 지상고 $h_{\text{cam}}$ 및 수평선 불변 Pitch/Roll 추출** |
| **양측 주행 회랑 소실점 & 순차 FoE** | Horizon-Constrained VP + Essential-Matrix FoE + IPM Lane KDE | 전방 소실점 / 직진 광류 확장점(FoE) → 카메라 **Yaw**, 좌우 차선 BEV 투영 → **횡방향 오프셋 $t_y$** | 편측 곡선로나 교차로 선분이 단독 유입되면 거짓 Yaw 유발 → **Stage 3: 좌·우 양측 주행 회랑(`±0.06W` 바깥) 동시 지지 조건 및 직진 광류 일관성 검증으로 Yaw 및 $t_y$ 안정화** |
| **E2E 자율주행 경로 표현** | **NVIDIA Alpamayo-R1 / Alpamayo-2** (`PhysicalAI-AV`) | ISO-8855 자차 좌표계(`+X` 전방, `+Y` 좌측, `+Z` 상방) 상의 6.4초(10Hz, 64스텝) 경로 `(x_i, y_i, yaw_i)` | **Stage 4: 다중 후보 경로(Multi-Modal CoC), 차폭(1.85m) 주행 카펫, 시간/거리 마커, 역투영 탑뷰(IPM) 동시 시각화** |

---

## 2. 좌표계 및 수학적 정식화

1. **자차 / Alpamayo BEV 좌표계 (ISO 8855)**
   - `+X_ego`: 전방 주행 방향 (m), `+Y_ego`: 좌측 방향 (m), `+Z_ego`: 노면 수직 상방 (m, 지면 `Z_ego = 0`).
   - 자차 좌표계 내 카메라 광학 중심 위치 ( $t_x$: 후륜축/원점 대비 전방 거리 기본 `1.50m`, $t_y$: 차선/차량 중심 대비 좌측 오프셋, $h_{\text{cam}}$: 노면 대비 설치 높이):

```math
\mathbf{t}_{\text{cam}}^{\text{ego}} = \begin{bmatrix} t_x \\ t_y \\ h_{\text{cam}} \end{bmatrix}
```

2. **자차 → OpenCV 카메라 회전 행렬** (`SO(3)`)

```math
R_{\text{ego}\to\text{cam}} = R_z(\phi_{\text{roll}})\, R_x(-\alpha_{\text{pitch\_down}})\, R_y(-\psi_{\text{yaw\_left}})\, R_0
```

```math
R_0 = \begin{bmatrix} 0 & -1 & 0 \\ 0 & 0 & -1 \\ 1 & 0 & 0 \end{bmatrix}
```

3. **2D BEV 경로점 `(x_i, y_i, 0)` → 이미지 픽셀 `(u_i, v_i)` 투영**

```math
\mathbf{p}_{\text{cam}, i} = R_{\text{ego}\to\text{cam}} \left( \begin{bmatrix} x_i \\ y_i \\ 0 \end{bmatrix} - \mathbf{t}_{\text{cam}}^{\text{ego}} \right)
```

```math
\begin{bmatrix} u_i \\ v_i \end{bmatrix} = \pi_{K, k_1}(\mathbf{p}_{\text{cam}, i})
```

4. **광각 F-theta 렌즈 모델 (`--camera-model f_theta`) 및 실측 광학 중심 `(cx, cy)` 정식화**
   - 광축 반경 $R = \sqrt{X_c^2 + Y_c^2}$ 및 입사각 $\theta = \mathrm{atan2}(R, Z_c)$ 에 대해 등거리/다항식 F-theta 투영 ( $k_1 = \dots = k_4 = 0$ 일 때 순수 등거리 $r_{\text{px}} = f\theta$ ) 및 실측 광학 중심 $(c_x, c_y)$ 고정 보정을 지원합니다:

```math
\theta_d(\theta) = \theta\left(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8\right)
```

```math
u = f_x\,\theta_d\frac{X_c}{R} + c_x, \qquad v = f_y\,\theta_d\frac{Y_c}{R} + c_y, \qquad R = \sqrt{X_c^2 + Y_c^2}
```

5. **다중 기반 모델 Tikhonov F-theta 광선 피팅 및 Dolly-Zoom 미터 스케일 불변 정합**
   - 실측 광학 중심 $(c_x, c_y)$ 기준 픽셀 반경 $r_p = \sqrt{(u - c_x)^2 + (v - c_y)^2}$ 과 `AnyCalib` 단위 광선 입사각 $\theta_p$ 에 대해 3차 왜곡 공선성을 억제하는 닫힌 형태(Closed-form) Tikhonov 정규화 해( $\beta_0 = f_\theta$, $\beta_1 = f_\theta k_1$ )를 구하고, 융합 초점거리 $f_{\text{fused}}$ 적용 시 `MoGe-2` 고유 초점거리 $f_{\text{free}}$ 대비 **Dolly-Zoom 비율 스케일링**으로 미터 지상고 $h_{\text{cam}}$ 과 픽셀 수평선 위치를 동시에 보존합니다:

```math
\min_{\beta_0, \beta_1} \sum_{p} \left(r_p - \beta_0\theta_p - \beta_1\theta_p^3\right)^2 + \lambda_{\text{reg}}\beta_1^2
```

```math
Z_{\text{metric}}(u,v) = m_{\text{scale}}\left(Z_{\text{aff}}(u,v) + s_{\text{free}}\right)\frac{f_{\text{fused}}}{f_{\text{free}}}
```

---

## 3. 공개 캘리브레이션 데이터셋 기반 정량 성능 검증 (Zero-Shot Benchmark)

아래 표와 그림은 **v0.3의 기록**입니다. 당시 경로 재투영 평가는 GT의 전후 오프셋을 예측에 제공했고, KITScenes 합성 광각 검증에는 카메라 높이 1.87m를 사용했습니다. 현재 평가는 예측을 그대로 평가한 결과와 GT 오프셋을 제공한 결과를 구분하고, KITScenes에서 데이터셋 기준 높이를 보존합니다. [평가 프로토콜](benchmarks/PROTOCOL.md)

사전 학습이나 데이터셋별 튜닝 없이 **동일한 기본 설정(`pinhole`, Zero-Shot)** 으로 실제 차량 센서 캘리브레이션 Ground-Truth가 공개된 **4개 자율주행 벤치마크(총 12개 실주행 씬, 수평 화각 `48.6° ~ 87.2°`, 설치 높이 `1.18m ~ 1.70m`)** 에서 추론 정확도 및 **BEV 경로 오버레이 픽셀 재투영 오차(Reprojection Error)** 를 측정했습니다.

- **비교 베이스라인 (`GeoCalib-Only + Fixed Prior`)**: 단일 영상 캘리브레이션 SOTA인 `GeoCalib`으로 화각·중력(Pitch/Roll)만 추론하고, 미지 스케일인 높이는 고정 사전값(`h = 1.50m`, `Yaw = 0°`, `t_y = 0m`)을 사용한 경우
- **제안 파이프라인 (`AutoCam-BEV` Tri-Foundation)**: `GeoCalib` + 무손실 언크롭 `AnyCalib`(ICCV 2025) + `MoGe-2` Dolly-Zoom 미터 노면 평면 추론 + 양측 주행 회랑 지평선 소실점/BEV 차선 보정 결합

### 3.1 데이터셋별 평균 추론 오차 및 BEV 경로 재투영 오차

| 데이터셋 (해상도 / GT 화각 / GT 높이 출처) | 씬 수 | \|ΔHFoV\| (°) | 초점거리 상대오차 (%) | \|Δh_cam\| (m) | \|ΔPitch\| (°) | \|ΔRoll\| (°) | \|ΔYaw\| (°) | GeoCalib 단독 경로 오차 (px / %W) | **AutoCam-BEV 경로 오차 (px / %W)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cityscapes** (`2048×1024`, GT `48.7°`, `1.21m` 실측) | 4 | **5.47°** | **10.93%** | **0.17 m** | **0.24°** | 0.72° | 1.70° | 92.43 px (4.51%W) | **25.73 px (1.26%W)** |
| **nuScenes** (`1600×900`, GT `64.6°`, `1.51m` 실측) | 1 | **4.00°** | **7.31%** | **0.23 m** | 1.23° | **0.16°** | 2.08° | 53.94 px (3.37%W) | **25.71 px (1.61%W)** |
| **KITTI** (`1242×375`, GT `81.5°`, `1.65m` 64ch LiDAR 평면) | 4 | **1.73°** | **2.97%** | **0.21 m** | **0.83°** | **0.55°** | **0.56°** | 17.76 px (1.44%W) | **14.34 px (1.16%W)** |
| **실측/LiDAR GT 3개 데이터셋 종합 평균** | **9** | **3.64°** | **6.99%** | **0.20 m** (13.8%) | **0.61°** | **0.58°** | **1.23°** | 54.97 px (3.02%W) | **20.66 px (1.25%W, -62.4%↓)** |
| **KITScenes-LongTail** (`1920×1244`, GT `87.2°`, 실제 전문가 BEV 경로)* | 3 | **6.03°** | **11.18%** | 0.46 m* | **0.39°** | 1.12° | **1.12°** | 48.13 px (2.51%W)* | 77.04 px (4.01%W)* |
| **전체 4개 데이터셋 통합 평균** | **12** | **4.24°** | **8.04%** | **0.26 m** | **0.56°** | **0.71°** | **1.20°** | 53.26 px (2.89%W) | **34.76 px (1.94%W, -34.7%↓)** |

> **\*주석 (`KITScenes-LongTail` 지상고 관련)**: `Voxel51/KITScenes-LongTail` 데이터셋은 카메라 내부 행렬 $K$와 회전 행렬 $R$은 캘리브레이션 원문(`verbatim_from_dataset`)을 제공하나, 지면 높이(`ground_z = -1.6m` → `h_cam = 1.415m`)는 데이터셋 카드에 명시된 추정치(`visual estimate`)입니다. 실제 촬영 차량(지붕 루프 타워 센서 리그)에서 `AutoCam-BEV`가 추론한 `h_cam ≈ 1.87m`와 광각 융합 화각(`~81.1°`)을 적용하면 아래 비교 이미지 우측 하단처럼 좌회전 교차로 실제 차선 중앙에 경로가 정확히 안착합니다.

![4개 공개 데이터셋 GT vs Zero-Shot 추론 비교](outputs/benchmark_gt_vs_pred.jpg)

<sub><i>정성 비교 시각화 출처 (비영리 연구용 데이터셋): Cityscapes (Cordts et al., CVPR 2016), nuScenes (Caesar et al., CVPR 2020, CC BY-NC-SA 4.0), KITTI (Geiger et al., CVPR 2012, CC BY-NC-SA 3.0), KITScenes-LongTail (<a href="https://kitscenes.com">kitscenes.com</a>, CC BY-NC 4.0).</i></sub>

<details>
<summary><b>전체 12개 벤치마크 씬 개별 측정 결과 펼치기</b></summary>

| Dataset | Scene ID | 해상도 | GT HFoV | Pred HFoV | GT h_cam | Pred h_cam | \|ΔPitch\| | \|ΔRoll\| | \|ΔYaw\| | BEV 경로 오차 (px / %W) |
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

현재 평가 프로토콜로 벤치마크와 속도 측정 실행
```bash
.venv/bin/python -m benchmarks.evaluate_datasets
```

### 3.2 광각 F-theta & 실측 광학 중심 다중 프레임 보정 — 미사용(Held-out) 프레임 중앙 vs 가장자리 오차 검증

보정에 사용한 프레임과 **완전히 분리된 미사용 검증 프레임(Held-out frame)** 위에서 화면 대각 반경 절반 ( $R_{\text{half}} = \frac{1}{2}\sqrt{W^2 + H^2}$ ) 대비 정규화 반경 $\rho(u,v) < 0.50$ 인 **화면 중앙(Center)** 과 $\rho(u,v) \ge 0.50$ 인 **화면 가장자리(Edge / Periphery)** 의 3D→2D 재투영 오차를 각각 측정한 절제 실험(Ablation) 결과입니다.

| 검증 시나리오 (보정 프레임 → 미사용 검증 프레임) | 보정 설정 | **미사용 중앙 오차 (Center)** | **미사용 가장자리 오차 (Edge)** | **전체 평균 오차 (Overall)** | 가장자리/중앙 비율 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **광각 F-theta 리그** (`1600×1000`, `HFoV 85°`, 비대칭 광학중심 `845, 460`)<br>보정 2장(`400, 401`) → **미사용 `402`** | `pinhole` + 자동 광학중심 (기본) | 87.70 px (5.48%W) | 210.83 px (13.18%W) | 144.43 px (9.03%W) | 2.40× |
| 〃 | `pinhole` + **실측 광학중심 고정** | 25.00 px (1.56%W, **-71.5%↓**) | 119.72 px (7.48%W) | 68.64 px (4.29%W) | 4.79× |
| 〃 | **`f_theta` + 실측 광학중심 고정** | **24.72 px (1.54%W, -71.8%↓)** | **31.25 px (1.95%W, -85.2%↓)** | **27.73 px (1.73%W, -80.8%↓)** | **1.26×** |
| **KITTI 64ch-LiDAR 광각 F-theta 리그** (`1242×375`, `HFoV 80°`, 광학중심 `648, 158`)<br>보정 2장(`000001, 000002`) → **미사용 `000008`** | `pinhole` + 자동 광학중심 | 31.66 px (2.55%W) | 57.11 px (4.60%W) | 44.70 px (3.60%W) | 1.80× |
| 〃 | **`f_theta` + 실측 광학중심 고정** (왜곡 미지) | **27.53 px (2.22%W)** | **32.95 px (2.65%W, -42.3%↓)** | **30.30 px (2.44%W, -32.2%↓)** | **1.20×** |
| 〃 | **`f_theta` + 실측 광학중심 + 왜곡 사전값** (`k1=-0.02`) | **15.05 px (1.21%W, -52.5%↓)** | **25.69 px (2.07%W, -55.0%↓)** | **20.50 px (1.65%W, -54.1%↓)** | **1.71×** |
| **KITTI 64ch-LiDAR 실측 리그** (`1242×375`, 비대칭 광학중심 `609.6, 172.9`)<br>보정 2장(`000001, 000002`) → **미사용 `000008`** | `pinhole` + 자동 광학중심 | 12.33 px (0.99%W) | 27.15 px (2.19%W) | 18.86 px (1.52%W) | 2.20× |
| 〃 | **`pinhole` + 실측 광학중심 고정** | **9.28 px (0.75%W, -24.7%↓)** | **22.55 px (1.82%W, -16.9%↓)** | **15.13 px (1.22%W, -19.8%↓)** | **2.43×** |

> **핵심 분석**:
> 1. **실측 광학 중심 `(cx, cy)` 고정 + 무손실 언크롭 `AnyCalib` 융합 효과**: 비대칭 광학 중심을 고정 정렬하고 파노라마 무손실 패딩 광선장을 결합하면 미사용 프레임 화면 중앙 오차가 **`0.75%W ~ 1.54%W`(`9.28 px ~ 24.72 px`)** 수준까지 감소합니다.
> 2. **Tikhonov 정규화 `f_theta` 다중 프레임 보정 효과**: 실측 광학 중심만 지정하고 `pinhole`을 유지하면 주변부에서 $\tan\theta$ 발산으로 인해 가장자리/중앙 오차 비율이 `4.79×`까지 치솟지만, **`f_theta` 렌즈 모델과 Tikhonov 광선 피팅을 결합하면 미사용 프레임 가장자리 오차가 `210.83 px → 31.25 px (-85.2%↓, 1.95%W)`로 급감**하며 가장자리/중앙 비율이 **`1.26×`** 로 균일해집니다.

현재 평가 프로토콜로 미사용 프레임 중앙과 가장자리 검증
```bash
.venv/bin/python -m benchmarks.evaluate_wide_angle_heldout
```

---

## 4. 연산 속도 및 측정 하드웨어 사양 (Latency Profile)

### 4.1 벤치마크 측정 하드웨어 환경
- **CPU**: `Intel(R) Xeon(R) CPU @ 2.30GHz` (**2 vCPUs** / 2 PyTorch threads, AVX2)
- **RAM / OS**: `7.77 GiB RAM`, `Linux 6.18 x86_64 (Ubuntu 24.04)`
- **GPU**: **없음 (`CPU-only` 실행 측정치)** — `Python 3.12.16`, `PyTorch 2.15.0+cpu`
- **입력 테스트 해상도**: `1376 × 768` RGB

> **실시간 운용 핵심 구조**: 차량에 장착된 카메라의 화각·높이·설치 각도는 고정되어 있으므로, **Stage 1~3 자동 캘리브레이션은 최초 1회(또는 백그라운드 저주파 보정)** 만 수행하고, 매 프레임 생성되는 E2E(Alpamayo) 2D 경로 오버레이(**Stage 4**)는 추론된 행렬로 즉시 투영합니다. 빠른 초기화가 필요할 때는 `--speed-preset fast`(2-모델 경량 모드, `7.63s`)를, 최고 정확도가 필요할 때는 기본값 `balanced`(3-모델 융합 모드)를 선택할 수 있습니다.

### 4.2 [1회성 / 초기화] 단일 이미지 자동 캘리브레이션 단계별 소요 시간 (2-Core CPU Warm 기준)

| 속도 프리셋 (`--speed-preset`) | Stage 1a: GeoCalib | Stage 1b: AnyCalib (`vitl14`) | Stage 2a: MoGe-2 (`vits`) | Stage 2b: 3D 노면 RANSAC | Stage 3: 차선 VP + BEV | **총 추론 시간 (2-Core CPU)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fast`** (`512px`, `600` tok, 2-모델 경량) | 5,410 ms | — (`off`) | 1,971 ms | 52 ms | 198 ms | **7.63 s** (±0.23 s) |
| **`balanced`** (`640px`, `1200` tok, **3-모델 기본값**) | 6,568 ms | 5,182 ms | 5,732 ms | 64 ms | 208 ms | **17.75 s** (±0.28 s) |
| **`high`** (`800px`, `1800` tok, 3-모델 고정밀) | 5,380 ms | 4,904 ms | 10,150 ms | 77 ms | 160 ms | **20.67 s** (±1.57 s) |

> *참고: CUDA 지원 NVIDIA GPU(예: RTX 3090 / 4090, FP16) 환경에서는 `setup_env.sh`가 자동으로 CUDA PyTorch 및 FP16 추론을 활성화하며, 3-모델(`GeoCalib` + `AnyCalib` + `MoGe-2`) 합산 초기화가 수백 ms 단위로 가속됩니다.*

### 4.3 [매 프레임 실시간] 캘리브레이션 완료 후 2D 경로 투영 및 렌더링 속도 (2-Core CPU 기준)

| 실시간 처리 단계 (`1376 × 768`, 64-step Alpamayo 경로 기준) | 연산 지연 시간 (ms) | 처리량 (FPS) |
| :--- | :---: | :---: |
| **순수 2D BEV → 이미지 픽셀 좌표 투영** (`project_bev_xy_to_image`, 64개 점) | **0.105 ms** | **9,573 FPS** |
| **AR 주행 카펫 + 차폭 레일 + 시간 마커 오버레이 렌더링** (`render_trajectory_overlay`) | **36.96 ms** | **27.1 FPS** |
| **AR 주행 카펫 + 노면 미터 그리드 + 3D 전경 차폐 블렌딩 포함 전체 렌더링** | **99.21 ms** | **10.1 FPS** |

---

## 5. 디렉토리 구조

```text
autocam-bev/
├── autocam_bev/
│   ├── camera_model.py        # Pinhole / Radial / Divisional / F-theta 렌즈 투영·역투영 및 광학 중심 정류 기하
│   ├── calibrator.py          # 공개 캘리브레이션 인터페이스
│   ├── calibration/          # 모델 추론, 기하 추정, 프레임 합의, 공동 최적화, 자세 추적
│   ├── integrations/         # Alpamayo NIM 요청, 응답, 경로 평가
│   ├── evaluation.py          # 보정 미사용(Held-out) 프레임 화면 중앙(Center) vs 가장자리(Edge) 재투영 오차 평가기
│   ├── trajectory.py          # Alpamayo (x,y,yaw) / (accel,curvature) 롤아웃 및 다중 경로 로더
│   ├── overlay.py             # F-theta 곡면 수평선, 3D 깊이 차폐 AR 주행 카펫, IPM 탑뷰, 2x2 진단 렌더러
│   ├── cli.py                 # 커맨드라인 인터페이스 (--camera-model f_theta, --optical-center, --eval-image 지원)
│   └── webapp.py              # FastAPI 웹 스튜디오 (F-theta / 광학 중심 / 미사용 프레임 중앙·가장자리 오차 대시보드)
├── benchmarks/
│   ├── evaluate_datasets.py           # Cityscapes / nuScenes / KITTI / KITScenes 단일 프레임 정량 벤치마크
│   ├── evaluate_wide_angle_heldout.py # 광각 F-theta & 실측 광학 중심 다중 프레임 보정 -> 미사용 프레임 중앙/가장자리 평가
│   ├── evaluate_acfr_refinement.py    # 실측 카메라·LiDAR 대응점의 공동 최적화 검증
│   ├── evaluate_ncf.py                # 실제 광각 렌즈와 시각 정렬 LiDAR 자세 검증
│   ├── evaluate_ncf_trajectory.py     # 실측 자차 경로에 대한 NIM 응답 및 등속 기준선 평가
│   ├── PROTOCOL.md                    # 기준 데이터, 지표와 재현 방법
│   └── results/                      # 실행 시 생성되는 평가 결과
├── samples/                   # 테스트용 전방 주행 영상 샘플 3종
├── outputs/                   # 추론된 JSON 캘리브레이션, 오버레이, 탑뷰 BEV, 벤치마크 비교 이미지
├── tests/                     # F-theta 역투영 정합성, 광학 중심 고정, 미사용 프레임 중앙/가장자리 오차 테스트
├── README.md                  # 한국어 문서 (상단 언어 토글 포함)
├── README.en.md               # 영어 문서 (상단 언어 토글 포함)
├── LICENSE                    # 본 저장소 소스 코드 라이선스 (Apache License 2.0)
└── THIRD_PARTY_NOTICES.md     # 기반 모델·사전학습 가중치·런타임 패키지·데이터셋별 라이선스 및 고지문
```

---

## 6. 로컬 PC 설치 및 빠른 실행 방법

### 0) 저장소 클론 및 원클릭 환경 세팅 (GPU / CPU 자동 감지)
```bash
git clone https://github.com/BinnHong/autocam-bev.git
cd autocam-bev
bash setup_env.sh
```
> `setup_env.sh`가 NVIDIA GPU(`nvidia-smi`) 유무를 자동 감지하여 CUDA 또는 CPU용 PyTorch를 설치하고, `third_party/` 하위에 `AnyCalib`, `GeoCalib` 및 `MoGe-2`를 클론·연동합니다.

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

---

## 8. 라이선스 및 서드파티 고지 (License & Third-Party Notices)

본 저장소 자체 코드(`autocam_bev/`)는 **[Apache License 2.0](LICENSE)** 하에 배포됩니다.  
연동되는 기반 모델·사전학습 가중치·런타임 패키지·평가 데이터셋별 세부 조건과 필수 귀속 문구는 **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** 에 정리되어 있습니다.

| 구분 | 대상 요소 | 라이선스 | 상업적 이용 | 주요 준수 사항 |
| :--- | :--- | :--- | :---: | :--- |
| **본 저장소 코드** | `autocam_bev/*`, `setup_env.sh`, `tests/*` | **[Apache-2.0](LICENSE)** | **가능** | 저작권·라이선스 고지 및 수정 파일 변경 표시 |
| **기반 모델 (코드)** | `GeoCalib`, `AnyCalib`, `DINOv2` (`Apache-2.0`) / `MoGe-2`, `utils3d-moge` (`MIT`) | **Apache-2.0 / MIT** | **가능** | 전염성(`GPL`/`AGPL`) 라이선스 없음, 각 저작권 고지 유지 |
| **기반 모델 (가중치)** | `GeoCalib` (**CC BY 4.0**), `AnyCalib` (**Apache-2.0**), `MoGe-2` (**MIT**) | **CC BY 4.0 / Apache-2.0 / MIT** | **가능** | **`GeoCalib` 가중치 사용·배포 시 `ETH Zurich` 출처 및 `CC BY 4.0` 링크 표기 필수** |
| **Python 패키지** | `PyTorch`, `OpenCV`, `SciPy`, `NumPy`, `Kornia`, `FastAPI` 등 | **BSD-3-Clause / Apache-2.0 / MIT** | **가능** | 표준 오픈소스 저작권 고지 유지 |
| **벤치마크 데이터셋** | `Cityscapes`, `nuScenes`, `KITTI`, `KITScenes-LongTail` *(평가 스크립트 전용)* | **비영리 연구 전용 (`NC`)** | **불가** | `benchmarks/` 재현 시에만 사용 (상용 패키징 시 벤치마크 데이터·시각화 제외) |

---

## 9. 참고 문헌 및 데이터셋 출처 (Acknowledgements & References)

- **GeoCalib**: A. Veicht, P.-E. Sarlin, P. Lindenberger, and M. Pollefeys, *"GeoCalib: Learning Single-image Calibration with Geometric Optimization"*, ECCV 2024 (`https://github.com/cvg/GeoCalib`).
- **AnyCalib**: J. Tirado-Garín and J. Civera, *"AnyCalib: On-Manifold Learning for Model-Agnostic Single-View Camera Calibration"*, ICCV 2025 (`https://github.com/javrtg/AnyCalib`).
- **MoGe / MoGe-2**: R. Wang et al., *"MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details"*, CVPR / arXiv 2025 (`https://github.com/microsoft/MoGe`).
- **벤치마크 평가 데이터셋**: Cityscapes (*Cordts et al., CVPR 2016*, `https://www.cityscapes-dataset.com`), nuScenes (*Caesar et al., CVPR 2020*, `https://www.nuscenes.org`), KITTI (*Geiger et al., CVPR 2012*, `https://www.cvlibs.net/datasets/kitti/`), KITScenes-LongTail (*KIT-MRT*, `https://kitscenes.com`).


