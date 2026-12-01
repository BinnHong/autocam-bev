# AutoCam-BEV: 단일 전방 사진 기반 자동 카메라 캘리브레이션 & E2E (Alpamayo) 2D 경로 오버레이 시스템

단 한 장의 전방 차량 카메라(블랙박스, 자율주행 전방 광각/표준 카메라) 사진으로부터 **카메라 내부 파라미터(화각 FoV, 초점거리 $f_x, f_y$, 렌즈 왜곡 $k_1$)** 및 **외부 설치 파라미터(설치 높이 $h_{\text{cam}}$, 상하 Pitch, 좌우 Roll, 주행축 대비 Yaw, 차선 중심 대비 횡방향 설치 오프셋 $t_y$)** 를 자동으로 추론하고, **NVIDIA Alpamayo** 등 End-to-End 자율주행 모델이 출력하는 **2차원 탑뷰(BEV) 경로 $\{(x_i, y_i, \theta_i)\}$** 를 원근·왜곡·전경 차폐(본네트/대시보드/선행차량)까지 고려해 사진 위에 정밀 오버레이하는 시스템입니다.

---

## 1. 관련 연구 및 오픈소스 서치 요약

단일 주행 이미지에서 **BEV $(x, y) \to$ 이미지 $(u, v)$ 투영**을 수행하려면 내부 파라미터($K$, 왜곡)와 지면 기준 6-DoF 외부 파라미터 중 지면 불변 자유도를 제외한 **4가지 핵심 외적 변수($h_{\text{cam}}, \text{Pitch}, \text{Roll}, \text{Yaw}, t_y$)** 가 모두 필요합니다. 단일 모델만으로는 이 중 일부만 복원 가능하므로, 본 시스템은 최신 SOTA 오픈소스 3종을 기하학적으로 결합했습니다.

| 구분 | 연구 / 오픈소스 | 추정 가능 파라미터 | 한계점 및 본 시스템에서의 역할 |
| :--- | :--- | :--- | :--- |
| **단일 영상 내부 파라미터 + 중력 추정** | **GeoCalib** (ECCV 2024, `cvg/GeoCalib`)<br>PerspectiveFields (CVPR 2023)<br>AnyCalib (ICCV 2025) | 수평/수직 화각(FoV), 초점거리 $(f_x, f_y)$, 방사/어안 왜곡($k_1$), 중력 벡터(Pitch, Roll) 및 불확실성($\sigma$) | 절대 스케일(카메라 지상고 $h_{\text{cam}}$)과 주행 방향 Yaw, 차선 내 횡오프셋($t_y$)은 추정 불가 $\rightarrow$ **Stage 1: 초기 $K, k_1$ 및 중력 기반 Up-vector 사전분포 제공** |
| **단일 영상 절대 스케일 3D 복원 + 법선 추정** | **MoGe-2** (CVPR 2025/2026, `microsoft/MoGe`)<br>UniDepthV2 / Depth Any Camera | 미터(m) 단위의 3D 포인트맵 $\mathbf{P}(u,v)$, 표면 법선 $\mathbf{N}(u,v)$, 정규화 초점거리 | 차량 좌표계 정렬(Yaw, $t_y$) 부재 $\rightarrow$ **Stage 2: 법선 필터링 + MSAC/Huber-IRLS 3D 노면 평면 피팅으로 카메라 설치 높이 $h_{\text{cam}}$ 및 경사로 반영 노면 Pitch/Roll 추출 + 전경 차폐(본네트/선행차) 깊이 마스크 제공** |
| **차선 소실점(FVP) 및 BEV 차선 기하** | SmartDashCam / Horizon-Constrained VP / IPM Lane KDE | 전방 소실점 $\mathbf{v}_{\text{vp}} \to$ 카메라 **Yaw**, 좌우 주행차선 BEV 투영 $\to$ **횡방향 오프셋 $t_y$** 및 차선폭 $W_{\text{lane}}$ | 단독 사용 시 초점거리/스케일 모호성 발생 $\rightarrow$ **Stage 3: MoGe-2 노면 법선으로 비노면 선분(차량/건물/횡단보도) 제거 후 지평선 구속 RANSAC으로 Yaw 및 $t_y$ 정밀 보정** |
| **E2E 자율주행 경로 표현** | **NVIDIA Alpamayo-R1 / Alpamayo-2** (`PhysicalAI-AV`) | ISO-8855 자차 좌표계(`+X` 전방, `+Y` 좌측, `+Z` 상방) 상의 6.4초(10Hz, 64스텝) 경로 $\{(x_i, y_i, \theta_i)\}$ 또는 가속도·곡률 시퀀스 $\{(a_i, \kappa_i)\}$ | **Stage 4: 다중 후보 경로(Multi-Modal CoC), 차폭(1.85m) 주행 카펫, 시간/거리 마커, 역투영 탑뷰(IPM) 동시 시각화** |

---

## 2. 좌표계 및 수학적 정식화

1. **자차 / Alpamayo BEV 좌표계 (ISO 8855)**:
   - $+X_{\text{ego}}$: 전방 주행 방향 (m), $+Y_{\text{ego}}$: 좌측 방향 (m), $+Z_{\text{ego}}$: 노면 수직 상방 (m, 지면 $Z_{\text{ego}} = 0$).
   - 카메라 광학 중심 위치: $\mathbf{t}_{\text{cam}}^{\text{ego}} = [t_x, t_y, h_{\text{cam}}]^\top$ ($t_x$: 후륜축/원점 대비 전방 거리 기본 `1.50m`, $t_y$: 차선/차량 중심 대비 좌측 오프셋, $h_{\text{cam}}$: 노면 대비 설치 높이).
2. **회전 행렬 $R_{\text{ego}\to\text{cam}} \in SO(3)$**:
   $$R_{\text{ego}\to\text{cam}} = R_z(\phi_{\text{roll}})\, R_x(-\alpha_{\text{pitch\_down}})\, R_y(-\psi_{\text{yaw\_left}})\, R_0, \quad R_0 = \begin{bmatrix} 0 & -1 & 0 \\ 0 & 0 & -1 \\ 1 & 0 & 0 \end{bmatrix}$$
3. **2D BEV 경로점 $(x_i, y_i, 0) \to$ 이미지 픽셀 $(u_i, v_i)$ 투영**:
   $$\mathbf{p}_{\text{cam}} = R_{\text{ego}\to\text{cam}} \left(\begin{bmatrix} x_i \\ y_i \\ 0 \end{bmatrix} - \mathbf{t}_{\text{cam}}^{\text{ego}}\right), \quad \begin{bmatrix} u_i \\ v_i \end{bmatrix} = \pi_{K, k_1}(\mathbf{p}_{\text{cam}})$$

---

## 3. 디렉토리 구조

```text
auto_cam_calib/
├── autocam_bev/
│   ├── camera_model.py   # CameraIntrinsics, CameraExtrinsics, ISO-8855 <-> OpenCV 투영/역투영/호모그래피
│   ├── calibrator.py     # GeoCalib + MoGe-2 3D 노면 RANSAC + 차선 소실점(Yaw) & BEV 횡오프셋 추론 엔진
│   ├── trajectory.py     # Alpamayo (x,y,yaw) / (accel,curvature) 롤아웃 및 다중 경로 로더
│   ├── overlay.py        # 3D 깊이 차폐 AR 주행 카펫, 거리 그리드, IPM 탑뷰, 2x2 진단 시트 렌더러
│   ├── cli.py            # 커맨드라인 인터페이스 (autocam-bev)
│   └── webapp.py         # FastAPI 기반 웹 스튜디오 (60fps 실시간 파라미터 슬라이더 & REST API)
├── samples/              # 테스트용 전방 주행 영상 샘플 3종
├── outputs/              # 추론된 JSON 캘리브레이션, 오버레이, 탑뷰 BEV, 2x2 진단 이미지
└── tests/                # 기하 역투영 정합성, 소실점 Yaw 복원, Alpamayo 롤아웃, E2E 추론 테스트
```

---

## 4. 로컬 PC 설치 및 빠른 실행 방법

### 0) 저장소 클론 및 원클릭 환경 세팅 (GPU / CPU 자동 감지)
```bash
git clone https://github.com/BinnHong/autocam-bev.git
cd autocam-bev
bash setup_env.sh
```
> `setup_env.sh`가 NVIDIA GPU 유무를 자동 감지하여 CUDA 또는 CPU용 PyTorch를 설치하고, `third_party/` 하위에 `GeoCalib` 및 `MoGe-2`를 클론·연동합니다.

### 1) CLI 실행 (단일 이미지 자동 캘리브레이션 + 경로 오버레이 생성)
```bash
.venv/bin/autocam-bev \
  --image samples/highway_dashcam.jpg \
  --preset multimodal_highway \
  --output-dir outputs
```

커스텀 Alpamayo / E2E 2D 경로 파일(`.json`, `.csv`, `.npy`) 오버레이:
```bash
.venv/bin/autocam-bev \
  --image path/to/front_photo.jpg \
  --trajectory path/to/alpamayo_traj.json \
  --camera-model simple_radial \
  --longitudinal-offset 1.65 \
  --output-dir outputs
```

### 2) Python API 사용 예시
```python
import numpy as np
from autocam_bev import AutoCameraCalibrator, Trajectory2D, render_trajectory_overlay
import cv2

calibrator = AutoCameraCalibrator()
img_bgr = cv2.imread("samples/highway_dashcam.jpg")
artifacts = calibrator.calibrate(img_bgr, return_artifacts=True)

# 예: Alpamayo 2D (x_forward, y_left) 경로 (단위: m)
xy_bev = np.column_stack([np.linspace(3.0, 55.0, 64), np.zeros(64)])
traj = Trajectory2D(xy=xy_bev, label="alpamayo_pred")

overlay_bgr = render_trajectory_overlay(
    img_bgr, artifacts.result, [traj], scene_depth_m=artifacts.depth_map_m
)
cv2.imwrite("overlay_result.jpg", overlay_bgr)
artifacts.result.save_json("calibration.json")
```

### 3) FastAPI 인터랙티브 웹 스튜디오 실행
```bash
.venv/bin/uvicorn autocam_bev.webapp:app --host 127.0.0.1 --port 8000
```
브라우저에서 `http://127.0.0.1:8000` 접속 시 전방 사진 업로드, AI 자동 캘리브레이션, 60fps 파라미터 슬라이더 미세조정 및 커스텀 2D 경로 오버레이를 바로 사용할 수 있습니다.

---

## 5. 샘플 추론 결과 미리보기

| 고속도로 블랙박스 다중 후보 경로 오버레이 | 2x2 기하 진단 시트 (노면 RANSAC + 깊이 + 오버레이 + IPM 탑뷰) |
| :---: | :---: |
| ![Highway Overlay](outputs/highway_dashcam_overlay.jpg) | ![Highway Diagnostic](outputs/highway_dashcam_diagnostic_2x2.jpg) |
| **도심 교차로 좌차선 변경 오버레이 (`simple_radial`)** | **밀집 정체 도심 구간 2x2 진단 및 선행차 3D 차폐** |
| ![Urban Overlay](outputs/urban_av_cam_overlay.jpg) | ![Traffic Diagnostic](outputs/traffic_street_diagnostic_2x2.jpg) |
