# Third-Party Licenses & Attribution Notices (`THIRD_PARTY_NOTICES.md`)

`autocam-bev` 자체 소스 코드(`autocam_bev/`, `cli.py`, `webapp.py`, `tests/` 등)는 **[Apache License 2.0](LICENSE)** 하에 배포됩니다.  
본 문서는 `setup_env.sh` 또는 런타임 시 연동·다운로드되는 **기반 모델(코드 및 사전학습 가중치)**, **Python 런타임 패키지**, **경로 포맷 참조 규격**, 그리고 **선택적 벤치마크 데이터셋** 각각의 라이선스 조건과 상업적 이용 가능 여부를 정리한 고지문입니다.

---

## 1. 한눈에 보는 상업적·연구용 사용 가능 여부 요약

| 구성 구분 | 포함 요소 | 라이선스 요약 | 상업적 사용 | 핵심 준수 조건 |
| :--- | :--- | :--- | :---: | :--- |
| **본 저장소 코드 (`autocam-bev`)** | `autocam_bev/*`, `setup_env.sh`, `tests/*` | **Apache-2.0** | **가능** | 저작권·라이선스 고지 유지, 수정 파일 변경 사실 명시 |
| **핵심 비전 기반 모델 (코드)** | `GeoCalib`, `AnyCalib`, `MoGe-2`, `DINOv2`, `utils3d-moge` | **Apache-2.0 / MIT** | **가능** | 각 오픈소스 저작권 및 라이선스 전문 고지 유지 (`GPL` 등 전염성 라이선스 없음) |
| **핵심 비전 기반 모델 (사전학습 가중치)** | `GeoCalib` (`CC BY 4.0`), `AnyCalib` (`Apache-2.0`), `MoGe-2` (`MIT`) | **CC BY 4.0 / Apache-2.0 / MIT** | **가능** | 특히 **`GeoCalib` 가중치(`CC BY 4.0`) 사용·재배포 시 ETH Zurich 출처 표기 및 라이선스 링크 명시 필수** |
| **Python 런타임 의존성** | `PyTorch`, `OpenCV`, `SciPy`, `NumPy`, `Kornia`, `FastAPI` 등 | **BSD-3-Clause / Apache-2.0 / MIT** | **가능** | 표준 오픈소스 저작권 고지 유지 |
| **연동 대상 E2E 경로 모델 (별도 시스템)** | `NVIDIA Alpamayo-R1 / Alpamayo 1` *(본 저장소에 미포함)* | 코드 **Apache-2.0**, 가중치 **OpenMDW-1.1** | 조건부 (OpenMDW-1.1 약관 확인) | `autocam-bev`는 단순 2D `(x, y)` 좌표 배열만 입력받으므로 Alpamayo 가중치 약관에 종속되지 않음 |
| **선택적 벤치마크 평가 데이터셋** | `Cityscapes`, `nuScenes`, `KITTI`, `KITScenes-LongTail` | **비영리 학술 전용 (`NC`)** | **불가 (연구·평가 전용)** | `benchmarks/` 재현 시에만 다운로드되며, 상업 제품 학습·배포에 데이터셋 이미지 사용 금지 |

---

## 2. 비전 기반 모델 (코드 및 사전학습 가중치) 상세 조건

본 저장소는 서드파티 코드나 가중치 바이너리를 Git에 직접 포함하지 않으며(`.gitignore`로 `third_party/` 제외), `setup_env.sh` 및 최초 실행 시 공식 저장소에서 클론·다운로드합니다. 시스템을 패키징하거나 배포할 때 아래 고지 조건을 준수해야 합니다.

### 2.1 GeoCalib (`cvg/GeoCalib`, ECCV 2024)
- **원저작자**: Alexander Veicht, Paul-Edouard Sarlin, Philipp Lindenberger, Marc Pollefeys (**ETH Zurich** & Microsoft)
- **공식 저장소**: https://github.com/cvg/GeoCalib
- **소스 코드 라이선스**: **Apache License 2.0**
- **사전학습 가중치 라이선스 (`geocalib-pinhole`, `geocalib-distorted`)**: **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**
  - 라이선스 전문: https://creativecommons.org/licenses/by/4.0/legalcode
  - **필수 준수 사항 (`CC BY 4.0`)**:
    1. 상업적·학술적 사용 및 파생물 제작이 허용됩니다.
    2. 배포·서비스 문서 또는 고지문에 **저작권자(`Copyright 2024 ETH Zurich`)**, **출처 링크(`https://github.com/cvg/GeoCalib`)**, **`CC BY 4.0` 라이선스 링크**를 명시하고 가중치 수정 여부를 표시해야 합니다.
    3. 원저작자의 보증으로 오인될 수 있는 표현을 사용하거나 기술적 보호조치(TPM)로 재이용을 제한할 수 없습니다.

### 2.2 AnyCalib (`javrtg/AnyCalib`, ICCV 2025)
- **원저작자**: Javier Tirado-Garín, Javier Civera (Universidad de Zaragoza)
- **공식 저장소**: https://github.com/javrtg/AnyCalib / https://huggingface.co/javrtg/AnyCalib
- **소스 코드 및 사전학습 가중치 라이선스 (`anycalib_pinhole`, `anycalib_gen`, `anycalib_dist`, `anycalib_edit`)**: **Apache License 2.0**
  - 코드와 사전학습 가중치 모두 **Apache License 2.0**으로 제공됩니다 (`Code and weights are provided under the Apache 2.0 license`).
  - 내부 백본으로 포함된 `DINOv2` 모듈 또한 Meta Platforms, Inc.의 **Apache License 2.0**을 따릅니다.
  - **필수 준수 사항**: 재배포 시 Apache-2.0 라이선스 사본과 저작권 고지를 포함하고, 파일 수정 시 변경 사실을 명시합니다.

### 2.3 MoGe / MoGe-2 (`microsoft/MoGe`, CVPR 2025 / arXiv 2025)
- **원저작자**: Ruicheng Wang et al. (**Microsoft Corporation**)
- **공식 저장소**: https://github.com/microsoft/MoGe / https://huggingface.co/Ruicheng/moge-2-vits-normal
- **소스 코드 라이선스**:
  - `MoGe` 본체 코드: **MIT License** (`Copyright (c) Microsoft Corporation`)
  - `moge/model/modules/dinov2` 서브모듈: **Apache License 2.0** (`Copyright (c) Meta Platforms, Inc. and affiliates`)
- **사전학습 가중치 라이선스 (`Ruicheng/moge-2-vits-normal`, `moge-2-vitb-normal`, `moge-2-vitl-normal`)**:
  - Hugging Face 공식 모델 카드 기준 **MIT License** (`license: mit`, 기반 모델 `facebook/dinov2`는 Apache-2.0)로 공개되어 있습니다.
  - **필수 준수 사항**: 배포 시 Microsoft Corporation의 MIT 저작권 고지문과 DINOv2의 Apache-2.0 고지문을 함께 유지합니다.

### 2.4 utils3d-moge (`EasternJournalist/utils3d-moge`)
- **원저작자**: Sicheng Xu (`EasternJournalist`)
- **공식 저장소**: https://github.com/EasternJournalist/utils3d-moge
- **라이선스**: **MIT License**

---

## 3. Python 런타임 및 개발 의존성 패키지 라이선스

`pyproject.toml` 및 `setup_env.sh`에서 설치되는 모든 라이브러리는 관대한(Permissive) 오픈소스 라이선스로 구성되어 있으며, `GPL` / `AGPL` 계열 전염성(Copyleft) 패키지를 포함하지 않습니다.

| 패키지명 | 버전 요건 | 라이선스 | 비고 |
| :--- | :--- | :--- | :--- |
| `torch` (PyTorch) | `>= 2.2` | **BSD-3-Clause** *(일부 서브모듈 Apache-2.0 / BSD-2-Clause)* | CPU 빌드 기본 사용 (CUDA 선택 시 NVIDIA CUDA EULA 별도 적용) |
| `torchvision` | `>= 0.17` | **BSD-3-Clause** | |
| `numpy` | `>= 1.26` | **BSD-3-Clause** | |
| `scipy` | `>= 1.10` | **BSD-3-Clause** | |
| `opencv-python-headless` | `>= 4.9` | **Apache-2.0** | OpenCV 4.5+ 기준 Apache-2.0 |
| `kornia` | `>= 0.7` | **Apache-2.0** | |
| `huggingface-hub` | `>= 0.24` | **Apache-2.0** | |
| `fastapi` | `>= 0.110` | **MIT** | |
| `uvicorn` | `>= 0.29` | **BSD-3-Clause** | |
| `python-multipart` | `>= 0.0.9` | **Apache-2.0** | |
| `Pillow` | 런타임 보조 | **MIT-CMU (HPND)** | |
| `pyarrow` | `>= 16`, 선택적 벤치마크 의존성 | **Apache-2.0** | NCF의 Parquet 센서 기록을 읽는 데 사용 |
| `matplotlib` | 벤치마크/시각화 보조 | **PSF 기반 Matplotlib License** | BSD 호환 관대한 라이선스 |
| `pytest` | 테스트 전용 | **MIT** | |

> **NVIDIA CUDA 런타임 참고**: GPU 환경에서 `setup_env.sh`로 CUDA용 PyTorch 휠을 설치해 배포(컨테이너 이미지 재배포 등)할 경우, 포함되는 CUDA 런타임 공유 라이브러리는 [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html) 재배포 조항의 적용을 받습니다.

---

## 4. 외부 연동 규격 및 벤치마크 데이터셋 주의사항

### 4.1 NVIDIA Alpamayo 연동 관련 (`NVlabs/alpamayo`)
- `autocam-bev`는 ISO-8855 자차 좌표계의 경로를 투영하고 별도 배포된 Alpamayo 2 Super NIM 서버의 요청·응답을 처리합니다. 서버를 배포할 때는 NVIDIA의 지원 환경과 해당 모델 약관을 따릅니다. [Alpamayo NIM 문서](https://docs.nvidia.com/nim/alpamayo/overview)
- 만약 별도로 **NVIDIA Alpamayo (`nvidia/Alpamayo-R1-10B` / `Alpamayo 1`)** 모델 자체를 구동하는 경우:
  - 추론 코드(`NVlabs/alpamayo`): **Apache License 2.0**
  - 모델 가중치: **OpenMDW-1.1** (NVIDIA Hugging Face 모델 카드 약관 참조)
  - `PhysicalAI-AV` 데이터셋: **NVIDIA Autonomous Vehicle Dataset License Agreement**

### 4.2 정량 벤치마크 데이터셋 (`benchmarks/evaluate_datasets.py` — 비영리 연구 전용)
`benchmarks/evaluate_datasets.py` 및 `benchmarks/evaluate_wide_angle_heldout.py` 검증에 사용된 아래 4개 공개 데이터셋은 **비영리 학술·연구 목적(`Non-Commercial`)으로만 사용 가능**합니다.

1. **Cityscapes Dataset** (`https://www.cityscapes-dataset.com/license/`)
   - **Cityscapes License Agreement**: 비영리 학술 연구 및 교육 목적 전용(상업적 이용·재배포 금지, 공개 결과물 발표 시 *Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016* 인용 필수).
2. **nuScenes Dataset** (`https://www.nuscenes.org/terms-of-use`)
   - **CC BY-NC-SA 4.0** (Motional): 비영리 목적 전용, 출처 표시(*Caesar et al., "nuScenes: A Multimodal Dataset for Autonomous Driving", CVPR 2020*) 및 동일조건변경허락(ShareAlike).
3. **KITTI Vision Benchmark Suite** (`https://www.cvlibs.net/datasets/kitti/`)
   - **CC BY-NC-SA 3.0** (Karlsruhe Institute of Technology & Toyota Technological Institute at Chicago): 비영리 목적 전용, 출처 표시(*Geiger et al., "Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite", CVPR 2012*) 및 동일조건변경허락.
4. **KITScenes-LongTail** (`https://kitscenes.com` / `https://huggingface.co/datasets/KIT-MRT/KITScenes-LongTail` / `Voxel51/KITScenes-LongTail`)
   - **CC BY-NC 4.0 + 추가 데이터셋 약관** (KIT-MRT): 비영리 연구 전용, 연구 출판 시 원문 논문 인용 및 미디어 활용 시 `https://kitscenes.com` 링크 표기 필수 (추가 약관이 CC BY-NC 4.0과 충돌 시 데이터셋 약관 우선).

### 4.3 번들 데모 샘플 이미지 (`samples/`) 출처
- `samples/highway_dashcam.jpg`, `samples/urban_av_cam.jpg`: 본 프로젝트 데모 검증을 위해 생성된 합성(Synthetic) 주행 이미지입니다.
- `samples/traffic_street.jpg`: `microsoft/MoGe` 공식 저장소 예제(`example_images/03_Traffic.jpg`)에서 가져온 데모 테스트 이미지입니다.

> **상업 배포 시 권고 사항**: 상업 제품이나 사내 상용 파이프라인으로 본 저장소를 패키징할 때는 `autocam_bev/` 핵심 라이브러리만 배포하고, 비영리 데이터셋 시각화가 담긴 `outputs/benchmark_gt_vs_pred.jpg`, 외부 데모 이미지 `samples/traffic_street.jpg`(`outputs/traffic_street_*` 포함), 및 `third_party/benchmark_cache/` 폴더는 배포 패키지에서 제외하시기 바랍니다.

### 4.4 실측 캘리브레이션 및 궤적 평가 데이터

- **ACFR VLP-16**의 카메라·LiDAR 체커보드 기록은 Tsai 등의 *Optimising the Selection of Samples for Robust Lidar Camera Calibration* (ITSC 2021)에 근거합니다. 재현에 사용한 리비전을 고정했습니다. [ACFR 데이터](https://github.com/acfr/cam_lidar_calibration/tree/ecda574ed902913fbc2ae50f92ad3356f318431c/data/vlp)
- **NCF**는 NVIDIA PhysicalAI-Autonomous-Vehicles에서 파생된 데이터입니다. 실제 캡처와 산출물에는 적용되는 데이터셋 약관을 따릅니다. NVIDIA 공개 약관 §3은 관련 벤치마크 결과와 성능 데이터를 기밀 범위에 포함합니다. [NVIDIA 데이터셋 약관](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/blob/main/README.md#nvidia-autonomous-vehicle-dataset-license-agreement) · [NCF 데이터셋 카드](https://huggingface.co/datasets/JocelynW/NCF)

---

## 5. 필수 서드파티 귀속 문구 (Attribution Notices)

배포물·문서에 그대로 포함할 수 있는 요약 귀속 문구입니다:

```text
This product includes or interoperates with the following third-party components:

1. GeoCalib (https://github.com/cvg/GeoCalib)
   - Source code: Copyright 2024 ETH Zurich, licensed under the Apache License, Version 2.0.
   - Pretrained model weights (geocalib-pinhole, geocalib-distorted): Copyright 2024 ETH Zurich,
     licensed under the Creative Commons Attribution 4.0 International Public License (CC BY 4.0)
     (https://creativecommons.org/licenses/by/4.0/). Unmodified weights loaded at runtime.

2. AnyCalib (https://github.com/javrtg/AnyCalib)
   - Source code and pretrained model weights: Copyright 2025 Javier Tirado-Garin and Javier Civera,
     licensed under the Apache License, Version 2.0.

3. MoGe / MoGe-2 (https://github.com/microsoft/MoGe)
   - Source code and pretrained model weights (Ruicheng/moge-2-vits-normal):
     Copyright (c) Microsoft Corporation, licensed under the MIT License.
   - DINOv2 modules (https://github.com/facebookresearch/dinov2):
     Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the Apache License, Version 2.0.

4. utils3d-moge (https://github.com/EasternJournalist/utils3d-moge)
   - Copyright (c) Sicheng Xu, licensed under the MIT License.
```
