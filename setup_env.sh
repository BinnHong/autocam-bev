#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "=== [1/4] Cloning third-party SOTA dependencies (AnyCalib, GeoCalib & MoGe-2) ==="
mkdir -p third_party
if [ ! -d "third_party/AnyCalib" ]; then
  git clone --depth 1 https://github.com/javrtg/AnyCalib.git third_party/AnyCalib
fi
if [ ! -d "third_party/GeoCalib" ]; then
  git clone --depth 1 https://github.com/cvg/GeoCalib.git third_party/GeoCalib
fi
if [ ! -d "third_party/MoGe" ]; then
  git clone --depth 1 https://github.com/microsoft/MoGe.git third_party/MoGe
fi

echo "=== [2/4] Setting up Python virtual environment (.venv) ==="
if command -v uv >/dev/null 2>&1; then
  uv venv .venv --python 3.12 || uv venv .venv
  PIP_CMD="uv pip install --python .venv/bin/python"
else
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip setuptools wheel
  PIP_CMD=".venv/bin/pip install"
fi

echo "=== [3/4] Installing PyTorch (Auto-detecting GPU / CUDA vs CPU) ==="
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "  -> NVIDIA GPU detected: installing CUDA PyTorch build"
  $PIP_CMD torch torchvision
else
  echo "  -> No NVIDIA GPU detected: installing lightweight CPU PyTorch build"
  $PIP_CMD --index-url https://download.pytorch.org/whl/cpu torch torchvision
fi

echo "=== [4/4] Installing AnyCalib, GeoCalib, MoGe-2, and autocam-bev ==="
$PIP_CMD opencv-python-headless kornia scipy numpy pillow matplotlib huggingface-hub requests tqdm fastapi uvicorn python-multipart pytest \
  "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"

$PIP_CMD --no-deps -e third_party/AnyCalib -e third_party/GeoCalib -e third_party/MoGe -e .

echo ""
echo "Setup complete! Quick commands:"
echo "  1) CLI Demo    : .venv/bin/autocam-bev -i samples/highway_dashcam.jpg --preset multimodal_highway -o outputs"
echo "  2) Web Studio  : .venv/bin/uvicorn autocam_bev.webapp:app --host 127.0.0.1 --port 8000"
echo "  3) Run Tests   : .venv/bin/pytest -v"
