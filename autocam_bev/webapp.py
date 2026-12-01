"""FastAPI Web Studio & REST API for Variable-Frame Auto-Calibration, F-theta/Optical-Center Support,
and Held-Out Center vs. Edge Reprojection Evaluation.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from .calibrator import (
    AutoCameraCalibrator,
    CalibratorConfig,
    load_calibration_frames,
)
from .evaluation import (
    evaluate_heldout_frames_self_supervised,
    split_calibration_and_heldout_frames,
)
from .overlay import render_bev_topdown_panel, render_trajectory_overlay
from .trajectory import load_trajectories, make_demo_alpamayo_trajectories

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "samples"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

app = FastAPI(
    title="AutoCam-BEV: Wide-Angle F-theta & Variable-Frame Camera Calibration API",
    version="0.3.0",
)

_CALIBRATOR: Optional[AutoCameraCalibrator] = None


def get_calibrator() -> AutoCameraCalibrator:
    global _CALIBRATOR
    if _CALIBRATOR is None:
        _CALIBRATOR = AutoCameraCalibrator(CalibratorConfig())
    return _CALIBRATOR


def _encode_jpeg_b64(img_bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


async def _decode_uploads_to_frames(
    uploads: List[UploadFile], max_f: int
) -> Tuple[List[np.ndarray], List[str]]:
    first_ext = Path(uploads[0].filename or "").suffix.lower()
    if len(uploads) == 1 and (
        first_ext in VIDEO_EXTS or (uploads[0].content_type or "").startswith("video/")
    ):
        suffix = first_ext if first_ext else ".mp4"
        raw_vid = await uploads[0].read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(raw_vid)
            tmp.flush()
            return load_calibration_frames(video_path=tmp.name, max_frames=max_f)

    if len(uploads) > max_f:
        idxs = np.linspace(0, len(uploads) - 1, max_f).round().astype(int)
        uploads = [uploads[i] for i in idxs]
    frames_bgr: List[np.ndarray] = []
    frame_labels: List[str] = []
    for up in uploads:
        raw = await up.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail=f"Invalid uploaded image: {up.filename}")
        frames_bgr.append(bgr)
        frame_labels.append(up.filename or "frame.jpg")
    h0, w0 = frames_bgr[0].shape[:2]
    frames_bgr = [
        f if f.shape[:2] == (h0, w0) else cv2.resize(f, (w0, h0), interpolation=cv2.INTER_AREA)
        for f in frames_bgr
    ]
    return frames_bgr, frame_labels


@app.get("/api/download_zip")
def download_project_zip() -> Response:
    proc = subprocess.run(
        ["git", "archive", "--format=zip", "--prefix=autocam-bev/", "HEAD"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        check=True,
    )
    return Response(
        content=proc.stdout,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="autocam-bev.zip"'},
    )


@app.get("/api/samples")
def list_samples() -> Dict[str, Any]:
    items = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.glob("*.jpg")):
            items.append({"name": p.name, "label": p.stem.replace("_", " ").title()})
    return {"samples": items}


@app.get("/api/sample_image/{name}")
def get_sample_image(name: str) -> Dict[str, Any]:
    safe_name = Path(name).name
    path = SAMPLES_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=500, detail="Could not decode sample image")
    h, w = bgr.shape[:2]
    return {
        "name": safe_name,
        "width": w,
        "height": h,
        "image_data_url": _encode_jpeg_b64(bgr, quality=92),
    }


@app.post("/api/calibrate")
async def api_calibrate(
    images: Optional[List[UploadFile]] = File(default=None),
    image: Optional[UploadFile] = File(default=None),
    eval_images: Optional[List[UploadFile]] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
    max_frames: int = Form(default=6),
    holdout_frames: int = Form(default=0),
    camera_model: str = Form(default="pinhole"),
    optical_center_x: Optional[str] = Form(default=None),
    optical_center_y: Optional[str] = Form(default=None),
    longitudinal_offset_m: float = Form(default=1.50),
    preset: str = Form(default="multimodal_highway"),
    trajectory_json: Optional[str] = Form(default=None),
) -> JSONResponse:
    uploads: List[UploadFile] = []
    if images:
        uploads.extend([u for u in images if u is not None and u.filename])
    if image is not None and image.filename:
        uploads.append(image)

    eval_uploads: List[UploadFile] = []
    if eval_images:
        eval_uploads.extend([u for u in eval_images if u is not None and u.filename])

    hold_n = max(0, min(int(holdout_frames), 6))
    max_f = max(1, min(int(max_frames), 12))

    eval_frames_bgr: List[np.ndarray] = []
    eval_labels: List[str] = []

    if uploads:
        all_frames, all_labels = await _decode_uploads_to_frames(uploads, max_f + hold_n)
        if hold_n > 0 and len(all_frames) >= 2:
            frames_bgr, frame_labels, eval_frames_bgr, eval_labels = split_calibration_and_heldout_frames(
                all_frames, all_labels, holdout_count=hold_n
            )
        else:
            frames_bgr, frame_labels = all_frames, all_labels
    elif sample_name:
        safe_name = Path(sample_name).name
        p = SAMPLES_DIR / safe_name
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Sample {safe_name} not found")
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=500, detail="Could not decode sample image")
        frames_bgr = [bgr]
        frame_labels = [safe_name]
    else:
        raise HTTPException(status_code=400, detail="Provide uploaded image(s)/video or sample_name")

    if eval_uploads:
        ext_f, ext_l = await _decode_uploads_to_frames(eval_uploads, 8)
        eval_frames_bgr.extend(ext_f)
        eval_labels.extend(ext_l)

    pp_xy: Optional[Tuple[float, float]] = None
    if optical_center_x and optical_center_x.strip() and optical_center_y and optical_center_y.strip():
        try:
            pp_xy = (float(optical_center_x.strip()), float(optical_center_y.strip()))
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid optical_center_x / optical_center_y")

    calibrator = get_calibrator()
    report = calibrator.calibrate_frames(
        frames_bgr,
        camera_model=camera_model,  # type: ignore[arg-type]
        principal_point_xy=pp_xy,
        longitudinal_offset_m=longitudinal_offset_m,
    )
    calib = report.calibration
    rep_bgr = report.representative_frame_bgr
    rep_art = report.representative_artifacts
    rep_label = frame_labels[report.representative_index]

    heldout_dict = None
    if eval_frames_bgr:
        heldout_rep = evaluate_heldout_frames_self_supervised(
            calib,
            eval_frames_bgr,
            heldout_labels=eval_labels,
        )
        heldout_dict = heldout_rep.to_dict()
        calib.diagnostics.heldout_reprojection = heldout_dict

    if trajectory_json and trajectory_json.strip():
        trajs = load_trajectories(json.loads(trajectory_json))
    else:
        trajs = make_demo_alpamayo_trajectories(preset=preset)  # type: ignore[arg-type]

    overlay_bgr = render_trajectory_overlay(rep_bgr, calib, trajs, scene_depth_m=rep_art.depth_map_m)
    bev_bgr = render_bev_topdown_panel(rep_bgr, calib, trajs)

    return JSONResponse(
        {
            "calibration": calib.to_dict(),
            "num_frames_used": len(frames_bgr),
            "representative_index": report.representative_index,
            "representative_label": rep_label,
            "frame_labels": frame_labels,
            "heldout_evaluation": heldout_dict,
            "trajectories": [
                {
                    "label": t.label,
                    "probability": t.probability,
                    "reasoning_trace": t.reasoning_trace,
                    "vehicle_width_m": t.vehicle_width_m,
                    "xy": np.round(t.xy, 3).tolist(),
                    "timestamps_s": np.round(t.timestamps_s, 2).tolist() if t.timestamps_s is not None else [],
                }
                for t in trajs
            ],
            "lane_segments": np.round(rep_art.lane_segments, 1).tolist(),
            "input_data_url": _encode_jpeg_b64(rep_bgr, quality=92),
            "server_overlay_data_url": _encode_jpeg_b64(overlay_bgr, quality=92),
            "bev_topview_data_url": _encode_jpeg_b64(bev_bgr, quality=90),
        }
    )


INDEX_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AutoCam-BEV — 광각 F-theta & 다중 프레임 자동 캘리브레이션 스튜디오</title>
  <meta name="description" content="실측 광학 중심 지정 및 F-theta 렌즈 모델을 지원하는 가변 N-프레임 카메라 보정 & 미사용 프레임 중앙/가장자리 오차 평가 시스템" />
  <style>
    :root {
      --bg: hsl(212, 24%, 8%);
      --surface: hsl(212, 20%, 12%);
      --surface-elevated: hsl(212, 18%, 15%);
      --border: hsl(212, 16%, 22%);
      --text: hsl(205, 25%, 94%);
      --muted: hsl(210, 14%, 64%);
      --accent: hsl(164, 86%, 44%);
      --accent-strong: hsl(164, 90%, 36%);
      --cyan: hsl(192, 90%, 56%);
      --amber: hsl(39, 94%, 60%);
      --radius: 10px;
      --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Pretendard', sans-serif;
      --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--font-sans);
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 24px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
    }
    header h1 {
      margin: 0;
      font-size: 1.08rem;
      font-weight: 650;
      letter-spacing: -0.015em;
    }
    header .subtitle {
      font-size: 0.82rem;
      color: var(--muted);
    }
    .layout {
      display: grid;
      grid-template-columns: 375px minmax(0, 1fr);
      gap: 18px;
      padding: 18px 24px 28px;
      max-width: 1680px;
      margin: 0 auto;
    }
    @media (max-width: 1080px) {
      .layout { grid-template-columns: 1fr; padding: 14px; }
    }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px;
    }
    .section-title {
      margin: 0 0 12px;
      font-size: 0.82rem;
      font-weight: 650;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }
    .control-group { margin-bottom: 13px; }
    label.ctrl-label {
      display: flex;
      justify-content: space-between;
      font-size: 0.81rem;
      margin-bottom: 5px;
      color: var(--text);
    }
    label.ctrl-label span.val {
      font-family: var(--font-mono);
      color: var(--accent);
      font-size: 0.80rem;
    }
    .hint {
      font-size: 0.74rem;
      color: var(--muted);
      margin-top: 4px;
    }
    select, input[type="file"], input[type="number"], textarea {
      width: 100%;
      background: var(--surface-elevated);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 7px 10px;
      font-size: 0.83rem;
      font-family: inherit;
    }
    .two-col {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    textarea {
      font-family: var(--font-mono);
      font-size: 0.76rem;
      resize: vertical;
      min-height: 70px;
    }
    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
      cursor: pointer;
    }
    .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
    button {
      background: var(--accent);
      color: hsl(212, 30%, 7%);
      border: none;
      border-radius: 7px;
      padding: 9px 13px;
      font-size: 0.84rem;
      font-weight: 650;
      cursor: pointer;
      transition: transform 0.1s ease, background 0.15s ease;
    }
    button:hover { background: var(--accent-strong); }
    button:active { transform: translateY(1px); }
    button.secondary {
      background: var(--surface-elevated);
      color: var(--text);
      border: 1px solid var(--border);
      font-weight: 550;
    }
    button.secondary:hover { border-color: var(--muted); }
    button:disabled { opacity: 0.55; cursor: wait; }
    .stage-grid {
      display: grid;
      grid-template-columns: minmax(0, 2fr) minmax(260px, 0.9fr);
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 1280px) {
      .stage-grid { grid-template-columns: 1fr; }
    }
    .canvas-wrap {
      position: relative;
      width: 100%;
      border-radius: 8px;
      overflow: hidden;
      background: #0b0e12;
      border: 1px solid var(--border);
    }
    canvas#overlayCanvas {
      display: block;
      width: 100%;
      height: auto;
    }
    img#bevImg {
      display: block;
      width: 100%;
      height: auto;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0e1318;
    }
    .metrics-bar {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-top: 14px;
    }
    .metric-box {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .metric-box .k { font-size: 0.73rem; color: var(--muted); }
    .metric-box .v {
      font-family: var(--font-mono);
      font-size: 0.92rem;
      font-weight: 600;
      margin-top: 3px;
      color: var(--text);
    }
    .status-line {
      font-size: 0.80rem;
      color: var(--cyan);
      font-family: var(--font-mono);
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>AutoCam-BEV · 광각 F-Theta & 다중 프레임 보정 스튜디오</h1>
      <div class="subtitle">실측 광학 중심(cx, cy) + F-theta 렌즈 모델 보정 및 미사용(Held-out) 프레임 중앙/가장자리 재투영 오차 검증</div>
    </div>
    <div style="display:flex; align-items:center; gap:12px;">
      <div id="statusText" class="status-line">Ready</div>
      <a href="/api/download_zip" download="autocam-bev.zip" style="text-decoration:none;">
        <button type="button" class="secondary" id="downloadProjectBtn">프로젝트 ZIP 다운로드</button>
      </a>
    </div>
  </header>

  <main class="layout">
    <aside class="panel">
      <h2 class="section-title">1. 다중 프레임 입력 & 광각 렌즈 설정</h2>
      <div class="control-group">
        <label class="ctrl-label" for="sampleSelect">내장 주행 샘플 선택</label>
        <select id="sampleSelect">
          <option value="highway_dashcam.jpg">Sedan Highway Dashcam (고속도로 다차선)</option>
          <option value="urban_av_cam.jpg">Urban Boulevard AV Cam (도심 교차로)</option>
          <option value="traffic_street.jpg">Traffic Street Scene (복잡 도심 주행)</option>
        </select>
      </div>
      <div class="control-group">
        <label class="ctrl-label" for="fileInput">보정용 사진(1~N장) 또는 영상 업로드</label>
        <input id="fileInput" type="file" accept="image/*,video/*" multiple />
      </div>
      <div class="control-group">
        <label class="ctrl-label" for="camModelSelect">카메라 렌즈 모델</label>
        <select id="camModelSelect">
          <option value="pinhole">Pinhole (표준 전방 카메라)</option>
          <option value="f_theta">F-Theta (광각/등거리 어안 r = f·θ)</option>
          <option value="simple_radial">Simple Radial k1 (방사 왜곡)</option>
          <option value="simple_divisional">Simple Divisional (초광각 나눗셈 모델)</option>
        </select>
      </div>
      <div class="control-group">
        <label class="ctrl-label">실측 광학 중심 (cx, cy px · 선택 지정)</label>
        <div class="two-col">
          <input id="optCx" type="number" step="0.1" placeholder="cx (비우면 자동)" />
          <input id="optCy" type="number" step="0.1" placeholder="cy (비우면 자동)" />
        </div>
        <div class="hint">입력 시 다중 프레임 보정 전 과정에서 실측 광학 중심으로 고정 정렬합니다.</div>
      </div>
      <div class="control-group">
        <label class="ctrl-label" for="evalFileInput">검증 전용 미사용 프레임 업로드 (선택)</label>
        <input id="evalFileInput" type="file" accept="image/*,video/*" multiple />
        <div class="hint">또는 아래 슬라이더로 업로드 시퀀스 중 일부를 보정에서 제외해 검증할 수 있습니다.</div>
      </div>
      <div class="control-group">
        <label class="ctrl-label">자동 분리 검증(Hold-out) 프레임 수 <span id="valHold" class="val">0장</span></label>
        <input id="slHold" type="range" min="0" max="4" step="1" value="0" />
      </div>
      <div class="control-group">
        <label class="ctrl-label" for="presetSelect">검증용 Alpamayo BEV 경로 프리셋</label>
        <select id="presetSelect">
          <option value="multimodal_highway">Alpamayo Multi-Modal Highway (주행+추월 후보)</option>
          <option value="lane_change_left">Left Lane Change (좌측 차선 변경)</option>
          <option value="lane_change_right">Right Lane Change (우측 차선 변경)</option>
          <option value="multimodal_urban_curve">Urban Left Boulevard Curve (도심 좌굽이)</option>
          <option value="straight">Straight Keep-Lane (직진 유지)</option>
        </select>
      </div>
      <div class="btn-row" style="margin-bottom: 16px;">
        <button id="runCalibBtn" style="flex:1;">캘리브레이션 실행</button>
        <button id="exportJsonBtn" class="secondary">JSON 저장</button>
        <button id="exportOverlayBtn" class="secondary">예시 사진 저장</button>
      </div>

      <h2 class="section-title">2. 실시간 파라미터 미세조정 (60fps 투영)</h2>
      <div class="control-group">
        <label class="ctrl-label">수평 화각 HFoV <span id="valHfov" class="val">65.0°</span></label>
        <input id="slHfov" type="range" min="30" max="150" step="0.2" value="65.0" />
      </div>
      <div class="control-group">
        <label class="ctrl-label">카메라 설치 높이 h_cam <span id="valHeight" class="val">1.35 m</span></label>
        <input id="slHeight" type="range" min="0.65" max="2.80" step="0.01" value="1.35" />
      </div>
      <div class="control-group">
        <label class="ctrl-label">상하 Pitch (아래 숙임 +) <span id="valPitch" class="val">+3.50°</span></label>
        <input id="slPitch" type="range" min="-12" max="18" step="0.05" value="3.50" />
      </div>
      <div class="control-group">
        <label class="ctrl-label">좌우 Yaw (좌회전 +) <span id="valYaw" class="val">0.00°</span></label>
        <input id="slYaw" type="range" min="-12" max="12" step="0.05" value="0.00" />
      </div>
      <div class="control-group">
        <label class="ctrl-label">수평 기울기 Roll <span id="valRoll" class="val">0.00°</span></label>
        <input id="slRoll" type="range" min="-10" max="10" step="0.05" value="0.00" />
      </div>
      <div class="control-group">
        <label class="ctrl-label">횡방향 오프셋 t_y (좌 +) <span id="valLat" class="val">+0.00 m</span></label>
        <input id="slLat" type="range" min="-1.00" max="1.00" step="0.01" value="0.00" />
      </div>
      <div class="control-group">
        <label class="ctrl-label">종방향 오프셋 t_x (원점→카메라) <span id="valLon" class="val">+1.50 m</span></label>
        <input id="slLon" type="range" min="0.00" max="3.50" step="0.05" value="1.50" />
      </div>
      <div class="control-group">
        <label class="ctrl-label" for="customTrajInput">커스텀 2D (x, y) 경로 JSON 입력 (선택)</label>
        <textarea id="customTrajInput" placeholder='예: [[4, 0], [10, 0.2], [20, 1.5], [35, 3.5]]'></textarea>
      </div>
    </aside>

    <section class="panel">
      <div class="stage-grid">
        <div>
          <h2 class="section-title" id="repTitle">대표 프레임 예시 오버레이 (ISO-8855 Ego Frame)</h2>
          <div class="canvas-wrap">
            <canvas id="overlayCanvas" width="1280" height="720"></canvas>
          </div>
        </div>
        <div>
          <h2 class="section-title">역투영 탑뷰 (IPM Bird's-Eye-View)</h2>
          <img id="bevImg" alt="Top-View BEV Projection" />
        </div>
      </div>

      <div class="metrics-bar">
        <div class="metric-box"><div class="k">렌즈 모델 / 합의 프레임</div><div id="mFrames" class="v">—</div></div>
        <div class="metric-box"><div class="k">화각 (HFoV / VFoV)</div><div id="mFov" class="v">—</div></div>
        <div class="metric-box"><div class="k">초점거리 / 광학중심 (cx,cy)</div><div id="mFocal" class="v">—</div></div>
        <div class="metric-box"><div class="k">설치 높이 / 자세 (P/R/Y)</div><div id="mPose" class="v">—</div></div>
        <div class="metric-box"><div class="k">미사용 프레임 중앙 오차</div><div id="mHoldCenter" class="v">—</div></div>
        <div class="metric-box"><div class="k">미사용 프레임 가장자리 오차</div><div id="mHoldEdge" class="v">—</div></div>
      </div>
    </section>
  </main>

  <script>
    const state = {
      img: new Image(),
      width: 1280,
      height: 720,
      calibJson: null,
      trajectories: [],
      params: { hfov: 65, cx: 640, cy: 360, height: 1.35, pitch: 3.5, yaw: 0, roll: 0, lat: 0, lon: 1.5, k1: 0, k2: 0, model: 'pinhole' }
    };

    const canvas = document.getElementById('overlayCanvas');
    const ctx = canvas.getContext('2d');
    const statusText = document.getElementById('statusText');

    document.getElementById('slHold').addEventListener('input', (e) => {
      document.getElementById('valHold').textContent = `${e.target.value}장`;
    });

    function rotX(a) { const c=Math.cos(a), s=Math.sin(a); return [[1,0,0],[0,c,s],[0,-s,c]]; }
    function rotY(a) { const c=Math.cos(a), s=Math.sin(a); return [[c,0,-s],[0,1,0],[s,0,c]]; }
    function rotZ(a) { const c=Math.cos(a), s=Math.sin(a); return [[c,s,0],[-s,c,0],[0,0,1]]; }
    function matMul(A, B) {
      const C = [[0,0,0],[0,0,0],[0,0,0]];
      for (let i=0;i<3;i++) for (let j=0;j<3;j++) for (let k=0;k<3;k++) C[i][j] += A[i][k]*B[k][j];
      return C;
    }
    function matVec(R, v) {
      return [
        R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2],
        R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2],
        R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2]
      ];
    }

    function buildProjector() {
      const W = state.width, H = state.height;
      const model = state.params.model || 'pinhole';
      const k1 = state.params.k1 || 0, k2 = state.params.k2 || 0;
      const cx = state.params.cx || (W / 2), cy = state.params.cy || (H / 2);
      const halfRad = (state.params.hfov * Math.PI / 180) / 2;
      let fx;
      if (model === 'f_theta') {
        const thd = halfRad * (1 + k1 * halfRad * halfRad + k2 * Math.pow(halfRad, 4));
        fx = (W / 2) / Math.max(thd, 1e-5);
      } else {
        fx = (W / 2) / Math.tan(halfRad);
      }
      const fy = fx;
      const R0 = [[0,-1,0],[0,0,-1],[1,0,0]];
      const r = state.params.roll * Math.PI / 180;
      const p = -state.params.pitch * Math.PI / 180;
      const y = -state.params.yaw * Math.PI / 180;
      const R = matMul(rotZ(r), matMul(rotX(p), matMul(rotY(y), R0)));
      const tCam = [state.params.lon, state.params.lat, state.params.height];

      function projectCamDir(pc) {
        if (pc[2] <= 0.05) return null;
        if (model === 'f_theta') {
          const rxy = Math.hypot(pc[0], pc[1]);
          const theta = Math.atan2(rxy, pc[2]);
          const t2 = theta * theta;
          const thd = theta * (1 + k1 * t2 + k2 * t2 * t2);
          const sc = rxy > 1e-8 ? thd / rxy : 1.0 / pc[2];
          return [fx * pc[0] * sc + cx, fy * pc[1] * sc + cy, pc[2]];
        }
        let xn = pc[0] / pc[2], yn = pc[1] / pc[2];
        if (Math.abs(k1) > 1e-6) {
          const r2 = xn*xn + yn*yn;
          const sc = model === 'simple_divisional'
            ? (1 - Math.sqrt(Math.max(0, 1 - 4*k1*r2))) / Math.max(2*k1*r2, 1e-7)
            : (1 + k1 * r2 + k2 * r2 * r2);
          xn *= sc; yn *= sc;
        }
        return [fx * xn + cx, fy * yn + cy, pc[2]];
      }

      return {
        fx, fy, cx, cy, R, tCam, projectCamDir,
        projectEgo(x, yEgo, z=0) {
          const d = [x - tCam[0], yEgo - tCam[1], z - tCam[2]];
          const pc = matVec(R, d);
          if (pc[2] < 0.35) return null;
          return projectCamDir(pc);
        }
      };
    }

    function renderCanvas() {
      if (!state.img.complete || !state.img.naturalWidth) return;
      canvas.width = state.width;
      canvas.height = state.height;
      ctx.drawImage(state.img, 0, 0, state.width, state.height);

      const proj = buildProjector();

      ctx.save();
      ctx.lineWidth = Math.max(1, state.width / 1000);
      ctx.strokeStyle = 'rgba(185, 230, 225, 0.24)';
      for (let yVal = -5.4; yVal <= 5.41; yVal += 1.8) {
        ctx.beginPath();
        let started = false;
        for (let xVal = 4; xVal <= 50; xVal += 1.2) {
          const uv = proj.projectEgo(xVal, yVal, 0);
          if (!uv) continue;
          if (!started) { ctx.moveTo(uv[0], uv[1]); started = true; }
          else ctx.lineTo(uv[0], uv[1]);
        }
        ctx.stroke();
      }
      for (let xVal = 5; xVal <= 50; xVal += 5) {
        ctx.beginPath();
        let started = false;
        for (let yVal = -5.4; yVal <= 5.41; yVal += 0.4) {
          const uv = proj.projectEgo(xVal, yVal, 0);
          if (!uv) continue;
          if (!started) { ctx.moveTo(uv[0], uv[1]); started = true; }
          else ctx.lineTo(uv[0], uv[1]);
        }
        ctx.stroke();
      }
      ctx.restore();

      // Curved / pinhole horizon & VP
      ctx.save();
      ctx.setLineDash([10, 8]);
      ctx.strokeStyle = 'rgba(95, 225, 255, 0.85)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      let hStarted = false;
      for (let deg = 75; deg >= -75; deg -= 2.5) {
        const az = deg * Math.PI / 180;
        const pc = matVec(proj.R, [Math.cos(az), Math.sin(az), 0]);
        const uv = proj.projectCamDir(pc);
        if (!uv) continue;
        if (!hStarted) { ctx.moveTo(uv[0], uv[1]); hStarted = true; }
        else ctx.lineTo(uv[0], uv[1]);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      const vpUv = proj.projectCamDir([proj.R[0][0], proj.R[1][0], proj.R[2][0]]);
      if (vpUv) {
        ctx.beginPath(); ctx.arc(vpUv[0], vpUv[1], 8, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.restore();

      const trajs = state.trajectories || [];
      for (let idx = trajs.length - 1; idx >= 0; idx--) {
        const t = trajs[idx];
        const pts = t.xy || [];
        if (pts.length < 2) continue;
        const hw = (idx === 0 ? (t.vehicle_width_m || 1.85) * 0.5 : 0.55);
        const leftUv = [], rightUv = [], centerUv = [];

        for (let i = 0; i < pts.length; i++) {
          const p0 = pts[Math.max(0, i - 1)], p1 = pts[Math.min(pts.length - 1, i + 1)];
          const yaw = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
          const nx = -Math.sin(yaw), ny = Math.cos(yaw);
          const uc = proj.projectEgo(pts[i][0], pts[i][1], 0);
          const ul = proj.projectEgo(pts[i][0] + hw * nx, pts[i][1] + hw * ny, 0);
          const ur = proj.projectEgo(pts[i][0] - hw * nx, pts[i][1] - hw * ny, 0);
          if (uc && ul && ur) {
            centerUv.push([uc[0], uc[1], pts[i][0], (t.timestamps_s || [])[i]]);
            leftUv.push(ul); rightUv.push(ur);
          }
        }
        if (leftUv.length < 2) continue;

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(leftUv[0][0], leftUv[0][1]);
        for (let i = 1; i < leftUv.length; i++) ctx.lineTo(leftUv[i][0], leftUv[i][1]);
        for (let i = rightUv.length - 1; i >= 0; i--) ctx.lineTo(rightUv[i][0], rightUv[i][1]);
        ctx.closePath();
        ctx.fillStyle = idx === 0 ? 'rgba(20, 230, 170, 0.34)' : 'rgba(255, 190, 70, 0.18)';
        ctx.fill();

        ctx.lineWidth = idx === 0 ? 3.2 : 2.0;
        ctx.strokeStyle = idx === 0 ? '#55ffaa' : '#ffc44d';
        if (idx !== 0) ctx.setLineDash([8, 6]);
        for (const rail of (idx === 0 ? [leftUv, rightUv] : [centerUv])) {
          ctx.beginPath();
          ctx.moveTo(rail[0][0], rail[0][1]);
          for (let i = 1; i < rail.length; i++) ctx.lineTo(rail[i][0], rail[i][1]);
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    function syncSlidersFromState() {
      const p = state.params;
      document.getElementById('slHfov').value = p.hfov;
      document.getElementById('slHeight').value = p.height;
      document.getElementById('slPitch').value = p.pitch;
      document.getElementById('slYaw').value = p.yaw;
      document.getElementById('slRoll').value = p.roll;
      document.getElementById('slLat').value = p.lat;
      document.getElementById('slLon').value = p.lon;
      updateSliderReadouts();
    }

    function updateSliderReadouts() {
      const p = state.params;
      document.getElementById('valHfov').textContent = `${p.hfov.toFixed(1)}°`;
      document.getElementById('valHeight').textContent = `${p.height.toFixed(2)} m`;
      document.getElementById('valPitch').textContent = `${p.pitch >= 0 ? '+' : ''}${p.pitch.toFixed(2)}°`;
      document.getElementById('valYaw').textContent = `${p.yaw >= 0 ? '+' : ''}${p.yaw.toFixed(2)}°`;
      document.getElementById('valRoll').textContent = `${p.roll >= 0 ? '+' : ''}${p.roll.toFixed(2)}°`;
      document.getElementById('valLat').textContent = `${p.lat >= 0 ? '+' : ''}${p.lat.toFixed(2)} m`;
      document.getElementById('valLon').textContent = `+${p.lon.toFixed(2)} m`;
    }

    for (const [id, key] of [['slHfov','hfov'],['slHeight','height'],['slPitch','pitch'],['slYaw','yaw'],['slRoll','roll'],['slLat','lat'],['slLon','lon']]) {
      document.getElementById(id).addEventListener('input', (e) => {
        state.params[key] = parseFloat(e.target.value);
        updateSliderReadouts();
        renderCanvas();
      });
    }

    document.getElementById('customTrajInput').addEventListener('input', (e) => {
      const txt = e.target.value.trim();
      if (!txt) return;
      try {
        const parsed = JSON.parse(txt);
        const xy = Array.isArray(parsed) ? parsed : (parsed.xy || parsed.waypoints);
        if (Array.isArray(xy) && xy.length >= 2) {
          state.trajectories = [{ label: 'custom_bev', probability: 1.0, vehicle_width_m: 1.85, xy }];
          renderCanvas();
        }
      } catch (_) {}
    });

    async function runAutoCalibration() {
      const btn = document.getElementById('runCalibBtn');
      btn.disabled = true;
      statusText.textContent = 'Calibrating...';
      try {
        const fd = new FormData();
        const fileEl = document.getElementById('fileInput');
        if (fileEl.files && fileEl.files.length > 0) {
          for (const f of fileEl.files) fd.append('images', f);
        } else {
          fd.append('sample_name', document.getElementById('sampleSelect').value);
        }
        const evalEl = document.getElementById('evalFileInput');
        if (evalEl.files && evalEl.files.length > 0) {
          for (const f of evalEl.files) fd.append('eval_images', f);
        }
        fd.append('holdout_frames', document.getElementById('slHold').value);
        fd.append('camera_model', document.getElementById('camModelSelect').value);
        const cxTxt = document.getElementById('optCx').value.trim();
        const cyTxt = document.getElementById('optCy').value.trim();
        if (cxTxt && cyTxt) {
          fd.append('optical_center_x', cxTxt);
          fd.append('optical_center_y', cyTxt);
        }
        fd.append('longitudinal_offset_m', state.params.lon.toString());
        fd.append('preset', document.getElementById('presetSelect').value);
        const customTxt = document.getElementById('customTrajInput').value.trim();
        if (customTxt) fd.append('trajectory_json', customTxt);

        const res = await fetch('/api/calibrate', { method: 'POST', body: fd });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();

        state.calibJson = data.calibration;
        state.trajectories = data.trajectories;

        const intr = data.calibration.intrinsics;
        const extr = data.calibration.extrinsics;
        const diag = data.calibration.diagnostics;

        state.width = intr.width;
        state.height = intr.height;
        state.params = {
          hfov: intr.hfov_deg,
          cx: intr.cx,
          cy: intr.cy,
          height: extr.height_m,
          pitch: extr.pitch_down_deg,
          yaw: extr.yaw_left_deg,
          roll: extr.roll_deg,
          lat: extr.lateral_offset_m,
          lon: extr.longitudinal_offset_m,
          k1: intr.k1 || 0,
          k2: intr.k2 || 0,
          model: intr.distortion_model
        };
        syncSlidersFromState();

        const nUsed = data.num_frames_used || 1;
        const repIdx = (data.representative_index || 0) + 1;
        document.getElementById('mFrames').textContent = `${intr.distortion_model} · ${nUsed}장 합의`;
        document.getElementById('repTitle').textContent = `대표 프레임 예시 오버레이 [${repIdx}/${nUsed} · ${data.representative_label || ''}]`;
        document.getElementById('mFov').textContent = `${intr.hfov_deg.toFixed(1)}° / ${intr.vfov_deg.toFixed(1)}°`;
        document.getElementById('mFocal').textContent = `f=${intr.fx.toFixed(0)} / c=(${intr.cx.toFixed(0)},${intr.cy.toFixed(0)})`;
        document.getElementById('mPose').textContent = `${extr.height_m.toFixed(2)}m · ${extr.pitch_down_deg.toFixed(1)}°/${extr.roll_deg.toFixed(1)}°/${extr.yaw_left_deg.toFixed(1)}°`;

        const he = data.heldout_evaluation;
        if (he && he.center_region && he.center_region.mean_px !== null) {
          document.getElementById('mHoldCenter').textContent = `${he.center_region.mean_px.toFixed(2)} px (${he.center_region.mean_pct_width.toFixed(2)}%W)`;
        } else {
          document.getElementById('mHoldCenter').textContent = '미지정 (검증 프레임 추가)';
        }
        if (he && he.edge_region && he.edge_region.mean_px !== null) {
          document.getElementById('mHoldEdge').textContent = `${he.edge_region.mean_px.toFixed(2)} px (${he.edge_region.mean_pct_width.toFixed(2)}%W)`;
        } else {
          document.getElementById('mHoldEdge').textContent = '미지정 (검증 프레임 추가)';
        }

        document.getElementById('bevImg').src = data.bev_topview_data_url;
        state.img.onload = () => renderCanvas();
        state.img.src = data.input_data_url;
        statusText.textContent = he ? `Complete (${nUsed} calib + ${he.num_heldout_frames} held-out)` : `Complete (${nUsed} frames)`;
      } catch (err) {
        statusText.textContent = 'Error: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    document.getElementById('runCalibBtn').addEventListener('click', runAutoCalibration);
    document.getElementById('sampleSelect').addEventListener('change', () => {
      document.getElementById('fileInput').value = '';
      runAutoCalibration();
    });
    document.getElementById('presetSelect').addEventListener('change', runAutoCalibration);
    document.getElementById('exportJsonBtn').addEventListener('click', () => {
      if (!state.calibJson) return;
      const blob = new Blob([JSON.stringify(state.calibJson, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'camera_calibration.json';
      a.click();
    });
    document.getElementById('exportOverlayBtn').addEventListener('click', () => {
      const a = document.createElement('a');
      a.href = canvas.toDataURL('image/jpeg', 0.94);
      a.download = 'example_overlay.jpg';
      a.click();
    });

    runAutoCalibration();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)
