"""FastAPI Web Studio & REST API for Single-Image Auto-Calibration and Alpamayo Trajectory Overlay."""

from __future__ import annotations

import base64
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from .calibrator import AutoCameraCalibrator, CalibratorConfig
from .overlay import render_bev_topdown_panel, render_trajectory_overlay
from .trajectory import load_trajectories, make_demo_alpamayo_trajectories

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "samples"

app = FastAPI(
    title="AutoCam-BEV: Single-Image Camera Calibration & Alpamayo Trajectory Overlay API",
    version="0.1.0",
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
    image: Optional[UploadFile] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
    camera_model: str = Form(default="pinhole"),
    longitudinal_offset_m: float = Form(default=1.50),
    preset: str = Form(default="multimodal_highway"),
    trajectory_json: Optional[str] = Form(default=None),
) -> JSONResponse:
    if image is not None:
        raw = await image.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail="Invalid uploaded image")
    elif sample_name:
        safe_name = Path(sample_name).name
        p = SAMPLES_DIR / safe_name
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Sample {safe_name} not found")
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    else:
        raise HTTPException(status_code=400, detail="Provide either uploaded image or sample_name")

    calibrator = get_calibrator()
    artifacts = calibrator.calibrate(
        bgr,
        camera_model=camera_model,  # type: ignore[arg-type]
        longitudinal_offset_m=longitudinal_offset_m,
        return_artifacts=True,
    )
    calib = artifacts.result

    if trajectory_json and trajectory_json.strip():
        import json

        trajs = load_trajectories(json.loads(trajectory_json))
    else:
        trajs = make_demo_alpamayo_trajectories(preset=preset)  # type: ignore[arg-type]

    overlay_bgr = render_trajectory_overlay(bgr, calib, trajs, scene_depth_m=artifacts.depth_map_m)
    bev_bgr = render_bev_topdown_panel(bgr, calib, trajs)

    return JSONResponse(
        {
            "calibration": calib.to_dict(),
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
            "lane_segments": np.round(artifacts.lane_segments, 1).tolist(),
            "input_data_url": _encode_jpeg_b64(bgr, quality=92),
            "server_overlay_data_url": _encode_jpeg_b64(overlay_bgr, quality=91),
            "bev_topview_data_url": _encode_jpeg_b64(bev_bgr, quality=90),
        }
    )


INDEX_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AutoCam-BEV — 전방 단일 영상 자동 캘리브레이션 & Alpamayo 2D 경로 오버레이 스튜디오</title>
  <meta name="description" content="GeoCalib + MoGe-2 + 차선 소실점 기반 전방 카메라 화각/설치위치 자동 추론 및 E2E(Alpamayo) BEV 경로 오버레이 시스템" />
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
      grid-template-columns: 360px minmax(0, 1fr);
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
    .control-group { margin-bottom: 14px; }
    label.ctrl-label {
      display: flex;
      justify-content: space-between;
      font-size: 0.82rem;
      margin-bottom: 5px;
      color: var(--text);
    }
    label.ctrl-label span.val {
      font-family: var(--font-mono);
      color: var(--accent);
      font-size: 0.80rem;
    }
    select, input[type="file"], textarea {
      width: 100%;
      background: var(--surface-elevated);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 8px 10px;
      font-size: 0.84rem;
      font-family: inherit;
    }
    textarea {
      font-family: var(--font-mono);
      font-size: 0.76rem;
      resize: vertical;
      min-height: 86px;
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
      padding: 9px 14px;
      font-size: 0.85rem;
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
      grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
      gap: 10px;
      margin-top: 14px;
    }
    .metric-box {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .metric-box .k { font-size: 0.74rem; color: var(--muted); }
    .metric-box .v {
      font-family: var(--font-mono);
      font-size: 0.96rem;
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
      <h1>AutoCam-BEV · 전방 카메라 자동 캘리브레이션 & Alpamayo 2D 경로 오버레이</h1>
      <div class="subtitle">GeoCalib (Intrinsics + Gravity) + MoGe-2 (Metric 3D Road RANSAC) + Lane Vanishing Point (Yaw & Lateral Offset)</div>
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
      <h2 class="section-title">1. 입력 영상 & AI 자동 추론</h2>
      <div class="control-group">
        <label class="ctrl-label" for="sampleSelect">내장 주행 샘플 선택</label>
        <select id="sampleSelect">
          <option value="highway_dashcam.jpg">Sedan Highway Dashcam (고속도로 다차선)</option>
          <option value="urban_av_cam.jpg">Urban Boulevard AV Cam (도심 교차로)</option>
          <option value="traffic_street.jpg">Traffic Street Scene (복잡 도심 주행)</option>
        </select>
      </div>
      <div class="control-group">
        <label class="ctrl-label" for="fileInput">또는 직접 전방 사진 업로드</label>
        <input id="fileInput" type="file" accept="image/*" />
      </div>
      <div class="control-group">
        <label class="ctrl-label" for="camModelSelect">카메라 렌즈 왜곡 모델</label>
        <select id="camModelSelect">
          <option value="pinhole">Pinhole (표준 전방 카메라)</option>
          <option value="simple_radial">Simple Radial k1 (광각 왜곡 보정)</option>
          <option value="simple_divisional">Simple Divisional (초광각/어안 120°+)</option>
        </select>
      </div>
      <div class="control-group">
        <label class="ctrl-label" for="presetSelect">E2E / Alpamayo BEV 경로 프리셋</label>
        <select id="presetSelect">
          <option value="multimodal_highway">Alpamayo Multi-Modal Highway (주행+추월 후보)</option>
          <option value="lane_change_left">Left Lane Change (좌측 차선 변경)</option>
          <option value="lane_change_right">Right Lane Change (우측 차선 변경)</option>
          <option value="multimodal_urban_curve">Urban Left Boulevard Curve (도심 좌굽이)</option>
          <option value="straight">Straight Keep-Lane (직진 유지)</option>
        </select>
      </div>
      <div class="btn-row" style="margin-bottom: 18px;">
        <button id="runCalibBtn" style="flex:1;">AI 자동 캘리브레이션 실행</button>
        <button id="exportJsonBtn" class="secondary">JSON 저장</button>
      </div>

      <h2 class="section-title">2. 실시간 파라미터 미세조정 (60fps 투영)</h2>
      <div class="control-group">
        <label class="ctrl-label">수평 화각 HFoV <span id="valHfov" class="val">65.0°</span></label>
        <input id="slHfov" type="range" min="30" max="135" step="0.2" value="65.0" />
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
          <h2 class="section-title">전방 카메라 실시간 3D→2D 경로 오버레이 (ISO-8855 Ego Frame)</h2>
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
        <div class="metric-box"><div class="k">추론 화각 (HFoV / VFoV)</div><div id="mFov" class="v">—</div></div>
        <div class="metric-box"><div class="k">초점거리 (fx, fy)</div><div id="mFocal" class="v">—</div></div>
        <div class="metric-box"><div class="k">설치 높이 (h_cam)</div><div id="mHeight" class="v">—</div></div>
        <div class="metric-box"><div class="k">자세 (Pitch / Roll / Yaw)</div><div id="mPose" class="v">—</div></div>
        <div class="metric-box"><div class="k">횡오프셋 / 차선폭</div><div id="mLane" class="v">—</div></div>
        <div class="metric-box"><div class="k">신뢰도 / 노면 Inliers</div><div id="mConf" class="v">—</div></div>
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
      laneSegments: [],
      params: { hfov: 65, height: 1.35, pitch: 3.5, yaw: 0, roll: 0, lat: 0, lon: 1.5, k1: 0, model: 'pinhole' }
    };

    const canvas = document.getElementById('overlayCanvas');
    const ctx = canvas.getContext('2d');
    const statusText = document.getElementById('statusText');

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
      const fx = (W / 2) / Math.tan((state.params.hfov * Math.PI / 180) / 2);
      const fy = fx;
      const cx = W / 2, cy = H / 2;
      const R0 = [[0,-1,0],[0,0,-1],[1,0,0]];
      const r = state.params.roll * Math.PI / 180;
      const p = -state.params.pitch * Math.PI / 180;
      const y = -state.params.yaw * Math.PI / 180;
      const R = matMul(rotZ(r), matMul(rotX(p), matMul(rotY(y), R0)));
      const tCam = [state.params.lon, state.params.lat, state.params.height];
      const k1 = state.params.k1 || 0;

      return {
        fx, fy, cx, cy, R, tCam,
        projectEgo(x, yEgo, z=0) {
          const d = [x - tCam[0], yEgo - tCam[1], z - tCam[2]];
          const pc = matVec(R, d);
          if (pc[2] < 0.35) return null;
          let xn = pc[0] / pc[2], yn = pc[1] / pc[2];
          if (Math.abs(k1) > 1e-6) {
            const r2 = xn*xn + yn*yn;
            const sc = 1 + k1 * r2;
            xn *= sc; yn *= sc;
          }
          return [fx * xn + cx, fy * yn + cy, pc[2]];
        }
      };
    }

    function renderCanvas() {
      if (!state.img.complete || !state.img.naturalWidth) return;
      canvas.width = state.width;
      canvas.height = state.height;
      ctx.drawImage(state.img, 0, 0, state.width, state.height);

      const proj = buildProjector();

      // 1. Metric ground grid
      ctx.save();
      ctx.lineWidth = Math.max(1, state.width / 1000);
      ctx.strokeStyle = 'rgba(185, 230, 225, 0.24)';
      for (let yVal = -5.4; yVal <= 5.41; yVal += 1.8) {
        ctx.beginPath();
        let started = false;
        for (let xVal = 4; xVal <= 50; xVal += 1.5) {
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
        for (let yVal = -5.4; yVal <= 5.41; yVal += 0.6) {
          const uv = proj.projectEgo(xVal, yVal, 0);
          if (!uv) continue;
          if (!started) { ctx.moveTo(uv[0], uv[1]); started = true; }
          else ctx.lineTo(uv[0], uv[1]);
        }
        ctx.stroke();
      }
      ctx.restore();

      // 2. Horizon & Vanishing Point
      const dFwd = [proj.R[0][0], proj.R[1][0], proj.R[2][0]];
      if (dFwd[2] > 0.05) {
        const uVp = proj.fx * (dFwd[0]/dFwd[2]) + proj.cx;
        const vVp = proj.fy * (dFwd[1]/dFwd[2]) + proj.cy;
        const uUp = [proj.R[0][2], proj.R[1][2], proj.R[2][2]];
        const a = uUp[0]/proj.fx, b = uUp[1]/proj.fy, c = uUp[2] - a*proj.cx - b*proj.cy;
        if (Math.abs(b) > 1e-6) {
          const vL = -c / b, vR = -(a * state.width + c) / b;
          ctx.save();
          ctx.setLineDash([10, 8]);
          ctx.strokeStyle = 'rgba(95, 225, 255, 0.85)';
          ctx.lineWidth = 2;
          ctx.beginPath(); ctx.moveTo(0, vL); ctx.lineTo(state.width, vR); ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath(); ctx.arc(uVp, vVp, 8, 0, Math.PI * 2); ctx.stroke();
          ctx.restore();
        }
      }

      // 3. Trajectories (secondary first, primary on top)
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
      statusText.textContent = 'Calibrating (GeoCalib + MoGe-2 + Lane VP)...';
      try {
        const fd = new FormData();
        const fileEl = document.getElementById('fileInput');
        if (fileEl.files && fileEl.files.length > 0) {
          fd.append('image', fileEl.files[0]);
        } else {
          fd.append('sample_name', document.getElementById('sampleSelect').value);
        }
        fd.append('camera_model', document.getElementById('camModelSelect').value);
        fd.append('longitudinal_offset_m', state.params.lon.toString());
        fd.append('preset', document.getElementById('presetSelect').value);
        const customTxt = document.getElementById('customTrajInput').value.trim();
        if (customTxt) fd.append('trajectory_json', customTxt);

        const res = await fetch('/api/calibrate', { method: 'POST', body: fd });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();

        state.calibJson = data.calibration;
        state.trajectories = data.trajectories;
        state.laneSegments = data.lane_segments || [];

        const intr = data.calibration.intrinsics;
        const extr = data.calibration.extrinsics;
        const diag = data.calibration.diagnostics;

        state.width = intr.width;
        state.height = intr.height;
        state.params = {
          hfov: intr.hfov_deg,
          height: extr.height_m,
          pitch: extr.pitch_down_deg,
          yaw: extr.yaw_left_deg,
          roll: extr.roll_deg,
          lat: extr.lateral_offset_m,
          lon: extr.longitudinal_offset_m,
          k1: intr.k1 || 0,
          model: intr.distortion_model
        };
        syncSlidersFromState();

        document.getElementById('mFov').textContent = `${intr.hfov_deg.toFixed(1)}° / ${intr.vfov_deg.toFixed(1)}°`;
        document.getElementById('mFocal').textContent = `${intr.fx.toFixed(0)}, ${intr.fy.toFixed(0)} px`;
        document.getElementById('mHeight').textContent = `${extr.height_m.toFixed(3)} m`;
        document.getElementById('mPose').textContent = `${extr.pitch_down_deg.toFixed(1)}° / ${extr.roll_deg.toFixed(1)}° / ${extr.yaw_left_deg.toFixed(1)}°`;
        document.getElementById('mLane').textContent = `${extr.lateral_offset_m >= 0 ? '+' : ''}${extr.lateral_offset_m.toFixed(2)}m / ${diag.estimated_lane_width_m ? diag.estimated_lane_width_m.toFixed(2)+'m' : '—'}`;
        document.getElementById('mConf').textContent = `${(diag.overall_confidence * 100).toFixed(0)}% (${diag.road_plane_inlier_count} pts)`;

        document.getElementById('bevImg').src = data.bev_topview_data_url;
        state.img.onload = () => renderCanvas();
        state.img.src = data.input_data_url;
        statusText.textContent = 'Calibration Complete';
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

    runAutoCalibration();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)
