"""
Komponen Visualisasi 3D Lengan Atas & Tangan Realistis + 3 Grafik Sinkron Real-Time
(HTML5 Canvas murni, tanpa library 3D eksternal).
Menampilkan lengan silinder oktagonal, telapak tangan & 5 jari 3D di panel kiri,
serta 3 grafik sinkron (Sudut Wrist, Stimulasi u(t), Torsi Aktif vs Pasif) dengan garis kursor
waktu merah berjalan di panel kanan.
"""

import json
from typing import Dict, Sequence


def build_arm_3d_html(
    frames_data: Sequence[Dict],
    height_px: int = 600,
    title: str = "Visualisasi 3D Lengan Atas & Tangan",
) -> str:
    """Menghasilkan komponen HTML+JS 3D solid-mesh + live graphs mandiri untuk Streamlit."""
    payload_json = json.dumps(list(frames_data), separators=(",", ":"))
    show_plots = len(frames_data) > 1
    body_height = height_px - 56
    layout_cols = "1.35fr 1fr" if show_plots else "1fr"

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: #0b1116; color: #e6edf3; }}
  .wrap {{ border: 1px solid #22303c; border-radius: 10px; overflow: hidden; background: #0d151c; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 10px 14px; background: #13202a; border-bottom: 1px solid #22303c;
  }}
  button {{
    background: #0d9488; color: #fff; border: none; border-radius: 6px;
    padding: 6px 14px; font-weight: 600; cursor: pointer; font-size: 13px;
  }}
  button:hover {{ background: #0f766e; }}
  button.sec {{ background: #334155; }}
  button.sec:hover {{ background: #475569; }}
  .slider {{ flex: 1; min-width: 150px; accent-color: #2dd4bf; cursor: pointer; }}
  .badge {{ font-size: 12px; color: #cbd5e1; background: #0b1319; padding: 4px 8px; border-radius: 6px; border: 1px solid #293845; }}
  select {{ background: #0b1319; color: #e2e8f0; border: 1px solid #293845; border-radius: 6px; padding: 4px 8px; font-size: 12px; }}

  .main-grid {{
    display: grid;
    grid-template-columns: {layout_cols};
    height: {body_height}px;
    min-height: 0;
    overflow: hidden;
  }}
  .canvas-box {{ position: relative; width: 100%; height: 100%; min-width: 0; min-height: 0; cursor: grab; overflow: hidden; }}
  .canvas-box:active {{ cursor: grabbing; }}
  #armCanvas {{ position: absolute; inset: 0; width: 100%; height: 100%; display: block; }}
  .hud {{
    position: absolute; top: 10px; left: 10px; pointer-events: none;
    background: rgba(11, 19, 25, 0.86); border: 1px solid #293845; border-radius: 8px;
    padding: 9px 11px; font-size: 11.5px; line-height: 1.5; backdrop-filter: blur(4px);
  }}
  .hud b {{ color: #2dd4bf; }}
  .hint {{
    position: absolute; bottom: 8px; right: 10px; pointer-events: none;
    font-size: 11px; color: #94a3b8; background: rgba(11,19,25,0.75); padding: 3px 8px; border-radius: 6px;
  }}

  .plots-col {{
    display: { "grid" if show_plots else "none" };
    grid-template-rows: repeat(3, minmax(0, 1fr));
    gap: 6px;
    padding: 8px;
    background: #0f1821;
    border-left: 1px solid #22303c;
    height: 100%;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
  }}
  .plot-card {{
    width: 100%;
    height: 100%;
    min-height: 0;
    background: #13202b;
    border: 1px solid #22303c;
    border-radius: 8px;
    position: relative;
    overflow: hidden;
    cursor: crosshair;
  }}
  .plot-card canvas {{ position: absolute; inset: 0; width: 100%; height: 100%; display: block; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="toolbar">
    <button id="playBtn">Play</button>
    <button id="resetViewBtn" class="sec">Reset Kamera</button>
    <input id="frameSlider" class="slider" type="range" min="0" max="0" value="0" />
    <span class="badge" id="timeBadge">t = 0.00 s</span>
    <label style="font-size:12px;color:#94a3b8;">Speed:
      <select id="speedSel">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1.0x</option>
        <option value="2">2.0x</option>
      </select>
    </label>
  </div>

  <div class="main-grid">
    <div class="canvas-box" id="canvasBox">
      <canvas id="armCanvas"></canvas>
      <div class="hud" id="hudBox"></div>
      <div class="hint">Drag mouse: putar 3D &bull; Scroll: zoom</div>
    </div>

    <div class="plots-col" id="plotsCol">
      <div class="plot-card"><canvas id="plotAngle"></canvas></div>
      <div class="plot-card"><canvas id="plotStim"></canvas></div>
      <div class="plot-card"><canvas id="plotTorque"></canvas></div>
    </div>
  </div>
</div>

<script>
const FRAMES = {payload_json};
const HAS_PLOTS = FRAMES.length > 1;
const canvas = document.getElementById("armCanvas");
const ctx = canvas.getContext("2d");
const slider = document.getElementById("frameSlider");
const playBtn = document.getElementById("playBtn");
const resetBtn = document.getElementById("resetViewBtn");
const timeBadge = document.getElementById("timeBadge");
const speedSel = document.getElementById("speedSel");
const hudBox = document.getElementById("hudBox");
const canvasBox = document.getElementById("canvasBox");

const cAngle = document.getElementById("plotAngle");
const cStim = document.getElementById("plotStim");
const cTorque = document.getElementById("plotTorque");

slider.max = Math.max(0, FRAMES.length - 1);
let frameIdx = 0;
let playing = FRAMES.length > 1;
let yaw = 0.72;
let pitch = 0.28;
let zoom = 1.08;
let lastTs = null;

// Pusat adegan 3D, lantai, & rentang sumbu grafik dihitung sekali
let SCENE_CENTER = [0.12, 0.0, -0.25];
let FLOOR_Z = -0.45;
let MAX_T = 1.0;
let ANG_MIN = 0.0, ANG_MAX = 45.0;
let TOR_MIN = -0.2, TOR_MAX = 0.4;
let HAS_TARGET = false;

if (FRAMES.length > 0) {{
  let minZ = 1e9, sx = 0, sy = 0, sz = 0;
  let aMin = 1e9, aMax = -1e9, tMin = 1e9, tMax = -1e9;
  for (const f of FRAMES) {{
    for (const p of [f.shoulder, f.elbow, f.wrist, f.hand_tip]) {{
      if (p[2] < minZ) minZ = p[2];
    }}
    sx += (f.elbow[0] + f.wrist[0]) * 0.5;
    sy += (f.elbow[1] + f.wrist[1]) * 0.5;
    sz += (f.elbow[2] + f.wrist[2]) * 0.5;

    if (f.deg6 < aMin) aMin = f.deg6;
    if (f.deg6 > aMax) aMax = f.deg6;
    if (f.target_deg !== null && f.target_deg !== undefined) {{
      HAS_TARGET = true;
      if (f.target_deg < aMin) aMin = f.target_deg;
      if (f.target_deg > aMax) aMax = f.target_deg;
    }}
    const at = f.active_t || 0, pt = f.passive_t || 0;
    tMin = Math.min(tMin, at, pt, 0);
    tMax = Math.max(tMax, at, pt, 0);
  }}
  const n = FRAMES.length;
  SCENE_CENTER = [sx / n, sy / n, sz / n];
  FLOOR_Z = minZ - 0.06;
  MAX_T = Math.max(0.1, FRAMES[n - 1].t);

  const aPad = Math.max(2.0, (aMax - aMin) * 0.12);
  ANG_MIN = Math.min(0, aMin) - aPad * 0.3;
  ANG_MAX = aMax + aPad;

  const tPad = Math.max(0.05, (tMax - tMin) * 0.15);
  TOR_MIN = tMin - tPad;
  TOR_MAX = tMax + tPad;
}}

function resizeCanvasEl(el, box) {{
  const rect = box.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  el.width = Math.max(120, Math.floor(rect.width * dpr));
  el.height = Math.max(80, Math.floor(rect.height * dpr));
  el.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
}}

function resize() {{
  resizeCanvasEl(canvas, canvasBox);
  if (HAS_PLOTS) {{
    resizeCanvasEl(cAngle, cAngle.parentElement);
    resizeCanvasEl(cStim, cStim.parentElement);
    resizeCanvasEl(cTorque, cTorque.parentElement);
  }}
}}
window.addEventListener("resize", () => {{ resize(); draw(); }});

let dragging3D = false, lastX = 0, lastY = 0;
canvasBox.addEventListener("mousedown", e => {{ dragging3D = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener("mouseup", () => {{ dragging3D = false; scrubbingPlot = false; }});
window.addEventListener("mousemove", e => {{
  if (dragging3D) {{
    yaw += (e.clientX - lastX) * 0.008;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX; lastY = e.clientY;
    draw();
  }}
}});
canvasBox.addEventListener("wheel", e => {{
  e.preventDefault();
  zoom = Math.max(0.45, Math.min(2.8, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
  draw();
}}, {{ passive: false }});

// Klik / geser langsung di grafik untuk meloncat ke detik tersebut
let scrubbingPlot = false;
function scrubFromPlotEvent(plotEl, clientX) {{
  if (!HAS_PLOTS) return;
  const rect = plotEl.getBoundingClientRect();
  const padL = 44, padR = 10;
  const ratio = Math.min(1, Math.max(0, (clientX - rect.left - padL) / Math.max(10, rect.width - padL - padR)));
  frameIdx = Math.min(FRAMES.length - 1, Math.round(ratio * (FRAMES.length - 1)));
  draw();
}}
for (const pCanvas of [cAngle, cStim, cTorque]) {{
  pCanvas.addEventListener("mousedown", e => {{ scrubbingPlot = true; scrubFromPlotEvent(pCanvas, e.clientX); }});
  pCanvas.addEventListener("mousemove", e => {{ if (scrubbingPlot) scrubFromPlotEvent(pCanvas, e.clientX); }});
}}

playBtn.addEventListener("click", () => {{
  if (FRAMES.length <= 1) return;
  playing = !playing;
  playBtn.textContent = playing ? "Pause" : "Play";
}});
resetBtn.addEventListener("click", () => {{ yaw = 0.72; pitch = 0.28; zoom = 1.08; draw(); }});
slider.addEventListener("input", () => {{
  frameIdx = parseInt(slider.value, 10) || 0;
  draw();
}});

// --- Utilitas Vektor 3D ---
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
function norm(v) {{
  const l = Math.hypot(v[0], v[1], v[2]) || 1.0;
  return [v[0] / l, v[1] / l, v[2] / l];
}}
function rotAroundAxis(v, axis, ang) {{
  const k = norm(axis);
  const c = Math.cos(ang), s = Math.sin(ang);
  const kdv = dot(k, v);
  const kxv = cross(k, v);
  return [
    v[0] * c + kxv[0] * s + k[0] * kdv * (1 - c),
    v[1] * c + kxv[1] * s + k[1] * kdv * (1 - c),
    v[2] * c + kxv[2] * s + k[2] * kdv * (1 - c),
  ];
}}

function transformCam(pt) {{
  const x = pt[0] - SCENE_CENTER[0];
  const y = pt[1] - SCENE_CENTER[1];
  const z = pt[2] - SCENE_CENTER[2];
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);

  const x1 = cy * x - sy * y;
  const y1 = sy * x + cy * y;
  const z1 = z;

  const y2 = cp * y1 - sp * z1;
  const z2 = sp * y1 + cp * z1;
  return [x1, y2, z2];
}}

function projectCam(camPt) {{
  const dist = 1.65;
  const persp = dist / Math.max(0.30, dist - camPt[1]);
  const w = canvasBox.clientWidth;
  const h = canvasBox.clientHeight;
  const scale = Math.min(w, h) * 0.88 * zoom * persp;
  return [w * 0.5 + camPt[0] * scale, h * 0.52 - camPt[2] * scale, camPt[1]];
}}

const LIGHT_DIR = norm([0.50, -0.55, 0.68]);

function shadeHex(rgb, factor) {{
  const r = Math.min(255, Math.max(0, Math.round(rgb[0] * factor)));
  const g = Math.min(255, Math.max(0, Math.round(rgb[1] * factor)));
  const b = Math.min(255, Math.max(0, Math.round(rgb[2] * factor)));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function pushPolygonFace(faceList, polyPts, segMid, baseRgb, strokeScale = 0.78) {{
  const n = polyPts.length;
  let cx = 0, cy = 0, cz = 0;
  for (const p of polyPts) {{ cx += p[0]; cy += p[1]; cz += p[2]; }}
  const center = [cx / n, cy / n, cz / n];

  let nWorld = norm(cross(sub(polyPts[1], polyPts[0]), sub(polyPts[2], polyPts[0])));
  if (dot(nWorld, sub(center, segMid)) < 0) nWorld = mul(nWorld, -1);

  const cPts = polyPts.map(transformCam);
  let depth = 0;
  for (const cp of cPts) depth += cp[1];
  depth /= n;

  const diff = Math.max(0, dot(nWorld, LIGHT_DIR));
  const rim = Math.max(0, -nWorld[2]) * 0.14;
  const shade = 0.42 + 0.58 * diff + rim;

  faceList.push({{
    pts: cPts.map(projectCam),
    depth,
    fill: shadeHex(baseRgb, shade),
    stroke: shadeHex(baseRgb, Math.max(0.28, shade * strokeScale)),
  }});
}}

function pushPrismFaces(faceList, origin, axisX, axisY, axisZ, len, wX0, wY0, wX1, wY1, baseRgb) {{
  const makeRing = (zOff, hx, hy) => [
    add(add(origin, mul(axisZ, zOff)), add(mul(axisX, -hx), mul(axisY, -hy))),
    add(add(origin, mul(axisZ, zOff)), add(mul(axisX,  hx), mul(axisY, -hy))),
    add(add(origin, mul(axisZ, zOff)), add(mul(axisX,  hx), mul(axisY,  hy))),
    add(add(origin, mul(axisZ, zOff)), add(mul(axisX, -hx), mul(axisY,  hy))),
  ];
  const b = makeRing(0.0, wX0 * 0.5, wY0 * 0.5);
  const t = makeRing(len, wX1 * 0.5, wY1 * 0.5);
  const mid = add(origin, mul(axisZ, len * 0.5));

  const quads = [
    [b[3], b[2], b[1], b[0]],
    [t[0], t[1], t[2], t[3]],
    [b[0], b[1], t[1], t[0]],
    [b[1], b[2], t[2], t[1]],
    [b[2], b[3], t[3], t[2]],
    [b[3], b[0], t[0], t[3]],
  ];
  for (const q of quads) pushPolygonFace(faceList, q, mid, baseRgb);
}}

function pushOctagonLimb(faceList, origin, axisX, axisY, axisZ, len, rX0, rY0, rX1, rY1, baseRgb) {{
  const sides = 8;
  const makeRing = (zOff, rx, ry) => {{
    const ring = [];
    for (let i = 0; i < sides; i++) {{
      const ang = (i + 0.5) * (Math.PI * 2 / sides);
      ring.push(add(
        add(origin, mul(axisZ, zOff)),
        add(mul(axisX, rx * Math.cos(ang)), mul(axisY, ry * Math.sin(ang)))
      ));
    }}
    return ring;
  }};
  const b = makeRing(0.0, rX0, rY0);
  const t = makeRing(len, rX1, rY1);
  const mid = add(origin, mul(axisZ, len * 0.5));

  for (let i = 0; i < sides; i++) {{
    const j = (i + 1) % sides;
    pushPolygonFace(faceList, [b[i], b[j], t[j], t[i]], mid, baseRgb, 0.85);
  }}
  pushPolygonFace(faceList, [...b].reverse(), mid, baseRgb, 0.85);
  pushPolygonFace(faceList, t, mid, baseRgb, 0.85);
}}

function drawLine3D(a, b, color, width) {{
  const pa = projectCam(transformCam(a));
  const pb = projectCam(transformCam(b));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(pa[0], pa[1]);
  ctx.lineTo(pb[0], pb[1]);
  ctx.stroke();
}}

function drawGrid() {{
  const cx = Math.round(SCENE_CENTER[0] * 10) / 10;
  const cy = Math.round(SCENE_CENTER[1] * 10) / 10;
  for (let g = -0.35; g <= 0.36; g += 0.1) {{
    drawLine3D([cx + g, cy - 0.35, FLOOR_Z], [cx + g, cy + 0.35, FLOOR_Z], "rgba(45,212,191,0.12)", 1);
    drawLine3D([cx - 0.35, cy + g, FLOOR_Z], [cx + 0.35, cy + g, FLOOR_Z], "rgba(45,212,191,0.12)", 1);
  }}
  const o = [cx - 0.30, cy - 0.30, FLOOR_Z];
  drawLine3D(o, [o[0] + 0.08, o[1], o[2]], "#f87171", 2);
  drawLine3D(o, [o[0], o[1] + 0.08, o[2]], "#34d399", 2);
  drawLine3D(o, [o[0], o[1], o[2] + 0.08], "#38bdf8", 2);
}}

// --- Gambar 1 Grafik Sinkron dengan Kursor Waktu Merah ---
function drawLivePlot(canvasEl, plotTitle, yMin, yMax, unitLabel, seriesList, currentIdx) {{
  const w = canvasEl.parentElement.clientWidth;
  const h = canvasEl.parentElement.clientHeight;
  const pCtx = canvasEl.getContext("2d");
  pCtx.clearRect(0, 0, w, h);

  const padL = 44, padR = 10, padT = 22, padB = 18;
  const pw = Math.max(20, w - padL - padR);
  const ph = Math.max(20, h - padT - padB);
  const spanY = Math.max(1e-6, yMax - yMin);

  const mapX = (t) => padL + (t / MAX_T) * pw;
  const mapY = (v) => padT + ph - ((v - yMin) / spanY) * ph;

  // Judul grafik
  pCtx.fillStyle = "#e2e8f0";
  pCtx.font = "bold 11px system-ui, sans-serif";
  pCtx.fillText(plotTitle, padL, 14);

  // Kisi & label sumbu Y (atas, nol jika ada, bawah)
  pCtx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  pCtx.lineWidth = 1;
  for (let i = 0; i <= 2; i++) {{
    const frac = i / 2;
    const yy = padT + frac * ph;
    pCtx.beginPath();
    pCtx.moveTo(padL, yy);
    pCtx.lineTo(padL + pw, yy);
    pCtx.stroke();

    const val = yMax - frac * spanY;
    pCtx.fillStyle = "#94a3b8";
    pCtx.font = "10px system-ui, sans-serif";
    pCtx.fillText(val.toFixed(spanY >= 5 ? 1 : 2), 4, yy + 3);
  }}
  if (yMin < 0 && yMax > 0) {{
    const y0 = mapY(0);
    pCtx.strokeStyle = "rgba(148, 163, 184, 0.30)";
    pCtx.beginPath();
    pCtx.moveTo(padL, y0);
    pCtx.lineTo(padL + pw, y0);
    pCtx.stroke();
  }}

  // Garis sumbu kotak
  pCtx.strokeStyle = "#293845";
  pCtx.strokeRect(padL, padT, pw, ph);

  // Label waktu sumbu X
  pCtx.fillStyle = "#94a3b8";
  pCtx.font = "10px system-ui, sans-serif";
  pCtx.fillText("0.0 s", padL, h - 4);
  pCtx.fillText(`${{MAX_T.toFixed(1)}} s`, w - 34, h - 4);
  pCtx.fillStyle = "#64748b";
  pCtx.fillText(unitLabel, 4, 14);

  // Gambar kurva data
  for (const s of seriesList) {{
    pCtx.save();
    pCtx.strokeStyle = s.color;
    pCtx.lineWidth = s.width || 1.8;
    if (s.dashed) pCtx.setLineDash([4, 3]);
    pCtx.beginPath();
    for (let i = 0; i < FRAMES.length; i++) {{
      const xx = mapX(FRAMES[i].t);
      const yy = mapY(s.getter(FRAMES[i]));
      if (i === 0) pCtx.moveTo(xx, yy);
      else pCtx.lineTo(xx, yy);
    }}
    pCtx.stroke();
    pCtx.restore();
  }}

  // Garis kursor vertikal merah sinkron waktu t saat ini
  const curF = FRAMES[currentIdx];
  const curX = mapX(curF.t);
  pCtx.strokeStyle = "#ef4444";
  pCtx.lineWidth = 1.6;
  pCtx.beginPath();
  pCtx.moveTo(curX, padT);
  pCtx.lineTo(curX, padT + ph);
  pCtx.stroke();

  // Titik penanda aktif pada kurva utama
  const mainSeries = seriesList[0];
  const curY = mapY(mainSeries.getter(curF));
  pCtx.fillStyle = "#ef4444";
  pCtx.beginPath();
  pCtx.arc(curX, curY, 3.2, 0, Math.PI * 2);
  pCtx.fill();
}}

function draw() {{
  if (!FRAMES.length) return;
  const safeIdx = Math.min(frameIdx, FRAMES.length - 1);
  const f = FRAMES[safeIdx];
  const w = canvasBox.clientWidth, h = canvasBox.clientHeight;
  ctx.clearRect(0, 0, w, h);

  const grad = ctx.createRadialGradient(w * 0.5, h * 0.40, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
  grad.addColorStop(0, "#14242d");
  grad.addColorStop(1, "#0b1116");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  drawGrid();

  const shoulder = f.shoulder;
  const elbow = f.elbow;
  const wrist = f.wrist;
  const handTip = f.hand_tip;
  const pq = f.palm_quad;

  const uaVec = sub(elbow, shoulder);
  const uaLen = Math.hypot(uaVec[0], uaVec[1], uaVec[2]) || 0.305;
  const uaZ = norm(uaVec);
  const uaY = [0, 1, 0];
  const uaX = norm(cross(uaZ, uaY));

  const faVec = sub(wrist, elbow);
  const faLen = Math.hypot(faVec[0], faVec[1], faVec[2]) || 0.265;
  const faZ = norm(faVec);
  const faY0 = [0, 1, 0];
  const faX0 = norm(cross(faZ, faY0));
  const r5 = (f.deg5 || 0) * Math.PI / 180.0;
  const faX = add(mul(faX0, Math.cos(r5)), mul(faY0, Math.sin(r5)));
  const faY = add(mul(faX0, -Math.sin(r5)), mul(faY0, Math.cos(r5)));

  const hZ = norm(sub(handTip, wrist));
  const hY = norm(sub(pq[1], pq[0]));
  const hX = norm(cross(hZ, hY));

  const faces = [];
  const stim = Math.min(1, Math.max(0, f.stim || 0));

  pushOctagonLimb(faces, shoulder, uaX, uaY, uaZ, uaLen, 0.039, 0.039, 0.033, 0.033, [76, 89, 104]);

  const elbowStart = add(elbow, mul(faZ, -0.022));
  pushOctagonLimb(faces, elbowStart, faX, faY, faZ, 0.044, 0.037, 0.037, 0.037, 0.037, [20, 168, 162]);

  pushOctagonLimb(faces, elbow, faX, faY, faZ, faLen, 0.032, 0.031, 0.022, 0.026, [112, 128, 144]);
  const fcrOrigin = add(add(elbow, mul(faZ, faLen * 0.24)), add(mul(faX, 0.024), mul(faY, 0.004)));
  const fcrRgb = [Math.round(35 + stim * 215), Math.round(195 - stim * 35), Math.round(180 - stim * 145)];
  pushPrismFaces(faces, fcrOrigin, faX, faY, faZ, faLen * 0.44, 0.012, 0.024, 0.010, 0.020, fcrRgb);

  const wristStart = add(wrist, mul(hZ, -0.013));
  pushOctagonLimb(faces, wristStart, hX, hY, hZ, 0.026, 0.017, 0.030, 0.016, 0.031, [42, 194, 188]);

  const palmLen = 0.084;
  const skinPalm = [232, 188, 152];
  const skinFinger = [242, 200, 166];
  pushPrismFaces(faces, wrist, hX, hY, hZ, palmLen, 0.021, 0.072, 0.018, 0.076, skinPalm);

  const fingerSpecs = [
    {{ yOff:  0.026, prox: 0.040, dist: 0.032, w: 0.0155, spread:  0.05 }},
    {{ yOff:  0.009, prox: 0.044, dist: 0.035, w: 0.0160, spread:  0.01 }},
    {{ yOff: -0.009, prox: 0.041, dist: 0.032, w: 0.0150, spread: -0.02 }},
    {{ yOff: -0.026, prox: 0.032, dist: 0.025, w: 0.0130, spread: -0.06 }},
  ];
  for (const fg of fingerSpecs) {{
    const knuckle = add(add(wrist, mul(hZ, palmLen - 0.004)), mul(hY, fg.yOff));
    const curl1 = 0.14 + stim * 0.18;
    let fZ1 = rotAroundAxis(hZ, hY, -curl1);
    fZ1 = norm(rotAroundAxis(fZ1, hX, fg.spread));
    const fX1 = norm(cross(fZ1, hY));
    pushPrismFaces(faces, knuckle, fX1, hY, fZ1, fg.prox, fg.w * 0.92, fg.w, fg.w * 0.80, fg.w * 0.88, skinFinger);

    const midJoint = add(knuckle, mul(fZ1, fg.prox - 0.002));
    const curl2 = curl1 + 0.24 + stim * 0.20;
    let fZ2 = rotAroundAxis(hZ, hY, -curl2);
    fZ2 = norm(rotAroundAxis(fZ2, hX, fg.spread));
    const fX2 = norm(cross(fZ2, hY));
    pushPrismFaces(faces, midJoint, fX2, hY, fZ2, fg.dist, fg.w * 0.78, fg.w * 0.85, fg.w * 0.62, fg.w * 0.70, skinFinger);
  }}

  const thumbBase = add(add(wrist, mul(hZ, 0.020)), add(mul(hY, 0.034), mul(hX, 0.005)));
  let thZ1 = norm(rotAroundAxis(hZ, hX, 0.56));
  thZ1 = norm(rotAroundAxis(thZ1, hY, -0.28));
  const thY1 = norm(cross(hX, thZ1));
  const thX1 = norm(cross(thZ1, thY1));
  pushPrismFaces(faces, thumbBase, thX1, thY1, thZ1, 0.036, 0.017, 0.018, 0.015, 0.016, skinPalm);

  const thumbMid = add(thumbBase, mul(thZ1, 0.034));
  const thZ2 = norm(rotAroundAxis(thZ1, thY1, -(0.24 + stim * 0.12)));
  const thX2 = norm(cross(thZ2, thY1));
  pushPrismFaces(faces, thumbMid, thX2, thY1, thZ2, 0.028, 0.015, 0.015, 0.012, 0.012, skinFinger);

  faces.sort((a, b) => a.depth - b.depth);
  for (const fc of faces) {{
    const p = fc.pts;
    ctx.fillStyle = fc.fill;
    ctx.strokeStyle = fc.stroke;
    ctx.lineWidth = 0.75;
    ctx.beginPath();
    ctx.moveTo(p[0][0], p[0][1]);
    for (let k = 1; k < p.length; k++) ctx.lineTo(p[k][0], p[k][1]);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }}

  if (f.target_deg !== null && f.target_deg !== undefined) {{
    const deltaRad = ((f.target_deg - f.deg6) * Math.PI) / 180.0;
    const tgtDir = norm(rotAroundAxis(hZ, hY, -deltaRad));
    const tgtTip = add(wrist, mul(tgtDir, 0.165));
    drawLine3D(wrist, tgtTip, "rgba(45, 212, 191, 0.85)", 2.2);
  }}

  // Render 3 grafik live sinkron di panel kanan
  if (HAS_PLOTS) {{
    const angleSeries = [{{ color: "#38bdf8", width: 2.0, getter: fr => fr.deg6 }}];
    if (HAS_TARGET) {{
      angleSeries.push({{ color: "#94a3b8", width: 1.4, dashed: true, getter: fr => fr.target_deg ?? 0 }});
    }}
    drawLivePlot(
      cAngle,
      HAS_TARGET ? "Wrist Angle (Biru) & Target (Putus)" : "Wrist Joint Angle (Palmar Flexion)",
      ANG_MIN, ANG_MAX, "Deg", angleSeries, safeIdx
    );

    drawLivePlot(
      cStim,
      "Normalized Stimulation u(t) [0 - 1]",
      -0.08, 1.08, "u(t)",
      [{{ color: "#34d399", width: 1.9, getter: fr => fr.stim }}],
      safeIdx
    );

    drawLivePlot(
      cTorque,
      "Wrist Torque: Active (Oranye) & Passive (Teal)",
      TOR_MIN, TOR_MAX, "Nm",
      [
        {{ color: "#fb923c", width: 1.8, getter: fr => fr.active_t || 0 }},
        {{ color: "#2dd4bf", width: 1.5, dashed: true, getter: fr => fr.passive_t || 0 }},
      ],
      safeIdx
    );
  }}

  timeBadge.textContent = `t = ${{f.t.toFixed(2)}} s / ${{MAX_T.toFixed(1)}} s`;
  slider.value = safeIdx;
  const tgtLine = (f.target_deg !== null && f.target_deg !== undefined)
    ? `<br/>Target Wrist: <b>${{f.target_deg.toFixed(1)}}&deg;</b>` : "";
  hudBox.innerHTML =
    `<b>{title}</b><br/>` +
    `Wrist (J6): <b>${{f.deg6.toFixed(2)}}&deg;</b>` + tgtLine +
    `<br/>Active T: <b>${{(f.active_t || 0).toFixed(3)}} Nm</b> &bull; Passive T: <b>${{(f.passive_t || 0).toFixed(3)}} Nm</b>` +
    `<br/>Elbow (J4): <b>${{f.deg4.toFixed(1)}}&deg;</b> &bull; Forearm (J5): <b>${{f.deg5.toFixed(1)}}&deg;</b> &bull; Radial (J7): <b>${{f.deg7.toFixed(1)}}&deg;</b>` +
    `<br/>Stimulasi u(t): <b>${{(f.stim || 0).toFixed(3)}}</b>`;
  playBtn.textContent = playing ? "Pause" : "Play";
}}

function tick(ts) {{
  if (playing && FRAMES.length > 1) {{
    if (lastTs === null) lastTs = ts;
    const elapsed = (ts - lastTs) / 1000.0;
    const speed = parseFloat(speedSel.value) || 1.0;
    const dtFrame = FRAMES.length > 1 ? Math.max(0.01, FRAMES[1].t - FRAMES[0].t) : 0.05;
    if (elapsed * speed >= dtFrame) {{
      frameIdx = (frameIdx + Math.max(1, Math.floor((elapsed * speed) / dtFrame))) % FRAMES.length;
      lastTs = ts;
      draw();
    }}
  }} else {{
    lastTs = ts;
  }}
  requestAnimationFrame(tick);
}}

resize();
draw();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""
