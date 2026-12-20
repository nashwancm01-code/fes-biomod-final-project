"""
Komponen Visualisasi 3D Lengan Atas & Tangan Realistis (HTML5 Canvas murni, tanpa library 3D eksternal).
Merender segmen lengan atas, sendi siku, lengan bawah (+ indikator stimulasi otot FCR),
sendi pergelangan, telapak tangan 3D, ibu jari, dan 4 jari tangan sebagai mesh balok 3D solid
dengan Painter's algorithm (depth sorting) dan pencahayaan directional.
"""

import json
from typing import Dict, Sequence


def build_arm_3d_html(
    frames_data: Sequence[Dict],
    height_px: int = 560,
    title: str = "Visualisasi 3D Lengan Atas & Tangan",
) -> str:
    """Menghasilkan komponen HTML+JS 3D solid-mesh mandiri untuk dirender di Streamlit."""
    payload_json = json.dumps(list(frames_data), separators=(",", ":"))

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: #0e1117; color: #e6edf3; }}
  .wrap {{ border: 1px solid #2b3240; border-radius: 10px; overflow: hidden; background: #121923; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 10px 14px; background: #182232; border-bottom: 1px solid #2b3240;
  }}
  button {{
    background: #2563eb; color: #fff; border: none; border-radius: 6px;
    padding: 6px 14px; font-weight: 600; cursor: pointer; font-size: 13px;
  }}
  button:hover {{ background: #1d4ed8; }}
  button.sec {{ background: #334155; }}
  button.sec:hover {{ background: #475569; }}
  .slider {{ flex: 1; min-width: 150px; accent-color: #38bdf8; cursor: pointer; }}
  .badge {{ font-size: 12px; color: #cbd5e1; background: #0f172a; padding: 4px 8px; border-radius: 6px; border: 1px solid #334155; }}
  select {{ background: #0f172a; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 4px 8px; font-size: 12px; }}
  .canvas-box {{ position: relative; width: 100%; height: {height_px - 58}px; cursor: grab; }}
  .canvas-box:active {{ cursor: grabbing; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  .hud {{
    position: absolute; top: 12px; left: 12px; pointer-events: none;
    background: rgba(15, 23, 42, 0.84); border: 1px solid #334155; border-radius: 8px;
    padding: 10px 12px; font-size: 12px; line-height: 1.55; backdrop-filter: blur(4px);
  }}
  .hud b {{ color: #38bdf8; }}
  .hint {{
    position: absolute; bottom: 10px; right: 12px; pointer-events: none;
    font-size: 11px; color: #94a3b8; background: rgba(15,23,42,0.72); padding: 4px 8px; border-radius: 6px;
  }}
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
  <div class="canvas-box" id="canvasBox">
    <canvas id="armCanvas"></canvas>
    <div class="hud" id="hudBox"></div>
    <div class="hint">Drag mouse: putar 3D &bull; Scroll: zoom</div>
  </div>
</div>

<script>
const FRAMES = {payload_json};
const canvas = document.getElementById("armCanvas");
const ctx = canvas.getContext("2d");
const slider = document.getElementById("frameSlider");
const playBtn = document.getElementById("playBtn");
const resetBtn = document.getElementById("resetViewBtn");
const timeBadge = document.getElementById("timeBadge");
const speedSel = document.getElementById("speedSel");
const hudBox = document.getElementById("hudBox");
const canvasBox = document.getElementById("canvasBox");

slider.max = Math.max(0, FRAMES.length - 1);
let frameIdx = 0;
let playing = FRAMES.length > 1;
let yaw = 0.72;
let pitch = 0.28;
let zoom = 1.08;
let lastTs = null;

// Hitung pusat adegan & posisi lantai otomatis agar pas di posisi siku 0 deg maupun 90 deg
let SCENE_CENTER = [0.12, 0.0, -0.25];
let FLOOR_Z = -0.45;
if (FRAMES.length > 0) {{
  let minZ = 1e9, sx = 0, sy = 0, sz = 0;
  for (const f of FRAMES) {{
    for (const p of [f.shoulder, f.elbow, f.wrist, f.hand_tip]) {{
      if (p[2] < minZ) minZ = p[2];
    }}
    sx += (f.elbow[0] + f.wrist[0]) * 0.5;
    sy += (f.elbow[1] + f.wrist[1]) * 0.5;
    sz += (f.elbow[2] + f.wrist[2]) * 0.5;
  }}
  const n = FRAMES.length;
  SCENE_CENTER = [sx / n, sy / n, sz / n];
  FLOOR_Z = minZ - 0.06;
}}

function resize() {{
  const rect = canvasBox.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(300, Math.floor(rect.width * dpr));
  canvas.height = Math.max(260, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener("resize", () => {{ resize(); draw(); }});

let dragging = false, lastX = 0, lastY = 0;
canvasBox.addEventListener("mousedown", e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener("mouseup", () => {{ dragging = false; }});
window.addEventListener("mousemove", e => {{
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.008;
  pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - lastY) * 0.008));
  lastX = e.clientX; lastY = e.clientY;
  draw();
}});
canvasBox.addEventListener("wheel", e => {{
  e.preventDefault();
  zoom = Math.max(0.45, Math.min(2.8, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
  draw();
}}, {{ passive: false }});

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

const LIGHT_DIR = norm([0.45, -0.55, 0.70]);

function shadeHex(rgb, factor) {{
  const r = Math.min(255, Math.max(0, Math.round(rgb[0] * factor)));
  const g = Math.min(255, Math.max(0, Math.round(rgb[1] * factor)));
  const b = Math.min(255, Math.max(0, Math.round(rgb[2] * factor)));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

// Membuat mesh balok 3D ter-orientasi dari titik pangkal `origin` sepanjang `axisZ`
// dengan lebar `wX` (searah axisX), `wY` (searah axisY), dan taper ujung `taper`
function pushPrismFaces(faceList, origin, axisX, axisY, axisZ, len, wX0, wY0, wX1, wY1, baseRgb, strokeRgb) {{
  const makeRing = (zOff, hx, hy) => [
    add(add(origin, mul(axisZ, zOff)), add(mul(axisX, -hx), mul(axisY, -hy))),
    add(add(origin, mul(axisZ, zOff)), add(mul(axisX,  hx), mul(axisY, -hy))),
    add(add(origin, mul(axisZ, zOff)), add(mul(axisX,  hx), mul(axisY,  hy))),
    add(add(origin, mul(axisZ, zOff)), add(mul(axisX, -hx), mul(axisY,  hy))),
  ];
  const b = makeRing(0.0, wX0 * 0.5, wY0 * 0.5);
  const t = makeRing(len, wX1 * 0.5, wY1 * 0.5);

  const quads = [
    [b[3], b[2], b[1], b[0]], // pangkal (-Z)
    [t[0], t[1], t[2], t[3]], // ujung (+Z)
    [b[0], b[1], t[1], t[0]], // sisi -Y
    [b[1], b[2], t[2], t[1]], // sisi +X
    [b[2], b[3], t[3], t[2]], // sisi +Y
    [b[3], b[0], t[0], t[3]], // sisi -X
  ];

  for (const q of quads) {{
    const e1 = sub(q[1], q[0]);
    const e2 = sub(q[2], q[0]);
    const nWorld = norm(cross(e1, e2));
    const nCam = transformCam(add(SCENE_CENTER, nWorld));
    const cPts = q.map(transformCam);
    const depth = (cPts[0][1] + cPts[1][1] + cPts[2][1] + cPts[3][1]) * 0.25;
    // Cahaya ambient + diffuse dua arah supaya sisi belakang tetap terbaca jelas
    const diff = Math.max(0, dot(nWorld, LIGHT_DIR));
    const rim = Math.max(0, -nWorld[2]) * 0.14;
    const shade = 0.44 + 0.56 * diff + rim;
    faceList.push({{
      pts: cPts.map(projectCam),
      depth,
      fill: shadeHex(baseRgb, shade),
      stroke: strokeRgb || shadeHex(baseRgb, Math.max(0.28, shade * 0.72)),
    }});
  }}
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
    drawLine3D([cx + g, cy - 0.35, FLOOR_Z], [cx + g, cy + 0.35, FLOOR_Z], "rgba(148,163,184,0.16)", 1);
    drawLine3D([cx - 0.35, cy + g, FLOOR_Z], [cx + 0.35, cy + g, FLOOR_Z], "rgba(148,163,184,0.16)", 1);
  }}
  const o = [cx - 0.30, cy - 0.30, FLOOR_Z];
  drawLine3D(o, [o[0] + 0.08, o[1], o[2]], "#ef4444", 2);
  drawLine3D(o, [o[0], o[1] + 0.08, o[2]], "#22c55e", 2);
  drawLine3D(o, [o[0], o[1], o[2] + 0.08], "#3b82f6", 2);
}}

function draw() {{
  if (!FRAMES.length) return;
  const f = FRAMES[Math.min(frameIdx, FRAMES.length - 1)];
  const w = canvasBox.clientWidth, h = canvasBox.clientHeight;
  ctx.clearRect(0, 0, w, h);

  const grad = ctx.createRadialGradient(w * 0.5, h * 0.42, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
  grad.addColorStop(0, "#1a2436");
  grad.addColorStop(1, "#0f1520");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  drawGrid();

  // Rekonstruksi basis ortonormal tiap segmen dari posisi sendi & sudut sendi 5
  const shoulder = f.shoulder;
  const elbow = f.elbow;
  const wrist = f.wrist;
  const handTip = f.hand_tip;
  const pq = f.palm_quad; // [ulnar_base, radial_base, radial_tip, ulnar_tip]

  // 1. Basis Lengan Atas
  const uaVec = sub(elbow, shoulder);
  const uaLen = Math.hypot(uaVec[0], uaVec[1], uaVec[2]) || 0.305;
  const uaZ = norm(uaVec);
  const uaY = [0, 1, 0];
  const uaX = norm(cross(uaZ, uaY));

  // 2. Basis Lengan Bawah (diputar pronasi/supinasi sebesar deg5)
  const faVec = sub(wrist, elbow);
  const faLen = Math.hypot(faVec[0], faVec[1], faVec[2]) || 0.265;
  const faZ = norm(faVec);
  const faY0 = [0, 1, 0];
  const faX0 = norm(cross(faZ, faY0));
  const r5 = (f.deg5 || 0) * Math.PI / 180.0;
  const faX = add(mul(faX0, Math.cos(r5)), mul(faY0, Math.sin(r5)));
  const faY = add(mul(faX0, -Math.sin(r5)), mul(faY0, Math.cos(r5)));

  // 3. Basis Tangan (langsung dari wrist, handTip, dan palm_quad)
  const hZ = norm(sub(handTip, wrist));
  const hY = norm(sub(pq[1], pq[0])); // arah ulnar -> radial (jempol)
  const hX = norm(cross(hZ, hY));     // arah fleksi palmar (+hX)

  const faces = [];
  const stim = Math.min(1, Math.max(0, f.stim || 0));

  // --- Segmen 1: Lengan Atas (Upper Arm) ---
  pushPrismFaces(faces, shoulder, uaX, uaY, uaZ, uaLen, 0.072, 0.072, 0.062, 0.062, [88, 120, 146]);

  // --- Sendi Siku (Elbow Collar) ---
  const elbowStart = add(elbow, mul(faZ, -0.024));
  pushPrismFaces(faces, elbowStart, faX, faY, faZ, 0.048, 0.068, 0.068, 0.068, 0.068, [202, 82, 52]);

  // --- Segmen 2: Lengan Bawah (Forearm) + Pad Elektroda/Otot FCR ---
  pushPrismFaces(faces, elbow, faX, faY, faZ, faLen, 0.060, 0.056, 0.042, 0.048, [100, 134, 160]);
  // Indikator otot FCR di sisi palmar-radial lengan bawah (menyala oranye-merah saat stimulasi naik)
  const fcrOrigin = add(add(elbow, mul(faZ, faLen * 0.22)), add(mul(faX, 0.022), mul(faY, 0.006)));
  const fcrRgb = [Math.round(70 + stim * 180), Math.round(135 - stim * 60), Math.round(170 - stim * 130)];
  pushPrismFaces(faces, fcrOrigin, faX, faY, faZ, faLen * 0.50, 0.016, 0.022, 0.012, 0.018, fcrRgb);

  // --- Sendi Pergelangan Tangan (Wrist Block) ---
  const wristStart = add(wrist, mul(hZ, -0.014));
  pushPrismFaces(faces, wristStart, hX, hY, hZ, 0.028, 0.028, 0.052, 0.026, 0.054, [224, 122, 56]);

  // --- Telapak Tangan 3D (Palm) ---
  const palmLen = 0.084;
  const skinBase = [212, 163, 118];
  const skinFinger = [224, 178, 136];
  pushPrismFaces(faces, wrist, hX, hY, hZ, palmLen, 0.021, 0.072, 0.018, 0.076, skinBase);

  // --- 4 Jari Tangan 3D (Telunjuk, Tengah, Manis, Kelingking) ---
  // Posisi lateral Y (radial + ke ulnar -) dan panjang masing-masing jari
  const fingerSpecs = [
    {{ yOff:  0.026, prox: 0.040, dist: 0.032, w: 0.0155, spread:  0.05 }}, // Telunjuk
    {{ yOff:  0.009, prox: 0.044, dist: 0.035, w: 0.0160, spread:  0.01 }}, // Tengah
    {{ yOff: -0.009, prox: 0.041, dist: 0.032, w: 0.0150, spread: -0.02 }}, // Manis
    {{ yOff: -0.026, prox: 0.032, dist: 0.025, w: 0.0130, spread: -0.06 }}, // Kelingking
  ];
  for (const fg of fingerSpecs) {{
    const knuckle = add(add(wrist, mul(hZ, palmLen - 0.004)), mul(hY, fg.yOff));
    // Sedikit menekuk alami ke arah palmar (+hX) saat santai/kontraksi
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

  // --- Ibu Jari 3D (Thumb) di sisi radial (+hY) ---
  const thumbBase = add(add(wrist, mul(hZ, 0.020)), add(mul(hY, 0.034), mul(hX, 0.005)));
  let thZ1 = norm(rotAroundAxis(hZ, hX, 0.56));      // membuka ke arah radial (+hY)
  thZ1 = norm(rotAroundAxis(thZ1, hY, -0.28));       // sedikit mengarah ke sisi telapak (+hX)
  const thY1 = norm(cross(hX, thZ1));
  const thX1 = norm(cross(thZ1, thY1));
  pushPrismFaces(faces, thumbBase, thX1, thY1, thZ1, 0.036, 0.017, 0.018, 0.015, 0.016, skinBase);

  const thumbMid = add(thumbBase, mul(thZ1, 0.034));
  const thZ2 = norm(rotAroundAxis(thZ1, thY1, -(0.24 + stim * 0.12)));
  const thX2 = norm(cross(thZ2, thY1));
  pushPrismFaces(faces, thumbMid, thX2, thY1, thZ2, 0.028, 0.015, 0.015, 0.012, 0.012, skinFinger);

  // Urutkan seluruh poligon dari paling jauh ke paling dekat (Painter's Algorithm)
  faces.sort((a, b) => a.depth - b.depth);
  for (const fc of faces) {{
    const p = fc.pts;
    ctx.fillStyle = fc.fill;
    ctx.strokeStyle = fc.stroke;
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    ctx.moveTo(p[0][0], p[0][1]);
    ctx.lineTo(p[1][0], p[1][1]);
    ctx.lineTo(p[2][0], p[2][1]);
    ctx.lineTo(p[3][0], p[3][1]);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }}

  // Garis bayangan halus target PID di pergelangan jika ada
  if (f.target_deg !== null && f.target_deg !== undefined) {{
    const deltaRad = ((f.target_deg - f.deg6) * Math.PI) / 180.0;
    const tgtDir = norm(rotAroundAxis(hZ, hY, -deltaRad));
    const tgtTip = add(wrist, mul(tgtDir, 0.165));
    drawLine3D(wrist, tgtTip, "rgba(56, 189, 248, 0.75)", 2.2);
  }}

  // Update HUD & Badge
  timeBadge.textContent = `t = ${{f.t.toFixed(2)}} s`;
  slider.value = frameIdx;
  const tgtLine = (f.target_deg !== null && f.target_deg !== undefined)
    ? `<br/>Target Wrist: <b>${{f.target_deg.toFixed(1)}}&deg;</b> <span style="color:#38bdf8;">(garis biru)</span>` : "";
  hudBox.innerHTML =
    `<b>{title}</b><br/>` +
    `Wrist Dorsi/Palmar (J6): <b>${{f.deg6.toFixed(2)}}&deg;</b>` + tgtLine +
    `<br/>Elbow (J4): <b>${{f.deg4.toFixed(1)}}&deg;</b> &bull; Forearm (J5): <b>${{f.deg5.toFixed(1)}}&deg;</b> &bull; Radial/Ulnar (J7): <b>${{f.deg7.toFixed(1)}}&deg;</b>` +
    `<br/>Stimulasi FES u(t): <b>${{(f.stim || 0).toFixed(3)}}</b>`;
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
