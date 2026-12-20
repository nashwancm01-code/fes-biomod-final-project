"""
Komponen Visualisasi 3D Interaktif (HTML5 Canvas murni, tanpa library 3D eksternal).
Titik-titik anatomi 3D (shoulder, elbow, wrist, palm, hand_tip) dihitung dari scratch
di Python menggunakan matriks rotasi 3x3 (`forward_kinematics_3d`), lalu diproyeksikan
secara perspektif ke kanvas HTML5 yang mendukung Play/Pause, scrubbing waktu, dan orbit kamera mouse.
"""

import json
from typing import Dict, List, Sequence


def build_arm_3d_html(
    frames_data: Sequence[Dict],
    height_px: int = 540,
    title: str = "Visualisasi 3D Lengan Atas & Pergelangan Tangan",
) -> str:
    """Menghasilkan kode HTML+JS mandiri untuk merender animasi 3D lengan di Streamlit."""
    payload_json = json.dumps(list(frames_data), separators=(",", ":"))

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: #0e1117; color: #e6edf3; }}
  .wrap {{ border: 1px solid #2b3240; border-radius: 10px; overflow: hidden; background: #131822; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 10px 14px; background: #1a2130; border-bottom: 1px solid #2b3240;
  }}
  button {{
    background: #2563eb; color: #fff; border: none; border-radius: 6px;
    padding: 6px 14px; font-weight: 600; cursor: pointer; font-size: 13px;
  }}
  button:hover {{ background: #1d4ed8; }}
  button.sec {{ background: #334155; }}
  button.sec:hover {{ background: #475569; }}
  .slider {{ flex: 1; min-width: 160px; accent-color: #38bdf8; cursor: pointer; }}
  .badge {{ font-size: 12px; color: #cbd5e1; background: #0f172a; padding: 4px 8px; border-radius: 6px; border: 1px solid #334155; }}
  select {{ background: #0f172a; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 4px 8px; font-size: 12px; }}
  .canvas-box {{ position: relative; width: 100%; height: {height_px - 60}px; cursor: grab; }}
  .canvas-box:active {{ cursor: grabbing; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  .hud {{
    position: absolute; top: 12px; left: 12px; pointer-events: none;
    background: rgba(15, 23, 42, 0.82); border: 1px solid #334155; border-radius: 8px;
    padding: 10px 12px; font-size: 12px; line-height: 1.55; backdrop-filter: blur(4px);
  }}
  .hud b {{ color: #38bdf8; }}
  .hint {{
    position: absolute; bottom: 10px; right: 12px; pointer-events: none;
    font-size: 11px; color: #94a3b8; background: rgba(15,23,42,0.7); padding: 4px 8px; border-radius: 6px;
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
    <div class="hint">Drag mouse untuk putar kamera 3D &bull; Scroll untuk zoom</div>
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
let yaw = 0.65;
let pitch = 0.35;
let zoom = 1.05;
let lastTs = null;

function resize() {{
  const rect = canvasBox.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(300, Math.floor(rect.width * dpr));
  canvas.height = Math.max(240, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener("resize", () => {{ resize(); draw(); }});

let dragging = false, lastX = 0, lastY = 0;
canvasBox.addEventListener("mousedown", e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener("mouseup", () => {{ dragging = false; }});
window.addEventListener("mousemove", e => {{
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.008;
  pitch = Math.max(-1.35, Math.min(1.35, pitch + (e.clientY - lastY) * 0.008));
  lastX = e.clientX; lastY = e.clientY;
  draw();
}});
canvasBox.addEventListener("wheel", e => {{
  e.preventDefault();
  zoom = Math.max(0.5, Math.min(2.5, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
  draw();
}}, {{ passive: false }});

playBtn.addEventListener("click", () => {{
  if (FRAMES.length <= 1) return;
  playing = !playing;
  playBtn.textContent = playing ? "Pause" : "Play";
}});
resetBtn.addEventListener("click", () => {{ yaw = 0.65; pitch = 0.35; zoom = 1.05; draw(); }});
slider.addEventListener("input", () => {{
  frameIdx = parseInt(slider.value, 10) || 0;
  draw();
}});

// Proyeksi 3D -> 2D murni (Euler kamera: Yaw di sumbu Z, Pitch di sumbu X)
function project(pt) {{
  // Center scene di sekitar siku/lengan bawah agar nyaman dilihat
  const cx = 0.14, cy = 0.0, cz = -0.22;
  const x = pt[0] - cx, y = pt[1] - cy, z = pt[2] - cz;

  const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);

  const x1 = cyaw * x - syaw * y;
  const y1 = syaw * x + cyaw * y;
  const z1 = z;

  const y2 = cp * y1 - sp * z1;
  const z2 = sp * y1 + cp * z1;

  const dist = 1.55;
  const persp = dist / Math.max(0.35, dist - y2);
  const w = canvasBox.clientWidth;
  const h = canvasBox.clientHeight;
  const scale = Math.min(w, h) * 0.85 * zoom * persp;
  return [w * 0.5 + x1 * scale, h * 0.52 - z2 * scale, y2, persp];
}}

function drawLine3D(a, b, color, width) {{
  const pa = project(a), pb = project(b);
  ctx.strokeStyle = color;
  ctx.lineWidth = width * ((pa[3] + pb[3]) * 0.5);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(pa[0], pa[1]);
  ctx.lineTo(pb[0], pb[1]);
  ctx.stroke();
}}

function drawJoint(pt, r, color, label) {{
  const p = project(pt);
  const rad = Math.max(3, r * p[3]);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(p[0], p[1], rad, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  if (label) {{
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillText(label, p[0] + rad + 5, p[1] + 4);
  }}
}}

function drawGrid() {{
  const zFloor = -0.36;
  ctx.lineWidth = 1;
  for (let g = -0.3; g <= 0.61; g += 0.1) {{
    drawLine3D([g, -0.3, zFloor], [g, 0.3, zFloor], "#1e293b", 1);
  }}
  for (let g = -0.3; g <= 0.31; g += 0.1) {{
    drawLine3D([-0.3, g, zFloor], [0.6, g, zFloor], "#1e293b", 1);
  }}
  // Sumbu koordinat di sudut lantai
  const o = [-0.25, -0.25, zFloor];
  drawLine3D(o, [-0.15, -0.25, zFloor], "#ef4444", 2); // +X
  drawLine3D(o, [-0.25, -0.15, zFloor], "#22c55e", 2); // +Y
  drawLine3D(o, [-0.25, -0.25, zFloor + 0.1], "#3b82f6", 2); // +Z
}}

function draw() {{
  if (!FRAMES.length) return;
  const f = FRAMES[Math.min(frameIdx, FRAMES.length - 1)];
  const w = canvasBox.clientWidth, h = canvasBox.clientHeight;
  ctx.clearRect(0, 0, w, h);

  // Background gradient halus
  const grad = ctx.createRadialGradient(w * 0.5, h * 0.45, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.7);
  grad.addColorStop(0, "#172033");
  grad.addColorStop(1, "#0d1118");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  drawGrid();

  // Garis bayangan vertikal dari bahu/siku/tangan ke lantai
  drawLine3D(f.elbow, [f.elbow[0], f.elbow[1], -0.36], "rgba(148,163,184,0.18)", 1);
  drawLine3D(f.wrist, [f.wrist[0], f.wrist[1], -0.36], "rgba(148,163,184,0.18)", 1);

  // Lengan atas (Shoulder -> Elbow)
  drawLine3D(f.shoulder, f.elbow, "#475569", 18);
  drawLine3D(f.shoulder, f.elbow, "#94a3b8", 8);

  // Lengan bawah (Elbow -> Wrist) - warna menyala mengikuti intensitas stimulasi FCR
  const stimGlow = Math.min(1, Math.max(0, f.stim || 0));
  const forearmColor = `rgb(${{Math.round(56 + stimGlow * 190)}}, ${{Math.round(189 - stimGlow * 70)}}, ${{Math.round(248 - stimGlow * 160)}})`;
  drawLine3D(f.elbow, f.wrist, "#1e3a5f", 14);
  drawLine3D(f.elbow, f.wrist, forearmColor, 7);

  // Telapak tangan 3D (Palm Quad)
  const pq = f.palm_quad.map(project);
  ctx.fillStyle = "rgba(245, 158, 11, 0.35)";
  ctx.strokeStyle = "#fbbf24";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(pq[0][0], pq[0][1]);
  ctx.lineTo(pq[1][0], pq[1][1]);
  ctx.lineTo(pq[2][0], pq[2][1]);
  ctx.lineTo(pq[3][0], pq[3][1]);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Garis pusat tangan (Wrist -> Hand Tip)
  drawLine3D(f.wrist, f.hand_tip, "#fbbf24", 5);

  // Titik Sendi
  drawJoint(f.shoulder, 9, "#64748b", "Shoulder");
  drawJoint(f.elbow, 8, "#38bdf8", "Elbow");
  drawJoint(f.wrist, 7, "#f59e0b", "Wrist");
  drawJoint(f.hand_tip, 4.5, "#fde68a", "Hand");

  // Update HUD & Badge
  timeBadge.textContent = `t = ${{f.t.toFixed(2)}} s`;
  slider.value = frameIdx;
  const tgtLine = (f.target_deg !== null && f.target_deg !== undefined)
    ? `<br/>Target Wrist: <b>${{f.target_deg.toFixed(1)}}&deg;</b>` : "";
  hudBox.innerHTML =
    `<b>{title}</b><br/>` +
    `Wrist Dorsi/Palmar (J6): <b>${{f.deg6.toFixed(2)}}&deg;</b>` + tgtLine +
    `<br/>Elbow (J4): <b>${{f.deg4.toFixed(1)}}&deg;</b> &bull; Forearm (J5): <b>${{f.deg5.toFixed(1)}}&deg;</b> &bull; Radial/Ulnar (J7): <b>${{f.deg7.toFixed(1)}}&deg;</b>` +
    `<br/>Stimulasi FES (u): <b>${{(f.stim || 0).toFixed(3)}}</b>`;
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
