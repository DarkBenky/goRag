import json
import struct
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

VECTORS_URL = "http://localhost:8087/api/vectors"
PORT = 8000

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Embedding groups</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #0b0b12; color: #e5e7eb; font: 14px/1.5 system-ui, sans-serif; }
  main { max-width: 1100px; margin: 0 auto; padding: 24px; }
  header { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
  h1 { margin: 0; font-size: 22px; }
  p { color: #9ca3af; }
  button { border: 1px solid #4c1d95; border-radius: 8px; padding: 8px 12px; background: #1e1b2e; color: #e5e7eb; cursor: pointer; }
  #wrap { position: relative; height: 70vh; background: #11111a; border: 1px solid #27272a; border-radius: 12px; overflow: hidden; }
  #map, #map3d { display: block; width: 100%; height: 100%; cursor: crosshair; }
  #map3d { display: none; }
  #tip { position: absolute; display: none; pointer-events: none; padding: 6px 8px; border-radius: 6px; background: #1e1b2e; border: 1px solid #4c1d95; color: #e5e7eb; font-size: 12px; white-space: nowrap; }
  #status { color: #9ca3af; font-size: 12px; }
  .controls { display: flex; align-items: center; gap: 12px; margin-top: 12px; color: #9ca3af; font-size: 13px; }
  .controls input { accent-color: #9333ea; }
  .legend { display: flex; align-items: center; gap: 8px; margin-top: 12px; color: #9ca3af; }
  .gradient { width: 180px; height: 8px; border-radius: 4px; background: linear-gradient(90deg, #4c1d95, #9333ea, #f97316, #ef4444); }
</style>
</head>
<body>
<main>
  <header>
    <div><h1>Embedding groups</h1><p id="status">Loading 3D view...</p></div>
    <button onclick="location.reload()">Refresh</button>
  </header>
  <div id="wrap">
    <canvas id="map"></canvas>
    <canvas id="map3d"></canvas>
    <div id="tip"></div>
  </div>
  <div class="controls">
    <label for="minCount">min embeddings per group: <span id="minCountValue">5</span></label>
    <input id="minCount" type="range" min="1" max="50" value="5">
  </div>
  <div class="legend"><span>fewer</span><div class="gradient"></div><span>more embeddings</span></div>
</main>
<script type="importmap">
{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/"}}
</script>
<script>
const groups = (__STATS__.groups || [])
  .map((g, i) => ({...g, groupIndex: i}))
  .filter(g =>
    (Number(g.count) || 0) > 0 &&
    g.bBoxMin?.length >= 2 && g.bBoxMax?.length >= 2);
const maxCount = Math.max(1, ...groups.map(g => Number(g.count) || 0));
let minCount = 5;
let applyFilter = () => draw();

const quantile = (values, q) => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * q)))];
};
const axisRange = (values) => {
  const lo = quantile(values, 0.01);
  const hi = quantile(values, 0.99);
  const pad = Math.max((hi - lo) * 0.05, 1e-3);
  return [lo - pad, hi + pad];
};
const X = groups.length ? axisRange(groups.flatMap(g => [g.centroid[0]])) : [0, 1];
const Y = groups.length ? axisRange(groups.flatMap(g => [g.centroid[1]])) : [0, 1];
const radiusFor = (count, scale) => scale * (0.004 + 0.03 * Math.sqrt(count / maxCount));

const STOPS = [[0, [76, 29, 149]], [0.35, [147, 51, 234]], [0.7, [249, 115, 22]], [1, [239, 68, 68]]];
const colorFor = (t) => {
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < STOPS.length; i++) {
    if (t <= STOPS[i][0]) {
      const [t0, a] = STOPS[i - 1], [t1, b] = STOPS[i];
      const k = (t - t0) / (t1 - t0);
      return a.map((v, j) => Math.round(v + (b[j] - v) * k));
    }
  }
  return STOPS[STOPS.length - 1][1];
};

const canvas = document.getElementById("map");
const tip = document.getElementById("tip");
const ctx = canvas.getContext("2d");
const PAD = {l: 56, r: 16, t: 14, b: 40};
let W = 0, H = 0;

const sx = x => PAD.l + (x - X[0]) / (X[1] - X[0]) * (W - PAD.l - PAD.r);
const sy = y => H - PAD.b - (y - Y[0]) / (Y[1] - Y[0]) * (H - PAD.t - PAD.b);
const ix = px => X[0] + (px - PAD.l) / (W - PAD.l - PAD.r) * (X[1] - X[0]);
const iy = py => Y[0] + (H - PAD.b - py) / (H - PAD.t - PAD.b) * (Y[1] - Y[0]);

const ticks = (lo, hi) => {
  const span = Math.max(hi - lo, 1e-6);
  const base = Math.pow(10, Math.floor(Math.log10(span / 5)));
  const mult = [1, 2, 5, 10].find(m => span / (base * m) <= 7);
  const step = base * mult;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) out.push(v);
  return out;
};

function draw() {
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#11111a";
  ctx.fillRect(0, 0, W, H);

  if (!groups.length) {
    ctx.fillStyle = "#9ca3af";
    ctx.font = "14px system-ui, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("No groups with embeddings to display", W / 2, H / 2);
    return;
  }

  ctx.font = "11px system-ui, sans-serif";
  ctx.lineWidth = 1;
  for (const v of ticks(X[0], X[1])) {
    const px = sx(v);
    ctx.strokeStyle = "#27272a";
    ctx.beginPath(); ctx.moveTo(px, PAD.t); ctx.lineTo(px, H - PAD.b); ctx.stroke();
    ctx.fillStyle = "#9ca3af"; ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText(v.toFixed(2), px, H - PAD.b + 8);
  }
  for (const v of ticks(Y[0], Y[1])) {
    const py = sy(v);
    ctx.strokeStyle = "#27272a";
    ctx.beginPath(); ctx.moveTo(PAD.l, py); ctx.lineTo(W - PAD.r, py); ctx.stroke();
    ctx.fillStyle = "#9ca3af"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(v.toFixed(2), PAD.l - 8, py);
  }

  const order = groups.filter(g => g.count >= minCount).sort((a, b) => a.count - b.count);
  const plotScale = Math.min(W - PAD.l - PAD.r, H - PAD.t - PAD.b);
  for (const g of order) {
    const cx = sx(g.centroid[0]), cy = sy(g.centroid[1]);
    const t = Math.log1p(g.count) / Math.log1p(maxCount);
    const [r, gc, b] = colorFor(t);
    const rad = Math.max(1.5, radiusFor(g.count, plotScale));
    ctx.fillStyle = `rgba(${r},${gc},${b},0.75)`;
    ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.fill();
  }

  ctx.fillStyle = "#9ca3af";
  ctx.textAlign = "center"; ctx.textBaseline = "bottom";
  ctx.fillText("PC1", PAD.l + (W - PAD.l - PAD.r) / 2, H - 6);
  ctx.save();
  ctx.translate(16, PAD.t + (H - PAD.t - PAD.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText("PC2", 0, 0);
  ctx.restore();
}

canvas.addEventListener("mousemove", (e) => {
  const rect = canvas.getBoundingClientRect();
  const px = e.clientX - rect.left, py = e.clientY - rect.top;
  let best = null;
  for (const g of groups) {
    if (g.count < minCount) continue;
    const dx = sx(g.centroid[0]) - px, dy = sy(g.centroid[1]) - py;
    const d = Math.hypot(dx, dy);
    if (d > 12) continue;
    if (!best || d < best.d) {
      best = {group: g, d};
    }
  }
  if (!best) { tip.style.display = "none"; return; }
  const g = best.group;
  tip.textContent = `group ${g.groupIndex} - ${g.count} embeddings`;
  tip.style.display = "block";
  tip.style.left = Math.min(px + 12, W - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.max(py - 30, 8) + "px";
});
canvas.addEventListener("mouseleave", () => { tip.style.display = "none"; });

function resize() {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  W = rect.width; H = rect.height;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
window.addEventListener("resize", resize);
resize();

document.getElementById("minCount").addEventListener("input", (event) => {
  minCount = Number(event.target.value) || 1;
  document.getElementById("minCountValue").textContent = minCount;
  applyFilter();
});

async function start3D() {
  const status = document.getElementById("status");
  try {
    const THREE = await import("three");
    const {OrbitControls} = await import("three/addons/controls/OrbitControls.js");
    const canvas3d = document.getElementById("map3d");
    const renderer = new THREE.WebGLRenderer({canvas: canvas3d, antialias: true});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x11111a);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.001, 1000);
    const controls = new OrbitControls(camera, canvas3d);
    controls.enableDamping = true;

    const bounds = new THREE.Box3();
    for (const g of groups) bounds.expandByPoint(new THREE.Vector3(...g.centroid));
    const center = bounds.getCenter(new THREE.Vector3());
    const radius = Math.max(bounds.getSize(new THREE.Vector3()).length() / 2, 0.001);

    const spheres = new THREE.InstancedMesh(
      new THREE.SphereGeometry(1, 12, 8),
      new THREE.MeshBasicMaterial({transparent: true, opacity: 0.85}),
      Math.max(groups.length, 1)
    );
    spheres.frustumCulled = false;
    spheres.userData.groups = [];
    scene.add(spheres);

    const matrix = new THREE.Matrix4();
    const color = new THREE.Color();
    applyFilter = () => {
      let shown = 0;
      for (const g of groups) {
        if (g.count < minCount) continue;
        const s = radius * (0.004 + 0.03 * Math.sqrt(g.count / maxCount));
        matrix.makeScale(s, s, s).setPosition(...g.centroid);
        spheres.setMatrixAt(shown, matrix);
        const [r, gc, b] = colorFor(Math.log1p(g.count) / Math.log1p(maxCount));
        spheres.setColorAt(shown, color.setRGB(r / 255, gc / 255, b / 255));
        spheres.userData.groups[shown] = g;
        shown++;
      }
      spheres.count = shown;
      spheres.instanceMatrix.needsUpdate = true;
      if (spheres.instanceColor) spheres.instanceColor.needsUpdate = true;
      status.textContent = `3D view: drag to orbit, scroll to zoom. Showing ${shown} of ${groups.length} groups.`;
    };

    controls.target.copy(center);
    camera.position.copy(center).add(new THREE.Vector3(radius * 1.4, radius, radius * 1.4));
    camera.near = radius / 1000;
    camera.far = radius * 100;
    camera.updateProjectionMatrix();
    controls.update();

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    canvas3d.addEventListener("mousemove", (event) => {
      const rect = canvas3d.getBoundingClientRect();
      pointer.set((event.clientX - rect.left) / rect.width * 2 - 1,
        -(event.clientY - rect.top) / rect.height * 2 + 1);
      raycaster.setFromCamera(pointer, camera);
      const hit = raycaster.intersectObject(spheres, false)[0];
      const tip = document.getElementById("tip");
      if (!hit) { tip.style.display = "none"; return; }
      const g = spheres.userData.groups[hit.instanceId];
      if (!g) { tip.style.display = "none"; return; }
      tip.textContent = `group ${g.groupIndex} - ${g.count} embeddings`;
      tip.style.display = "block";
      tip.style.left = Math.min(event.clientX - rect.left + 12, rect.width - tip.offsetWidth - 8) + "px";
      tip.style.top = Math.max(event.clientY - rect.top - 30, 8) + "px";
    });
    canvas3d.addEventListener("mouseleave", () => {
      document.getElementById("tip").style.display = "none";
    });

    function resize3D() {
      const rect = canvas3d.parentElement.getBoundingClientRect();
      renderer.setSize(rect.width, rect.height, false);
      camera.aspect = rect.width / rect.height;
      camera.updateProjectionMatrix();
    }
    window.addEventListener("resize", resize3D);
    resize3D();

    canvas3d.style.display = "block";
    canvas.style.display = "none";
    applyFilter();
    renderer.setAnimationLoop(() => {
      controls.update();
      renderer.render(scene, camera);
    });
  } catch (error) {
    console.error(error);
    status.textContent = `3D unavailable (${error && error.message ? error.message : error}); showing 2D view.`;
  }
}
start3D();
</script>
</body>
</html>
"""

def fetchVectors(url: str = VECTORS_URL):
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    n, dim = struct.unpack_from("<II", data, 0)
    off = 8
    counts = np.frombuffer(data, dtype="<u4", count=n, offset=off); off += 4 * n
    centroids = np.frombuffer(data, dtype="<f4", count=n * dim, offset=off).reshape(n, dim); off += 4 * n * dim
    bBoxMin = np.frombuffer(data, dtype="<f4", count=n * dim, offset=off).reshape(n, dim); off += 4 * n * dim
    bBoxMax = np.frombuffer(data, dtype="<f4", count=n * dim, offset=off).reshape(n, dim)
    return counts, centroids, bBoxMin, bBoxMax


def projectTo3D(centroids, bBoxMin, bBoxMax):
    """PCA on centroids: project points and the exact projected bbox (linear projection of a box)."""
    mean = centroids.mean(axis=0)
    centered = centroids - mean
    cov = centered.T @ centered / max(len(centroids) - 1, 1)
    _, eigenvecs = np.linalg.eigh(cov)
    basis = eigenvecs[:, -3:][:, ::-1].T.astype(np.float32)  # 3 biggest components

    projCentroids = centered @ basis.T

    projMin = np.empty((len(centroids), 3), dtype=np.float32)
    projMax = np.empty((len(centroids), 3), dtype=np.float32)
    for k in range(3):
        pk = basis[k]
        pos = pk >= 0
        shift = float(mean @ pk)
        projMin[:, k] = bBoxMin[:, pos] @ pk[pos] + bBoxMax[:, ~pos] @ pk[~pos] - shift
        projMax[:, k] = bBoxMax[:, pos] @ pk[pos] + bBoxMin[:, ~pos] @ pk[~pos] - shift
    return projCentroids, projMin, projMax


def buildStats(url: str = VECTORS_URL):
    counts, centroids, bBoxMin, bBoxMax = fetchVectors(url)
    if len(counts) == 0:
        return {"groups": []}
    projCentroids, projMin, projMax = projectTo3D(centroids, bBoxMin, bBoxMax)
    groups = []
    for i in range(len(counts)):
        groups.append({
            "count": int(counts[i]),
            "centroid": projCentroids[i].round(5).tolist(),
            "bBoxMin": projMin[i].round(5).tolist(),
            "bBoxMax": projMax[i].round(5).tolist(),
        })
    return {"groups": groups}


class StatsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        try:
            stats = buildStats()
        except Exception as exc:
            self.send_error(502, str(exc))
            return
        body = PAGE.replace("__STATS__", json.dumps(stats)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(port: int = PORT):
    server = ThreadingHTTPServer(("127.0.0.1", port), StatsHandler)
    print(f"Open http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    serve()
