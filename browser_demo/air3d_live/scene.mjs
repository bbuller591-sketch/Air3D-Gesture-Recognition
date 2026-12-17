// Lightweight GLB animal viewer. The gesture-to-action interface is intentionally unchanged.
const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d", { alpha: false });
const DEFAULT_YAW = 0.5 + Math.PI;
const DEFAULT_PITCH = 0.24;
export const view = { yaw: DEFAULT_YAW, pitch: DEFAULT_PITCH, zoom: 1, target: 1, model: 0, material: 0, laser: null, frames: 0 };

const MODEL_DEFS = [
  { file: "./assets/models/low-poly-rabbit.glb", label: "小兔子", targetHeight: 1.9 },
  { file: "./assets/models/low-poly-fox.glb", label: "小狐狸", targetHeight: 1.9 },
  { file: "./assets/models/low-poly-panda.glb", label: "大熊猫", targetHeight: 1.75 }
];
const MATERIALS = ["原生配色", "线框模式", "法线着色"];
const meshes = [];

function componentInfo(type) {
  if (type === 5126) return { Type: Float32Array, bytes: 4, read: "getFloat32" };
  if (type === 5123) return { Type: Uint16Array, bytes: 2, read: "getUint16" };
  if (type === 5125) return { Type: Uint32Array, bytes: 4, read: "getUint32" };
  throw new Error("Unsupported glTF component type: " + type);
}

function readAccessor(doc, buffer, binOffset, accessorIndex) {
  const acc = doc.accessors[accessorIndex];
  const view = doc.bufferViews[acc.bufferView];
  const components = ({ SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 })[acc.type];
  if (!components) throw new Error("Unsupported glTF accessor type: " + acc.type);
  const info = componentInfo(acc.componentType);
  const start = binOffset + (view.byteOffset || 0) + (acc.byteOffset || 0);
  const stride = view.byteStride || components * info.bytes;
  if (stride === components * info.bytes) {
    return new info.Type(buffer, start, acc.count * components);
  }
  const dv = new DataView(buffer);
  const out = new info.Type(acc.count * components);
  for (let i = 0; i < acc.count; i++) {
    for (let c = 0; c < components; c++) {
      out[i * components + c] = dv[info.read](start + i * stride + c * info.bytes, true);
    }
  }
  return out;
}

async function loadGLB(def) {
  const response = await fetch(def.file, { cache: "force-cache" });
  if (!response.ok) throw new Error("Cannot load " + def.file + " (" + response.status + ")");
  const buffer = await response.arrayBuffer();
  const dv = new DataView(buffer);
  if (dv.getUint32(0, true) !== 0x46546c67 || dv.getUint32(4, true) !== 2) {
    throw new Error("Invalid GLB file: " + def.file);
  }
  let offset = 12, doc = null, binOffset = 0;
  while (offset + 8 <= buffer.byteLength) {
    const length = dv.getUint32(offset, true);
    const type = dv.getUint32(offset + 4, true);
    const start = offset + 8;
    if (type === 0x4e4f534a) {
      doc = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, start, length)).replace(/\0+$/g, "").trim());
    } else if (type === 0x004e4942) {
      binOffset = start;
    }
    offset = start + length;
  }
  if (!doc || !doc.meshes || !doc.meshes.length) throw new Error("GLB has no mesh: " + def.file);

  const primitive = doc.meshes[0].primitives[0];
  const positions = readAccessor(doc, buffer, binOffset, primitive.attributes.POSITION);
  const uvs = readAccessor(doc, buffer, binOffset, primitive.attributes.TEXCOORD_0);
  const indices = primitive.indices !== undefined
    ? readAccessor(doc, buffer, binOffset, primitive.indices)
    : Uint32Array.from({ length: positions.length / 3 }, (_, i) => i);

  let pixels = null, texWidth = 0, texHeight = 0;
  const imageDef = doc.images && doc.images[0];
  if (imageDef && imageDef.bufferView !== undefined) {
    const imageView = doc.bufferViews[imageDef.bufferView];
    const imageStart = binOffset + (imageView.byteOffset || 0);
    const imageBytes = new Uint8Array(buffer, imageStart, imageView.byteLength);
    const imageBlob = new Blob([imageBytes], { type: imageDef.mimeType || "image/png" });
    const imageUrl = URL.createObjectURL(imageBlob);
    const image = new Image();
    image.src = imageUrl;
    try {
      await image.decode();
      const textureCanvas = document.createElement("canvas");
      textureCanvas.width = image.naturalWidth;
      textureCanvas.height = image.naturalHeight;
      const textureContext = textureCanvas.getContext("2d", { willReadFrequently: true });
      textureContext.drawImage(image, 0, 0);
      pixels = textureContext.getImageData(0, 0, textureCanvas.width, textureCanvas.height).data;
      texWidth = textureCanvas.width;
      texHeight = textureCanvas.height;
    } finally {
      URL.revokeObjectURL(imageUrl);
    }
  }

  const vertexCount = positions.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vertexCount; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z);
  }
  const scale = def.targetHeight / Math.max(0.0001, maxY - minY);
  const vertices = new Float32Array(positions.length);
  for (let i = 0; i < vertexCount; i++) {
    vertices[i * 3] = (positions[i * 3] - (minX + maxX) * 0.5) * scale;
    // glTF is Y-up; this canvas renderer uses positive Y down.
    vertices[i * 3 + 1] = 1.4 - (positions[i * 3 + 1] - minY) * scale;
    vertices[i * 3 + 2] = (positions[i * 3 + 2] - (minZ + maxZ) * 0.5) * scale;
  }

  const faces = [];
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    let r = 205, g = 210, bl = 218;
    if (pixels && uvs) {
      const u = (uvs[a * 2] + uvs[b * 2] + uvs[c * 2]) / 3;
      const v = (uvs[a * 2 + 1] + uvs[b * 2 + 1] + uvs[c * 2 + 1]) / 3;
      const px = Math.max(0, Math.min(texWidth - 1, Math.floor(u * texWidth)));
      const py = Math.max(0, Math.min(texHeight - 1, Math.floor(v * texHeight)));
      const k = (py * texWidth + px) * 4;
      r = pixels[k]; g = pixels[k + 1]; bl = pixels[k + 2];
    }
    faces.push({ a, b, c, r, g, bl, depth: 0 });
  }
  if (!faces.length) throw new Error("GLB has no triangles: " + def.file);
  return {
    label: def.label,
    vertices,
    faces,
    drawOrder: faces.slice(),
    rx: new Float32Array(vertexCount),
    ry: new Float32Array(vertexCount),
    rz: new Float32Array(vertexCount),
    triangleCount: faces.length
  };
}

const loaded = await Promise.all(MODEL_DEFS.map(async def => {
  try {
    const mesh = await loadGLB(def);
    console.info("[Air3D] loaded", mesh.label, mesh.triangleCount, "triangles");
    return mesh;
  } catch (error) {
    console.error("[Air3D] model load failed:", def.label, error);
    return null;
  }
}));
loaded.forEach(mesh => { if (mesh) meshes.push(mesh); });
if (!meshes.length) throw new Error("动物模型加载失败，请检查 assets/models/ 下的 GLB 文件。");
const labels = meshes.map(mesh => mesh.label);

function rotatePoint(x, y, z, cy, sy, cp, sp) {
  const a = x * cy + z * sy;
  const b = z * cy - x * sy;
  return [a, y * cp - b * sp, y * sp + b * cp];
}

function project(p, w, h) {
  const k = Math.min(w, h) * 0.78 * view.zoom / (4 + p[2]);
  return [w * 0.5 + p[0] * k, h * 0.48 + p[1] * k];
}

function rgb(r, g, b) {
  return "rgb(" + Math.max(0, Math.min(255, Math.round(r))) + "," +
    Math.max(0, Math.min(255, Math.round(g))) + "," +
    Math.max(0, Math.min(255, Math.round(b))) + ")";
}

function render(now) {
  requestAnimationFrame(render);
  if (now - lastRender < 1000 / 30) return;
  lastRender = now;
  const dpr = Math.min(window.devicePixelRatio || 1, 1.25);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  view.zoom += (view.target - view.zoom) * 0.12;
  if (view.reset) {
    view.yaw += (DEFAULT_YAW - view.yaw) * 0.1;
    view.pitch += (DEFAULT_PITCH - view.pitch) * 0.1;
    if (Math.abs(view.yaw - DEFAULT_YAW) + Math.abs(view.pitch - DEFAULT_PITCH) < 0.001) view.reset = false;
  }

  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0, "#101a2a");
  bg.addColorStop(0.58, "#18283a");
  bg.addColorStop(1, "#0c1725");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);
  const glow = ctx.createRadialGradient(w * 0.5, h * 0.40, 2, w * 0.5, h * 0.40, h * 0.72);
  glow.addColorStop(0, "rgba(91,145,177,0.20)");
  glow.addColorStop(1, "rgba(24,40,58,0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, w, h);

  const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw);
  const cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
  ctx.strokeStyle = "rgba(132,174,199,0.13)";
  ctx.lineWidth = dpr;
  for (let n = -6; n <= 6; n++) {
    const x = n * 0.4;
    let p1 = project(rotatePoint(x, 1.4, -2.4, cy, sy, cp, sp), w, h);
    let p2 = project(rotatePoint(x, 1.4, 2.4, cy, sy, cp, sp), w, h);
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
    p1 = project(rotatePoint(-2.4, 1.4, n * 0.4, cy, sy, cp, sp), w, h);
    p2 = project(rotatePoint(2.4, 1.4, n * 0.4, cy, sy, cp, sp), w, h);
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
  }

  const ground = project(rotatePoint(0, 1.4, 0, cy, sy, cp, sp), w, h);
  ctx.save();
  ctx.translate(ground[0], ground[1] + 3 * dpr);
  ctx.scale(1, 0.25);
  const shadow = ctx.createRadialGradient(0, 0, 5, 0, 0, 115 * dpr * view.zoom);
  shadow.addColorStop(0, "rgba(0,0,0,0.36)");
  shadow.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = shadow;
  ctx.beginPath(); ctx.arc(0, 0, 115 * dpr * view.zoom, 0, Math.PI * 2); ctx.fill();
  ctx.restore();

  const mesh = meshes[view.model % meshes.length];
  const count = mesh.vertices.length / 3;
  for (let i = 0; i < count; i++) {
    const x = mesh.vertices[i * 3], y = mesh.vertices[i * 3 + 1], z = mesh.vertices[i * 3 + 2];
    const a = x * cy + z * sy;
    const b = z * cy - x * sy;
    mesh.rx[i] = a;
    mesh.ry[i] = y * cp - b * sp;
    mesh.rz[i] = y * sp + b * cp;
  }
  for (const face of mesh.faces) {
    face.depth = (mesh.rz[face.a] + mesh.rz[face.b] + mesh.rz[face.c]) / 3;
  }
  mesh.drawOrder.sort((a, b) => b.depth - a.depth);

  for (const face of mesh.drawOrder) {
    const ia = face.a, ib = face.b, ic = face.c;
    const ax = mesh.rx[ia], ay = mesh.ry[ia], az = mesh.rz[ia];
    const bx = mesh.rx[ib], by = mesh.ry[ib], bz = mesh.rz[ib];
    const cx = mesh.rx[ic], cyv = mesh.ry[ic], cz = mesh.rz[ic];
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cyv - ay, vz = cz - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const norm = Math.hypot(nx, ny, nz) || 1;
    const light = 0.55 + 0.45 * Math.abs((nx * 0.35 - ny * 0.72 + nz * 0.58) / norm);
    const pa = project([ax, ay, az], w, h);
    const pb = project([bx, by, bz], w, h);
    const pc = project([cx, cyv, cz], w, h);
    ctx.beginPath();
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
    ctx.lineTo(pc[0], pc[1]);
    ctx.closePath();
    if (view.material === 2) {
      ctx.fillStyle = rgb(128 + 118 * nx / norm, 128 + 118 * ny / norm, 128 + 118 * nz / norm);
      ctx.fill();
    } else if (view.material === 1) {
      ctx.strokeStyle = "rgba(219,238,248,0.72)";
      ctx.lineWidth = 0.7 * dpr;
      ctx.stroke();
    } else {
      ctx.fillStyle = rgb(face.r * light, face.g * light, face.bl * light);
      ctx.fill();
      ctx.strokeStyle = "rgba(15,25,35,0.10)";
      ctx.lineWidth = 0.45 * dpr;
      ctx.stroke();
    }
  }

  if (view.laser) {
    const [x, y] = view.laser;
    ctx.fillStyle = "#ff746d";
    ctx.shadowBlur = 16 * dpr;
    ctx.shadowColor = "#ff746d";
    ctx.beginPath(); ctx.arc(x * w, y * h, 5 * dpr, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0;
  }
  ctx.save();
  ctx.fillStyle = "rgba(224,241,250,0.68)";
  ctx.font = "600 " + (11 * dpr) + "px Inter,system-ui,sans-serif";
  ctx.fillText("AIR-3D  /  INTERACTIVE OBJECT", 18 * dpr, 25 * dpr);
  ctx.restore();

  if (view.toast && performance.now() < view.toastUntil) {
    const alpha = Math.min(1, (view.toastUntil - performance.now()) / 400);
    const pad = 12 * dpr;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.font = "600 " + (15 * dpr) + "px Inter,system-ui,sans-serif";
    const tw = ctx.measureText(view.toast).width;
    ctx.fillStyle = "rgba(20,107,118,0.94)";
    ctx.fillRect(14 * dpr, 14 * dpr, tw + pad * 2, 34 * dpr);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(view.toast, 14 * dpr + pad, 36 * dpr);
    ctx.restore();
  }
  const modelLabel = labels[view.model % labels.length] || "3D 模型";
  document.getElementById("sceneinfo").textContent =
    modelLabel + " · " + MATERIALS[view.material] + " · " + Math.round(view.zoom * 100) + "% · " + mesh.triangleCount + " 面";
  view.frames++;
}

let lastRender = 0;
export function action(id) {
  let msg = "";
  if (id === 7 || id === 8) {
    view.model = (view.model + (id === 7 ? meshes.length - 1 : 1)) % meshes.length;
    msg = (id === 7 ? "TLT 上一个模型" : "TRT 下一个模型") + " · " + labels[view.model];
  }
  if (id === 5 || id === 6) {
    view.material = (view.material + (id === 5 ? 1 : 2)) % MATERIALS.length;
    msg = (id === 5 ? "TUP 切换材质" : "TDN 切换材质") + " · " + MATERIALS[view.material];
  }
  if (id === 12) {
    view.target = Math.min(2.6, view.target * 1.28);
    msg = "ZIN 放大 · " + Math.round(view.target * 100) + "%";
  }
  if (id === 13) {
    view.target = Math.max(0.45, view.target / 1.28);
    msg = "ZOT 缩小 · " + Math.round(view.target * 100) + "%";
  }
  if (id === 9) {
    view.target = 1;
    view.reset = true;
    msg = "OP2 重置视角";
  }
  if (msg) {
    view.toast = "✓ " + msg;
    view.toastUntil = performance.now() + 1800;
  }
}

let drag = null;
canvas.onpointerdown = e => {
  view.reset = false;
  drag = [e.clientX, e.clientY];
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = e => {
  if (drag) {
    view.yaw += (e.clientX - drag[0]) * 0.008;
    view.pitch += (e.clientY - drag[1]) * 0.008;
    drag = [e.clientX, e.clientY];
  }
};
canvas.onpointerup = canvas.onpointercancel = () => { drag = null; };
canvas.onwheel = e => {
  e.preventDefault();
  view.target = Math.max(0.5, Math.min(2.5, view.target * Math.exp(-e.deltaY * 0.001)));
};
for (const button of document.querySelectorAll("[data-action]")) {
  button.onclick = () => action(Number(button.dataset.action));
}
requestAnimationFrame(render);
