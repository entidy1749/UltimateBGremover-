// UltimateBGremover — client-side background removal.
// Uses ONNX Runtime Web + U2-Net (Apache-2.0). Nothing is uploaded.

const ORT_VERSION = "1.19.2";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

// WASM-only build: no WebGPU glue, fewer secondary imports to fail.
const ort = await import(ORT_BASE + "ort.wasm.min.mjs");

// Single-threaded, non-SIMD-threaded disabled -> loads ort-wasm-simd-threaded.* only,
// no cross-origin-isolation (SharedArrayBuffer) needed.
ort.env.wasm.wasmPaths = ORT_BASE;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

// The model is served from this site itself (same origin) so no CORS can block it.
// A remote mirror is kept as a fallback in case the local file is ever missing.
const MODEL_URLS = [
  "models/u2netp.onnx",
  "https://huggingface.co/tomjackson2023/rembg/resolve/main/u2netp.onnx?download=true",
];
const MODEL_SIZE = 320;

const els = {
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  browseBtn: document.getElementById("browseBtn"),
  status: document.getElementById("status"),
  statusText: document.getElementById("statusText"),
  result: document.getElementById("result"),
  originalImg: document.getElementById("originalImg"),
  resultImg: document.getElementById("resultImg"),
  downloadBtn: document.getElementById("downloadBtn"),
  resetBtn: document.getElementById("resetBtn"),
  aboutToggle: document.getElementById("aboutToggle"),
  about: document.getElementById("about"),
};

// About toggle (footer link reveals the about section).
if (els.aboutToggle && els.about) {
  els.aboutToggle.addEventListener("click", () => {
    const show = els.about.hidden;
    els.about.hidden = !show;
    els.aboutToggle.setAttribute("aria-expanded", String(show));
    if (show) els.about.scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

// "Made by AI" reveal button.
const aiToggle = document.getElementById("aiToggle");
const aiNote = document.getElementById("aiNote");
if (aiToggle && aiNote) {
  aiToggle.addEventListener("click", () => {
    const show = aiNote.hidden;
    aiNote.hidden = !show;
    aiToggle.setAttribute("aria-expanded", String(show));
  });
}

let session = null;
let currentObjectUrls = [];

function setStatus(text, show = true) {
  els.statusText.textContent = text;
  els.status.hidden = !show;
}

function revokeUrls() {
  currentObjectUrls.forEach((u) => URL.revokeObjectURL(u));
  currentObjectUrls = [];
}
function trackUrl(url) { currentObjectUrls.push(url); return url; }

async function fetchModel() {
  // Try each mirror in order; same-origin first so CORS can't block it.
  let lastErr;
  for (const url of MODEL_URLS) {
    try {
      const res = await fetch(url, { mode: "cors" });
      if (!res.ok) { lastErr = new Error(`HTTP ${res.status} from ${url}`); continue; }
      const buf = await res.arrayBuffer();
      if (buf.byteLength < 100000) { lastErr = new Error(`File too small from ${url}`); continue; }
      return new Uint8Array(buf);
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error("All model sources failed.");
}

async function loadModel() {
  if (session) return session;

  // Stage 1: download the model file.
  setStatus("Loading AI model (first time only)…");
  let modelBytes;
  try {
    modelBytes = await fetchModel();
  } catch (e) {
    console.error("Model download failed:", e);
    throw new Error("Could not download the AI model. Check your connection and try again.");
  }

  // Stage 2: create the inference session (this loads the WASM runtime).
  try {
    session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
  } catch (e) {
    console.error("Session create (wasm) failed:", e);
    throw new Error("The AI runtime failed to start in this browser. Try Chrome or Edge, or disable strict/shield blockers.");
  }
  return session;
}

function imageToTensor(img) {
  const canvas = document.createElement("canvas");
  canvas.width = MODEL_SIZE; canvas.height = MODEL_SIZE;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, MODEL_SIZE, MODEL_SIZE);
  const { data } = ctx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE);

  const size = MODEL_SIZE * MODEL_SIZE;
  const float = new Float32Array(size * 3);
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  for (let i = 0; i < size; i++) {
    float[i]            = (data[i * 4]     / 255 - mean[0]) / std[0];
    float[size + i]     = (data[i * 4 + 1] / 255 - mean[1]) / std[1];
    float[size * 2 + i] = (data[i * 4 + 2] / 255 - mean[2]) / std[2];
  }
  return new ort.Tensor("float32", float, [1, 3, MODEL_SIZE, MODEL_SIZE]);
}

// Sharpen the alpha edge: values well below LOW become fully transparent,
// values above HIGH become fully opaque, and the band between is a smooth ramp.
// This removes the muddy grey halo that a soft 0..1 mask leaves behind.
function sharpenAlpha(v) {
  const LOW = 0.35, HIGH = 0.65;
  if (v <= LOW) return 0;
  if (v >= HIGH) return 255;
  const t = (v - LOW) / (HIGH - LOW); // 0..1
  return Math.round(t * 255);
}

function maskToCanvas(maskData, w, h) {
  const small = document.createElement("canvas");
  small.width = MODEL_SIZE; small.height = MODEL_SIZE;
  const sctx = small.getContext("2d");
  const imgData = sctx.createImageData(MODEL_SIZE, MODEL_SIZE);

  // u2netp output is already a 0..1 probability; use it directly (no min-max stretch).
  for (let i = 0; i < maskData.length; i++) {
    const a = sharpenAlpha(maskData[i]);
    imgData.data[i * 4] = 255;
    imgData.data[i * 4 + 1] = 255;
    imgData.data[i * 4 + 2] = 255;
    imgData.data[i * 4 + 3] = a;
  }
  sctx.putImageData(imgData, 0, 0);

  const big = document.createElement("canvas");
  big.width = w; big.height = h;
  const bctx = big.getContext("2d");
  bctx.imageSmoothingEnabled = true;
  bctx.drawImage(small, 0, 0, w, h);
  return big;
}

function applyMask(img, maskCanvas) {
  const out = document.createElement("canvas");
  out.width = img.naturalWidth; out.height = img.naturalHeight;
  const ctx = out.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const maskCtx = maskCanvas.getContext("2d");
  const mask = maskCtx.getImageData(0, 0, out.width, out.height).data;
  const frame = ctx.getImageData(0, 0, out.width, out.height);
  const W = out.width, H = out.height;

  for (let i = 0; i < W * H; i++) {
    frame.data[i * 4 + 3] = mask[i * 4 + 3];
  }

  // Remove the dark fringe: on partially transparent edge pixels, "unmultiply"
  // toward the subject by nudging RGB away from the (dark) background it blended with.
  // Cheap decontamination: brighten edge pixels proportional to how transparent they are.
  for (let i = 0; i < W * H; i++) {
    const a = frame.data[i * 4 + 3];
    if (a > 0 && a < 255) {
      const k = a / 255;
      // divide stored color by alpha (reverse of alpha-over-dark) and clamp
      for (let c = 0; c < 3; c++) {
        const idx = i * 4 + c;
        frame.data[idx] = Math.min(255, Math.round(frame.data[idx] / Math.max(k, 0.25)));
      }
    }
  }

  ctx.putImageData(frame, 0, 0);
  return out;
}

async function removeBackground(file) {
  revokeUrls();
  els.result.hidden = true;

  const img = new Image();
  const srcUrl = trackUrl(URL.createObjectURL(file));
  await new Promise((res, rej) => {
    img.onload = res;
    img.onerror = () => rej(new Error("Could not read that image."));
    img.src = srcUrl;
  });

  await loadModel();
  setStatus("Removing background…");

  const input = imageToTensor(img);
  const feeds = {};
  feeds[session.inputNames[0]] = input;
  let output;
  try {
    output = await session.run(feeds);
  } catch (e) {
    console.error("Inference failed:", e);
    throw new Error("The model could not process this image. Try a different file.");
  }
  const mask = output[session.outputNames[0]].data;

  const maskCanvas = maskToCanvas(mask, img.naturalWidth, img.naturalHeight);
  const outCanvas = applyMask(img, maskCanvas);

  const blob = await new Promise((res) => outCanvas.toBlob(res, "image/png"));
  const outUrl = trackUrl(URL.createObjectURL(blob));

  els.originalImg.src = srcUrl;
  els.resultImg.src = outUrl;
  els.downloadBtn.href = outUrl;

  setStatus("", false);
  els.result.hidden = false;
  els.result.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    setStatus("Please choose a PNG, JPG or WebP image.");
    return;
  }
  try {
    await removeBackground(file);
  } catch (err) {
    console.error(err);
    setStatus(err.message || "Something went wrong. Try another image.");
  }
}

els.browseBtn.addEventListener("click", (e) => { e.stopPropagation(); els.fileInput.click(); });
els.dropzone.addEventListener("click", (e) => { if (e.target !== els.browseBtn) els.fileInput.click(); });
els.fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

["dragenter", "dragover"].forEach((ev) =>
  els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.add("dragover"); })
);
["dragleave", "drop"].forEach((ev) =>
  els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.remove("dragover"); })
);
els.dropzone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));

els.resetBtn.addEventListener("click", () => {
  revokeUrls();
  els.result.hidden = true;
  els.fileInput.value = "";
  window.scrollTo({ top: 0, behavior: "smooth" });
});
