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

// U2-Net-p (Apache-2.0, commercial-safe) served same-origin so no CORS can block it.
// Remote mirror kept as a fallback if the local file is ever missing.
const MODEL_URLS = [
  "models/u2netp.onnx",
  "https://huggingface.co/tomjackson2023/rembg/resolve/main/u2netp.onnx?download=true",
];
const MODEL_SIZE = 320; // u2netp expects 320x320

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
  // u2net normalization: ImageNet mean/std.
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  for (let i = 0; i < size; i++) {
    float[i]            = (data[i * 4]     / 255 - mean[0]) / std[0];
    float[size + i]     = (data[i * 4 + 1] / 255 - mean[1]) / std[1];
    float[size * 2 + i] = (data[i * 4 + 2] / 255 - mean[2]) / std[2];
  }
  return new ort.Tensor("float32", float, [1, 3, MODEL_SIZE, MODEL_SIZE]);
}

// Map the 0..1 mask to alpha with a tight threshold band: clear background fully,
// keep the subject fully, and leave only a thin smooth edge (minimal halo).
function cleanAlpha(v) {
  const LOW = 0.4, HIGH = 0.6;
  if (v <= LOW) return 0;
  if (v >= HIGH) return 255;
  const t = (v - LOW) / (HIGH - LOW);
  return Math.round(t * 255);
}

// Remove isolated specks: a foreground pixel with almost no foreground neighbours
// is noise; a background pixel surrounded by foreground is a pinhole to fill.
function despeckle(alpha, n) {
  const out = alpha.slice();
  for (let y = 1; y < n - 1; y++) {
    for (let x = 1; x < n - 1; x++) {
      const i = y * n + x;
      let fg = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          if (alpha[(y + dy) * n + (x + dx)] > 127) fg++;
        }
      }
      if (alpha[i] > 127 && fg <= 1) out[i] = 0;        // lone speck -> clear
      else if (alpha[i] <= 127 && fg >= 7) out[i] = 255; // pinhole -> fill
    }
  }
  return out;
}

function maskToCanvas(maskData, w, h) {
  const n = MODEL_SIZE;
  const small = document.createElement("canvas");
  small.width = n; small.height = n;
  const sctx = small.getContext("2d");
  const imgData = sctx.createImageData(n, n);

  // u2netp output is a 0..1 probability per pixel; threshold it.
  const alpha = new Uint8ClampedArray(n * n);
  for (let i = 0; i < maskData.length; i++) alpha[i] = cleanAlpha(maskData[i]);

  const clean = despeckle(alpha, n);

  for (let i = 0; i < clean.length; i++) {
    imgData.data[i * 4] = 255;
    imgData.data[i * 4 + 1] = 255;
    imgData.data[i * 4 + 2] = 255;
    imgData.data[i * 4 + 3] = clean[i];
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

  // Reduce dark halo on partial edge pixels by un-blending toward the subject color.
  for (let i = 0; i < W * H; i++) {
    const a = frame.data[i * 4 + 3];
    if (a > 0 && a < 255) {
      const k = Math.max(a / 255, 0.35);
      for (let c = 0; c < 3; c++) {
        const idx = i * 4 + c;
        frame.data[idx] = Math.min(255, Math.round(frame.data[idx] / k));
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
