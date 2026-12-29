// UltimateBGremover — client-side background removal.
// Uses ONNX Runtime Web + U2-Net (Apache-2.0). Nothing is uploaded.
//
// Model: u2netp (lightweight, ~4.7 MB) in ONNX format.
// Swap MODEL_URL for a self-hosted copy before launch (see README).

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";

// Self-host this file for production (Cloudflare R2). See README.
const MODEL_URL = "https://huggingface.co/tomjackson2023/rembg/resolve/main/u2netp.onnx";
const MODEL_SIZE = 320; // u2netp expects 320x320 input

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
  year: document.getElementById("year"),
};

if (els.year) els.year.textContent = new Date().getFullYear();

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

function trackUrl(url) {
  currentObjectUrls.push(url);
  return url;
}

async function loadModel() {
  if (session) return session;
  setStatus("Loading AI model (first time only)…");
  const providers = [];
  if (navigator.gpu) providers.push("webgpu");
  providers.push("wasm");
  session = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders: providers,
  });
  return session;
}

function imageToTensor(img) {
  // Resize to MODEL_SIZE, normalize to [0,1], layout NCHW.
  const canvas = document.createElement("canvas");
  canvas.width = MODEL_SIZE;
  canvas.height = MODEL_SIZE;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, MODEL_SIZE, MODEL_SIZE);
  const { data } = ctx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE);

  const size = MODEL_SIZE * MODEL_SIZE;
  const float = new Float32Array(size * 3);
  // u2net normalization: mean ~0.485/0.456/0.406, std ~0.229/0.224/0.225
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  for (let i = 0; i < size; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    float[i] = (r - mean[0]) / std[0];
    float[size + i] = (g - mean[1]) / std[1];
    float[size * 2 + i] = (b - mean[2]) / std[2];
  }
  return new ort.Tensor("float32", float, [1, 3, MODEL_SIZE, MODEL_SIZE]);
}

function maskToCanvas(maskData, w, h) {
  // maskData is MODEL_SIZE x MODEL_SIZE floats in [0,1]; stretch to w x h.
  const small = document.createElement("canvas");
  small.width = MODEL_SIZE;
  small.height = MODEL_SIZE;
  const sctx = small.getContext("2d");
  const imgData = sctx.createImageData(MODEL_SIZE, MODEL_SIZE);
  // Normalize mask to full range for crisp edges.
  let min = Infinity, max = -Infinity;
  for (const v of maskData) { if (v < min) min = v; if (v > max) max = v; }
  const range = max - min || 1;
  for (let i = 0; i < maskData.length; i++) {
    const a = Math.round(((maskData[i] - min) / range) * 255);
    imgData.data[i * 4] = 255;
    imgData.data[i * 4 + 1] = 255;
    imgData.data[i * 4 + 2] = 255;
    imgData.data[i * 4 + 3] = a;
  }
  sctx.putImageData(imgData, 0, 0);

  const big = document.createElement("canvas");
  big.width = w;
  big.height = h;
  const bctx = big.getContext("2d");
  bctx.imageSmoothingEnabled = true;
  bctx.drawImage(small, 0, 0, w, h);
  return big;
}

function applyMask(img, maskCanvas) {
  const out = document.createElement("canvas");
  out.width = img.naturalWidth;
  out.height = img.naturalHeight;
  const ctx = out.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const maskCtx = maskCanvas.getContext("2d");
  const mask = maskCtx.getImageData(0, 0, out.width, out.height).data;
  const frame = ctx.getImageData(0, 0, out.width, out.height);
  for (let i = 0; i < out.width * out.height; i++) {
    frame.data[i * 4 + 3] = mask[i * 4 + 3];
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
  const output = await session.run(feeds);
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

// Events
els.browseBtn.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("click", (e) => {
  if (e.target === els.browseBtn) return;
  els.fileInput.click();
});
els.fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

["dragenter", "dragover"].forEach((ev) =>
  els.dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((ev) =>
  els.dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
  })
);
els.dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  handleFile(file);
});

els.resetBtn.addEventListener("click", () => {
  revokeUrls();
  els.result.hidden = true;
  els.fileInput.value = "";
  document.getElementById("tool").scrollIntoView({ behavior: "smooth" });
});
