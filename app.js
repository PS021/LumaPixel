/* Image Enhancer — runs 100% in the browser. No server, no uploads. */

const $ = (id) => document.getElementById(id);
const MAX_PIXELS = 7680 * 4320 * 1.01;

const PRESETS = {
  natural: { sharp: 0.4, hdr: 0.2, contrast: 1.03, sat: 1.05 },
  hdr:     { sharp: 0.6, hdr: 0.7, contrast: 1.06, sat: 1.15 },
  sharp:   { sharp: 1.2, hdr: 0.4, contrast: 1.05, sat: 1.08 },
};

// Optional AI mode (UpscalerJS + TensorFlow.js from a CDN). Experimental.
const AI_SCRIPTS = [
  "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
  "https://cdn.jsdelivr.net/npm/upscaler@1.0.0-beta.19/dist/browser/umd/upscaler.min.js",
];

let sourceImg = null;   // HTMLImageElement
let sourceURL = null;
let resultURL = null;

/* ---------- UI wiring ---------- */
const drop = $("drop"), fileInput = $("file");
drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") fileInput.click(); });
["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); });
fileInput.addEventListener("change", () => { if (fileInput.files[0]) loadFile(fileInput.files[0]); });

const sliders = { sharp: "o-sharp", hdr: "o-hdr", contrast: "o-contrast", sat: "o-sat" };
Object.keys(sliders).forEach((k) => $(k).addEventListener("input", () => { $(sliders[k]).textContent = $(k).value; }));

function applyPreset(name) {
  const p = PRESETS[name];
  for (const k in p) { $(k).value = p[k]; $(sliders[k]).textContent = p[k]; }
  document.querySelectorAll(".presets button").forEach((b) => b.classList.toggle("active", b.dataset.preset === name));
}
document.querySelectorAll(".presets button").forEach((b) => b.addEventListener("click", () => applyPreset(b.dataset.preset)));
applyPreset("hdr");

$("slider").addEventListener("input", (e) => {
  const v = e.target.value;
  $("img-after").style.clipPath = `inset(0 0 0 ${v}%)`;
  $("handle").style.left = v + "%";
});

$("go").addEventListener("click", enhance);

function setStatus(t) { $("status").textContent = t; }
const tick = () => new Promise((r) => setTimeout(r, 30));

function loadFile(file) {
  if (!file.type.startsWith("image/")) { setStatus("Please choose an image file."); return; }
  if (sourceURL) URL.revokeObjectURL(sourceURL);
  sourceURL = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    sourceImg = img;
    $("info").textContent = `${file.name} — ${img.naturalWidth}×${img.naturalHeight}`;
    $("controls").hidden = false;
    $("result").hidden = true;
    setStatus("");
  };
  img.onerror = () => setStatus("Could not read that image.");
  img.src = sourceURL;
}

/* ---------- Size planning ---------- */
function targetSize(w, h) {
  const mode = $("size").value;
  const long = Math.max(w, h);
  let scale = 1;
  if (mode === "4k") scale = 3840 / long;
  else if (mode === "8k") scale = 7680 / long;
  else if (mode.endsWith("x")) scale = parseInt(mode, 10);
  // Never shrink an already-large photo just because of the "4K" label.
  if (mode === "4k" || mode === "8k") scale = Math.max(scale, 1);
  let tw = Math.round(w * scale), th = Math.round(h * scale);
  while (tw * th > MAX_PIXELS) { tw = Math.round(tw * 0.9); th = Math.round(th * 0.9); }
  return [tw, th];
}

/* ---------- Resizing: step up by <=2x for smoother results ---------- */
function resizeSteps(src, tw, th) {
  let cur = src;
  let cw = src.naturalWidth || src.width;
  let ch = src.naturalHeight || src.height;
  while (cw < tw || ch < th) {
    const nw = Math.min(tw, Math.round(cw * 2));
    const nh = Math.min(th, Math.round(ch * 2));
    const c = document.createElement("canvas");
    c.width = nw; c.height = nh;
    const ctx = c.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(cur, 0, 0, nw, nh);
    cur = c; cw = nw; ch = nh;
  }
  if (cw !== tw || ch !== th) {
    const c = document.createElement("canvas");
    c.width = tw; c.height = th;
    const ctx = c.getContext("2d");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(cur, 0, 0, tw, th);
    cur = c;
  }
  return cur;
}

/* ---------- Optional AI 2x ---------- */
function loadScript(src) {
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = src; s.onload = res; s.onerror = () => rej(new Error("Failed to load " + src));
    document.head.appendChild(s);
  });
}
async function aiUpscale2x(img) {
  if (!window.Upscaler) for (const s of AI_SCRIPTS) await loadScript(s);
  const upscaler = new window.Upscaler();
  const out = await upscaler.upscale(img, {
    patchSize: 64, padding: 4,
    progress: (p) => setStatus(`AI upscaling… ${Math.round(p * 100)}%`),
  });
  return await new Promise((res, rej) => {
    const i = new Image();
    i.onload = () => res(i); i.onerror = rej; i.src = out;
  });
}

/* ---------- Image processing ---------- */
// Separable box blur on a single float plane (3 passes ≈ gaussian).
function blurPlane(src, w, h, r, passes = 3) {
  r = Math.max(1, Math.round(r));
  let a = Float32Array.from(src), b = new Float32Array(src.length);
  const d = 2 * r + 1;
  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < h; y++) {                       // horizontal
      const row = y * w;
      let sum = 0;
      for (let x = -r; x <= r; x++) sum += a[row + Math.min(w - 1, Math.max(0, x))];
      for (let x = 0; x < w; x++) {
        b[row + x] = sum / d;
        sum += a[row + Math.min(w - 1, x + r + 1)] - a[row + Math.max(0, x - r)];
      }
    }
    for (let x = 0; x < w; x++) {                       // vertical
      let sum = 0;
      for (let y = -r; y <= r; y++) sum += b[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (let y = 0; y < h; y++) {
        a[y * w + x] = sum / d;
        sum += b[Math.min(h - 1, y + r + 1) * w + x] - b[Math.max(0, y - r) * w + x];
      }
    }
  }
  return a;
}

async function enhanceCanvas(canvas, opts, scale) {
  const w = canvas.width, h = canvas.height;
  const ctx = canvas.getContext("2d");
  const img = ctx.getImageData(0, 0, w, h);
  const px = img.data, n = w * h;

  setStatus("Analyzing light…"); await tick();
  const Y = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4)
    Y[i] = (0.2126 * px[j] + 0.7152 * px[j + 1] + 0.0722 * px[j + 2]) / 255;

  setStatus("Sharpening detail…"); await tick();
  const fineR = Math.max(1, scale * 0.7);
  const fine = blurPlane(Y, w, h, fineR, 2);

  setStatus("Applying HDR tone mapping…"); await tick();
  const coarseR = Math.max(8, Math.max(w, h) * 0.012);
  const coarse = blurPlane(Y, w, h, coarseR, 3);

  setStatus("Rendering…"); await tick();
  const { sharp, hdr, contrast, sat } = opts;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const y = Y[i];
    const base = coarse[i];
    const toneBase = base + hdr * 0.4 * (0.5 - base);          // lift shadows, tame highlights
    const local = (y - base) * (1 + hdr);                       // local contrast
    const fineDetail = (y - fine[i]) * sharp;                   // sharpening
    const delta = toneBase + local + fineDetail - y;

    for (let c = 0; c < 3; c++) {
      let v = px[j + c] / 255 + delta;
      const lum = y + delta;
      v = lum + (v - lum) * sat;                                // saturation around luma
      v = 0.5 + (v - 0.5) * contrast;                           // contrast
      px[j + c] = v * 255;                                      // clamped array rounds & clamps
    }
  }
  ctx.putImageData(img, 0, 0);
}

/* ---------- Main ---------- */
async function enhance() {
  if (!sourceImg) return;
  const btn = $("go");
  btn.disabled = true;
  try {
    const opts = {
      sharp: +$("sharp").value, hdr: +$("hdr").value,
      contrast: +$("contrast").value, sat: +$("sat").value,
    };
    let input = sourceImg;
    if ($("method").value === "ai") {
      try {
        setStatus("Loading AI model…");
        input = await aiUpscale2x(sourceImg);
      } catch (err) {
        console.warn(err);
        setStatus("AI mode unavailable (offline or blocked) — using fast method instead.");
        await tick();
        input = sourceImg;
      }
    }
    const [tw, th] = targetSize(sourceImg.naturalWidth, sourceImg.naturalHeight);
    setStatus(`Resizing to ${tw}×${th}…`); await tick();
    const canvas = resizeSteps(input, tw, th);
    const scale = tw / sourceImg.naturalWidth;

    await enhanceCanvas(canvas, opts, scale);

    const type = $("format").value;
    const blob = await new Promise((res) => canvas.toBlob(res, type, 0.95));
    if (!blob) throw new Error("Browser could not export an image this large. Try a smaller output size.");
    if (resultURL) URL.revokeObjectURL(resultURL);
    resultURL = URL.createObjectURL(blob);

    $("img-before").src = sourceURL;
    $("img-after").src = resultURL;
    $("slider").value = 50; $("slider").dispatchEvent(new Event("input"));
    const ext = type === "image/png" ? "png" : "jpg";
    $("download").href = resultURL;
    $("download").download = `enhanced_${tw}x${th}.${ext}`;
    $("out-info").textContent = `${tw}×${th}, ${(blob.size / 1048576).toFixed(1)} MB`;
    $("result").hidden = false;
    $("result").scrollIntoView({ behavior: "smooth" });
    setStatus("Done.");
  } catch (err) {
    console.error(err);
    setStatus("Error: " + err.message);
  } finally {
    btn.disabled = false;
  }
}
