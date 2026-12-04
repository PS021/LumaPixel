/* Enhance - AI photo upscaler. Runs Real-ESRGAN models in the browser with ONNX Runtime Web.
   No server, no uploads. Models are downloaded once and cached by the browser. */
"use strict";
const $ = (id) => document.getElementById(id);

const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const MODELS = {
  // Compact Real-ESRGAN (general-x4v3): ~5 MB, roughly 10x cheaper than the full model. Two mirrors, tried in order.
  fast: {
    mb: 5, name: "Fast model",
    urls: [
      "https://huggingface.co/TensorStack/Upscale-onnx/resolve/main/realesr-general-x4/model.onnx",
      "https://huggingface.co/OwlMaster/AllFilesRope/resolve/main/realesr-general-x4v3.onnx",
    ],
  },
  // Full Real-ESRGAN x4+: best detail, but heavy for a phone.
  best: {
    mb: 69, name: "Best-quality model",
    urls: ["https://huggingface.co/liangmu261004/real-esrgan-onnx/resolve/main/RealESRGAN_x4plus.onnx"],
  },
};
const LOOKS = { natural: { strength: 0.9, grain: 0.15 }, detail: { strength: 1.0, grain: 0.1 } };
const MAX_AI_OUT_PIXELS = 16_000_000;                 // safe canvas size on phones
const TILE_CANDIDATES = [192, 128, 64, 256, 32, 512];
const SLOW_SECONDS = 150;                             // offer a faster option above this estimate

let hasGPU = false, ortReady = false, bitmap = null, srcFile = null, srcURL = null, resultURL = null, resultBlob = null;
let sessions = {}, cancelFlag = false, abortCtl = null, busy = false;

/* ---------- tiny helpers ---------- */
const tick = () => new Promise((r) => setTimeout(r, 0));
const fmtTime = (s) => (s < 90 ? `${Math.max(1, Math.round(s))} sec` : `${Math.round(s / 60)} min`);
const esc = (t) => String(t).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
function show(...ids) {
  for (const id of ["step-pick", "step-edit", "step-run", "result", "actionbar"]) $(id).hidden = !ids.includes(id);
}
let baseBanner = "";                                   // permanent notice (e.g. no GPU)
function banner(t) { $("banner").textContent = t || ""; $("banner").hidden = !t; }
const clearErrors = () => banner(baseBanner);
function seg(id, onChange) {
  const el = $(id);
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    setSeg(id, b.dataset.v); if (onChange) onChange(b.dataset.v);
  });
}
function setSeg(id, v) {
  for (const b of $(id).children) { const on = b.dataset.v === v; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); }
}
const getSeg = (id) => $(id).querySelector(".on").dataset.v;
function stage(title, sub, frac, eta) {
  $("run-title").textContent = title; $("run-sub").textContent = sub || "";
  if (frac != null) $("bar").style.width = Math.round(Math.min(1, Math.max(0, frac)) * 100) + "%";
  $("run-eta").textContent = eta || "";
}

/* ---------- startup ---------- */
function loadScript(src) {
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = src; s.onload = res; s.onerror = () => rej(new Error("Could not load " + src));
    document.head.appendChild(s);
  });
}
async function init() {
  try { hasGPU = !!(navigator.gpu && (await navigator.gpu.requestAdapter())); } catch { hasGPU = false; }
  $("chip").classList.add(hasGPU ? "ok" : "slow");
  $("chip-text").textContent = hasGPU ? "GPU acceleration on" : "No GPU acceleration";
  if (!hasGPU) {
    baseBanner = "This browser has no WebGPU, so the AI will run on the CPU: it works, but it is slow and the output is limited to about 2K. For full speed open this page in Chrome on Android, or the latest Safari.";
    banner(baseBanner);
  }
  try {
    await loadScript(ORT_BASE + "ort.webgpu.min.js");
    ort.env.wasm.wasmPaths = ORT_BASE;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    ortReady = true;
  } catch { banner("Could not load the AI engine. Check your internet connection and reload the page."); }
}

/* ---------- photo selection ---------- */
const drop = $("drop"), fileInput = $("file");
["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) pick(e.dataTransfer.files[0]); });
fileInput.addEventListener("change", () => { if (fileInput.files[0]) pick(fileInput.files[0]); fileInput.value = ""; });
$("change").addEventListener("click", () => fileInput.click());
$("another").addEventListener("click", () => fileInput.click());
$("again").addEventListener("click", () => show("step-edit", "actionbar"));

async function decode(f) {
  try { return await createImageBitmap(f, { imageOrientation: "from-image" }); }
  catch {
    const url = URL.createObjectURL(f);
    try {
      const img = new Image(); img.src = url; await img.decode();
      return await createImageBitmap(img);
    } finally { URL.revokeObjectURL(url); }
  }
}
async function pick(f) {
  if (busy) return;
  if (!f.type.startsWith("image/")) { banner("That file is not an image. Please choose a JPG, PNG or WebP photo."); return; }
  let bmp;
  try { bmp = await decode(f); } catch { banner("Could not open that image. Try another photo."); return; }
  if (bitmap && bitmap.close) bitmap.close();
  bitmap = bmp; srcFile = f;
  if (srcURL) URL.revokeObjectURL(srcURL);
  srcURL = URL.createObjectURL(f);
  $("thumb").src = srcURL;
  $("fname").textContent = f.name || "photo";
  $("fmeta").textContent = `${bmp.width} x ${bmp.height} px  -  ${(f.size / 1048576).toFixed(1)} MB`;
  clearErrors();
  show("step-edit", "actionbar");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ---------- controls ---------- */
seg("seg-quality"); seg("seg-size");
seg("seg-look", (v) => applyLook(v));
function applyLook(v) {
  const p = LOOKS[v]; if (!p) return;
  for (const k in p) { $(k).value = p[k]; $("o-" + k).textContent = p[k].toFixed(2); }
}
["strength", "grain"].forEach((k) => {
  $(k).addEventListener("input", () => { $("o-" + k).textContent = (+$(k).value).toFixed(2); });
});
applyLook("natural");
$("cancel").addEventListener("click", () => { cancelFlag = true; if (abortCtl) abortCtl.abort(); stage("Cancelling...", "", null, ""); });

/* before / after slider: drag anywhere on the picture */
(() => {
  const cmp = $("compare"); let drag = false;
  const set = (x) => {
    const r = cmp.getBoundingClientRect();
    cmp.style.setProperty("--pos", Math.min(100, Math.max(0, ((x - r.left) / r.width) * 100)).toFixed(1) + "%");
  };
  cmp.addEventListener("pointerdown", (e) => { drag = true; cmp.setPointerCapture(e.pointerId); set(e.clientX); });
  cmp.addEventListener("pointermove", (e) => { if (drag) set(e.clientX); });
  ["pointerup", "pointercancel"].forEach((ev) => cmp.addEventListener(ev, () => { drag = false; }));
})();

/* ---------- model download (cached) ---------- */
async function fetchWithProgress(url, mb, label) {
  abortCtl = new AbortController();
  const resp = await fetch(url, { signal: abortCtl.signal });
  if (!resp.ok) throw new Error("HTTP " + resp.status);
  const total = +resp.headers.get("Content-Length") || mb * 1048576;
  const reader = resp.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    stage(label, `${(got / 1048576).toFixed(1)} of about ${(total / 1048576).toFixed(0)} MB, first time only`, 0.02 + 0.2 * Math.min(1, got / total), "");
  }
  return new Blob(chunks);
}
async function* modelSources(key) {
  const custom = $("modelfile").files[0];
  if (custom) { stage("Reading your model file...", "", 0.05, ""); yield { bytes: await custom.arrayBuffer(), url: null }; return; }
  let cache = null;
  try { cache = await caches.open("enhance-models-v2"); } catch { /* no cache available */ }
  for (const url of MODELS[key].urls) {
    try {
      const hit = cache && (await cache.match(url));
      if (hit) { yield { bytes: await hit.arrayBuffer(), url, cache }; continue; }
    } catch { /* ignore */ }
    try {
      const blob = await fetchWithProgress(url, MODELS[key].mb, `Downloading ${MODELS[key].name}...`);
      try { if (cache) await cache.put(url, new Response(blob)); } catch { /* quota */ }
      yield { bytes: await blob.arrayBuffer(), url, cache };
    } catch (e) {
      if (cancelFlag) throw new Error("Cancelled");
      console.warn("download failed", url, e);
    }
  }
}

/* ---------- ONNX session, layout + tile-size probe ---------- */
function makeRunTile(session, T, layout) {
  const inName = session.inputNames[0], outName = session.outputNames[0];
  let div = null;
  return async (planar) => {
    let data = planar;
    if (layout === "nhwc") {                       // planar RGB -> interleaved
      const p = T * T; data = new Float32Array(3 * p);
      for (let i = 0; i < p; i++) { data[3 * i] = planar[i]; data[3 * i + 1] = planar[p + i]; data[3 * i + 2] = planar[2 * p + i]; }
    }
    const dims = layout === "nhwc" ? [1, T, T, 3] : [1, 3, T, T];
    const res = await session.run({ [inName]: new ort.Tensor("float32", data, dims) });
    let out = res[outName].data;
    if (layout === "nhwc") {                       // interleaved -> planar
      const n = out.length / 3, pl = new Float32Array(out.length);
      for (let i = 0; i < n; i++) { pl[i] = out[3 * i]; pl[n + i] = out[3 * i + 1]; pl[2 * n + i] = out[3 * i + 2]; }
      out = pl;
    }
    if (div === null) {                            // some exports output 0..255 instead of 0..1
      let mx = 0; for (let i = 0; i < out.length; i += 997) if (out[i] > mx) mx = out[i];
      div = mx > 2 ? 255 : 1;
    }
    if (div === 1) return out;
    const f = new Float32Array(out.length); for (let i = 0; i < f.length; i++) f[i] = out[i] / div;
    return f;
  };
}
async function probe(session) {
  let lastErr;
  for (const layout of ["nchw", "nhwc"]) {
    for (const T of TILE_CANDIDATES) {
      try {
        const run = makeRunTile(session, T, layout);
        const zeros = new Float32Array(3 * T * T);
        const t0 = performance.now();
        const out = await run(zeros);
        let ms = performance.now() - t0;
        if (Math.round(Math.sqrt(out.length / 3) / T) !== 4) throw new Error("Model is not 4x");
        if (ms < 20000) { const t1 = performance.now(); await run(zeros); ms = performance.now() - t1; }  // 2nd run excludes shader compile
        return { T, layout, run, msPerTile: ms };
      } catch (e) { lastErr = e; }
    }
  }
  throw lastErr || new Error("The model did not accept any tile size.");
}
async function getSession(key) {
  const ck = key + (hasGPU ? ":gpu" : ":cpu") + ($("modelfile").files[0] ? ":custom" : "");
  if (sessions[ck]) return sessions[ck];
  let lastErr;
  for await (const src of modelSources(key)) {
    stage("Starting the AI engine...", "Compiling for your device, this can take a moment", 0.25, "");
    await tick();
    for (const provider of hasGPU ? ["webgpu", "wasm"] : ["wasm"]) {
      try {
        const session = await ort.InferenceSession.create(src.bytes, { executionProviders: [provider], graphOptimizationLevel: "all" });
        const p = await probe(session);
        if (provider === "wasm" && hasGPU) banner("GPU mode failed on this device, so the CPU is used. It will be slower and the output is limited.");
        return (sessions[ck] = { ...p, provider });
      } catch (e) { lastErr = e; console.warn(provider, "failed:", e); }
    }
    if (src.cache && src.url) { try { await src.cache.delete(src.url); } catch { /* ignore */ } }   // do not keep a bad file
  }
  if (cancelFlag) throw new Error("Cancelled");
  throw new Error("Could not load the AI model" + (lastErr ? ": " + (lastErr.message || lastErr) : ". Check your internet connection.") +
    " You can also pick a model file under Advanced.");
}

/* ---------- canvas helpers ---------- */
function canvasOf(w, h) { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; }
function resize(srcImg, sw, sh, w, h) {          // halve repeatedly when shrinking a lot (better quality)
  let cur = srcImg, cw = sw, ch = sh;
  while (cw / 2 >= w && ch / 2 >= h) {
    const nw = Math.max(w, Math.floor(cw / 2)), nh = Math.max(h, Math.floor(ch / 2));
    const c = canvasOf(nw, nh), x = c.getContext("2d");
    x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high"; x.drawImage(cur, 0, 0, nw, nh);
    cur = c; cw = nw; ch = nh;
  }
  const c = canvasOf(w, h), x = c.getContext("2d");
  x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high"; x.drawImage(cur, 0, 0, w, h);
  return c;
}

/* ---------- main ---------- */
$("go").addEventListener("click", enhance);

async function enhance() {
  if (!bitmap || busy) return;
  if (!ortReady) { banner("The AI engine is not loaded. Reload the page."); return; }
  busy = true; cancelFlag = false; clearErrors();
  show("step-run");
  stage("Getting ready...", "", 0.01, "");
  const notes = [];
  try {
    const key = getSeg("seg-quality");
    const m = await getSession(key);
    const gpu = m.provider === "webgpu";
    notes.push(`${MODELS[key].name} on ${gpu ? "GPU" : "CPU"}, tile ${m.T}px`);

    // time estimate, and offer a faster option when it would take long
    let size = getSeg("seg-size");
    let p = Core.plan(bitmap.width, bitmap.height, size, gpu, MAX_AI_OUT_PIXELS);
    let est = (Core.countTiles(p.aw, p.ah, m.T) * m.msPerTile) / 1000;
    if (est > SLOW_SECONDS) {
      if (key === "best" && confirm(`The Best-quality model would take about ${fmtTime(est)} on this device.\n\nOK = use the Fast model instead (much quicker)\nCancel = continue with Best`)) {
        setSeg("seg-quality", "fast"); busy = false; return await enhance();
      }
      if (size !== "2k") {
        const p2 = Core.plan(bitmap.width, bitmap.height, "2k", gpu, MAX_AI_OUT_PIXELS);
        const est2 = (Core.countTiles(p2.aw, p2.ah, m.T) * m.msPerTile) / 1000;
        if (confirm(`This would take about ${fmtTime(est)} at the chosen size.\n\nOK = make a 2K version instead (about ${fmtTime(est2)})\nCancel = keep the chosen size`)) {
          size = "2k"; setSeg("seg-size", "2k"); p = p2; est = est2;
        }
      }
    }
    if (!gpu) notes.push("Output was limited because the CPU is slow.");

    stage("Preparing your photo...", "", 0.26, "");
    await tick();
    const aiIn = resize(bitmap, bitmap.width, bitmap.height, p.aw, p.ah);
    const srcData = aiIn.getContext("2d").getImageData(0, 0, p.aw, p.ah).data;

    const t0 = performance.now();
    const out = await Core.runTiled({
      src: srcData, W: p.aw, H: p.ah, T: m.T, scale: 4, runTile: m.run,
      shouldCancel: () => cancelFlag,
      onProgress: (f, d, n) => {
        const el = (performance.now() - t0) / 1000, left = d > 0 ? (el / d) * (n - d) : est;
        stage("Enhancing your photo...", `${d} of ${n} tiles`, 0.26 + 0.64 * f, `about ${fmtTime(left)} left`);
      },
    });

    stage("Finishing...", "Resizing and adding fine grain", 0.92, "");
    await tick();
    const ow = p.aw * 4, oh = p.ah * 4;
    const aiOut = canvasOf(ow, oh);
    aiOut.getContext("2d").putImageData(new ImageData(out, ow, oh), 0, 0);
    const finalCanvas = ow === p.fw && oh === p.fh ? aiOut : resize(aiOut, ow, oh, p.fw, p.fh);
    if (p.fw > ow) notes.push("The AI result was enlarged a little more (normal resize) to reach the requested size.");
    const fctx = finalCanvas.getContext("2d");
    const img = fctx.getImageData(0, 0, p.fw, p.fh);
    const strength = +$("strength").value;
    if (strength < 0.995) {
      const plain = resize(aiIn, p.aw, p.ah, p.fw, p.fh).getContext("2d").getImageData(0, 0, p.fw, p.fh).data;
      Core.blend(img.data, plain, strength);
    }
    Core.addGrain(img.data, +$("grain").value);
    fctx.putImageData(img, 0, 0);

    const type = $("fmt").value, ext = type === "image/png" ? "png" : "jpg";
    const blob = await new Promise((r) => finalCanvas.toBlob(r, type, 0.95));
    if (!blob) throw new Error("This browser could not save an image this large. Choose the 2K size.");
    if (resultURL) URL.revokeObjectURL(resultURL);
    resultURL = URL.createObjectURL(blob); resultBlob = blob;

    const base = ((srcFile && srcFile.name) || "photo").replace(/\.[^.]+$/, "").replace(/[^\w.-]+/g, "_");
    const fname = `${base}_enhanced_${p.fw}x${p.fh}.${ext}`;
    $("compare").style.aspectRatio = `${p.fw} / ${p.fh}`;
    $("compare").style.setProperty("--pos", "50%");
    $("img-before").src = srcURL; $("img-after").src = resultURL;
    $("download").href = resultURL; $("download").download = fname;
    $("full").href = resultURL;
    $("out-info").textContent = `${p.fw} x ${p.fh} px  -  ${(blob.size / 1048576).toFixed(1)} MB  -  drag the picture to compare`;
    $("notes").innerHTML = notes.map((n) => `<li>${esc(n)}</li>`).join("");
    const file = new File([blob], fname, { type });
    $("share").hidden = !(navigator.canShare && navigator.canShare({ files: [file] }));
    $("share").onclick = () => navigator.share({ files: [file], title: "Enhanced photo" }).catch(() => {});
    show("result");
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (err) {
    console.error(err);
    show("step-edit", "actionbar");
    if (err.message !== "Cancelled" && err.name !== "AbortError") banner("Something went wrong: " + (err.message || err));
    else clearErrors();
  } finally {
    busy = false;
  }
}

init();
