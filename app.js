/* AI Image Enhancer - runs Real-ESRGAN in your browser with ONNX Runtime Web.
   No server, no uploads. First run downloads the model once (cached afterwards). */
"use strict";
const $ = (id) => document.getElementById(id);

const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const HF = "https://huggingface.co/liangmu261004/real-esrgan-onnx/resolve/main/";
const MODELS = {
  photo: { label: "Photo (Real-ESRGAN x4+) - best quality", url: HF + "RealESRGAN_x4plus.onnx", mb: 69 },
  anime: { label: "Anime / illustration (6B, smaller)", url: HF + "RealESRGAN_x4plus_anime_6B.onnx", mb: 18 },
};
const LOOKS = {
  natural: { strength: 0.9, grain: 0.15 },   // realistic, like the original
  detail: { strength: 1.0, grain: 0.10 },    // strongest AI detail
};
const MAX_AI_OUT_PIXELS = 16_000_000;        // safe canvas size on phones
const TILE_CANDIDATES = [128, 64, 256, 32, 512];

let hasGPU = false, ortReady = false, bitmap = null, srcURL = null, resultURL = null;
let sessions = {}, cancelFlag = false;

const setStatus = (t) => { $("status").textContent = t; };
const tick = () => new Promise((r) => setTimeout(r, 0));
function banner(t) { const b = $("banner"); b.textContent = t; b.hidden = !t; }

/* ---------- startup ---------- */
function loadScript(src) {
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = src; s.onload = res; s.onerror = () => rej(new Error("Could not load " + src));
    document.head.appendChild(s);
  });
}
async function init() {
  $("model").innerHTML = Object.entries(MODELS).map(([k, m]) => `<option value="${k}">${m.label}</option>`).join("");
  try { hasGPU = !!(navigator.gpu && (await navigator.gpu.requestAdapter())); } catch { hasGPU = false; }
  $("device").textContent = hasGPU
    ? "Graphics acceleration (WebGPU): available - fast mode"
    : "Graphics acceleration (WebGPU): NOT available - slow mode, output limited";
  if (!hasGPU) banner("Your browser has no WebGPU, so the AI runs on the CPU. It still works but is slow, and the output is limited to about 2K. Use a recent Chrome (Android or desktop) or the latest Safari for full speed.");
  try {
    await loadScript(ORT_BASE + "ort.webgpu.min.js");
    ort.env.wasm.wasmPaths = ORT_BASE;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    ortReady = true;
  } catch (e) {
    banner("Could not load the AI engine (are you offline?). Reload the page when connected.");
  }
}

/* ---------- file selection ---------- */
const drop = $("drop"), fileInput = $("file");
drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") fileInput.click(); });
["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) pick(e.dataTransfer.files[0]); });
fileInput.addEventListener("change", () => { if (fileInput.files[0]) pick(fileInput.files[0]); });

async function pick(f) {
  if (!f.type.startsWith("image/")) { setStatus("Please choose an image file."); return; }
  try {
    bitmap = await createImageBitmap(f, { imageOrientation: "from-image" });
  } catch { setStatus("Could not read that image."); return; }
  if (srcURL) URL.revokeObjectURL(srcURL);
  srcURL = URL.createObjectURL(f);
  $("info").textContent = `${f.name} - ${bitmap.width}x${bitmap.height}`;
  $("controls").hidden = false; $("result").hidden = true; setStatus("");
}

$("slider").addEventListener("input", (e) => {
  $("img-after").style.clipPath = `inset(0 0 0 ${e.target.value}%)`;
  $("handle").style.left = e.target.value + "%";
});
["strength", "grain"].forEach((k) => {
  const upd = () => { $("o-" + k).textContent = (+$(k).value).toFixed(2); };
  $(k).addEventListener("input", () => { upd(); $("look").value = "custom"; }); upd();
});
$("look").addEventListener("change", () => {
  const p = LOOKS[$("look").value]; if (!p) return;
  for (const k in p) { $(k).value = p[k]; $("o-" + k).textContent = p[k].toFixed(2); }
});
$("look").dispatchEvent(new Event("change"));
$("cancel").addEventListener("click", () => { cancelFlag = true; setStatus("Cancelling..."); });

/* ---------- model download (cached) ---------- */
async function getModelBytes(key) {
  const custom = $("modelfile").files[0];
  if (custom) { setStatus("Reading your model file..."); return await custom.arrayBuffer(); }
  const url = MODELS[key].url;
  let cache = null;
  try { cache = await caches.open("ai-enhancer-models-v1"); const hit = await cache.match(url); if (hit) return await hit.arrayBuffer(); } catch { /* cache unavailable */ }
  setStatus(`Downloading AI model (about ${MODELS[key].mb} MB, first time only)...`);
  let resp;
  try { resp = await fetch(url); } catch (e) { throw new Error("Model download failed (network or blocked). You can download it manually and use 'Advanced: load model file'."); }
  if (!resp.ok) throw new Error("Model download failed: HTTP " + resp.status);
  const total = +resp.headers.get("Content-Length") || MODELS[key].mb * 1048576;
  const reader = resp.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    $("bar").value = Math.min(0.99, got / total);
    setStatus(`Downloading AI model... ${Math.round((got / total) * 100)}%`);
  }
  const blob = new Blob(chunks);
  try { if (cache) await cache.put(url, new Response(blob)); } catch { /* ignore quota errors */ }
  return await blob.arrayBuffer();
}

/* ---------- session + tile-size probe ---------- */
function makeRunTile(session, T, scale) {
  const inName = session.inputNames[0], outName = session.outputNames[0];
  let rangeChecked = false, div = 1;
  return async (input) => {
    const t = new ort.Tensor("float32", input, [1, 3, T, T]);
    const res = await session.run({ [inName]: t });
    const o = res[outName];
    const data = o.data;
    if (!rangeChecked) {                 // some exports output 0..255 instead of 0..1
      let mx = 0; for (let i = 0; i < data.length; i += 997) if (data[i] > mx) mx = data[i];
      div = mx > 2 ? 255 : 1; rangeChecked = true;
    }
    if (div === 1) return data;
    const f = new Float32Array(data.length); for (let i = 0; i < f.length; i++) f[i] = data[i] / div;
    return f;
  };
}
async function createSession(bytes, provider) {
  return await ort.InferenceSession.create(bytes, { executionProviders: [provider], graphOptimizationLevel: "all" });
}
async function probe(session) {
  let lastErr;
  for (const T of TILE_CANDIDATES) {
    try {
      const zeros = new Float32Array(3 * T * T);
      const res = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", zeros, [1, 3, T, T]) });
      const o = res[session.outputNames[0]];
      const scale = Math.round(o.dims[2] / T);
      if (scale !== 4) throw new Error("Unsupported model: expected 4x output, got " + scale + "x.");
      return { T, scale };
    } catch (e) { lastErr = e; }
  }
  throw lastErr || new Error("Model did not accept any tile size.");
}
async function getSession(key) {
  const cacheKey = key + (hasGPU ? ":gpu" : ":cpu");
  if (sessions[cacheKey]) return sessions[cacheKey];
  const bytes = await getModelBytes(key);
  setStatus("Starting AI engine...");
  await tick();
  const order = hasGPU ? ["webgpu", "wasm"] : ["wasm"];
  let lastErr;
  for (const provider of order) {
    try {
      const session = await createSession(bytes, provider);
      const { T, scale } = await probe(session);
      if (provider === "wasm" && hasGPU) banner("WebGPU failed on this device, so the CPU is used instead. It will be slow; output is limited.");
      return (sessions[cacheKey] = { session, T, scale, provider });
    } catch (e) { lastErr = e; console.warn(provider, "failed:", e); }
  }
  throw new Error("Could not start the AI model: " + (lastErr && lastErr.message ? lastErr.message : lastErr));
}

/* ---------- canvas helpers ---------- */
function canvasOf(w, h) { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; }
function resize(srcImg, sw, sh, w, h) {      // halve repeatedly when shrinking a lot (better quality)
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
$("go").addEventListener("click", async () => {
  if (!bitmap) return;
  if (!ortReady) { setStatus("AI engine not loaded. Reload the page."); return; }
  cancelFlag = false;
  $("go").disabled = true; $("cancel").hidden = false; $("result").hidden = true;
  $("bar").hidden = false; $("bar").value = 0;
  const notes = [];
  try {
    const key = $("model").value;
    const { session, T, scale, provider } = await getSession(key);
    notes.push(`AI engine: ${provider === "webgpu" ? "WebGPU (graphics chip)" : "CPU"}, tile ${T}px`);

    const p = Core.plan(bitmap.width, bitmap.height, $("size").value, provider === "webgpu", MAX_AI_OUT_PIXELS);
    if (p.aw === bitmap.width && p.ah === bitmap.height && p.resizedAfter && p.finalLong > p.aiLong * scale) {
      notes.push("The photo is small, so the AI result was enlarged a little more to reach the requested size.");
    }
    if (!hasGPU || provider !== "webgpu") notes.push("Output was limited because the CPU is slow.");

    setStatus("Preparing image...");
    await tick();
    const aiIn = resize(bitmap, bitmap.width, bitmap.height, p.aw, p.ah);
    const srcData = aiIn.getContext("2d").getImageData(0, 0, p.aw, p.ah).data;

    const t0 = performance.now();
    const runTile = makeRunTile(session, T, scale);
    const out = await Core.runTiled({
      src: srcData, W: p.aw, H: p.ah, T, scale, runTile,
      shouldCancel: () => cancelFlag,
      onProgress: (f, d, n) => {
        $("bar").value = f;
        const el = (performance.now() - t0) / 1000, eta = d > 0 ? Math.round((el / d) * (n - d)) : 0;
        setStatus(`AI enhancing... ${Math.round(f * 100)}%  (${d}/${n} tiles, about ${eta}s left)`);
      },
    });

    setStatus("Finishing...");
    await tick();
    const ow = p.aw * scale, oh = p.ah * scale;
    const aiOut = canvasOf(ow, oh);
    aiOut.getContext("2d").putImageData(new ImageData(out, ow, oh), 0, 0);
    const finalCanvas = (ow === p.fw && oh === p.fh) ? aiOut : resize(aiOut, ow, oh, p.fw, p.fh);
    const fctx = finalCanvas.getContext("2d");
    const img = fctx.getImageData(0, 0, p.fw, p.fh);

    const strength = +$("strength").value;
    if (strength < 0.995) {
      const plain = resize(aiIn, p.aw, p.ah, p.fw, p.fh).getContext("2d").getImageData(0, 0, p.fw, p.fh).data;
      Core.blend(img.data, plain, strength);
    }
    Core.addGrain(img.data, +$("grain").value);
    fctx.putImageData(img, 0, 0);

    const type = $("fmt").value;
    const blob = await new Promise((r) => finalCanvas.toBlob(r, type, 0.95));
    if (!blob) throw new Error("This browser could not save an image this large. Try the 2K size.");
    if (resultURL) URL.revokeObjectURL(resultURL);
    resultURL = URL.createObjectURL(blob);
    $("img-before").src = srcURL; $("img-after").src = resultURL;
    $("slider").value = 50; $("slider").dispatchEvent(new Event("input"));
    $("download").href = resultURL;
    $("download").download = `enhanced_${p.fw}x${p.fh}.${type === "image/png" ? "png" : "jpg"}`;
    $("full").href = resultURL;
    $("out-info").textContent = `Result: ${p.fw}x${p.fh}, ${(blob.size / 1048576).toFixed(1)} MB`;
    $("notes").innerHTML = notes.map((n) => `<li>${n.replace(/</g, "&lt;")}</li>`).join("");
    $("result").hidden = false; $("result").scrollIntoView({ behavior: "smooth" });
    setStatus("Done.");
  } catch (err) {
    console.error(err);
    setStatus(err.message === "Cancelled" ? "Cancelled." : "Error: " + (err.message || err));
  } finally {
    $("go").disabled = false; $("cancel").hidden = true; $("bar").hidden = true;
  }
});

init();
