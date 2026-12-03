/* Image Enhancer v2 — runs 100% in the browser.
   Pipeline: stepwise upscale -> edge-aware (guided-filter) split into fine detail / mid-tone / base
   -> noise-aware detail coring + limited sharpening -> halo-free clarity -> tone + levels + S-curve
   -> edge-protected chroma denoise + vibrance -> dither (no banding). */
const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const ci = (v, n) => (v < 0 ? 0 : v >= n ? n - 1 : v);
const tick = () => new Promise((r) => setTimeout(r, 0));
const MAXPX = 7680 * 4320 * 1.01, PREVIEW = 1100;

const CTRL = [
  ["smooth", "Smoothness", 1], ["detail", "Detail recovery", 1.5], ["clarity", "Clarity (HDR)", 1],
  ["light", "Shadows & highlights", 1], ["contrast", "Contrast", 1], ["color", "Vibrance", 1],
];
const PRESETS = {
  natural: { smooth: .45, detail: .5, clarity: .25, light: .3, contrast: .2, color: .15 },
  vivid:   { smooth: .5, detail: .7, clarity: .7, light: .5, contrast: .45, color: .5 },
  crisp:   { smooth: .4, detail: 1.2, clarity: .4, light: .3, contrast: .3, color: .25 },
};
const AI_SCRIPTS = [
  "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
  "https://cdn.jsdelivr.net/npm/upscaler@1.0.0-beta.19/dist/browser/umd/upscaler.min.js",
];

let src = null, srcURL = null, resultURL = null, autoOpts = null, base = null, O = {}, run = 0, timer = 0;

/* ---------- UI ---------- */
CTRL.forEach(([k, label, max]) => {
  const l = document.createElement("label");
  l.innerHTML = `<span class="top2">${label}<output id="o-${k}"></output></span><input id="${k}" type="range" min="0" max="${max}" step="0.05">`;
  $("sliders").appendChild(l);
  $(k).addEventListener("input", () => { O[k] = +$(k).value; $("o-" + k).textContent = O[k].toFixed(2); markPreset(null); schedule(); });
});
["auto", "natural", "vivid", "crisp"].forEach((n) => {
  const b = document.createElement("button");
  b.type = "button"; b.dataset.p = n; b.textContent = n === "auto" ? "Auto" : n[0].toUpperCase() + n.slice(1);
  b.onclick = () => applyPreset(n); $("presets").appendChild(b);
});
function markPreset(n) { document.querySelectorAll("#presets button").forEach((b) => b.classList.toggle("active", b.dataset.p === n)); }
function applyPreset(n) {
  O = { ...(n === "auto" ? autoOpts : PRESETS[n]) };
  CTRL.forEach(([k]) => { $(k).value = O[k]; $("o-" + k).textContent = O[k].toFixed(2); });
  markPreset(n); schedule();
}

const drop = $("drop"), fileInput = $("file");
drop.onclick = $("change").onclick = () => fileInput.click();
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") fileInput.click(); };
fileInput.onchange = () => { if (fileInput.files[0]) loadFile(fileInput.files[0]); fileInput.value = ""; };
["dragenter", "dragover"].forEach((ev) => addEventListener(ev, (e) => { e.preventDefault(); document.body.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => addEventListener(ev, (e) => { e.preventDefault(); if (ev === "drop" || !e.relatedTarget) document.body.classList.remove("over"); }));
addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) loadFile(f); });

// Before/after divider: drag anywhere on the picture or use arrow keys on the handle.
const cmp = $("compare");
function setPos(p) { p = clamp(p, 0, 100); cmp.style.setProperty("--p", p + "%"); $("handle").setAttribute("aria-valuenow", Math.round(p)); }
const move = (e) => { const r = cmp.getBoundingClientRect(); setPos(((e.clientX - r.left) / r.width) * 100); };
cmp.addEventListener("pointerdown", (e) => { cmp.setPointerCapture(e.pointerId); move(e); cmp.onpointermove = move; });
cmp.addEventListener("pointerup", () => (cmp.onpointermove = null));
$("handle").addEventListener("keydown", (e) => {
  const p = parseFloat(cmp.style.getPropertyValue("--p")) || 50;
  if (e.key === "ArrowLeft") setPos(p - 4); if (e.key === "ArrowRight") setPos(p + 4);
});
setPos(50);

const setStatus = (t) => ($("status").textContent = t);

function loadFile(file) {
  if (!file.type.startsWith("image/")) { setStatus("That file isn't an image. Choose a JPG, PNG or WebP."); return; }
  const url = URL.createObjectURL(file), img = new Image();
  img.onload = () => {
    if (srcURL) URL.revokeObjectURL(srcURL);
    src = img; srcURL = url;
    $("thumb").src = url; $("fname").textContent = file.name;
    $("finfo").textContent = `${img.naturalWidth}×${img.naturalHeight} · ${(file.size / 1048576).toFixed(1)} MB`;
    drop.hidden = true; $("editor").hidden = false; $("download").hidden = true; setStatus("");
    const a = analyze(img);
    autoOpts = a.opts;
    $("autonote").textContent = a.note;
    buildBase();
    applyPreset("auto");
    $("editor").scrollIntoView({ behavior: "smooth" });
  };
  img.onerror = () => { URL.revokeObjectURL(url); setStatus("Couldn't read that image. Try another file."); };
  img.src = url;
}

/* ---------- Auto analysis: measures noise, blur and exposure, then picks settings ---------- */
function analyze(img) {
  const k = Math.min(1, 1400 / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(8, Math.round(img.naturalWidth * k)), h = Math.max(8, Math.round(img.naturalHeight * k));
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true }); ctx.drawImage(img, 0, 0, w, h);
  const d = ctx.getImageData(0, 0, w, h).data, Y = new Float32Array(w * h);
  let mean = 0;
  for (let i = 0, j = 0; i < Y.length; i++, j += 4) { Y[i] = (0.2126 * d[j] + 0.7152 * d[j + 1] + 0.0722 * d[j + 2]) / 255; mean += Y[i]; }
  mean /= Y.length;
  let nSum = 0, lSum = 0;
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, n = Y[i - w], s = Y[i + w], e = Y[i + 1], ww = Y[i - 1];
    nSum += Math.abs(Y[i - w - 1] + Y[i - w + 1] + Y[i + w - 1] + Y[i + w + 1] - 2 * (n + s + e + ww) + 4 * Y[i]);
    lSum += Math.abs(4 * Y[i] - n - s - e - ww);
  }
  const cnt = (w - 2) * (h - 2), sigma = (nSum * Math.sqrt(Math.PI / 2)) / (6 * cnt), lap = lSum / cnt;
  const opts = {
    smooth: +clamp(0.3 + sigma * 22, 0.3, 1).toFixed(2),
    detail: +clamp(1.5 - lap * 28, 0.55, 1.5).toFixed(2),
    clarity: 0.45, light: mean < 0.38 ? 0.6 : mean > 0.65 ? 0.3 : 0.4, contrast: 0.35, color: 0.3,
  };
  const q = (v, lo, hi, a, b, c2) => (v < lo ? a : v > hi ? c2 : b);
  const note = `Auto read this photo as ${q(lap, 0.012, 0.03, "soft / blurry", "moderately sharp", "already sharp")}, ` +
    `${q(sigma, 0.008, 0.02, "clean", "slightly noisy", "noisy")}, ${q(mean, 0.38, 0.65, "dark", "well exposed", "bright")}.`;
  return { opts, note };
}

/* ---------- Sizes & resizing ---------- */
function targetSize(w, h) {
  const m = $("size").value, long = Math.max(w, h);
  let s = m === "4k" ? Math.max(3840 / long, 1) : m === "8k" ? Math.max(7680 / long, 1) : m === "1x" ? 1 : parseInt(m, 10);
  let tw = Math.round(w * s), th = Math.round(h * s);
  while (tw * th > MAXPX) { tw = Math.round(tw * 0.9); th = Math.round(th * 0.9); }
  return [tw, th];
}
function resizeSteps(s, tw, th) {
  let cur = s, cw = s.naturalWidth || s.width, ch = s.naturalHeight || s.height;
  const step = (nw, nh) => {
    const c = document.createElement("canvas"); c.width = nw; c.height = nh;
    const x = c.getContext("2d"); x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high";
    x.drawImage(cur, 0, 0, nw, nh); cur = c; cw = nw; ch = nh;
  };
  while (cw < tw || ch < th) step(Math.min(tw, Math.round(cw * 2)), Math.min(th, Math.round(ch * 2)));
  while (cw > tw * 2) step(Math.round(cw / 2), Math.round(ch / 2));   // gentle multi-step downscale
  if (cw !== tw || ch !== th) step(tw, th);
  return cur;
}

/* ---------- Edge-aware filtering ---------- */
function box(s, w, h, r) {
  const t = new Float32Array(s.length), o = new Float32Array(s.length), d = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const q = y * w; let m = 0;
    for (let x = -r; x <= r; x++) m += s[q + ci(x, w)];
    for (let x = 0; x < w; x++) { t[q + x] = m / d; m += s[q + ci(x + r + 1, w)] - s[q + ci(x - r, w)]; }
  }
  for (let x = 0; x < w; x++) {
    let m = 0;
    for (let y = -r; y <= r; y++) m += t[ci(y, h) * w + x];
    for (let y = 0; y < h; y++) { o[y * w + x] = m / d; m += t[ci(y + r + 1, h) * w + x] - t[ci(y - r, h) * w + x]; }
  }
  return o;
}
// Guided filter (self-guided): smooths flat areas, keeps edges — the key to halo-free results.
function guided(I, w, h, r, eps) {
  const n = I.length, a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = I[i] * I[i];
  const mI = box(I, w, h, r), mII = box(a, w, h, r);
  for (let i = 0; i < n; i++) { const v = mII[i] - mI[i] * mI[i], k = v / (v + eps); a[i] = k; b[i] = mI[i] * (1 - k); }
  const ma = box(a, w, h, r), mb = box(b, w, h, r);
  for (let i = 0; i < n; i++) ma[i] = ma[i] * I[i] + mb[i];
  return ma;
}
const lim = (x) => x / (1 + 3 * Math.abs(x));   // soft limiter: no harsh halos or clipped edges

async function enhanceCanvas(cv, o, step, abort) {
  const w = cv.width, h = cv.height, ctx = cv.getContext("2d", { willReadFrequently: true });
  const im = ctx.getImageData(0, 0, w, h), px = im.data, n = w * h, L = Math.max(w, h);
  const stage = async (t) => { if (step) step(t); await tick(); return !(abort && abort()); };

  const Y = new Float32Array(n), cr = new Float32Array(n), cb = new Float32Array(n), hist = new Uint32Array(256);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const r = px[j] / 255, g = px[j + 1] / 255, b = px[j + 2] / 255, y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    Y[i] = y; cr[i] = r - y; cb[i] = b - y; hist[(y * 255) | 0]++;
  }
  let lo = 0, hi = 255, acc = 0;                      // auto-levels: ignore the extreme 0.4 % each side
  while (lo < 254 && (acc += hist[lo]) < n * 0.004) lo++;
  acc = 0; while (hi > lo + 8 && (acc += hist[hi]) < n * 0.004) hi--;
  const lv0 = (lo / 255) * 0.7, lv1 = 1 - (1 - hi / 255) * 0.7;

  if (!(await stage("Cleaning noise & compression…"))) return false;
  const rf = Math.max(2, Math.round(L * 0.0015)), rm = rf * 5;
  const bf = guided(Y, w, h, rf, Math.pow(0.02 + 0.05 * o.smooth, 2));
  if (!(await stage("Analysing tones…"))) return false;
  const bm = guided(Y, w, h, rm, 0.01);
  if (!(await stage("Smoothing colour…"))) return false;
  const rc = Math.max(2, Math.round(L * 0.0012 * (0.6 + o.smooth * 1.4)));
  const crB = box(cr, w, h, rc), cbB = box(cb, w, h, rc);

  if (!(await stage("Rendering…"))) return false;
  const t2 = Math.pow(0.001 + 0.016 * o.smooth, 2), gD = 1 + 1.6 * o.detail, gM = 1 + 1.2 * o.clarity;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const y = Y[i], d = y - bf[i], mid = bf[i] - bm[i];
    const dd = d * ((d * d) / (d * d + t2));          // coring: removes low-amplitude noise, keeps real edges
    let b = clamp((bm[i] - lv0) / (lv1 - lv0), 0, 1); // levels on the base layer
    b += o.light * (0.35 * (1 - b) * (1 - b) * Math.min(1, b * 6) - 0.6 * Math.pow(Math.max(0, b - 0.6), 2));
    let v = clamp(b + lim(mid * gM) + lim(dd * gD), 0, 1);
    v += o.contrast * (v * v * (3 - 2 * v) - v);      // gentle S-curve
    const e = 1 / (1 + Math.abs(d) * 14), k = 0.85 * e; // chroma denoise, protected at edges
    let r = cr[i] + (crB[i] - cr[i]) * k, bl = cb[i] + (cbB[i] - cb[i]) * k;
    const vib = 1 + o.color * (1 - Math.min(1, (Math.abs(r) + Math.abs(bl)) * 2.2));
    r *= vib; bl *= vib;
    const R = v + r, B = v + bl, G = (v - 0.2126 * R - 0.0722 * B) / 0.7152, dith = (Math.random() - 0.5) * 0.9;
    px[j] = R * 255 + dith; px[j + 1] = G * 255 + dith; px[j + 2] = B * 255 + dith;
  }
  ctx.putImageData(im, 0, 0);
  return true;
}

/* ---------- Live preview ---------- */
function buildBase() {
  const k = PREVIEW / Math.max(src.naturalWidth, src.naturalHeight);
  const pw = Math.round(src.naturalWidth * k), ph = Math.round(src.naturalHeight * k);
  base = resizeSteps(src, pw, ph);
  for (const id of ["cv-before", "cv-after"]) { const c = $(id); c.width = pw; c.height = ph; }
  $("cv-before").getContext("2d").drawImage(base, 0, 0);
  cmp.style.aspectRatio = `${pw} / ${ph}`;
}
function schedule() { clearTimeout(timer); timer = setTimeout(preview, 120); }
async function preview() {
  if (!base) return;
  const id = ++run, c = $("cv-after");
  $("busy").classList.add("on");
  const ok = await (async () => { c.getContext("2d").drawImage(base, 0, 0); await tick(); return enhanceCanvas(c, O, null, () => id !== run); })();
  if (id === run) $("busy").classList.remove("on");
  return ok;
}

/* ---------- Optional AI 2x ---------- */
const loadScript = (s) => new Promise((res, rej) => { const e = document.createElement("script"); e.src = s; e.onload = res; e.onerror = () => rej(new Error("load failed")); document.head.appendChild(e); });
async function aiUpscale2x(img) {
  if (!window.Upscaler) for (const s of AI_SCRIPTS) await loadScript(s);
  const out = await new window.Upscaler().upscale(img, { patchSize: 64, padding: 4, progress: (p) => setStatus(`AI upscaling… ${Math.round(p * 100)}%`) });
  return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = out; });
}

/* ---------- Full-size export ---------- */
$("go").onclick = async () => {
  if (!src) return;
  const btn = $("go"); btn.disabled = true; $("download").hidden = true; ++run;
  try {
    let input = src;
    if ($("ai").checked) {
      try { setStatus("Loading AI model…"); input = await aiUpscale2x(src); }
      catch (e) { console.warn(e); setStatus("AI mode unavailable (offline or blocked) — using the standard upscaler."); await tick(); }
    }
    const [tw, th] = targetSize(src.naturalWidth, src.naturalHeight);
    setStatus(`Resizing to ${tw}×${th}…`); await tick();
    const cv = resizeSteps(input, tw, th);
    await enhanceCanvas(cv, O, setStatus);
    const type = $("format").value;
    setStatus("Encoding…"); await tick();
    const blob = await new Promise((r) => cv.toBlob(r, type, 0.95));
    if (!blob) throw new Error("Your browser couldn't export an image this large. Try a smaller output size.");
    if (resultURL) URL.revokeObjectURL(resultURL);
    resultURL = URL.createObjectURL(blob);
    const a = $("download"); a.href = resultURL; a.download = `enhanced_${tw}x${th}.${type === "image/png" ? "png" : "jpg"}`;
    a.hidden = false;
    setStatus(`Done — ${tw}×${th}, ${(blob.size / 1048576).toFixed(1)} MB.`);
  } catch (err) { console.error(err); setStatus("Error: " + err.message); }
  finally { btn.disabled = false; }
};
