/* Pure image logic (no DOM, no AI runtime) so it can be tested in Node.
   Browser: exposed as window.Core.  Node: module.exports. */
(function (root) {
  "use strict";

  /** Decide AI input size and final output size. */
  function plan(w, h, mode, hasGPU, maxAiOutPixels) {
    const srcLong = Math.max(w, h);
    const target = mode === "4k" ? 3840 : mode === "2k" ? 1920 : null;
    let aiLong = target ? Math.min(srcLong, Math.ceil(target / 4)) : srcLong;
    if (!hasGPU) aiLong = Math.min(aiLong, 512);          // CPU fallback is slow: keep it small
    const dims = (L) => [Math.max(1, Math.round((w * L) / srcLong)), Math.max(1, Math.round((h * L) / srcLong))];
    let [aw, ah] = dims(aiLong);
    while (16 * aw * ah > maxAiOutPixels && aiLong > 16) {   // output = 4x each side = 16x pixels
      aiLong = Math.floor(aiLong * 0.95);
      [aw, ah] = dims(aiLong);
    }
    const finalLong = target || aiLong * 4;
    const [fw, fh] = dims(finalLong);
    return { aw, ah, fw, fh, aiLong, finalLong, resizedAfter: 4 * aiLong !== finalLong };
  }

  /** How many model calls runTiled will make for a W x H image with tile size T. */
  function countTiles(W, H, T) {
    const core = T - 2 * Math.min(16, Math.floor(T / 4));
    return Math.ceil(W / core) * Math.ceil(H / core);
  }

  /** Seam-free tiled inference.
   *  src: RGBA Uint8ClampedArray (W x H). Every model call gets a fixed TxT patch that contains
   *  `pad` px of real context around the part we keep, and only the centre is copied out.
   *  runTile(Float32Array[3*T*T] planar RGB 0..1) -> Promise<Float32Array[3*(T*scale)^2]> 0..1 */
  async function runTiled({ src, W, H, T, scale, runTile, onProgress, shouldCancel }) {
    const pad = Math.min(16, Math.floor(T / 4));
    const core = T - 2 * pad;
    const OW = W * scale, OH = H * scale, OT = T * scale;
    const out = new Uint8ClampedArray(OW * OH * 4);
    const nx = Math.ceil(W / core), ny = Math.ceil(H / core), total = nx * ny;
    const plane = T * T;
    const input = new Float32Array(3 * plane);
    let done = 0;
    for (let cy = 0; cy < H; cy += core) {
      const y1 = Math.min(cy + core, H);
      for (let cx = 0; cx < W; cx += core) {
        if (shouldCancel && shouldCancel()) throw new Error("Cancelled");
        const x1 = Math.min(cx + core, W);
        for (let ty = 0; ty < T; ty++) {
          let sy = cy - pad + ty; sy = sy < 0 ? 0 : sy >= H ? H - 1 : sy;
          for (let tx = 0; tx < T; tx++) {
            let sx = cx - pad + tx; sx = sx < 0 ? 0 : sx >= W ? W - 1 : sx;
            const i = (sy * W + sx) * 4, o = ty * T + tx;
            input[o] = src[i] / 255; input[plane + o] = src[i + 1] / 255; input[2 * plane + o] = src[i + 2] / 255;
          }
        }
        const res = await runTile(input);
        const oplane = OT * OT;
        const rows = (y1 - cy) * scale, cols = (x1 - cx) * scale;
        for (let oy = 0; oy < rows; oy++) {
          const ro = (pad * scale + oy) * OT + pad * scale;
          let d = ((cy * scale + oy) * OW + cx * scale) * 4;
          for (let ox = 0; ox < cols; ox++, d += 4) {
            const k = ro + ox;
            out[d] = res[k] * 255; out[d + 1] = res[oplane + k] * 255; out[d + 2] = res[2 * oplane + k] * 255; out[d + 3] = 255;
          }
        }
        done++;
        if (onProgress) onProgress(done / total, done, total);
      }
    }
    return out;
  }

  /** a = plain + s * (ai - plain), in place on `ai`. */
  function blend(ai, plain, s) {
    if (s >= 0.995) return;
    for (let i = 0; i < ai.length; i += 4) {
      ai[i] = plain[i] + s * (ai[i] - plain[i]);
      ai[i + 1] = plain[i + 1] + s * (ai[i + 1] - plain[i + 1]);
      ai[i + 2] = plain[i + 2] + s * (ai[i + 2] - plain[i + 2]);
    }
  }

  /** Fine luminance-only grain (same offset on R,G,B), weaker in deep shadows / highlights. */
  function addGrain(data, amount) {
    if (amount <= 0.001) return;
    const sigma = 7 * amount;
    let s = 123456789;
    const rnd = () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return ((s >>> 0) / 4294967296); };
    for (let i = 0; i < data.length; i += 4) {
      const n = (rnd() + rnd() + rnd() - 1.5) * 2 * sigma;       // ~gaussian, std ≈ sigma
      const lum = (data[i] + data[i + 1] + data[i + 2]) / 3;
      let w = 1 - Math.abs(lum - 128) / 160; w = w < 0.25 ? 0.25 : w > 1 ? 1 : w;
      const d = n * w;
      data[i] += d; data[i + 1] += d; data[i + 2] += d;
    }
  }

  const api = { plan, countTiles, runTiled, blend, addGrain };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Core = api;
})(typeof window !== "undefined" ? window : globalThis);
