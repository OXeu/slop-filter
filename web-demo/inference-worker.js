// Dedicated Module Web Worker for zero-jank WASM Scheme 3 inference + Cache API weight caching.

const CACHE_NAME = "slop-filter-wasm-v9";
const WASM_URL = "../artifacts/slop_filter_wasm.wasm?v=9";
const SFM_URL = "../artifacts/scheme3_transformer.sfm?v=9";

let enginePromise = null;
const encoder = new TextEncoder();

async function fetchCachedBytes(url) {
  if (typeof caches !== "undefined") {
    try {
      const keys = await caches.keys();
      await Promise.all(keys.filter((k) => k !== CACHE_NAME && k.startsWith("slop-filter-wasm")).map((k) => caches.delete(k)));
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        return { bytes: new Uint8Array(await cached.arrayBuffer()), fromCache: true };
      }
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
      cache.put(url, resp.clone()).catch(() => {});
      return { bytes: new Uint8Array(await resp.arrayBuffer()), fromCache: false };
    } catch {
      // Fallback when Cache API is unavailable (e.g., restricted context)
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
  return { bytes: new Uint8Array(await resp.arrayBuffer()), fromCache: false };
}

async function initEngine(customWasmBytes = null, customSfmBytes = null) {
  const t0 = performance.now();
  const wasmRes = customWasmBytes
    ? { bytes: customWasmBytes, fromCache: false }
    : await fetchCachedBytes(WASM_URL);
  const sfmRes = customSfmBytes
    ? { bytes: customSfmBytes, fromCache: false }
    : await fetchCachedBytes(SFM_URL);

  const { instance } = await WebAssembly.instantiate(wasmRes.bytes, {});
  const ex = instance.exports;

  const modelPtr = ex.alloc(sfmRes.bytes.byteLength);
  new Uint8Array(ex.memory.buffer, modelPtr, sfmRes.bytes.byteLength).set(sfmRes.bytes);
  const rc = ex.init_model(modelPtr, sfmRes.bytes.byteLength);
  ex.dealloc(modelPtr, sfmRes.bytes.byteLength);
  if (rc !== 0) {
    throw new Error(`WASM init_model failed (code ${rc})`);
  }

  const infoPtr = ex.alloc(28);
  ex.get_model_info(infoPtr);
  const infoArr = Array.from(new Uint32Array(ex.memory.buffer, infoPtr, 7));
  ex.dealloc(infoPtr, 28);

  const outPtr = ex.alloc(16);
  const loadMs = performance.now() - t0;

  return {
    ex,
    outPtr,
    meta: {
      wasmBytes: wasmRes.bytes.byteLength,
      sfmBytes: sfmRes.bytes.byteLength,
      fromCache: wasmRes.fromCache && sfmRes.fromCache,
      loadMs,
      hashBuckets: infoArr[0],
      embedDim: infoArr[1],
      dModel: infoArr[2],
      nLayers: infoArr[3],
      nHeads: infoArr[4],
      dFf: infoArr[5],
      maxTokens: infoArr[6],
    },
  };
}

function runScore(engine, text) {
  const { ex, outPtr } = engine;
  const utf8 = encoder.encode(text);
  const t0 = performance.now();
  const len = utf8.byteLength;
  const inPtr = ex.alloc(Math.max(len, 1));
  if (len > 0) {
    new Uint8Array(ex.memory.buffer, inPtr, len).set(utf8);
  }
  const rc = ex.score_utf8(inPtr, len, outPtr);
  ex.dealloc(inPtr, Math.max(len, 1));
  const inferMs = performance.now() - t0;
  if (rc !== 0) {
    throw new Error(`score_utf8 failed (code ${rc})`);
  }
  const v = new Float32Array(ex.memory.buffer, outPtr, 4);
  return {
    dimA: v[0],
    dimB: v[1],
    combined: v[2],
    tokens: Math.round(v[3]),
    inferMs,
  };
}

self.addEventListener("message", async ({ data }) => {
  try {
    if (data.type === "init") {
      enginePromise ??= initEngine();
      const engine = await enginePromise;
      self.postMessage({ type: "ready", meta: engine.meta });
      return;
    }

    if (data.type === "infer") {
      enginePromise ??= initEngine();
      const engine = await enginePromise;
      const result = runScore(engine, data.text ?? "");
      self.postMessage({ type: "result", id: data.id, result, meta: engine.meta });
      return;
    }

    if (data.type === "benchmark") {
      enginePromise ??= initEngine();
      const engine = await enginePromise;
      const texts = data.texts || [];
      const iters = data.iters || 50;
      // Warmup
      for (const t of texts) runScore(engine, t);
      const times = [];
      const tStart = performance.now();
      for (let i = 0; i < iters; i++) {
        for (const t of texts) {
          times.push(runScore(engine, t).inferMs);
        }
      }
      const totalMs = performance.now() - tStart;
      times.sort((a, b) => a - b);
      const n = times.length;
      self.postMessage({
        type: "benchmark_result",
        stats: {
          runs: n,
          meanMs: totalMs / Math.max(n, 1),
          p50Ms: times[Math.floor(n * 0.5)] ?? 0,
          p95Ms: times[Math.floor(n * 0.95)] ?? 0,
          p99Ms: times[Math.floor(n * 0.99)] ?? 0,
        },
      });
    }
  } catch (err) {
    enginePromise = null;
    self.postMessage({ type: "error", message: err?.message || String(err) });
  }
});
