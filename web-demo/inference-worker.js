const enc = new TextEncoder();
let ex = null;
let numDims = 8;
let outPtr = 0;

self.addEventListener("message", async (ev) => {
  const { id, type, payload } = ev.data;
  try {
    if (type === "init") {
      const t0 = performance.now();
      const [wasmRes, modelRes] = await Promise.all([
        fetch(payload.wasmUrl),
        fetch(payload.modelUrl),
      ]);
      if (!wasmRes.ok) throw new Error(`HTTP ${wasmRes.status} loading WASM`);
      if (!modelRes.ok) throw new Error(`HTTP ${modelRes.status} loading model`);
      const [wasmBuf, modelBuf] = await Promise.all([
        wasmRes.arrayBuffer(),
        modelRes.arrayBuffer(),
      ]);
      const wasmMod = await WebAssembly.instantiate(wasmBuf, {});
      ex = wasmMod.instance.exports;

      const modelBytes = new Uint8Array(modelBuf);
      const mPtr = ex.alloc(modelBytes.length);
      new Uint8Array(ex.memory.buffer, mPtr, modelBytes.length).set(modelBytes);
      const rc = ex.init_model(mPtr, modelBytes.length);
      ex.dealloc(mPtr, modelBytes.length);
      if (rc !== 0) throw new Error(`init_model returned ${rc}`);

      const infoPtr = ex.alloc(10 * 4);
      ex.get_model_info(infoPtr);
      const infoArr = new Uint32Array(ex.memory.buffer, infoPtr, 10).slice();
      ex.dealloc(infoPtr, 10 * 4);
      numDims = infoArr[7];
      outPtr = ex.alloc((numDims + 1) * 4);

      self.postMessage({
        id,
        type: "init_ok",
        payload: {
          initMs: performance.now() - t0,
          wasmBytes: wasmBuf.byteLength,
          modelBytes: modelBuf.byteLength,
          info: {
            vocabSize: infoArr[0],
            dModel: infoArr[1],
            nLayers: infoArr[2],
            nHeads: infoArr[3],
            dFf: infoArr[4],
            maxSeqLen: infoArr[5],
            windowSize: infoArr[6],
            numDims,
            windowStride: infoArr[8],
            useEvGate: infoArr[9] === 1,
          },
        },
      });
    } else if (type === "score") {
      if (!ex) throw new Error("WASM engine not initialized");
      const t0 = performance.now();
      const bytes = enc.encode(payload.text || "");
      const ptr = bytes.length ? ex.alloc(bytes.length) : 0;
      if (bytes.length) new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
      const rc = ex.score_utf8(ptr, bytes.length, outPtr);
      if (ptr) ex.dealloc(ptr, bytes.length);
      if (rc !== 0) throw new Error(`score_utf8 returned ${rc}`);
      const out = new Float32Array(ex.memory.buffer, outPtr, numDims + 1);
      const scores = [];
      for (let i = 0; i < numDims; i++) scores.push(out[i]);
      self.postMessage({
        id,
        type: "score_ok",
        payload: {
          scores,
          tokLen: Math.round(out[numDims]),
          ms: performance.now() - t0,
        },
      });
    }
  } catch (err) {
    self.postMessage({ id, type: "err", error: err && err.message ? err.message : String(err) });
  }
});
