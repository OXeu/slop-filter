// Verify Rust/WASM SIMD128 parity & latency against dist/model.sfm & dist/parity_cases.json.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const wasmBytes = fs.readFileSync(path.join(ROOT, "dist", "slop_filter_wasm.wasm"));
const sfmBytes = fs.readFileSync(path.join(ROOT, "dist", "model.sfm"));
const cases = JSON.parse(fs.readFileSync(path.join(ROOT, "dist", "parity_cases.json"), "utf8"));

const mod = await WebAssembly.instantiate(wasmBytes, {});
const ex = mod.instance.exports;

const mPtr = ex.alloc(sfmBytes.length);
new Uint8Array(ex.memory.buffer, mPtr, sfmBytes.length).set(sfmBytes);
assert.equal(ex.init_model(mPtr, sfmBytes.length), 0, "init_model failed");
ex.dealloc(mPtr, sfmBytes.length);

const infoPtr = ex.alloc(10 * 4);
ex.get_model_info(infoPtr);
const info = new Uint32Array(ex.memory.buffer, infoPtr, 10).slice();
ex.dealloc(infoPtr, 10 * 4);
const numDims = info[7];
const outPtr = ex.alloc((numDims + 1) * 4);
const enc = new TextEncoder();

let maxDiff = 0;
let totalMs = 0;
for (const c of cases) {
  const txtBytes = enc.encode(c.text);
  const tPtr = ex.alloc(txtBytes.length);
  new Uint8Array(ex.memory.buffer, tPtr, txtBytes.length).set(txtBytes);
  const t0 = performance.now();
  assert.equal(ex.score_utf8(tPtr, txtBytes.length, outPtr), 0);
  totalMs += performance.now() - t0;
  ex.dealloc(tPtr, txtBytes.length);

  const out = new Float32Array(ex.memory.buffer, outPtr, numDims + 1);
  assert.equal(Math.round(out[numDims]), c.token_count, `tokLen mismatch on ${c.name}`);
  for (let i = 0; i < numDims; i++) {
    const d = Math.abs(out[i] - c.scores[i]);
    if (d > maxDiff) maxDiff = d;
    assert.ok(d < 1e-4, `WASM parity fail on ${c.name} dim ${i}: diff=${d}`);
  }
}

console.log(
  `WASM SIMD128 parity PASS: ${cases.length} cases | max_abs_diff=${maxDiff.toExponential(3)} | mean=${(totalMs / cases.length).toFixed(2)}ms`
);
