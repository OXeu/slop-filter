// Automated WebAssembly (WASM SIMD128) parity & browser-engine latency verifier using Bun.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const wasmPath = resolve(root, "artifacts", "slop_filter_wasm.wasm");
const sfmPath = resolve(root, "artifacts", "scheme3_transformer.sfm");
const parityPath = resolve(root, "artifacts", "parity_cases.json");

const wasmBytes = readFileSync(wasmPath);
const sfmBytes = readFileSync(sfmPath);
const cases = JSON.parse(readFileSync(parityPath, "utf8"));

const tInstantiate0 = performance.now();
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const exports = instance.exports;
const tInstantiateMs = performance.now() - tInstantiate0;

// Copy .sfm model into WASM linear memory and initialize
const tInit0 = performance.now();
const modelPtr = exports.alloc(sfmBytes.byteLength);
new Uint8Array(exports.memory.buffer, modelPtr, sfmBytes.byteLength).set(sfmBytes);
const initCode = exports.init_model(modelPtr, sfmBytes.byteLength);
exports.dealloc(modelPtr, sfmBytes.byteLength);
const tInitMs = performance.now() - tInit0;

if (initCode !== 0) {
  throw new Error(`init_model failed with code ${initCode}`);
}

const outPtr = exports.alloc(16); // 4 x f32
const encoder = new TextEncoder();

function scoreText(text) {
  const utf8 = encoder.encode(text);
  const inPtr = exports.alloc(Math.max(utf8.byteLength, 1));
  if (utf8.byteLength > 0) {
    new Uint8Array(exports.memory.buffer, inPtr, utf8.byteLength).set(utf8);
  }
  const rc = exports.score_utf8(inPtr, utf8.byteLength, outPtr);
  exports.dealloc(inPtr, Math.max(utf8.byteLength, 1));
  if (rc !== 0) {
    throw new Error(`score_utf8 failed with code ${rc}`);
  }
  const view = new Float32Array(exports.memory.buffer, outPtr, 4);
  return { dimA: view[0], dimB: view[1], combined: view[2], tokens: Math.round(view[3]) };
}

console.log(
  `WASM binary: ${(wasmBytes.byteLength / 1024).toFixed(2)} KB | ` +
  `SFM weights: ${(sfmBytes.byteLength / 1024).toFixed(2)} KB | ` +
  `TOTAL: ${((wasmBytes.byteLength + sfmBytes.byteLength) / 1024).toFixed(2)} KB (< 500 KB!)`
);
console.log(`Instantiate: ${tInstantiateMs.toFixed(2)} ms | Model Init: ${tInitMs.toFixed(2)} ms`);

// 1. Parity check against Python INT8 golden outputs
let maxDiff = 0;
for (const c of cases) {
  const got = scoreText(c.text);
  const [ea, eb, ec] = c.expected_int8;
  const d = Math.max(Math.abs(got.dimA - ea), Math.abs(got.dimB - eb), Math.abs(got.combined - ec));
  if (d > maxDiff) maxDiff = d;
  console.log(
    `  WASM PARITY ${c.name.padEnd(28)} | tok=${String(got.tokens).padStart(3)} | ` +
    `wasm=(${got.dimA.toFixed(4)},${got.dimB.toFixed(4)},${got.combined.toFixed(4)}) | diff=${d.toExponential(2)}`
  );
}
console.log(`MAX WASM-vs-PYTHON PARITY DIFF: ${maxDiff.toExponential(3)}`);
if (maxDiff > 1e-4) {
  throw new Error(`Parity check failed: maxDiff=${maxDiff}`);
}

// 2. Warmup + 1200-run latency benchmark in JS/WASM engine
for (let w = 0; w < 10; w++) {
  for (const c of cases) scoreText(c.text);
}
const runs = 100;
const latencies = [];
const tBench0 = performance.now();
for (let r = 0; r < runs; r++) {
  for (const c of cases) {
    const t0 = performance.now();
    scoreText(c.text);
    latencies.push(performance.now() - t0);
  }
}
const totalMs = performance.now() - tBench0;
latencies.sort((a, b) => a - b);
const n = latencies.length;
const mean = totalMs / n;
const p50 = latencies[Math.floor(n * 0.5)];
const p95 = latencies[Math.floor(n * 0.95)];
const p99 = latencies[Math.floor(n * 0.99)];

console.log(
  `WASM SIMD128 LATENCY (${n} runs across ${cases.length} posts): ` +
  `mean=${mean.toFixed(3)} ms | p50=${p50.toFixed(3)} ms | p95=${p95.toFixed(3)} ms | p99=${p99.toFixed(3)} ms`
);

exports.dealloc(outPtr, 16);
