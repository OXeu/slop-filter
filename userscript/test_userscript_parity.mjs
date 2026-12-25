// Verify BOTH embedded engines inside `userscript/slop-filter.user.js` (WASM SIMD128 + Pure-JS CSP Fallback)
// match Python INT8 golden vectors (`artifacts/parity_cases.json`) to < 1e-5!

import fs from "fs";
import path from "path";

const ROOT = path.resolve(import.meta.dir, "..");
const scriptSrc = fs.readFileSync(path.join(ROOT, "userscript", "slop-filter.user.js"), "utf8");
const parityCases = JSON.parse(fs.readFileSync(path.join(ROOT, "artifacts", "parity_cases.json"), "utf8"));
const userBlind = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "user_real_blind_slop.json"), "utf8"));

globalThis.__SLOP_FILTER_TEST_MODE__ = true;
new Function(scriptSrc)();
const { initEngine, gunzipBytes, b64ToBytes, WASM_GZ_B64, SFM_GZ_B64 } = globalThis.__SLOP_FILTER_EXPORTS__;

// 1. Byte-for-byte verification of our Pure-JS RFC 1952/1951 gunzip against raw artifacts
const rawWasm = fs.readFileSync(path.join(ROOT, "artifacts", "slop_filter_wasm.wasm"));
const rawSfm = fs.readFileSync(path.join(ROOT, "artifacts", "scheme3_transformer.sfm"));
const decWasm = gunzipBytes(b64ToBytes(WASM_GZ_B64));
const decSfm = gunzipBytes(b64ToBytes(SFM_GZ_B64));
if (decWasm.length !== rawWasm.length || !decWasm.every((b, i) => b === rawWasm[i])) {
  throw new Error(`Pure-JS gunzip WASM mismatch! got ${decWasm.length}, expected ${rawWasm.length}`);
}
if (decSfm.length !== rawSfm.length || !decSfm.every((b, i) => b === rawSfm[i])) {
  throw new Error(`Pure-JS gunzip SFM mismatch! got ${decSfm.length}, expected ${rawSfm.length}`);
}
console.log(`Pure-JS RFC1952/1951 gunzip: 100% byte-identical (WASM ${decWasm.length} B, SFM ${decSfm.length} B)`);

const wasmEng = await initEngine(false);
const jsEng = await initEngine(true);

console.log(`Primary engine : ${wasmEng.backend} (init ${wasmEng.loadMs.toFixed(1)} ms)`);
console.log(`Fallback engine: ${jsEng.backend} (init ${jsEng.loadMs.toFixed(1)} ms)`);

let maxDiffWasm = 0;
let maxDiffJs = 0;
let maxDiffCross = 0;

for (const c of parityCases) {
  const [pa, pb, pc] = c.expected_int8;
  const w = wasmEng.score(c.text);
  const j = jsEng.score(c.text);
  const dw = Math.max(Math.abs(w.dimA - pa), Math.abs(w.dimB - pb), Math.abs(w.combined - pc));
  const dj = Math.max(Math.abs(j.dimA - pa), Math.abs(j.dimB - pb), Math.abs(j.combined - pc));
  const dc = Math.max(Math.abs(w.dimA - j.dimA), Math.abs(w.dimB - j.dimB), Math.abs(w.combined - j.combined));
  maxDiffWasm = Math.max(maxDiffWasm, dw);
  maxDiffJs = Math.max(maxDiffJs, dj);
  maxDiffCross = Math.max(maxDiffCross, dc);
}

console.log(`MAX DIFF vs Python INT8 -> WASM: ${maxDiffWasm.toExponential(3)} | Pure-JS Fallback: ${maxDiffJs.toExponential(3)} | WASM-vs-JS: ${maxDiffCross.toExponential(3)}`);
if (maxDiffWasm > 1e-5 || maxDiffJs > 1e-5) {
  throw new Error(`Parity failed! wasm=${maxDiffWasm}, js=${maxDiffJs}`);
}

console.log("\nUser 4 real blind slop samples + short clean sanity (inside compiled userscript):");
for (const c of [...userBlind, { name: "short_zhendema", text: "真的吗" }, { name: "short_shizhendema", text: "是真的吗" }]) {
  const w = wasmEng.score(c.text);
  const j = jsEng.score(c.text);
  console.log(`  ${c.name.padEnd(30)} | WASM=${w.combined.toFixed(3)} (${w.ms.toFixed(2)}ms) | JS=${j.combined.toFixed(3)} (${j.ms.toFixed(2)}ms)`);
}
console.log("\nUSERSCRIPT DUAL-ENGINE PARITY CHECK PASSED!");
