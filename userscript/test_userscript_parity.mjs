// Verify Userscript Pure-JS gunzip, chunked GM_xmlhttpRequest cache + SHA-256 verification,
// tokenizer exact ID parity, and Pure-JS SFM inference parity against dist/model.sfm.

import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const sfmPath = path.join(ROOT, "dist", "model.sfm");
const wasmPath = path.join(ROOT, "dist", "slop_filter_wasm.wasm");
const casesPath = path.join(ROOT, "dist", "parity_cases.json");

// Load userscript in headless test mode (typeof window === "undefined")
const scriptSrc = fs.readFileSync(path.join(ROOT, "userscript", "slop-filter.user.js"), "utf8");
new Function(scriptSrc)();
const T = globalThis.__SLOP_FILTER_TEST__;
assert.ok(T, "userscript test hook missing");

// 1. Gunzip round-trip test
const samplePayload = new Uint8Array(zlib.gzipSync(Buffer.from("hello slop-filter 你好世界!").subarray(0)));
const inflated = Buffer.from(T.gunzipBytes(samplePayload)).toString("utf8");
assert.equal(inflated, "hello slop-filter 你好世界!");

// 2. Policy score monotonicity & hashText determinism sanity
assert.ok(T.computePolicyScore([0.9, 0, 0, 0, 0, 0, 0, 0]) > T.computePolicyScore([0.9, 0, 0, 0, 0.9, 0, 0, 0]));
assert.equal(typeof T.hashText, "function");
assert.equal(T.hashText("hello 你好"), T.hashText("hello 你好"));
assert.notEqual(T.hashText("hello 你好"), T.hashText("hello 你好!"));
assert.equal(T.hashText("test").length, 16);

// 3. Chunked GM_xmlhttpRequest + GM_setValue cache + SHA-256 verification test
const sfmRaw = fs.readFileSync(sfmPath);
const wasmRaw = fs.readFileSync(wasmPath);
const sfmGz = zlib.gzipSync(sfmRaw, { level: 9 });
const wasmGz = zlib.gzipSync(wasmRaw, { level: 9 });
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");

const manifest = {
  version: "1.0.0-test",
  model: { file: "model.sfm.gz", gz_sha256: sha(sfmGz) },
  wasm: { file: "slop_filter_wasm.wasm.gz", gz_sha256: sha(wasmGz) },
};
const store = new Map();
let xhrCalls = 0;
const progressPhases = [];
const mockGm = {
  gmGet: (k, d) => (store.has(k) ? store.get(k) : d),
  gmSet: (k, v) => store.set(k, v),
  gmDel: (k) => store.delete(k),
  gmXhr: ({ url, responseType, onload, onerror, onprogress }) => {
    xhrCalls++;
    if (url.endsWith("manifest.json")) return onload({ status: 200, response: JSON.stringify(manifest) });
    if (url.endsWith("model.sfm.gz")) {
      if (onprogress) onprogress({ lengthComputable: true, loaded: Math.floor(sfmGz.length / 2), total: sfmGz.length });
      return onload({ status: 200, response: sfmGz.buffer.slice(sfmGz.byteOffset, sfmGz.byteOffset + sfmGz.byteLength) });
    }
    if (url.endsWith("slop_filter_wasm.wasm.gz")) {
      if (onprogress) onprogress({ lengthComputable: true, loaded: wasmGz.length, total: wasmGz.length });
      return onload({ status: 200, response: wasmGz.buffer.slice(wasmGz.byteOffset, wasmGz.byteOffset + wasmGz.byteLength) });
    }
    return onerror();
  },
  onProgress: (evt) => progressPhases.push(evt.phase),
};

const first = await T.loadReleaseArtifacts("http://127.0.0.1:8765/dist/release/manifest.json", mockGm);
assert.equal(first.source, "network");
assert.equal(xhrCalls, 3);
assert.ok(progressPhases.includes("checking"), "missing checking phase");
assert.ok(progressPhases.includes("downloading_model"), "missing downloading_model phase");
assert.ok(progressPhases.includes("verifying_model"), "missing verifying_model phase");
assert.ok(progressPhases.includes("downloading_wasm"), "missing downloading_wasm phase");
assert.deepEqual(Buffer.from(first.sfmBytes), sfmRaw);
assert.deepEqual(Buffer.from(first.wasmBytes), wasmRaw);

progressPhases.length = 0;
const second = await T.loadReleaseArtifacts("http://127.0.0.1:8765/dist/release/manifest.json", mockGm);
assert.equal(second.source, "cache");
assert.ok(progressPhases.includes("cache_hit"), "missing cache_hit phase");
assert.equal(xhrCalls, 3, "second load should hit GM_setValue cache without network calls");

// 4. Token ID + Pure-JS SFM inference parity
const cases = JSON.parse(fs.readFileSync(casesPath, "utf8"));
const jsEngine = T.createPureJsEngine(sfmRaw);
let maxDiff = 0;
let jsTotalMs = 0;
for (const c of cases) {
  const jsIds = jsEngine.encode(c.text);
  assert.deepEqual(jsIds, c.token_ids, `token ID mismatch on ${c.name}`);
  const t0 = performance.now();
  const { scores, tokLen } = jsEngine.score(c.text);
  jsTotalMs += performance.now() - t0;
  assert.equal(tokLen, c.token_count, `tokLen mismatch on ${c.name}`);
  for (let i = 0; i < c.scores.length; i++) {
    const d = Math.abs(scores[i] - c.scores[i]);
    if (d > maxDiff) maxDiff = d;
    assert.ok(d < 1e-4, `Pure-JS parity fail on ${c.name} dim ${i}: diff=${d}`);
  }
}

console.log(
  `Userscript Pure-JS + Cache PASS: ${cases.length} cases | max_abs_diff=${maxDiff.toExponential(3)} | mean=${(jsTotalMs / cases.length).toFixed(1)}ms | script_bytes=${Buffer.byteLength(scriptSrc)}`
);
