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

// 2. Policy score monotonicity, hashText determinism, pre-fold priority & collapse plan sanity
assert.ok(T.computePolicyScore([0.9, 0, 0, 0, 0, 0, 0, 0]) > T.computePolicyScore([0.9, 0, 0, 0, 0.9, 0, 0, 0]));
assert.equal(typeof T.hashText, "function");
assert.equal(T.hashText("hello 你好"), T.hashText("hello 你好"));
assert.notEqual(T.hashText("hello 你好"), T.hashText("hello 你好!"));
assert.equal(T.hashText("test").length, 16);

assert.equal(typeof T.computeQueuePriority, "function");
assert.equal(typeof T.decideCollapsePlan, "function");
const cmpPrio = (a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]);
const vh = 900;
// Scrolling down: incoming below-viewport < visible < deeper below < above
const downIncoming = T.computeQueuePriority({ top: 1020, bottom: 1220 }, vh, 1, true);
const downVisible = T.computeQueuePriority({ top: 200, bottom: 500 }, vh, 1, true);
const downFarBelow = T.computeQueuePriority({ top: 4500, bottom: 4700 }, vh, 1, true);
const downAbove = T.computeQueuePriority({ top: -300, bottom: -50 }, vh, 1, true);
assert.ok(cmpPrio(downIncoming, downVisible) < 0, "scrolling down must pre-fold incoming posts before visible");
assert.ok(cmpPrio(downVisible, downFarBelow) < 0, "visible must beat far-below");
assert.ok(cmpPrio(downFarBelow, downAbove) < 0, "far-below must beat above when scrolling down");
// Scrolling up: incoming above-viewport < visible < below
const upIncoming = T.computeQueuePriority({ top: -250, bottom: -50 }, vh, -1, true);
const upVisible = T.computeQueuePriority({ top: 200, bottom: 500 }, vh, -1, true);
const upBelow = T.computeQueuePriority({ top: 1050, bottom: 1250 }, vh, -1, true);
assert.ok(cmpPrio(upIncoming, upVisible) < 0, "scrolling up must pre-fold incoming above-viewport before visible");
assert.ok(cmpPrio(upVisible, upBelow) < 0, "visible must beat below when scrolling up");
// Stationary: visible < incoming below < far below < above
const statVisible = T.computeQueuePriority({ top: 200, bottom: 500 }, vh, 1, false);
const statIncoming = T.computeQueuePriority({ top: 1020, bottom: 1220 }, vh, 1, false);
const statFarBelow = T.computeQueuePriority({ top: 4500, bottom: 4700 }, vh, 1, false);
const statAbove = T.computeQueuePriority({ top: -300, bottom: -50 }, vh, 1, false);
assert.ok(cmpPrio(statVisible, statIncoming) < 0, "stationary must score visible before incoming below");
assert.ok(cmpPrio(statIncoming, statFarBelow) < 0, "stationary must pre-fold near below before far below");
assert.ok(cmpPrio(statFarBelow, statAbove) < 0, "stationary must score far below before above");
// Collapse plan: never defer visible or top-straddling posts
assert.equal(T.decideCollapsePlan({ top: 120, bottom: 400 }, vh, true), "instant");
assert.equal(T.decideCollapsePlan({ top: 950, bottom: 1200 }, vh, false), "instant");
assert.equal(T.decideCollapsePlan({ top: -300, bottom: -20 }, vh, false), "instant_anchor");
assert.equal(T.decideCollapsePlan({ top: 120, bottom: 400 }, vh, false), "animate");
assert.equal(T.decideCollapsePlan({ top: -120, bottom: 180 }, vh, false), "animate");

// 2b. Context-aware reply labeling & local feedback store round-trip
assert.equal(typeof T.getDimDisplayLabel, "function");
assert.ok(!T.getDimDisplayLabel("clickbait_hype", "reply", false).includes("标题党"), "reply full label must not say 标题党");
assert.ok(!T.getDimDisplayLabel("clickbait_hype", "reply", true).includes("标题党"), "reply short label must not say 标题党");
assert.ok(T.getDimDisplayLabel("clickbait_hype", "post", false).includes("标题党"), "post label should retain 标题党");
assert.ok(T.getDimDisplayLabel("clickbait_hype", "post", true).includes("标题党"), "post short label should retain 标题党");

const fbStore = new Map();
const fbGet = (k, d) => (fbStore.has(k) ? fbStore.get(k) : d);
const fbSet = (k, v) => fbStore.set(k, v);
const sampleText = "好爸爸，让你明白了你对这个家有多重要。";
const sampleScores = [0.0223, 0.0147, 0.5188, 0.1086, 0.0012, 0.0085, 0.0141, 0.1353];
const r1 = T.buildFeedbackRecord({
  text: sampleText,
  hash: T.hashText(sampleText),
  scores: sampleScores,
  weights: T.DEFAULT_WEIGHTS,
  threshold: 0.5,
  topDim: "clickbait_hype",
  feedbackType: "false_positive",
  postKind: "reply",
  site: "x.com",
  pageUrl: "https://x.com/demo/status/123",
  postUrl: "https://x.com/reply/status/456",
  modelVersion: "1.0.4",
  modelSha256: "abc123",
});
assert.equal(r1.feedback_type, "false_positive");
assert.equal(r1.expected_group, "normal");
assert.equal(r1.post_kind, "reply");
assert.equal(r1.scores.clickbait_hype, 0.5188);

const u1 = T.upsertFeedbackSample(r1, fbGet, fbSet);
assert.equal(u1.total, 1);
assert.equal(u1.existed, false);
// Dedup same (id, feedback_type)
const u2 = T.upsertFeedbackSample({ ...r1, note: "updated" }, fbGet, fbSet);
assert.equal(u2.total, 1);
assert.equal(u2.existed, true);
assert.equal(u2.list[0].note, "updated");

const r2 = T.buildFeedbackRecord({
  text: "限时优惠私信领资料包！",
  hash: T.hashText("限时优惠私信领资料包！"),
  scores: [0.02, 0.35, 0.1, 0.02, 0, 0, 0, 0.05],
  topDim: "promo_ad",
  feedbackType: "false_negative",
  postKind: "post",
  site: "x.com",
});
const u3 = T.upsertFeedbackSample(r2, fbGet, fbSet);
assert.equal(u3.total, 2);
assert.equal(u3.list[0].feedback_type, "false_negative", "newest record must be first");

const jsonl = T.formatFeedbackJsonl(T.loadFeedbackSamples(fbGet));
const parsedJsonl = jsonl.trim().split("\n").map((ln) => JSON.parse(ln));
assert.equal(parsedJsonl.length, 2);
assert.equal(parsedJsonl[1].text, sampleText);
assert.equal(parsedJsonl[1].post_kind, "reply");

const parsedJson = JSON.parse(T.formatFeedbackJson(T.loadFeedbackSamples(fbGet)));
assert.equal(parsedJson.length, 2);

const afterDel = T.removeFeedbackSample(r1.id, "false_positive", fbGet, fbSet);
assert.equal(afterDel.length, 1);
assert.equal(afterDel[0].id, r2.id);

T.clearFeedbackSamples(fbSet);
assert.equal(T.loadFeedbackSamples(fbGet).length, 0);
assert.equal(T.formatFeedbackJsonl([]), "");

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
