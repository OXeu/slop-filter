"""Audit all 3 schemes + Rust/WASM on 100% real wild human corpora & print top-risk false positives."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.scheme1_patterns import Scheme1PatternNgramModel  # noqa: E402
from slop_filter.splits import load_jsonl  # noqa: E402


def score_wasm_batch(texts):
    js = r"""
import { readFileSync } from "node:fs";
const wasm = readFileSync("artifacts/slop_filter_wasm.wasm");
const sfm = readFileSync("artifacts/scheme3_transformer.sfm");
const { instance } = await WebAssembly.instantiate(wasm, {});
const ex = instance.exports;
const mp = ex.alloc(sfm.byteLength);
new Uint8Array(ex.memory.buffer, mp, sfm.byteLength).set(sfm);
if (ex.init_model(mp, sfm.byteLength) !== 0) process.exit(2);
ex.dealloc(mp, sfm.byteLength);
const outPtr = ex.alloc(16);
const enc = new TextEncoder();
const texts = JSON.parse(readFileSync(0, "utf8"));
const results = [];
for (const t of texts) {
  const u = enc.encode(t);
  const ip = ex.alloc(Math.max(u.byteLength, 1));
  if (u.byteLength > 0) new Uint8Array(ex.memory.buffer, ip, u.byteLength).set(u);
  ex.score_utf8(ip, u.byteLength, outPtr);
  ex.dealloc(ip, Math.max(u.byteLength, 1));
  const v = new Float32Array(ex.memory.buffer, outPtr, 4);
  results.push([v[0], v[1], v[2]]);
}
console.log(JSON.stringify(results));
"""
    proc = subprocess.run(
        ["bun", "-e", js],
        input=json.dumps(list(texts), ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        check=True,
    )
    arr = np.array(json.loads(proc.stdout), dtype=np.float64)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def main() -> None:
    v4_p = ROOT / "data" / "real_v4_dataset.jsonl"
    v3_p = ROOT / "data" / "real_v3_dataset.jsonl"
    samples = load_jsonl(v4_p if v4_p.exists() else (v3_p if v3_p.exists() else (ROOT / "data" / "real_dataset.jsonl")))
    wild = [s for s in samples if s.split == "test_wild_human"]
    texts = [s.text for s in wild]

    s1 = Scheme1PatternNgramModel.load(ROOT / "artifacts" / "scheme1_model.json")
    s2l = joblib.load(ROOT / "artifacts" / "scheme2_linear.joblib")
    s2g = joblib.load(ROOT / "artifacts" / "scheme2_lgbm.joblib")

    s1_a, s1_b, s1_c = s1.predict_batch(texts)
    s2l_a, s2l_b, s2l_c = s2l.predict_batch(texts)
    s2g_a, s2g_b, s2g_c = s2g.predict_batch(texts)
    s3_a, s3_b, s3_c = score_wasm_batch(texts)

    print(f"=== REAL WILD HUMAN STRESS AUDIT ({len(wild)} 100%-real unseen posts) ===")
    for name, c in [
        ("Scheme 1 (Pattern+Ngram)", s1_c),
        ("Scheme 2A (Linear ML)", s2l_c),
        ("Scheme 2B (LightGBM)", s2g_c),
        ("Scheme 3 (WASM Transformer)", s3_c),
    ]:
        print(
            f"  {name:28s} | FPR@0.50={(c >= 0.50).mean():.4f} ({int((c >= 0.50).sum()):2d}/{len(c)}) "
            f"| FPR@0.65={(c >= 0.65).mean():.4f} ({int((c >= 0.65).sum()):2d}/{len(c)}) "
            f"| mean={c.mean():.4f} | p95={np.quantile(c, 0.95):.4f}"
        )

    # Breakdown by wild source domain for Scheme 3 WASM
    print("\n=== Scheme 3 WASM Wild FPR by Unseen Real Source ===")
    for topic in sorted({s.topic for s in wild}):
        idx = [i for i, s in enumerate(wild) if s.topic == topic]
        sub = s3_c[idx]
        print(
            f"  {topic:28s} (n={len(idx):3d}) | FPR@0.50={(sub >= 0.50).mean():.4f} "
            f"| FPR@0.65={(sub >= 0.65).mean():.4f} | mean={sub.mean():.4f} | max={sub.max():.4f}"
        )

    # Show top 5 highest-scored wild human posts for transparent error inspection
    top_idx = np.argsort(-s3_c)[:5]
    print("\n=== Top-5 Highest-Scoring Wild Human Posts (Scheme 3 WASM Inspection) ===")
    for rank, i in enumerate(top_idx, start=1):
        s = wild[i]
        preview = s.text.replace("\n", " ")[:120]
        print(
            f"  #{rank} [{s.topic}] A={s3_a[i]:.3f} B={s3_b[i]:.3f} C={s3_c[i]:.3f} | {preview}..."
        )


if __name__ == "__main__":
    main()
