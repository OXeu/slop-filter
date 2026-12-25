"""Zero-trust batch auditor for evaluating YOUR OWN clean or slop text files across all 4 models.

Usage examples:
  # Audit a clean human file (expects low scores -> measures False Positive Rate!)
  .venv\Scripts\python.exe scripts\audit_custom_file.py --file my_clean_posts.txt --expect clean --threshold 0.65

  # Audit an AI-slop file (expects high scores -> measures Recall / Miss Rate!)
  .venv\Scripts\python.exe scripts\audit_custom_file.py --file my_slop_posts.jsonl --expect slop --threshold 0.65

Supported input formats:
  - `.jsonl`: one JSON object per line with `"text"` field (or bare JSON string per line)
  - `.json`: JSON array of strings or `{"text": ...}` objects
  - `.txt`: posts separated by a line containing `---` (or one post per line if no `---` found)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.scheme1_patterns import Scheme1PatternNgramModel  # noqa: E402


def load_texts(path: Path) -> List[str]:
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if path.suffix.lower() == ".json":
        arr = json.loads(raw)
        return [x["text"].strip() if isinstance(x, dict) else str(x).strip() for x in arr if x]
    if path.suffix.lower() == ".jsonl":
        out = []
        for ln in raw.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            out.append(obj["text"].strip() if isinstance(obj, dict) else str(obj).strip())
        return [t for t in out if t]
    if "\n---" in raw or raw.startswith("---"):
        parts = [p.strip() for p in raw.split("\n---") if p.strip()]
        return [p.lstrip("-").strip() for p in parts if p.lstrip("-").strip()]
    return [ln.strip() for ln in raw.splitlines() if ln.strip()]


def score_wasm(texts: List[str]) -> np.ndarray:
    tmp_in = ROOT / "artifacts" / "_custom_in.json"
    tmp_out = ROOT / "artifacts" / "_custom_out.json"
    tmp_in.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    js = r'''
import fs from "fs";
const wasmBytes = fs.readFileSync("artifacts/slop_filter_wasm.wasm");
const sfmBytes = fs.readFileSync("artifacts/scheme3_transformer.sfm");
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const ex = instance.exports;
const mp = ex.alloc(sfmBytes.byteLength);
new Uint8Array(ex.memory.buffer, mp, sfmBytes.byteLength).set(sfmBytes);
if (ex.init_model(mp, sfmBytes.byteLength) !== 0) throw new Error("init failed");
ex.dealloc(mp, sfmBytes.byteLength);
const outPtr = ex.alloc(16);
const enc = new TextEncoder();
const texts = JSON.parse(fs.readFileSync("artifacts/_custom_in.json", "utf8"));
const res = texts.map((t) => {
  const u = enc.encode(t);
  const p = ex.alloc(Math.max(u.byteLength, 1));
  if (u.byteLength) new Uint8Array(ex.memory.buffer, p, u.byteLength).set(u);
  ex.score_utf8(p, u.byteLength, outPtr);
  ex.dealloc(p, Math.max(u.byteLength, 1));
  const v = new Float32Array(ex.memory.buffer, outPtr, 4);
  return [v[0], v[1], v[2]];
});
fs.writeFileSync("artifacts/_custom_out.json", JSON.stringify(res));
'''
    subprocess.run(["bun", "-e", js], cwd=str(ROOT), check=True)
    arr = np.array(json.loads(tmp_out.read_text(encoding="utf-8")), dtype=np.float64)
    tmp_in.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="Path to .txt / .jsonl / .json file")
    ap.add_argument("--expect", choices=["clean", "slop"], required=True)
    ap.add_argument("--threshold", type=float, default=0.65)
    ap.add_argument("--top-k", type=int, default=12, help="Show top-k worst errors")
    args = ap.parse_args()

    texts = load_texts(Path(args.file))
    print(f"Loaded {len(texts)} samples from {args.file} (expect={args.expect}, threshold={args.threshold})\n")

    s1 = Scheme1PatternNgramModel.load(ROOT / "artifacts" / "scheme1_model.json")
    s2a = joblib.load(ROOT / "artifacts" / "scheme2_linear.joblib")
    s2b = joblib.load(ROOT / "artifacts" / "scheme2_lgbm.joblib")

    _, _, c1 = s1.predict_batch(texts)
    _, _, c2a = s2a.predict_batch(texts)
    _, _, c2b = s2b.predict_batch(texts)
    w3 = score_wasm(texts)
    a3, b3, c3 = w3[:, 0], w3[:, 1], w3[:, 2]

    for name, sc in [("Scheme 1", c1), ("Scheme 2A (Linear)", c2a), ("Scheme 2B (LightGBM)", c2b), ("Scheme 3 (WASM)", c3)]:
        if args.expect == "clean":
            errs = int((sc >= args.threshold).sum())
            rate = errs / max(len(sc), 1)
            print(f"  {name:22s} | False Positives: {errs:4d}/{len(sc)} (FPR = {rate:.2%}) | mean={sc.mean():.3f} p95={np.quantile(sc,0.95):.3f}")
        else:
            hits = int((sc >= args.threshold).sum())
            rate = hits / max(len(sc), 1)
            print(f"  {name:22s} | Caught: {hits:4d}/{len(sc)} (Recall = {rate:.2%}, Miss = {1-rate:.2%}) | mean={sc.mean():.3f} p05={np.quantile(sc,0.05):.3f}")

    order = np.argsort(-c3) if args.expect == "clean" else np.argsort(c3)
    label = "WORST FALSE POSITIVES (highest S3 scores)" if args.expect == "clean" else "WORST FALSE NEGATIVES (lowest S3 scores)"
    print(f"\n=== {label} ===")
    for i in order[: args.top_k]:
        prev = texts[i].replace("\n", "\\n")[:130]
        print(f"  S3={c3[i]:.3f} (A={a3[i]:.2f},B={b3[i]:.2f}) | S2A={c2a[i]:.2f} | S2B={c2b[i]:.2f} | len={len(texts[i]):3d} | {prev}")


if __name__ == "__main__":
    main()
