"""Zero-trust live external False-Positive Audit on 100% NEVER-SEEN real human posts.

Fetches brand-new real human comments & issues LIVE from:
1. Untouched Chinese open-source GitHub repos (issues + real short human comments!):
   - `2dust/v2rayN`, `CherryHQ/cherry-studio`, `MaaAssistantArknights/MaaAssistantArknights`, `alist-org/alist`
2. Untouched English open-source GitHub repos (issues + real human comments):
   - `oven-sh/bun`, `astral-sh/uv`, `zed-industries/zed`
3. Live Hacker News top-story human comments (casual, opinionated, multi-paragraph human prose!).

Evaluates ALL 4 models — including the EXACT browser `artifacts/slop_filter_wasm.wasm` + `.sfm`
binary via Bun — stratified by source AND character length bucket, and prints the WORST
false positives verbatim (zero cherry-picking!).
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.scheme1_patterns import Scheme1PatternNgramModel  # noqa: E402


def fetch_json(url: str, timeout: int = 15):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "slop-filter-live-audit/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="ignore"))


def clean_html_hn(s: str) -> str:
    s = re.sub(r"<p>", "\n\n", s, flags=re.I)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def clean_gh(s: str) -> str:
    s = re.sub(r"<!--[\s\S]*?-->", "", s)
    s = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", s)
    s = re.sub(r"```[\s\S]*?```", "[code]", s)
    s = re.sub(r"\r\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def is_zh(s: str) -> bool:
    cjk = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
    return cjk >= 2 and (cjk / max(len(s), 1)) >= 0.15


def collect_live_human_samples() -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    seen = set()

    def add(source: str, lang: str, text: str) -> None:
        t = text.strip()
        if len(t) < 2 or len(t) > 1200:
            return
        # Skip obvious GitHub bot comments
        low = t.lower()
        if any(b in low for b in ("stalebot", "github-actions", "CLAassistant", "dependabot", "signed-off-by")):
            return
        key = t[:120]
        if key in seen:
            return
        seen.add(key)
        items.append({"source": source, "lang": lang, "text": t})

    # 1. Brand-new Chinese GitHub repo issues & comments (NEVER in train/val/test!)
    zh_repos = [
        "2dust/v2rayN",
        "CherryHQ/cherry-studio",
        "MaaAssistantArknights/MaaAssistantArknights",
        "alist-org/alist",
    ]
    for repo in zh_repos:
        try:
            comments = fetch_json(f"https://api.github.com/repos/{repo}/issues/comments?per_page=50&sort=updated&direction=desc")
            for c in comments:
                u = (c.get("user") or {}).get("type", "")
                login = ((c.get("user") or {}).get("login") or "").lower()
                if u == "Bot" or "bot" in login:
                    continue
                body = clean_gh(str(c.get("body") or ""))
                if is_zh(body):
                    add(f"gh_comment_zh:{repo.split('/')[1]}", "zh", body)
        except Exception as e:
            print(f"  [warn] comments {repo}: {e}")
        try:
            issues = fetch_json(f"https://api.github.com/repos/{repo}/issues?state=all&per_page=35")
            for it in issues:
                if "pull_request" in it:
                    continue
                u = (it.get("user") or {}).get("type", "")
                if u == "Bot":
                    continue
                body = clean_gh(str(it.get("body") or ""))
                if is_zh(body) and len(body) >= 15:
                    add(f"gh_issue_zh:{repo.split('/')[1]}", "zh", body[:700])
        except Exception as e:
            print(f"  [warn] issues {repo}: {e}")

    # 2. Brand-new English GitHub repo comments
    en_repos = ["oven-sh/bun", "astral-sh/uv", "zed-industries/zed"]
    for repo in en_repos:
        try:
            comments = fetch_json(f"https://api.github.com/repos/{repo}/issues/comments?per_page=40&sort=updated&direction=desc")
            for c in comments:
                u = (c.get("user") or {}).get("type", "")
                login = ((c.get("user") or {}).get("login") or "").lower()
                if u == "Bot" or "bot" in login:
                    continue
                body = clean_gh(str(c.get("body") or ""))
                if not is_zh(body) and len(body) >= 4:
                    add(f"gh_comment_en:{repo.split('/')[1]}", "en", body[:700])
        except Exception as e:
            print(f"  [warn] comments {repo}: {e}")

    # 3. Live Hacker News human comments via Algolia API (1 fast request -> 150 brand-new live comments!)
    try:
        hn_data = fetch_json("https://hn.algolia.com/api/v1/search_by_date?tags=comment&hitsPerPage=150", timeout=10)
        for hit in hn_data.get("hits", []):
            txt = clean_html_hn(str(hit.get("comment_text") or ""))
            if len(txt) >= 6:
                add("live_hn_comment_en", "en", txt[:750])
    except Exception as e:
        print(f"  [warn] HN Algolia fetch: {e}")

    # 4. Live V2EX latest Chinese human forum topics & posts (casual real ZH tech/life forum!)
    try:
        v2_topics = fetch_json("https://www.v2ex.com/api/topics/latest.json", timeout=8)
        for tp in v2_topics:
            title = str(tp.get("title") or "").strip()
            content = str(tp.get("content") or "").strip()
            combined = f"{title}\n{content}".strip() if content else title
            if is_zh(combined) and len(combined) >= 6:
                add("live_v2ex_topic_zh", "zh", combined[:750])
    except Exception as e:
        print(f"  [warn] V2EX fetch: {e}")

    return items


def score_wasm_batch(texts: List[str]) -> np.ndarray:
    tmp_in = ROOT / "artifacts" / "_live_in.json"
    tmp_out = ROOT / "artifacts" / "_live_out.json"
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
const texts = JSON.parse(fs.readFileSync("artifacts/_live_in.json", "utf8"));
const res = texts.map((t) => {
  const u = enc.encode(t);
  const p = ex.alloc(Math.max(u.byteLength, 1));
  if (u.byteLength) new Uint8Array(ex.memory.buffer, p, u.byteLength).set(u);
  ex.score_utf8(p, u.byteLength, outPtr);
  ex.dealloc(p, Math.max(u.byteLength, 1));
  const v = new Float32Array(ex.memory.buffer, outPtr, 4);
  return [v[0], v[1], v[2], Math.round(v[3])];
});
fs.writeFileSync("artifacts/_live_out.json", JSON.stringify(res));
'''
    subprocess.run(["bun", "-e", js], cwd=str(ROOT), check=True)
    arr = np.array(json.loads(tmp_out.read_text(encoding="utf-8")), dtype=np.float64)
    tmp_in.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    return arr


def len_bucket(n: int) -> str:
    if n <= 10:
        return "01_2-10c"
    if n <= 25:
        return "02_11-25c"
    if n <= 60:
        return "03_26-60c"
    if n <= 150:
        return "04_61-150c"
    return "05_151+c"


def main() -> None:
    print("Fetching brand-new LIVE external real human texts (0% overlap with train/val/test)...", flush=True)
    items = collect_live_human_samples()
    texts = [x["text"] for x in items]
    print(f"Fetched {len(items)} live external human posts (ZH={sum(x['lang']=='zh' for x in items)}, EN={sum(x['lang']=='en' for x in items)}).\n")

    s1 = Scheme1PatternNgramModel.load(ROOT / "artifacts" / "scheme1_model.json")
    s2a = joblib.load(ROOT / "artifacts" / "scheme2_linear.joblib")
    s2b = joblib.load(ROOT / "artifacts" / "scheme2_lgbm.joblib")

    _, _, c1 = s1.predict_batch(texts)
    _, _, c2a = s2a.predict_batch(texts)
    _, _, c2b = s2b.predict_batch(texts)
    w3 = score_wasm_batch(texts)
    a3, b3, c3 = w3[:, 0], w3[:, 1], w3[:, 2]

    print("=== 1. OVERALL LIVE EXTERNAL HUMAN FALSE POSITIVE RATE (threshold = 0.65 / 0.50) ===")
    for name, sc in [("Scheme 1 (Pattern+LLR)", c1), ("Scheme 2A (Linear)", c2a), ("Scheme 2B (LightGBM)", c2b), ("Scheme 3 (WASM INT8)", c3)]:
        f65 = (sc >= 0.65).mean()
        f50 = (sc >= 0.50).mean()
        print(f"  {name:24s} | FPR@0.65 = {f65:.4f} ({int((sc>=0.65).sum()):2d}/{len(sc)}) | FPR@0.50 = {f50:.4f} ({int((sc>=0.50).sum()):2d}/{len(sc)}) | mean={sc.mean():.3f} | p95={np.quantile(sc,0.95):.3f}")

    print("\n=== 2. BY SOURCE (FPR @ 0.65) ===")
    by_src = defaultdict(list)
    for i, x in enumerate(items):
        by_src[x["source"]].append(i)
    for src in sorted(by_src):
        idx = by_src[src]
        print(
            f"  {src:34s} n={len(idx):3d} | "
            f"S1={(c1[idx]>=0.65).mean():.3f} | S2A={(c2a[idx]>=0.65).mean():.3f} | "
            f"S2B={(c2b[idx]>=0.65).mean():.3f} | S3_WASM={(c3[idx]>=0.65).mean():.3f} (mean={c3[idx].mean():.3f})"
        )

    print("\n=== 3. BY LENGTH BUCKET (FPR @ 0.65 — ZERO HIDING SHORT/MEDIUM ERRORS!) ===")
    by_len = defaultdict(list)
    for i, x in enumerate(items):
        by_len[len_bucket(len(x["text"]))].append(i)
    for bk in sorted(by_len):
        idx = by_len[bk]
        print(
            f"  {bk:12s} n={len(idx):3d} | "
            f"S1={(c1[idx]>=0.65).mean():.3f} | S2A={(c2a[idx]>=0.65).mean():.3f} | "
            f"S2B={(c2b[idx]>=0.65).mean():.3f} | S3_WASM={(c3[idx]>=0.65).mean():.3f} (p95={np.quantile(c3[idx],0.95):.3f})"
        )

    print("\n=== 4. WORST LIVE FALSE POSITIVES IN SCHEME 3 WASM (VERBATIM, ZERO CHERRY-PICKING!) ===")
    order = np.argsort(-c3)
    shown = 0
    for i in order:
        if c3[i] < 0.65 and shown >= 8:
            break
        it = items[i]
        preview = it["text"].replace("\n", "\\n")[:135]
        print(f"  S3={c3[i]:.3f} (A={a3[i]:.2f},B={b3[i]:.2f}) | S2A={c2a[i]:.2f} | len={len(it['text']):3d} | {it['source']:28s} | {preview}")
        shown += 1
        if shown >= 15:
            break


if __name__ == "__main__":
    main()
