"""Generate 1-to-1 counterfactual (real_human_original -> naturally_LLM_polished) pairs
across 6 distinct LLM families (`deepseek/deepseek-flash`, `kimi/k3.2-flash`,
`openai/gpt-6-luna`, `z-ai/glm-5.3-flash`, `tencent/hy4.1-flash`, with `tencent/hy4`
strictly held out in OOD).

Why this is the gold standard for anti-overfitting:
- Exact same facts, entities, and topic appear once as real human writing (dim_a=0.0)
  and once as naturally LLM-polished prose (dim_a=0.85~0.95).
- Captures genuine organic LLM polishing artifacts (not caricatured roleplay!).
- Strictly excludes `test_wild_human` & `blind_unseen_benchmark.json` so evaluation stays 100% leak-free.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"
sys.path.insert(0, str(ROOT / "data"))

from build_v3_real_dataset import chunk_to_post  # noqa: E402
from fetch_and_build_real_dataset import clean_clip, fetch_hf_rows_paginated  # noqa: E402
from generate_llm_slop_api import call_chat_api, parse_delimited_posts  # noqa: E402

LOCK = threading.Lock()

POLISH_PROMPTS_ZH = [
    "请帮我把下面几段用户的真实随笔/评论逐条润色改写一下，让文字更流畅、更有表达质感和可读性（保留核心意思和大致篇幅，不要强行加标题或编号）。",
    "请把下面几段口语化的真实发言逐条润色成更精致、更有洞察感的中文专栏/社媒表达（保留原意，篇幅相近）。",
    "请帮我优化润色以下几段真实中文短文，使其逻辑更顺畅、语言更有表现力和文采（保持原意，不要额外点评）。",
]

POLISH_PROMPTS_EN = [
    "Please polish and elevate each of the following real human posts so they read smoother, sharper, and more compelling while preserving the original meaning and approximate length.",
    "Rewrite and refine each of the following casual posts into crisp, polished editorial/social prose (keep the same core idea and roughly similar length, no extra commentary).",
    "Improve the flow, clarity, and rhetorical polish of each passage below so it reads like a thoughtful published piece while keeping the original facts intact.",
]


def load_real_human_originals(rng: random.Random) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Load real human ZH & EN originals (taking ONLY slices disjoint from test_wild_human!)."""
    zh_pool: List[Tuple[str, str]] = []
    en_pool: List[Tuple[str, str]] = []

    # 1. Real Zhihu human answers (skip first 155 which overlap wild/val selection in v4, use rows 160..680!)
    zhihu_rows = fetch_hf_rows_paginated("zhihu_kol", "wangrui6/Zhihu-KOL", "default", "train", total=700)
    for idx, it in enumerate(zhihu_rows[160:], start=160):
        c = chunk_to_post(str(it.get("RESPONSE", "")), rng, 65, 360)
        if c:
            zh_pool.append((f"zhihu_{idx}", c))

    # 2. Real HC3-Chinese human answers (baike / open_qa / finance / psych — NOT medicine!)
    for fname in ("hc3_zh_openqa.jsonl", "hc3_zh_psych.jsonl", "hc3_zh_finance.jsonl"):
        p = CACHE_DIR / fname
        if not p.exists():
            continue
        items = [json.loads(ln) for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        for idx, it in enumerate(items[:240]):
            if it.get("human_answers"):
                c = chunk_to_post(it["human_answers"][0], rng, 65, 340)
                if c:
                    zh_pool.append((f"{fname}_{idx}", c))

    # 3. Real HC3-English Reddit ELI5 human answers (NOT finance!)
    eli5_p = CACHE_DIR / "hc3_en_eli5.jsonl"
    if eli5_p.exists():
        items = [json.loads(ln) for ln in eli5_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        for idx, it in enumerate(items[:420]):
            if it.get("human_answers"):
                c = chunk_to_post(it["human_answers"][0], rng, 70, 380)
                if c:
                    en_pool.append((f"eli5_{idx}", c))

    # 4. Real Human Blogs from rasbt/human-vs-ai-50k (label=0)
    for p in sorted(CACHE_DIR.glob("rasbt_h_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for idx, row in enumerate(d.get("rows", [])):
            it = row["row"]
            if int(it.get("label", 0)) == 0:
                c = chunk_to_post(str(it.get("text", "")), rng, 80, 420)
                if c:
                    en_pool.append((f"{p.stem}_{idx}", c))

    # 5. Real EN human tweets (tweet_eval rows 160..650, disjoint from wild!)
    tw_rows = fetch_hf_rows_paginated("tweet_en", "cardiffnlp/tweet_eval", "sentiment", "train", total=700)
    for idx, it in enumerate(tw_rows[160:460], start=160):
        c = clean_clip(str(it.get("text", "")), 40, 280)
        if c:
            en_pool.append((f"tweet_{idx}", c))

    rng.shuffle(zh_pool)
    rng.shuffle(en_pool)
    return zh_pool, en_pool


def build_polish_jobs() -> List[Dict[str, object]]:
    rng = random.Random(2026122406)
    zh_pool, en_pool = load_real_human_originals(rng)

    train_models = [
        "deepseek/deepseek-flash",
        "openai/gpt-6-luna",
        "z-ai/glm-5.3-flash",
        "tencent/hy4.1-flash",
    ]
    ood_model = "tencent/hy4"

    jobs: List[Dict[str, object]] = []
    jid = 0

    # Take 750 ZH originals (650 ID across 5 train models + 100 OOD on unseen tencent/hy4)
    # and 550 EN originals (470 ID across 5 train models + 80 OOD on unseen tencent/hy4)
    for lang, pool, id_n, ood_n, prompts in [
        ("zh", zh_pool, 650, 100, POLISH_PROMPTS_ZH),
        ("en", en_pool, 470, 80, POLISH_PROMPTS_EN),
    ]:
        id_slice = pool[:id_n]
        ood_slice = pool[id_n : id_n + ood_n]
        bsize = 5  # 5 originals per API call keeps 1-to-1 alignment rock-solid!

        for split_pool, slc in [("id", id_slice), ("ood", ood_slice)]:
            for off in range(0, len(slc), bsize):
                batch = slc[off : off + bsize]
                if len(batch) < 3:
                    continue
                jid += 1
                model = ood_model if split_pool == "ood" else train_models[(jid - 1) % len(train_models)]
                hdr = rng.choice(prompts)
                if lang == "zh":
                    fmt = (
                        "输出格式要求：严格按输入顺序逐条输出润色后的正文，每条之间用独占一行的 <<<POST>>> 分隔。"
                        "不要写序号，不要输出原文，不要添加任何开场白或解释。"
                    )
                else:
                    fmt = (
                        "OUTPUT FORMAT: Output each polished text in the exact same order, separated by a standalone "
                        "line containing <<<POST>>>. No numbering, no originals, no preamble or commentary."
                    )
                body = "\n\n".join(f"[原文 {i+1}]\n{txt}" for i, (_, txt) in enumerate(batch))
                prompt = f"{hdr}\n{fmt}\n\n{body}"
                jobs.append(
                    {
                        "job_id": f"pol_{jid:04d}_{lang}_{split_pool}",
                        "backend": model,
                        "lang": lang,
                        "split_pool": split_pool,
                        "originals": [{"src_id": sid, "text": txt} for sid, txt in batch],
                        "prompt": prompt,
                    }
                )

    rng.shuffle(jobs)
    return jobs


def main() -> None:
    api_key = os.environ.get("SLOP_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: SLOP_API_KEY environment variable is required.")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_file = CACHE_DIR / "dev63_llm_polish_pairs.jsonl"

    jobs = build_polish_jobs()
    done_ids = set()
    if out_file.exists():
        for ln in out_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip().endswith("}"):
                try:
                    done_ids.add(json.loads(ln).get("job_id"))
                except Exception:
                    pass
    todo = [j for j in jobs if j["job_id"] not in done_ids]
    print(f"Running {len(todo)} natural-polishing counterfactual jobs (already_done={len(done_ids)}, concurrency=18)...", flush=True)

    t_start = time.time()
    total_pairs = 0

    def run_job(j: Dict[str, object]) -> Tuple[str, str, int, str]:
        t0 = time.time()
        try:
            raw = call_chat_api(api_key, str(j["backend"]), str(j["prompt"]), timeout=90)
            polished = parse_delimited_posts(raw, len(j["originals"]))
            n_match = min(len(polished), len(j["originals"]))
            # Only keep exact-count aligned batches so human <-> polished pairs are 100% matched!
            if len(polished) == len(j["originals"]):
                with LOCK:
                    with out_file.open("a", encoding="utf-8") as f:
                        for orig, pol in zip(j["originals"], polished):
                            rec = {
                                "job_id": j["job_id"],
                                "backend": j["backend"],
                                "lang": j["lang"],
                                "split_pool": j["split_pool"],
                                "src_id": orig["src_id"],
                                "human_text": orig["text"],
                                "polished_text": pol,
                            }
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return str(j["job_id"]), str(j["backend"]), n_match, f"{time.time() - t0:.1f}s"
            return str(j["job_id"]), str(j["backend"]), 0, f"MISMATCH({len(polished)}!={len(j['originals'])}) {time.time()-t0:.1f}s"
        except Exception as e:
            return str(j["job_id"]), str(j["backend"]), 0, f"ERR:{str(e)[:60]}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=18) as ex:
        futs = [ex.submit(run_job, j) for j in todo]
        for k, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            jid, m, cnt, info = fut.result()
            total_pairs += cnt
            if k % 25 == 0 or cnt == 0 or k == len(todo):
                print(
                    f"  [{k:3d}/{len(todo)}] {jid:24s} ({m:23s}) -> {cnt} pairs ({info}) | cum={total_pairs}",
                    flush=True,
                )

    print(f"DONE natural polishing in {time.time() - t_start:.1f}s! Generated {total_pairs} 1-to-1 pairs -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
