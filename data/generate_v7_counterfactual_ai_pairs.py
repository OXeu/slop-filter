"""Generate 1-to-1 counterfactual pairs on CONTEMPORARY 2024-2025 AI/Agent/Dev-Tool topics.

Takes authentic human GitHub/HN comments discussing AI, Claude, LLMs, Agents, software releases,
and versions (`data/raw_cache/v7_contemporary_human.jsonl`) and asks 5 LLM families to rewrite
them into X-style AI slop / AI tech-commentary posts (`data/raw_cache/v7_counterfactual_ai_pairs.jsonl`).

Why this kills the temporal topic-word leak:
- The EXACT same modern words (`AI`, `Claude`, `Agent`, `version`, `release`, `模型`, `版本`, `开源`)
  appear equally as CLEAN human (`0.0`) and as AI slop (`0.90`), forcing every model to score
  100% on writing style and 0% on AI/tech topic nouns!
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"
sys.path.insert(0, str(ROOT / "data"))

from generate_llm_slop_api import call_chat_api, parse_delimited_posts  # noqa: E402

LOCK = threading.Lock()


def main() -> None:
    api_key = os.environ.get("SLOP_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: SLOP_API_KEY required")

    src_path = CACHE_DIR / "v7_contemporary_human.jsonl"
    assert src_path.exists(), f"Missing {src_path}!"
    items = [json.loads(ln) for ln in src_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]

    rng = random.Random(2026122477)
    zh_pool = [x for x in items if x["lang"] == "zh" and 45 <= len(x["text"]) <= 320]
    en_pool = [x for x in items if x["lang"] == "en" and 60 <= len(x["text"]) <= 360]
    rng.shuffle(zh_pool)
    rng.shuffle(en_pool)

    # Pick ~200 ZH + ~200 EN contemporary comments (leaving the rest as pure clean human negatives!)
    zh_sel = zh_pool[:200]
    en_sel = en_pool[:200]

    train_models = [
        "deepseek/deepseek-flash",
        "openai/gpt-6-luna",
        "z-ai/glm-5.3-flash",
        "tencent/hy4.1-flash",
    ]
    ood_model = "tencent/hy4"

    out_file = CACHE_DIR / "v7_counterfactual_ai_pairs.jsonl"
    done_ids = set()
    if out_file.exists():
        for ln in out_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip().endswith("}"):
                try:
                    done_ids.add(json.loads(ln).get("job_id"))
                except Exception:
                    pass

    jobs = []
    jid = 0
    for lang, sel in [("zh", zh_sel), ("en", en_sel)]:
        id_cut = int(len(sel) * 0.85)
        for sp_pool, slc in [("id", sel[:id_cut]), ("ood", sel[id_cut:])]:
            for off in range(0, len(slc), 5):
                batch = slc[off : off + 5]
                if len(batch) < 3:
                    continue
                jid += 1
                job_id = f"v7cf_{jid:04d}_{lang}_{sp_pool}"
                if job_id in done_ids:
                    continue
                model = ood_model if sp_pool == "ood" else train_models[(jid - 1) % len(train_models)]
                if lang == "zh":
                    hdr = (
                        "请把下面几条真实开发者的口语讨论，逐条改写成中文 X (Twitter) 上典型的『AI 味科技评论 / AI 润色资讯帖』。"
                        "保留里面的核心技术主题、产品名和事实（不要出现‘虚构’字样，不要用 Markdown 星号），"
                        "但明显改成那种顺滑工整、带 AI 对比/拔高/总结腔调的社媒风格（每条 70~240 字）。\n"
                        "输出格式：严格按顺序逐条输出，每条之间用独占一行的 <<<POST>>> 分隔，不要写序号和解释。"
                    )
                else:
                    hdr = (
                        "Rewrite each of the following real human developer/HN comments into a polished AI-slop X (Twitter) "
                        "commentary or tech-digest post (50-160 words each, preserving the exact same technical topic/products, "
                        "no markdown bold asterisks). Give each rewrite unmistakable overly-smooth LLM essay/digest cadence "
                        "(tidy contrasts, pseudo-deep framing, sleek wrap-ups).\n"
                        "OUTPUT FORMAT: Output each rewrite in order separated by a standalone line containing <<<POST>>>. No numbering."
                    )
                body = "\n\n".join(f"[{i+1}]\n{x['text']}" for i, x in enumerate(batch))
                jobs.append({
                    "job_id": job_id,
                    "backend": model,
                    "lang": lang,
                    "split_pool": sp_pool,
                    "originals": batch,
                    "prompt": f"{hdr}\n\n{body}",
                })

    print(f"Running {len(jobs)} v7 counterfactual AI-topic rewrite jobs (concurrency=20)...", flush=True)
    t0 = time.time()
    total = 0

    def run_job(j):
        try:
            raw = call_chat_api(api_key, j["backend"], j["prompt"], timeout=90)
            posts = parse_delimited_posts(raw, len(j["originals"]))
            n = min(len(posts), len(j["originals"]))
            if n > 0:
                with LOCK:
                    with out_file.open("a", encoding="utf-8") as f:
                        for k in range(n):
                            orig = j["originals"][k]
                            rec = {
                                "job_id": j["job_id"],
                                "backend": j["backend"],
                                "lang": j["lang"],
                                "split_pool": j["split_pool"],
                                "domain": orig["domain"],
                                "human_text": orig["text"],
                                "ai_text": posts[k].replace("**", "").strip(),
                            }
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return j["job_id"], n
        except Exception:
            return j["job_id"], 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for k, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            jid_s, cnt = fut.result()
            total += cnt
            if k % 15 == 0 or k == len(jobs):
                print(f"  [{k:2d}/{len(jobs)}] {jid_s} -> {cnt} | total={total}", flush=True)

    print(f"DONE in {time.time() - t0:.1f}s! Generated {total} contemporary AI-topic counterfactual pairs -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
