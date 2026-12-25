"""Fast multi-model corpus generator via OpenAI-compatible Chat Completions API.

Uses 6 distinct LLM families (`deepseek/deepseek-flash`, `kimi/k3.2-flash`,
`openai/gpt-6-luna`, `z-ai/glm-5.3-flash`, `tencent/hy4.1-flash`, and
`tencent/hy4` strictly held out for cross-model OOD evaluation!).

Reads API key ONLY from `SLOP_API_KEY` environment variable (never stored on disk).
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
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"
sys.path.insert(0, str(ROOT / "data"))

from generate_llm_slop_dev63 import (  # noqa: E402
    ID_SEEDS_EN,
    ID_SEEDS_ZH,
    OOD_SEEDS_EN,
    OOD_SEEDS_ZH,
    STYLE_BRIEFS,
    load_extra_real_zhihu_topics,
)

API_URL = os.environ.get("SLOP_API_URL", "https://api.openai.com/v1/chat/completions")
LOCK = threading.Lock()


def call_chat_api(api_key: str, model: str, prompt: str, timeout: int = 90) -> str:
    """Call OpenAI-compatible SSE streaming endpoint and assemble final text."""
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.92,
            "stream": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    headers = {
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "slop-filter-gen/1.0",
    }

    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(API_URL, data=payload, headers=headers, method="POST")
            chunks: List[str] = []
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" in ctype:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            obj = json.loads(data_str)
                            delta = obj.get("choices", [{}])[0].get("delta", {})
                            content = delta.get("content")
                            if content:
                                chunks.append(content)
                        except json.JSONDecodeError:
                            continue
                    return "".join(chunks).strip()
                else:
                    body = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    return str(body["choices"][0]["message"]["content"]).strip()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError) as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"API failed ({model}): {last_err}")


def parse_delimited_posts(raw: str, expected_n: int) -> List[str]:
    """Robustly parse <<<POST>>>-delimited items (handles quotes & multi-paragraph \n\n cleanly)."""
    if not raw:
        return []
    text = raw.strip()
    # Strip thinking tags if any model emits them
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    # Remove outer code fences if present
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    parts = [p.strip() for p in re.split(r"<<<\s*POST\s*>>>", text) if p.strip()]
    cleaned: List[str] = []
    for p in parts:
        # Remove leading numbering like "1. " or "【话题1】" if model added it
        p = re.sub(r"^(?:【[^】]{1,20}】|\d{1,2}[\.、\)]\s*|话题\s*\d+\s*[:：]\s*)", "", p).strip()
        if 35 <= len(p) <= 950:
            cleaned.append(p)
    return cleaned[: expected_n + 2]


def build_api_jobs() -> List[Dict[str, object]]:
    rng = random.Random(2026122405)
    zh_extra = load_extra_real_zhihu_topics(rng)
    zh_id_pool = ID_SEEDS_ZH + zh_extra
    zh_ood_pool = list(OOD_SEEDS_ZH)
    en_id_pool = list(ID_SEEDS_EN)
    en_ood_pool = list(OOD_SEEDS_EN)

    # 5 diverse train/val LLM families; 6th family (`tencent/hy4`) strictly held out for cross-model OOD!
    train_models = [
        "deepseek/deepseek-flash",
        "kimi/k3.2-flash",
        "openai/gpt-6-luna",
        "z-ai/glm-5.3-flash",
        "tencent/hy4.1-flash",
    ]
    ood_models = [
        "tencent/hy4",
        "deepseek/deepseek-flash",
        "openai/gpt-6-luna",
    ]

    # Target ~3,000 ultra-diverse authentic posts across all 7 styles & 6 model families
    style_batches = [
        # (style, id_batches_per_train_model, ood_batches_per_ood_model)
        ("ai_metaphor_zh", 10, 3),      # 5*10*8 = 400 ID, 3*3*8 = 72 OOD
        ("ai_commentary_zh", 9, 3),     # 360 ID, 72 OOD
        ("x_bait_zh", 12, 3),           # 480 ID, 72 OOD
        ("x_hybrid_zh", 6, 2),          # 240 ID, 48 OOD
        ("ai_prose_en", 9, 3),          # 360 ID, 72 OOD
        ("x_linkedin_bait_en", 11, 3),  # 440 ID, 72 OOD
        ("x_hybrid_en", 5, 2),          # 200 ID, 48 OOD
    ]

    jobs: List[Dict[str, object]] = []
    jid = 0
    for style, id_per_m, ood_per_m in style_batches:
        spec = STYLE_BRIEFS[style]
        lang = spec["lang"]
        # Replace JSON instruction in header with ultra-reliable <<<POST>>> separator instruction
        base_hdr = re.sub(
            r"(?:只输出一个合法的 JSON 字符串数组.*|Output ONLY a valid JSON array.*)",
            "",
            str(spec["prompt_header"]),
        ).strip()
        if lang == "zh":
            fmt_rule = (
                "输出格式要求：严格用独占一行的 <<<POST>>> 分隔每条正文，直接输出正文内容，"
                "不要写序号、不要写话题标题、不要写任何开场白或解释。"
            )
        else:
            fmt_rule = (
                "OUTPUT FORMAT: Separate each post with a standalone line containing <<<POST>>>. "
                "Output ONLY the raw post texts—no numbering, no topic headers, no preamble or explanation."
            )

        # ID batches across all 5 train model families
        id_pool = zh_id_pool if lang == "zh" else en_id_pool
        for m in train_models:
            for _ in range(id_per_m):
                jid += 1
                topics = rng.sample(id_pool, k=8)
                t_lines = "\n".join(f"- {t}" for t in topics)
                prompt = f"{base_hdr}\n{fmt_rule}\n\nTopics ({len(topics)}):\n{t_lines}"
                jobs.append(
                    {
                        "job_id": f"api_{jid:04d}_{style}_id",
                        "backend": m,
                        "style": style,
                        "lang": lang,
                        "split_pool": "id",
                        "topics": topics,
                        "dim_a_range": list(spec["dim_a"]),
                        "dim_b_range": list(spec["dim_b"]),
                        "prompt": prompt,
                    }
                )

        # OOD batches on unseen OOD topics + unseen `tencent/hy4` model family
        ood_pool = zh_ood_pool if lang == "zh" else en_ood_pool
        for m in ood_models:
            for _ in range(ood_per_m):
                jid += 1
                topics = rng.sample(ood_pool, k=8)
                t_lines = "\n".join(f"- {t}" for t in topics)
                prompt = f"{base_hdr}\n{fmt_rule}\n\nTopics ({len(topics)}):\n{t_lines}"
                jobs.append(
                    {
                        "job_id": f"api_{jid:04d}_{style}_ood",
                        "backend": m,
                        "style": style,
                        "lang": lang,
                        "split_pool": "ood",
                        "topics": topics,
                        "dim_a_range": list(spec["dim_a"]),
                        "dim_b_range": list(spec["dim_b"]),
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
    out_file = CACHE_DIR / "dev63_llm_slop.jsonl"

    # Smoke-test all 6 models first so we catch any invalid model alias immediately
    models_to_check = [
        "deepseek/deepseek-flash",
        "kimi/k3.2-flash",
        "openai/gpt-6-luna",
        "z-ai/glm-5.3-flash",
        "tencent/hy4.1-flash",
        "tencent/hy4",
    ]
    print("Smoke-testing all 6 LLM families on API endpoint...", flush=True)
    working_models = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(call_chat_api, api_key, m, "Reply with OK only.", 30): m for m in models_to_check}
        for fut in concurrent.futures.as_completed(futs):
            m = futs[fut]
            try:
                ans = fut.result()
                print(f"  OK  {m:26s} -> {ans[:30]!r}", flush=True)
                working_models.add(m)
            except Exception as e:
                print(f"  FAIL {m:25s} -> {e}", flush=True)

    if not working_models:
        raise SystemExit("No models responded on API!")

    jobs = [j for j in build_api_jobs() if j["backend"] in working_models]

    done_ids = set()
    if out_file.exists():
        for ln in out_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip().endswith("}"):
                try:
                    done_ids.add(json.loads(ln).get("job_id"))
                except Exception:
                    pass
    todo = [j for j in jobs if j["job_id"] not in done_ids]
    print(f"Running {len(todo)} API batch jobs (already_done={len(done_ids)}, concurrency=18)...", flush=True)

    t_start = time.time()
    total_items = 0
    by_model: Dict[str, int] = {}

    def run_job(j: Dict[str, object]) -> Tuple[str, str, int, str]:
        t0 = time.time()
        try:
            raw = call_chat_api(api_key, str(j["backend"]), str(j["prompt"]), timeout=90)
            posts = parse_delimited_posts(raw, len(j["topics"]))
            if posts:
                with LOCK:
                    with out_file.open("a", encoding="utf-8") as f:
                        for idx, txt in enumerate(posts):
                            topic = j["topics"][idx] if idx < len(j["topics"]) else j["topics"][0]
                            rec = {
                                "job_id": j["job_id"],
                                "backend": j["backend"],
                                "style": j["style"],
                                "lang": j["lang"],
                                "split_pool": j["split_pool"],
                                "topic_seed": topic,
                                "dim_a_range": j["dim_a_range"],
                                "dim_b_range": j["dim_b_range"],
                                "text": txt,
                            }
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return str(j["job_id"]), str(j["backend"]), len(posts), f"{time.time() - t0:.1f}s"
        except Exception as e:
            return str(j["job_id"]), str(j["backend"]), 0, f"ERR:{str(e)[:60]}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=18) as ex:
        futs = [ex.submit(run_job, j) for j in todo]
        for k, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            jid, m, cnt, info = fut.result()
            total_items += cnt
            by_model[m] = by_model.get(m, 0) + cnt
            if k % 25 == 0 or cnt == 0 or k == len(todo):
                print(
                    f"  [{k:3d}/{len(todo)}] {jid:28s} ({m:23s}) -> {cnt:2d} posts ({info}) | total={total_items}",
                    flush=True,
                )

    print(f"DONE in {time.time() - t_start:.1f}s! Generated {total_items} real multi-model posts -> {out_file}", flush=True)
    print(f"Breakdown by model family: {json.dumps(by_model, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
