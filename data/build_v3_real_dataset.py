"""Build v3 open-world bilingual dataset (`data/real_v3_dataset.jsonl`) anchored by >90% REAL
multi-model Human vs AI & Marketing/Clickbait corpora with ZERO keyword-list circularity.

Real Multi-Model Sources:
- ZH Human: GitHub Issues (repo-separated), HC3-Chinese human (baike/open_qa/finance/law/psych;
  medicine held out), Zhihu-KOL, ZH Wikipedia.
- ZH AI-ese (Dim A, NO keyword filter!): DeepSeek-R1 Chinese prose (`Chinese-DeepSeek-R1-Distill`),
  HC3-Chinese ChatGPT answers across 6 domains (medicine held out).
- ZH Clickbait/Marketing (Dim B): Real WeChat Ad/Marketing articles (`WechatArticle_Advertisement`)
  + small template-disjoint X-style Chinese newsroom supplement.
- EN Human: GitHub Issues (repo-separated), X/Twitter real human tweets (`tweet-human-vs-ai-v5`,
  official eval held out), Sebastian Raschka's `human-vs-ai-50k` human blogs/wiki,
  HC3-English human (Reddit ELI5, Wiki-CSAI; finance held out), EN Wikipedia, tweet_eval, non-clickbait.
- EN AI-ese (Dim A, NO keyword filter!): Real counterfactual AI tweets (`tweet-human-vs-ai-v5`,
  Claude Opus/GPT/Gemini; official eval held out), `human-vs-ai-50k` multi-provider AI essays,
  HC3-English ChatGPT answers (finance held out).
- EN Clickbait (Dim B): `clickbait_title_classification` + `Multilingual_Clickbait_Dataset`
  + small template-disjoint X-thread supplement.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

import build_seed_dataset as seed_gen  # noqa: E402
from fetch_and_build_real_dataset import (  # noqa: E402
    clean_clip,
    fetch_github_issues,
    fetch_hf_rows_paginated,
    fetch_json_cached,
    fetch_jsonl_head_cached,
    is_zh_dominant,
)
from slop_filter.splits import load_jsonl, verify_no_leakage  # noqa: E402


def download_text_cached(cache_name: str, url: str, max_bytes: Optional[int] = None, timeout: int = 35) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = CACHE_DIR / cache_name
    if cpath.exists():
        return cpath.read_text(encoding="utf-8", errors="ignore")
    headers = {"User-Agent": "slop-filter-v3/1.0"}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    last_err = None
    for attempt in range(5):
        try:
            time.sleep(1.2 if attempt == 0 else min(3.0 * (2 ** attempt), 25.0))
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            cpath.write_text(raw, encoding="utf-8")
            return raw
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 429:
                wait_s = min(5.0 * (attempt + 1), 25.0)
                print(f"  [429 backoff] {cache_name}: sleeping {wait_s:.0f}s (attempt {attempt + 1}/5)...")
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def fetch_hf_rows_polite(
    prefix: str,
    dataset: str,
    config: str,
    split: str,
    offsets: List[int],
    page_size: int = 100,
) -> List[Dict]:
    out: List[Dict] = []
    for off in offsets:
        cname = f"{prefix}_{off}_{page_size}.json"
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={off}&length={page_size}"
        )
        try:
            raw = download_text_cached(cname, url, max_bytes=None, timeout=25)
            data = json.loads(raw)
            for item in data.get("rows", []):
                out.append(item["row"])
        except Exception as e:
            print(f"  [warn] polite HF fetch {cname} failed: {e}")
            break
    return out


def strip_deepseek_think(output: str) -> Optional[str]:
    """Strip <think>...</think> reasoning block and skip math/code/LaTeX-heavy responses."""
    if not isinstance(output, str):
        return None
    if "</think>" in output:
        ans = output.split("</think>", 1)[1].strip()
    else:
        ans = output.strip()
    # Skip math formulas, programming code dumps, or overly robotic markdown tables
    if any(tok in ans for tok in ("\\frac", "\\begin", "$$", "```", "#include", "def ", "import ", "SELECT ")):
        return None
    if not is_zh_dominant(ans):
        return None
    return ans


def chunk_to_post(text: str, rng: random.Random, min_len: int = 55, max_len: int = 620) -> Optional[str]:
    """Extract a coherent social-post-sized passage (prevents long-essay length bias)."""
    if not isinstance(text, str):
        return None
    t = text.strip()
    if len(t) < min_len:
        return None
    target_max = rng.randint(180, max_len)
    if len(t) <= target_max:
        return t
    # Prefer slicing on paragraph or sentence boundary from beginning or a middle paragraph
    paras = [p.strip() for p in re.split(r"\n{2,}", t) if len(p.strip()) >= 30]
    if len(paras) >= 3 and rng.random() < 0.45:
        start = rng.randint(0, len(paras) - 2)
        chunk = "\n\n".join(paras[start : start + 2])
        if min_len <= len(chunk) <= max_len:
            return chunk
    return clean_clip(t, min_len=min_len, max_len=target_max)


def main() -> None:
    rng = random.Random(2026122403)
    seen: set = set()
    rows: List[Dict[str, object]] = []
    counter = 0

    # Load blind benchmark texts to guarantee ZERO accidental overlap!
    blind_path = ROOT / "data" / "blind_unseen_benchmark.json"
    blind_keys = set()
    if blind_path.exists():
        for b in json.loads(blind_path.read_text(encoding="utf-8")):
            blind_keys.add(re.sub(r"\s+", " ", b["text"].strip())[:160])

    def add_row(
        text: Optional[str],
        lang: str,
        topic: str,
        style_family: str,
        template_group: str,
        dim_a: float,
        dim_b: float,
        split: str,
        is_hard_neg: bool = False,
        author_cluster: str = "real",
    ) -> bool:
        nonlocal counter
        if not text:
            return False
        cleaned = text.strip()
        key = re.sub(r"\s+", " ", cleaned)[:200]
        if len(key) < 18 or key in seen or key[:160] in blind_keys:
            return False
        seen.add(key)
        counter += 1
        rows.append(
            {
                "id": f"{split}_{lang}_{topic}_{counter:05d}",
                "text": cleaned,
                "lang": lang,
                "topic": topic,
                "author_cluster": author_cluster,
                "style_family": style_family,
                "template_group": template_group,
                "dim_a": round(float(dim_a), 3),
                "dim_b": round(float(dim_b), 3),
                "is_hard_negative": bool(is_hard_neg),
                "split": split,
            }
        )
        return True

    # =========================================================================
    # 1. REAL GITHUB ISSUES (ZH + EN, repo-separated; openRin/Rin strictly held out!)
    # =========================================================================
    print("1/8 Loading cached real GitHub Issues (ZH & EN, repo-separated)...")
    for repo in ["ant-design/ant-design", "clash-verge-rev/clash-verge-rev"]:
        iss = [t for t in fetch_github_issues(repo, pages=1) if is_zh_dominant(t)]
        rng.shuffle(iss)
        for i, t in enumerate(iss):
            sp = "val_id" if i < 12 else "train"
            add_row(t, "zh", "github_issue", "real_github_issue", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=repo)

    for repo in ["rust-lang/rust", "microsoft/vscode", "tailwindlabs/tailwindcss"]:
        iss = [t for t in fetch_github_issues(repo, pages=1) if not is_zh_dominant(t)]
        rng.shuffle(iss)
        for i, t in enumerate(iss):
            sp = "val_id" if i < 15 else "train"
            add_row(t, "en", "github_issue", "real_github_issue", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=repo)

    # Strictly held-out real wild GitHub repos!
    for repo in ["openRin/Rin", "halo-dev/halo"]:
        for t in fetch_github_issues(repo, pages=1):
            if is_zh_dominant(t):
                add_row(t, "zh", "wild_github_rin_halo", "real_github_issue", "none", 0.0, 0.0, "test_wild_human", is_hard_neg=True, author_cluster=repo)
    for repo in ["vitejs/vite", "fastapi/fastapi"]:
        for t in fetch_github_issues(repo, pages=1):
            if not is_zh_dominant(t):
                add_row(t, "en", "wild_github_vite_fastapi", "real_github_issue", "none", 0.0, 0.0, "test_wild_human", is_hard_neg=True, author_cluster=repo)

    # =========================================================================
    # 2. REAL X/TWITTER COUNTERFACTUAL PAIRS (`poseljacob/tweet-human-vs-ai-v5`)
    # =========================================================================
    print("2/8 Fetching real X/Twitter Human vs AI pairs (poseljacob/tweet-human-vs-ai-v5)...")
    tw_train_raw = download_text_cached(
        "tweet_hvai_train_v5.jsonl",
        "https://huggingface.co/datasets/poseljacob/tweet-human-vs-ai-v5/resolve/main/human_vs_ai_train_v5.jsonl",
    )
    tw_eval_raw = download_text_cached(
        "tweet_hvai_eval_v5.jsonl",
        "https://huggingface.co/datasets/poseljacob/tweet-human-vs-ai-v5/resolve/main/human_vs_ai_eval_v5.jsonl",
    )
    tw_tr_items = [json.loads(ln) for ln in tw_train_raw.splitlines() if ln.strip().endswith("}")]
    tw_ev_items = [json.loads(ln) for ln in tw_eval_raw.splitlines() if ln.strip().endswith("}")]
    # Group-split train vs val_id by author so NO X author leaks across train and val!
    tw_authors = sorted({str(x.get("author", "unknown")) for x in tw_tr_items})
    rng.shuffle(tw_authors)
    val_authors = set(tw_authors[: max(len(tw_authors) // 6, 1)])
    tw_h_cnt, tw_ai_cnt = 0, 0
    for it in tw_tr_items:
        txt = clean_clip(it.get("text"), 25, 600)
        if not txt:
            continue
        is_human = str(it.get("source", "")).lower() == "human" or int(it.get("label", 0)) == 1
        auth = str(it.get("author", "unknown"))
        sp = "val_id" if auth in val_authors else "train"
        if is_human:
            if add_row(txt, "en", "real_x_tweets", "real_x_human", "none", 0.0, 0.0, sp, author_cluster=auth):
                tw_h_cnt += 1
        else:
            if add_row(txt, "en", "real_x_tweets", "real_x_ai", "none", rng.uniform(0.84, 0.96), rng.uniform(0.0, 0.15), sp, author_cluster=auth):
                tw_ai_cnt += 1

    # Official held-out eval split -> test_ood & test_wild_human!
    for it in tw_ev_items:
        txt = clean_clip(it.get("text"), 25, 600)
        if not txt:
            continue
        is_human = str(it.get("source", "")).lower() == "human" or int(it.get("label", 0)) == 1
        auth = str(it.get("author", "unknown"))
        if is_human:
            add_row(txt, "en", "ood_real_x_tweets", "real_x_human", "none", 0.0, 0.0, "test_ood", author_cluster=auth)
        else:
            add_row(txt, "en", "ood_real_x_tweets", "real_x_ai", "none", rng.uniform(0.84, 0.96), rng.uniform(0.0, 0.15), "test_ood", author_cluster=auth)
    print(f"  tweet-human-vs-ai-v5: train/val human={tw_h_cnt}, ai={tw_ai_cnt}; official eval={len(tw_ev_items)}")

    # =========================================================================
    # 3. REAL HC3-CHINESE & HC3-ENGLISH (ALL natural human vs ChatGPT, ZERO keyword filter!)
    # =========================================================================
    print("3/8 Loading real HC3-Chinese (6 domains) & HC3-English (3 domains) — NO keyword filter...")
    hc3_zh_files = [
        ("hc3_zh_baike.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/baike.jsonl", "hc3_baike"),
        ("hc3_zh_openqa.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/open_qa.jsonl", "hc3_openqa"),
        ("hc3_zh_finance.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/finance.jsonl", "hc3_finance"),
        ("hc3_zh_law.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/law.jsonl", "hc3_law"),
        ("hc3_zh_psych.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/psychology.jsonl", "hc3_psych"),
        ("hc3_zh_medicine.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/medicine.jsonl", "hc3_medicine"),
    ]
    zh_hc3_h_added, zh_hc3_a_added = 0, 0
    for fname, url, dom in hc3_zh_files:
        raw = download_text_cached(fname, url, max_bytes=3_000_000)
        items = []
        for ln in raw.splitlines():
            ln = ln.strip()
            if ln.endswith("}"):
                try:
                    items.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
        rng.shuffle(items)
        is_ood_dom = dom == "hc3_medicine"
        h_cap = 80 if is_ood_dom else 380
        a_cap = 110 if is_ood_dom else 340
        h_c, a_c = 0, 0
        for it in items:
            if h_c < h_cap and it.get("human_answers"):
                txt = chunk_to_post(it["human_answers"][0], rng, 45, 620)
                if txt:
                    if is_ood_dom:
                        sp = "test_wild_human" if h_c < 60 else "test_ood"
                        top = "wild_hc3_zh_med" if sp == "test_wild_human" else "ood_hc3_zh_med"
                    else:
                        sp = "val_id" if h_c < 45 else "train"
                        top = dom
                    if add_row(txt, "zh", top, "real_hc3_human", "none", 0.0, 0.0, sp, is_hard_neg=("不是" in txt and "而是" in txt)):
                        h_c += 1
                        zh_hc3_h_added += 1
            if a_c < a_cap and it.get("chatgpt_answers"):
                txt = chunk_to_post(it["chatgpt_answers"][0], rng, 85, 620)
                if txt:
                    if is_ood_dom:
                        sp, top = "test_ood", "ood_hc3_zh_med"
                    else:
                        sp = "val_id" if a_c < 45 else "train"
                        top = dom
                    if add_row(txt, "zh", top, "real_hc3_ai", "none", rng.uniform(0.84, 0.96), rng.uniform(0.0, 0.06), sp):
                        a_c += 1
                        zh_hc3_a_added += 1

    hc3_en_files = [
        ("hc3_en_eli5.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/reddit_eli5.jsonl", "hc3_eli5"),
        ("hc3_en_wiki.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/wiki_csai.jsonl", "hc3_wikics"),
        ("hc3_en_finance.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/finance.jsonl", "hc3_en_fin"),
    ]
    en_hc3_h_added, en_hc3_a_added = 0, 0
    for fname, url, dom in hc3_en_files:
        raw = download_text_cached(fname, url, max_bytes=3_500_000)
        items = []
        for ln in raw.splitlines():
            ln = ln.strip()
            if ln.endswith("}"):
                try:
                    items.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
        rng.shuffle(items)
        is_ood_dom = dom == "hc3_en_fin"
        h_cap = 90 if is_ood_dom else 550
        a_cap = 110 if is_ood_dom else 480
        h_c, a_c = 0, 0
        for it in items:
            if h_c < h_cap and it.get("human_answers"):
                txt = chunk_to_post(it["human_answers"][0], rng, 45, 650)
                if txt:
                    if is_ood_dom:
                        sp = "test_wild_human" if h_c < 60 else "test_ood"
                        top = "wild_hc3_en_fin" if sp == "test_wild_human" else "ood_hc3_en_fin"
                    else:
                        sp = "val_id" if h_c < 70 else "train"
                        top = dom
                    if add_row(txt, "en", top, "real_hc3_human", "none", 0.0, 0.0, sp):
                        h_c += 1
                        en_hc3_h_added += 1
            if a_c < a_cap and it.get("chatgpt_answers"):
                txt = chunk_to_post(it["chatgpt_answers"][0], rng, 90, 650)
                if txt:
                    if is_ood_dom:
                        sp, top = "test_ood", "ood_hc3_en_fin"
                    else:
                        sp = "val_id" if a_c < 65 else "train"
                        top = dom
                    if add_row(txt, "en", top, "real_hc3_ai", "none", rng.uniform(0.84, 0.96), rng.uniform(0.0, 0.06), sp):
                        a_c += 1
                        en_hc3_a_added += 1
    print(f"  HC3 added (ZERO keyword filter): zh_h={zh_hc3_h_added}, zh_ai={zh_hc3_a_added}, en_h={en_hc3_h_added}, en_ai={en_hc3_a_added}")

    # =========================================================================
    # 4. REAL MODERN CHINESE LLM PROSE (`Chinese-DeepSeek-R1-Distill-data-110k-SFT`)
    #    Single-request Range download (14 MB -> ~2,000+ real Chinese DeepSeek responses!)
    # =========================================================================
    print("4/8 Fetching real Chinese DeepSeek-R1 prose in ONE bulk Range download...")
    ds_raw = download_text_cached(
        "deepseek_r1_110k_head.jsonl",
        "https://huggingface.co/datasets/Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT/resolve/main/distill_r1_110k_sft.jsonl",
        max_bytes=14_000_000,
        timeout=60,
    )
    ds_rows: List[Dict] = []
    for ln in ds_raw.splitlines():
        ln = ln.strip()
        if ln.endswith("}"):
            try:
                ds_rows.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    rng.shuffle(ds_rows)
    ds_added = 0
    for it in ds_rows:
        ans = strip_deepseek_think(it.get("output", ""))
        txt = chunk_to_post(ans, rng, 85, 620) if ans else None
        if not txt:
            continue
        if ds_added < 130:
            sp, top = "test_ood", "ood_deepseek_zh"
        elif ds_added < 250:
            sp, top = "val_id", "real_deepseek_zh"
        elif ds_added < 1250:
            sp, top = "train", "real_deepseek_zh"
        else:
            break
        if add_row(txt, "zh", top, "real_deepseek_ai", "none", rng.uniform(0.86, 0.97), rng.uniform(0.0, 0.06), sp):
            ds_added += 1
    print(f"  DeepSeek-R1 real Chinese AI prose added: {ds_added} (from {len(ds_rows)} raw rows)")

    # =========================================================================
    # 5. REAL MULTI-PROVIDER ENGLISH BLOG/WIKI HUMAN vs AI (`rasbt/human-vs-ai-50k`)
    # =========================================================================
    print("5/8 Fetching real multi-provider English Human vs AI (rasbt/human-vs-ai-50k)...")
    rasbt_h_rows = fetch_hf_rows_polite("rasbt_h", "rasbt/human-vs-ai-50k", "default", "train", list(range(0, 600, 100)))
    rasbt_a_rows = fetch_hf_rows_polite("rasbt_a", "rasbt/human-vs-ai-50k", "default", "train", list(range(25000, 25800, 100)))

    rng.shuffle(rasbt_h_rows)
    rng.shuffle(rasbt_a_rows)
    rh_cnt, ra_cnt = 0, 0
    for it in rasbt_h_rows:
        if int(it.get("label", 0)) != 0:
            continue
        txt = chunk_to_post(str(it.get("text", "")), rng, 70, 650)
        if not txt:
            continue
        if rh_cnt < 70:
            sp, top = "val_id", "real_rasbt_human"
        elif rh_cnt < 520:
            sp, top = "train", "real_rasbt_human"
        else:
            break
        if add_row(txt, "en", top, "real_blog_human", "none", 0.0, 0.0, sp):
            rh_cnt += 1

    for it in rasbt_a_rows:
        if int(it.get("label", 0)) != 1:
            continue
        txt = chunk_to_post(str(it.get("text", "")), rng, 85, 650)
        if not txt:
            continue
        if ra_cnt < 100:
            sp, top = "test_ood", "ood_rasbt_ai"
        elif ra_cnt < 180:
            sp, top = "val_id", "real_rasbt_ai"
        elif ra_cnt < 750:
            sp, top = "train", "real_rasbt_ai"
        else:
            break
        if add_row(txt, "en", top, "real_multi_llm_ai", "none", rng.uniform(0.86, 0.97), rng.uniform(0.0, 0.06), sp):
            ra_cnt += 1
    print(f"  rasbt human-vs-ai-50k added: human={rh_cnt}, multi_llm_ai={ra_cnt}")

    # =========================================================================
    # 6. REAL CHINESE WECHAT MARKETING/AD COPY + REAL CLICKBAIT + ZHIHU/WIKI/TWEETS
    # =========================================================================
    print("6/8 Loading real WeChat marketing copy, Zhihu, Wikipedia, EN Tweets & Clickbait...")
    # WeChat Ad/Marketing articles (real Chinese promotional/marketing-account prose -> Dim B + mild Dim A!)
    wc_raw = download_text_cached(
        "wechat_ad_sft.json",
        "https://huggingface.co/datasets/zrrraa/WechatArticle_Advertisement/resolve/main/sft_data.json",
    )
    wc_items = json.loads(wc_raw)
    wc_chunks: List[str] = []
    for it in wc_items:
        out = str(it.get("output", "")).strip()
        paras = [p.strip() for p in re.split(r"\n{2,}", out) if len(p.strip()) >= 45]
        for k in range(0, len(paras), 2):
            ch = "\n\n".join(paras[k : k + 2])
            c = clean_clip(ch, 60, 520)
            if c:
                wc_chunks.append(c)
    rng.shuffle(wc_chunks)
    wc_added = 0
    for txt in wc_chunks:
        if wc_added < 55:
            sp, top = "test_ood", "ood_wechat_ad_zh"
        elif wc_added < 105:
            sp, top = "val_id", "real_wechat_ad_zh"
        elif wc_added < 380:
            sp, top = "train", "real_wechat_ad_zh"
        else:
            break
        if add_row(txt, "zh", top, "real_wechat_marketing", "none", rng.uniform(0.20, 0.40), rng.uniform(0.82, 0.95), sp):
            wc_added += 1
    print(f"  Real Chinese WeChat marketing chunks added: {wc_added}")

    # Real Zhihu KOL human answers (NO AI-cue filtering so we don't bias Zhihu!)
    zhihu_rows = fetch_hf_rows_paginated("zhihu_kol", "wangrui6/Zhihu-KOL", "default", "train", total=700)
    rng.shuffle(zhihu_rows)
    zh_kept = 0
    for item in zhihu_rows:
        c = chunk_to_post(str(item.get("RESPONSE", "")), rng, 45, 650)
        if not c:
            continue
        if zh_kept < 75:
            sp, top = "test_wild_human", "wild_zhihu"
        elif zh_kept < 145:
            sp, top = "val_id", "real_zhihu"
        elif zh_kept < 560:
            sp, top = "train", "real_zhihu"
        else:
            break
        if add_row(c, "zh", top, "real_zhihu_human", "none", 0.0, 0.0, sp, is_hard_neg=("不是" in c and "而是" in c)):
            zh_kept += 1

    # Real ZH & EN Wikipedia
    for lang, prefix, cfg_name in [("zh", "wiki_zh", "20231101.zh"), ("en", "wiki_en", "20231101.en")]:
        wrows = fetch_hf_rows_paginated(prefix, "wikimedia/wikipedia", cfg_name, "train", total=400)
        rng.shuffle(wrows)
        kept = 0
        for item in wrows:
            c = chunk_to_post(str(item.get("text", "")), rng, 90, 650)
            if not c:
                continue
            if kept < 40:
                sp, top = "test_wild_human", f"wild_wiki_{lang}"
            elif kept < 80:
                sp, top = "val_id", f"real_wiki_{lang}"
            elif kept < 300:
                sp, top = "train", f"real_wiki_{lang}"
            else:
                break
            if add_row(c, lang, top, "real_wiki_human", "none", 0.0, 0.0, sp):
                kept += 1

    # Real EN Tweets
    tweet_en_rows = fetch_hf_rows_paginated("tweet_en", "cardiffnlp/tweet_eval", "sentiment", "train", total=700)
    rng.shuffle(tweet_en_rows)
    tw_kept = 0
    for item in tweet_en_rows:
        c = clean_clip(str(item.get("text", "")), 25, 400)
        if not c:
            continue
        if tw_kept < 70:
            sp, top = "test_wild_human", "wild_tweet_en"
        elif tw_kept < 140:
            sp, top = "val_id", "real_tweet_en"
        elif tw_kept < 520:
            sp, top = "train", "real_tweet_en"
        else:
            break
        if add_row(c, "en", top, "real_tweet_human", "none", 0.0, 0.0, sp):
            tw_kept += 1

    # Real EN Clickbait vs Normal Headlines (marksverdhei already cached + polite multi_cb)
    cb_rows_1 = fetch_hf_rows_paginated("clickbait_en", "marksverdhei/clickbait_title_classification", "default", "train", total=800)
    cb_rows_2 = fetch_hf_rows_polite("multi_cb_en", "christinacdl/Multilingual_Clickbait_Dataset", "default", "train", list(range(0, 500, 100)))
    cb_pos, cb_neg = 0, 0
    combined_cb = [(str(x.get("title", "")), int(x.get("clickbait", 0)) == 1) for x in cb_rows_1] + [
        (str(x.get("text", "")), str(x.get("label", "0")) == "1") for x in cb_rows_2
    ]
    rng.shuffle(combined_cb)
    for raw_t, is_cb in combined_cb:
        c = clean_clip(raw_t, 20, 260)
        if not c:
            continue
        if is_cb:
            if cb_pos < 80:
                sp, top = "test_ood", "ood_real_clickbait_en"
            elif cb_pos < 160:
                sp, top = "val_id", "real_clickbait_en"
            elif cb_pos < 650:
                sp, top = "train", "real_clickbait_en"
            else:
                continue
            if add_row(c, "en", top, "real_clickbait_headline", "none", 0.0, rng.uniform(0.82, 0.96), sp):
                cb_pos += 1
        else:
            if cb_neg < 60:
                sp, top = "val_id", "real_news_en"
            elif cb_neg < 360:
                sp, top = "train", "real_news_en"
            else:
                continue
            if add_row(c, "en", top, "real_news_headline", "none", 0.0, 0.0, sp):
                cb_neg += 1

    # =========================================================================
    # 7. SMALL TARGETED X-STYLE SUPPLEMENT (~12% of train, strictly template-disjoint!)
    #    Only covers X-specific ZH/EN clickbait/newsroom tropes & curated hard negatives.
    # =========================================================================
    print("7/8 Adding small targeted X-style newsroom supplement & adversarial hard negatives...")
    zh_hn_tr, zh_hn_va, zh_hn_oo = seed_gen.split_builders(seed_gen.ZH_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    zh_ai_tr, zh_ai_va, zh_ai_oo = seed_gen.split_builders(seed_gen.ZH_AI_BUILDERS, val_count=2, ood_count=3)
    zh_cb_tr, zh_cb_va, zh_cb_oo = seed_gen.split_builders(seed_gen.ZH_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)
    zh_hy_tr, zh_hy_va, zh_hy_oo = seed_gen.split_builders(seed_gen.ZH_HYBRID_BUILDERS, val_count=1, ood_count=1)
    zh_bd_tr, zh_bd_va, zh_bd_oo = seed_gen.split_builders(seed_gen.ZH_BORDERLINE_BUILDERS, val_count=1, ood_count=1)

    en_hn_tr, en_hn_va, en_hn_oo = seed_gen.split_builders(seed_gen.EN_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    en_ai_tr, en_ai_va, en_ai_oo = seed_gen.split_builders(seed_gen.EN_AI_BUILDERS, val_count=2, ood_count=3)
    en_cb_tr, en_cb_va, en_cb_oo = seed_gen.split_builders(seed_gen.EN_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)
    en_hy_tr, en_hy_va, en_hy_oo = seed_gen.split_builders(seed_gen.EN_HYBRID_BUILDERS, val_count=1, ood_count=1)
    en_bd_tr, en_bd_va, en_bd_oo = seed_gen.split_builders(seed_gen.EN_BORDERLINE_BUILDERS, val_count=1, ood_count=1)

    zh_ai_tr = zh_ai_tr + [("zh_ai_comp", seed_gen._comp_zh_ai)] * 3
    zh_cb_tr = zh_cb_tr + [("zh_cb_comp", seed_gen._comp_zh_cb)] * 3
    en_ai_tr = en_ai_tr + [("en_ai_comp", seed_gen._comp_en_ai)] * 3
    en_cb_tr = en_cb_tr + [("en_cb_comp", seed_gen._comp_en_cb)] * 3

    seed_seen: set = set()
    # Keep supplement intentionally compact (~10-15%) so real multi-model corpora dominate!
    for lang, topics_map, b_hn, b_ai, b_cb, b_hy, b_bd in [
        ("zh", seed_gen.ID_TOPICS_ZH, zh_hn_tr, zh_ai_tr, zh_cb_tr, zh_hy_tr, zh_bd_tr),
        ("en", seed_gen.ID_TOPICS_EN, en_hn_tr, en_ai_tr, en_cb_tr, en_hy_tr, en_bd_tr),
    ]:
        specs = [
            ("hard_negative", b_hn, (0.0, 0.04), (0.0, 0.04), True, 16),
            ("x_ai_commentary", b_ai, (0.88, 0.98), (0.0, 0.08), False, 14),
            ("x_clickbait", b_cb, (0.0, 0.08), (0.88, 0.98), False, 34),
            ("x_hybrid", b_hy, (0.86, 0.98), (0.86, 0.98), False, 12),
            ("x_borderline", b_bd, (0.25, 0.42), (0.38, 0.52), False, 8),
        ]
        for r_item in seed_gen.generate_split_samples("train", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, r_item["topic"], r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "train", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    for lang, topics_map, b_hn, b_ai, b_cb, b_hy, b_bd in [
        ("zh", seed_gen.ID_TOPICS_ZH, zh_hn_va, zh_ai_va, zh_cb_va, zh_hy_va, zh_bd_va),
        ("en", seed_gen.ID_TOPICS_EN, en_hn_va, en_ai_va, en_cb_va, en_hy_va, en_bd_va),
    ]:
        specs = [
            ("hard_negative", b_hn, (0.0, 0.04), (0.0, 0.04), True, 6),
            ("x_ai_commentary", b_ai, (0.88, 0.98), (0.0, 0.08), False, 5),
            ("x_clickbait", b_cb, (0.0, 0.08), (0.88, 0.98), False, 8),
            ("x_hybrid", b_hy, (0.86, 0.98), (0.86, 0.98), False, 3),
            ("x_borderline", b_bd, (0.25, 0.42), (0.38, 0.52), False, 2),
        ]
        for r_item in seed_gen.generate_split_samples("val_id", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, r_item["topic"], r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "val_id", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    for lang, topics_map, b_hn, b_ai, b_cb, b_hy, b_bd in [
        ("zh", seed_gen.OOD_TOPICS_ZH, zh_hn_oo, zh_ai_oo, zh_cb_oo, zh_hy_oo, zh_bd_oo),
        ("en", seed_gen.OOD_TOPICS_EN, en_hn_oo, en_ai_oo, en_cb_oo, en_hy_oo, en_bd_oo),
    ]:
        specs = [
            ("hard_negative", b_hn, (0.0, 0.04), (0.0, 0.04), True, 10),
            ("x_ai_commentary", b_ai, (0.88, 0.98), (0.0, 0.08), False, 10),
            ("x_clickbait", b_cb, (0.0, 0.08), (0.88, 0.98), False, 14),
            ("x_hybrid", b_hy, (0.86, 0.98), (0.86, 0.98), False, 4),
            ("x_borderline", b_bd, (0.25, 0.42), (0.38, 0.52), False, 3),
        ]
        for r_item in seed_gen.generate_split_samples("test_ood", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, r_item["topic"], r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "test_ood", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    # Curated hard negatives + unseen OOD hard negatives
    for i, (lang, topic, txt) in enumerate(seed_gen.CURATED_HARD_NEGATIVES, start=1):
        add_row(txt, lang, topic, "hard_negative", "none", 0.0, 0.0, "test_hard_neg", is_hard_neg=True, author_cluster=f"curated_{i}")
    for lang, topics_map, b_hn in [("zh", seed_gen.OOD_TOPICS_ZH, zh_hn_oo), ("en", seed_gen.OOD_TOPICS_EN, en_hn_oo)]:
        for r_item in seed_gen.generate_split_samples("test_hard_neg", lang, topics_map, [("hard_negative", b_hn, (0.0, 0.04), (0.0, 0.04), True, 20)], rng, seed_seen):
            add_row(r_item["text"], lang, r_item["topic"], "hard_negative", r_item["template_group"], 0.0, 0.0, "test_hard_neg", is_hard_neg=True)

    # =========================================================================
    # 8. WRITE & AUDIT
    # =========================================================================
    print("8/8 Shuffling, saving data/real_v3_dataset.jsonl & auditing...")
    rng.shuffle(rows)
    out_path = ROOT / "data" / "real_v3_dataset.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    loaded = load_jsonl(out_path)
    audit = verify_no_leakage(loaded)
    tr_rows = [s for s in loaded if s.split == "train"]
    tr_real = [s for s in tr_rows if s.style_family.startswith("real_")]
    tr_pos = [s for s in tr_rows if s.dim_a >= 0.6 or s.dim_b >= 0.6]
    tr_pos_real = [s for s in tr_pos if s.style_family.startswith("real_")]
    tr_clean = [s for s in tr_rows if s.dim_a <= 0.2 and s.dim_b <= 0.2]

    print(f"Total v3 samples: {len(loaded)}")
    print(f"Split counts: {audit['counts']}")
    print(f"Train REAL corpus share: {len(tr_real)}/{len(tr_rows)} ({len(tr_real)/len(tr_rows):.1%})")
    print(f"Train POSITIVE REAL share: {len(tr_pos_real)}/{len(tr_pos)} ({len(tr_pos_real)/len(tr_pos):.1%})  [was 8% in v2!]")
    print(f"Train clean vs slop: clean={len(tr_clean)} ({len(tr_clean)/len(tr_rows):.1%}), slop={len(tr_pos)} ({len(tr_pos)/len(tr_rows):.1%})")
    print(f"Train layout audit: {audit['train_layout_shortcut_audit']}")
    print(f"Topic overlap (train vs ood): {audit['train_vs_ood_topic_overlap']}")
    print(f"Template overlap (val / ood): {audit['train_vs_val_template_overlap_count']} / {audit['train_vs_ood_template_overlap_count']}")
    print(f"Exact text leaks: {audit['exact_text_leaks']}")

    assert audit["train_vs_ood_topic_overlap"] == []
    assert audit["train_vs_val_template_overlap_count"] == 0
    assert audit["train_vs_ood_template_overlap_count"] == 0
    assert all(v == 0 for v in audit["exact_text_leaks"].values())
    print("V3 REAL MULTI-MODEL DATASET AUDIT PASSED!")


if __name__ == "__main__":
    main()
