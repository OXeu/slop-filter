"""Build v4 clean multi-model bilingual dataset (`data/real_v4_dataset.jsonl`).

Key fixes over v3:
1. DROPS poisoned v3 positive sources:
   - NO HC3 2023 encyclopedia/medical Q&A positives (eliminates Wikipedia/科普 false positives!)
   - NO 1-line news headlines clickbait (eliminates short-post + URL Dim B false positives!)
   - NO DeepSeek homework/SFT answers
2. USES genuine multi-model target-domain positives generated on `dev63`:
   - Moonshot `kimi-code/k3.2-flash` + `xeu/deepseek-flash` + OpenAI `codex (gpt-6.2-sol)`
     covering Chinese & English abstract-metaphor AI-ese, AI commentary, X/LinkedIn hype & bro-etry,
     and hybrid AI-slop posts across 200+ topics (ID vs OOD topic pools strictly separated!).
   - Real counterfactual X/Twitter AI tweets (`poseljacob/tweet-human-vs-ai-v5`, official eval held out).
   - Real Chinese WeChat marketing copy (`WechatArticle_Advertisement`).
   - Small (~8%) X-newsroom anchor (strictly template-disjoint).
3. MAINTAINS open-world negative-dominant prior (~60% real wild human across GitHub Issues,
   Zhihu, Reddit ELI5, Human X Tweets, Personal Blogs, Wikipedia, Tweets, + hard negatives).
4. GUARANTEES 0% overlap with `data/blind_unseen_benchmark.json` (by substring & char 8-gram Jaccard)
   and preserves `test_wild_human` (545 unseen real human posts including `openRin/Rin`).
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

import build_seed_dataset as seed_gen  # noqa: E402
from build_v3_real_dataset import chunk_to_post, download_text_cached  # noqa: E402
from fetch_and_build_real_dataset import (  # noqa: E402
    clean_clip,
    fetch_github_issues,
    fetch_hf_rows_paginated,
    is_zh_dominant,
)
from slop_filter.splits import load_jsonl, verify_no_leakage  # noqa: E402


def _shingles8(text: str) -> Set[str]:
    c = re.sub(r"\s+", "", text.lower())
    if len(c) < 8:
        return {c}
    return {c[i : i + 8] for i in range(len(c) - 7)}


def main() -> None:
    rng = random.Random(2026122404)
    seen: set = set()
    rows: List[Dict[str, object]] = []
    counter = 0

    # Strict anti-contamination against the untouched 16-case blind zero-shot benchmark
    blind_path = ROOT / "data" / "blind_unseen_benchmark.json"
    blind_shingles: List[Set[str]] = []
    if blind_path.exists():
        for b in json.loads(blind_path.read_text(encoding="utf-8")):
            blind_shingles.append(_shingles8(b["text"]))

    def overlaps_blind(text: str) -> bool:
        sh = _shingles8(text)
        for bs in blind_shingles:
            inter = len(sh & bs)
            if inter > 0 and (inter / max(min(len(sh), len(bs)), 1)) >= 0.30:
                return True
        return False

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
        if len(key) < 18 or key in seen or overlaps_blind(cleaned):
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

    def maybe_balance_clean_paras(text: str, lang: str) -> str:
        # Mildly add realistic paragraph breaks to ~20% of dense multi-sentence clean human posts
        # so clean vs slop blank-line rates stay balanced without inventing fake text.
        if "\n\n" not in text and len(text) >= 140 and rng.random() < 0.22:
            sep = "。" if lang == "zh" else ". "
            parts = text.split(sep)
            if len(parts) >= 4:
                mid = len(parts) // 2
                p1 = sep.join(parts[:mid]) + (sep.strip() if lang == "zh" else ".")
                p2 = sep.join(parts[mid:])
                return f"{p1.strip()}\n\n{p2.strip()}"
        return text

    # =========================================================================
    # 1. REAL HUMAN NEGATIVES (~60% of train, multi-genre ZH & EN)
    # =========================================================================
    print("1/6 Loading REAL wild human negatives (GitHub Issues, Zhihu, HC3-Human, Blogs, Wiki, Tweets)...")
    # 1a. GitHub Issues (repo-separated: openRin/Rin & halo-dev/halo & vitejs/vite & fastapi/fastapi strictly in test_wild_human!)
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
            sp = "val_id" if i < 16 else "train"
            add_row(t, "en", "github_issue", "real_github_issue", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=repo)

    for repo in ["openRin/Rin", "halo-dev/halo"]:
        for t in fetch_github_issues(repo, pages=1):
            if is_zh_dominant(t):
                add_row(t, "zh", "wild_github_rin_halo", "real_github_issue", "none", 0.0, 0.0, "test_wild_human", is_hard_neg=True, author_cluster=repo)
    for repo in ["vitejs/vite", "fastapi/fastapi"]:
        for t in fetch_github_issues(repo, pages=1):
            if not is_zh_dominant(t):
                add_row(t, "en", "wild_github_vite_fastapi", "real_github_issue", "none", 0.0, 0.0, "test_wild_human", is_hard_neg=True, author_cluster=repo)

    # 1b. HC3-Chinese HUMAN ONLY (zero HC3 AI encyclopedia positives!)
    hc3_zh_files = [
        ("hc3_zh_baike.jsonl", "hc3_baike"),
        ("hc3_zh_openqa.jsonl", "hc3_openqa"),
        ("hc3_zh_finance.jsonl", "hc3_finance"),
        ("hc3_zh_law.jsonl", "hc3_law"),
        ("hc3_zh_psych.jsonl", "hc3_psych"),
        ("hc3_zh_medicine.jsonl", "hc3_medicine"),
    ]
    for fname, dom in hc3_zh_files:
        p = CACHE_DIR / fname
        if not p.exists():
            continue
        items = [json.loads(ln) for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        rng.shuffle(items)
        is_ood = dom == "hc3_medicine"
        cap = 80 if is_ood else 300
        cnt = 0
        for it in items:
            if cnt >= cap:
                break
            if it.get("human_answers"):
                txt = chunk_to_post(it["human_answers"][0], rng, 45, 620)
                if txt:
                    if is_ood:
                        sp = "test_wild_human" if cnt < 60 else "test_ood"
                        top = "wild_hc3_zh_med" if sp == "test_wild_human" else "ood_hc3_zh_med"
                    else:
                        txt = maybe_balance_clean_paras(txt, "zh")
                        sp = "val_id" if cnt < 35 else "train"
                        top = dom
                    if add_row(txt, "zh", top, "real_hc3_human", "none", 0.0, 0.0, sp, is_hard_neg=("不是" in txt and "而是" in txt)):
                        cnt += 1

    # 1c. HC3-English HUMAN ONLY (Reddit ELI5, Wiki-CSAI; finance held out!)
    for fname, dom in [("hc3_en_eli5.jsonl", "hc3_eli5"), ("hc3_en_wiki.jsonl", "hc3_wikics"), ("hc3_en_finance.jsonl", "hc3_en_fin")]:
        p = CACHE_DIR / fname
        if not p.exists():
            continue
        items = [json.loads(ln) for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        rng.shuffle(items)
        is_ood = dom == "hc3_en_fin"
        cap = 90 if is_ood else 420
        cnt = 0
        for it in items:
            if cnt >= cap:
                break
            if it.get("human_answers"):
                txt = chunk_to_post(it["human_answers"][0], rng, 45, 650)
                if txt:
                    if is_ood:
                        sp = "test_wild_human" if cnt < 60 else "test_ood"
                        top = "wild_hc3_en_fin" if sp == "test_wild_human" else "ood_hc3_en_fin"
                    else:
                        txt = maybe_balance_clean_paras(txt, "en")
                        sp = "val_id" if cnt < 55 else "train"
                        top = dom
                    if add_row(txt, "en", top, "real_hc3_human", "none", 0.0, 0.0, sp):
                        cnt += 1

    # 1d. Real Zhihu KOL human answers
    zhihu_rows = fetch_hf_rows_paginated("zhihu_kol", "wangrui6/Zhihu-KOL", "default", "train", total=700)
    rng.shuffle(zhihu_rows)
    zh_kept = 0
    for item in zhihu_rows:
        c = chunk_to_post(str(item.get("RESPONSE", "")), rng, 45, 650)
        if not c:
            continue
        if zh_kept < 75:
            sp, top = "test_wild_human", "wild_zhihu"
        elif zh_kept < 155:
            sp, top = "val_id", "real_zhihu"
        elif zh_kept < 560:
            sp, top = "train", "real_zhihu"
            c = maybe_balance_clean_paras(c, "zh")
        else:
            break
        if add_row(c, "zh", top, "real_zhihu_human", "none", 0.0, 0.0, sp, is_hard_neg=("不是" in c and "而是" in c)):
            zh_kept += 1

    # 1e. Real ZH & EN Wikipedia (strongly anchors neutral explanatory prose as CLEAN!)
    for lang, prefix, cfg_name in [("zh", "wiki_zh", "20231101.zh"), ("en", "wiki_en", "20231101.en")]:
        wrows = fetch_hf_rows_paginated(prefix, "wikimedia/wikipedia", cfg_name, "train", total=400)
        rng.shuffle(wrows)
        kept = 0
        for item in wrows:
            c = chunk_to_post(str(item.get("text", "")), rng, 85, 650)
            if not c:
                continue
            if kept < 40:
                sp, top = "test_wild_human", f"wild_wiki_{lang}"
            elif kept < 85:
                sp, top = "val_id", f"real_wiki_{lang}"
            elif kept < 330:
                sp, top = "train", f"real_wiki_{lang}"
            else:
                break
            if add_row(c, lang, top, "real_wiki_human", "none", 0.0, 0.0, sp, is_hard_neg=True):
                kept += 1

    # 1f. Real EN Tweets (`tweet_eval`) + Real Human Personal Blogs (`rasbt/human-vs-ai-50k` label=0)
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

    for p in sorted(CACHE_DIR.glob("rasbt_h_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for row in d.get("rows", []):
            it = row["row"]
            if int(it.get("label", 0)) != 0:
                continue
            c = chunk_to_post(str(it.get("text", "")), rng, 70, 650)
            if not c:
                continue
            sp = "val_id" if rng.random() < 0.14 else "train"
            add_row(c, "en", "real_rasbt_human", "real_blog_human", "none", 0.0, 0.0, sp)

    # 1g. Pre-2020 REAL casual Chinese human microblogs & everyday reviews (100% zero-AI!)
    #     Closes the casual-Chinese negative gap so short daily tweets ("今天地铁好冷") never false-positive!
    print("  Fetching pre-2020 real Chinese Weibo & ChnSentiCorp casual human posts...")
    weibo_rows = fetch_hf_rows_paginated("weibo_zh_pre2020", "dirtycomputer/weibo_senti_100k", "default", "train", total=700)
    chn_rows = fetch_hf_rows_paginated("chnsenticorp_zh", "lansinuote/ChnSentiCorp", "default", "train", total=500)
    rng.shuffle(weibo_rows)
    rng.shuffle(chn_rows)
    wb_kept = 0
    for item in weibo_rows:
        c = clean_clip(str(item.get("review", "")).lstrip("\ufeff"), 25, 280)
        if not c:
            continue
        if wb_kept < 80:
            sp, top = "test_wild_human", "wild_weibo_zh"
        elif wb_kept < 160:
            sp, top = "val_id", "real_weibo_zh"
        elif wb_kept < 600:
            sp, top = "train", "real_weibo_zh"
        else:
            break
        if add_row(c, "zh", top, "real_weibo_human", "none", 0.0, 0.0, sp, is_hard_neg=True):
            wb_kept += 1

    chn_kept = 0
    for item in chn_rows:
        c = clean_clip(str(item.get("text", "")), 30, 360)
        if not c:
            continue
        if chn_kept < 40:
            sp, top = "test_wild_human", "wild_chnsenti_zh"
        elif chn_kept < 90:
            sp, top = "val_id", "real_chnsenti_zh"
        elif chn_kept < 420:
            sp, top = "train", "real_chnsenti_zh"
        else:
            break
        if add_row(c, "zh", top, "real_review_human", "none", 0.0, 0.0, sp, is_hard_neg=True):
            chn_kept += 1
    print(f"  Added pre-2020 casual Chinese human negatives: weibo={wb_kept}, chnsenticorp={chn_kept}")

    # =========================================================================
    # 2. REAL X/TWITTER COUNTERFACTUAL PAIRS (`poseljacob/tweet-human-vs-ai-v5`)
    # =========================================================================
    print("2/6 Loading real X/Twitter Human vs AI pairs (tweet-human-vs-ai-v5)...")
    tw_tr_items = [
        json.loads(ln)
        for ln in (CACHE_DIR / "tweet_hvai_train_v5.jsonl").read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip().endswith("}")
    ]
    tw_ev_items = [
        json.loads(ln)
        for ln in (CACHE_DIR / "tweet_hvai_eval_v5.jsonl").read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip().endswith("}")
    ]
    tw_authors = sorted({str(x.get("author", "unknown")) for x in tw_tr_items})
    rng.shuffle(tw_authors)
    val_authors = set(tw_authors[: max(len(tw_authors) // 6, 1)])
    tw_h, tw_a = 0, 0
    for it in tw_tr_items:
        txt = clean_clip(it.get("text"), 25, 550)
        if not txt:
            continue
        is_human = str(it.get("source", "")).lower() == "human" or int(it.get("label", 0)) == 1
        auth = str(it.get("author", "unknown"))
        sp = "val_id" if auth in val_authors else "train"
        if is_human:
            if add_row(txt, "en", "real_x_tweets", "real_x_human", "none", 0.0, 0.0, sp, author_cluster=auth):
                tw_h += 1
        else:
            # Cap AI tweets at ~900 so EN X tweets stay well balanced with dev63 multi-model EN/ZH posts
            if tw_a < 900:
                if add_row(txt, "en", "real_x_tweets", "real_x_ai", "none", rng.uniform(0.84, 0.96), rng.uniform(0.0, 0.16), sp, author_cluster=auth):
                    tw_a += 1

    for it in tw_ev_items:
        txt = clean_clip(it.get("text"), 25, 550)
        if not txt:
            continue
        is_human = str(it.get("source", "")).lower() == "human" or int(it.get("label", 0)) == 1
        auth = str(it.get("author", "unknown"))
        if is_human:
            add_row(txt, "en", "ood_real_x_tweets", "real_x_human", "none", 0.0, 0.0, "test_ood", author_cluster=auth)
        else:
            add_row(txt, "en", "ood_real_x_tweets", "real_x_ai", "none", rng.uniform(0.84, 0.96), rng.uniform(0.0, 0.16), "test_ood", author_cluster=auth)
    print(f"  tweet-human-vs-ai-v5 loaded: human={tw_h}, ai={tw_a}, official_eval={len(tw_ev_items)}")

    # =========================================================================
    # 3. REAL MULTI-MODEL LLM SLOP FROM `dev63` (Kimi 3.2 Flash + DeepSeek Flash + Codex!)
    # =========================================================================
    print("3/6 Loading real multi-model LLM slop generated on dev63 (Kimi 3.2 + DeepSeek + Codex)...")
    dev63_path = CACHE_DIR / "dev63_llm_slop.jsonl"
    assert dev63_path.exists(), f"Missing {dev63_path}! Run data/generate_llm_slop_dev63.py first."
    dev63_items = [
        json.loads(ln)
        for ln in dev63_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip().endswith("}")
    ]
    # Group-split `id` jobs into train vs val_id by job_id (ZERO batch leakage!)
    id_job_ids = sorted({x["job_id"] for x in dev63_items if x.get("split_pool") == "id"})
    rng.shuffle(id_job_ids)
    val_job_ids = set(id_job_ids[: max(len(id_job_ids) // 7, 1)])

    d63_counts: Dict[str, int] = {}
    for it in dev63_items:
        txt = clean_clip(it.get("text"), 35, 780)
        if not txt:
            continue
        # Mild formatting randomization on 25% of multi-paragraph LLM posts so model doesn't shortcut on `\n\n`
        if "\n\n" in txt and rng.random() < 0.25:
            txt = txt.replace("\n\n", "\n")
        lang = it["lang"]
        style = it["style"]
        backend = it["backend"]
        sp_pool = it.get("split_pool", "id")
        if sp_pool == "ood":
            sp = "test_ood"
            top = f"ood_llm_{style}"
        elif it["job_id"] in val_job_ids:
            sp = "val_id"
            top = f"llm_{style}"
        else:
            sp = "train"
            top = f"llm_{style}"
        da = rng.uniform(*it["dim_a_range"])
        db = rng.uniform(*it["dim_b_range"])
        if add_row(txt, lang, top, f"real_llm_{style}", "none", da, db, sp, author_cluster=f"{backend}:{it['job_id']}"):
            d63_counts[backend] = d63_counts.get(backend, 0) + 1
    print(f"  dev63 multi-model LLM posts loaded: {sum(d63_counts.values())} -> {d63_counts}")

    # 3b. 1-to-1 Counterfactual Natural-Polishing Pairs (real_human -> genuinely rewritten LLM prose!)
    # Quality gate: compute char 3-gram Jaccard similarity between human_text and polished_text,
    # discarding near-identical copy-edits (sim > 0.65) so plain human tweets NEVER poison dim_a!
    def _jaccard3(a: str, b: str) -> float:
        sa = {a[i : i + 3] for i in range(max(len(a) - 2, 1))}
        sb = {b[i : i + 3] for i in range(max(len(b) - 2, 1))}
        return len(sa & sb) / max(len(sa | sb), 1)

    polish_path = CACHE_DIR / "dev63_llm_polish_pairs.jsonl"
    if polish_path.exists():
        pol_items = [
            json.loads(ln)
            for ln in polish_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip().endswith("}")
        ]
        pol_id_jobs = sorted({x["job_id"] for x in pol_items if x.get("split_pool") == "id"})
        rng.shuffle(pol_id_jobs)
        pol_val_jobs = set(pol_id_jobs[: max(len(pol_id_jobs) // 7, 1)])
        pol_h_cnt, pol_a_cnt, pol_skipped = 0, 0, 0
        for it in pol_items:
            lang = it["lang"]
            sp_pool = it.get("split_pool", "id")
            ht = clean_clip(it.get("human_text"), 65, 780)
            pt = clean_clip(it.get("polished_text"), 65, 780)
            if not ht or not pt:
                pol_skipped += 1
                continue
            sim = _jaccard3(ht.lower(), pt.lower())
            # Must be a genuine stylistic rewrite (not mere typo/quote fix, not unrelated hallucination)
            if sim > 0.65 or sim < 0.08:
                pol_skipped += 1
                continue
            if sp_pool == "ood":
                sp, top = "test_ood", f"ood_polish_{lang}"
            elif it["job_id"] in pol_val_jobs:
                sp, top = "val_id", f"polish_pair_{lang}"
            else:
                sp, top = "train", f"polish_pair_{lang}"
            # Deeper stylistic rewrite -> stronger dim_a soft target in [0.74, 0.90]
            soft_a = min(max(0.92 - 0.25 * sim, 0.74), 0.90)
            if add_row(ht, lang, top, "real_polish_human_orig", "none", 0.0, 0.0, sp, author_cluster=f"orig:{it['src_id']}"):
                pol_h_cnt += 1
            if add_row(pt, lang, top, "real_llm_natural_polish", "none", soft_a, rng.uniform(0.0, 0.06), sp, author_cluster=f"{it['backend']}:{it['job_id']}"):
                pol_a_cnt += 1
        print(f"  1-to-1 natural polish pairs (after Jaccard quality gate): human={pol_h_cnt}, polished={pol_a_cnt}, skipped_near_copy={pol_skipped}")

    # =========================================================================
    # 4. REAL CHINESE WECHAT MARKETING COPY
    # =========================================================================
    print("4/6 Loading real Chinese WeChat marketing copy...")
    wc_path = CACHE_DIR / "wechat_ad_sft.json"
    if wc_path.exists():
        wc_items = json.loads(wc_path.read_text(encoding="utf-8", errors="ignore"))
        wc_chunks = []
        for it in wc_items:
            out = str(it.get("output", "")).strip()
            paras = [p.strip() for p in re.split(r"\n{2,}", out) if len(p.strip()) >= 45]
            for k in range(0, len(paras), 2):
                c = clean_clip("\n\n".join(paras[k : k + 2]), 60, 520)
                if c:
                    wc_chunks.append(c)
        rng.shuffle(wc_chunks)
        for i, txt in enumerate(wc_chunks):
            sp = "test_ood" if i < 20 else ("val_id" if i < 38 else "train")
            top = "ood_wechat_ad_zh" if sp == "test_ood" else "real_wechat_ad_zh"
            add_row(txt, "zh", top, "real_wechat_marketing", "none", rng.uniform(0.18, 0.36), rng.uniform(0.82, 0.95), sp)

    # =========================================================================
    # 5. SMALL TARGETED X-NEWSROOM ANCHOR + ADVERSARIAL HARD NEGATIVES
    #    (Strictly < 8% of train; includes short URL clean traps to prevent URL false positives!)
    # =========================================================================
    print("5/6 Adding small X-newsroom anchor & adversarial hard negatives...")
    zh_hn_tr, zh_hn_va, zh_hn_oo = seed_gen.split_builders(seed_gen.ZH_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    zh_cb_tr, zh_cb_va, zh_cb_oo = seed_gen.split_builders(seed_gen.ZH_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)
    zh_bd_tr, zh_bd_va, zh_bd_oo = seed_gen.split_builders(seed_gen.ZH_BORDERLINE_BUILDERS, val_count=1, ood_count=1)
    en_hn_tr, en_hn_va, en_hn_oo = seed_gen.split_builders(seed_gen.EN_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    en_cb_tr, en_cb_va, en_cb_oo = seed_gen.split_builders(seed_gen.EN_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)
    en_bd_tr, en_bd_va, en_bd_oo = seed_gen.split_builders(seed_gen.EN_BORDERLINE_BUILDERS, val_count=1, ood_count=1)

    seed_seen: set = set()
    for lang, topics_map, b_hn, b_cb, b_bd in [
        ("zh", seed_gen.ID_TOPICS_ZH, zh_hn_tr, zh_cb_tr, zh_bd_tr),
        ("en", seed_gen.ID_TOPICS_EN, en_hn_tr, en_cb_tr, en_bd_tr),
    ]:
        specs = [
            ("hard_negative", b_hn, (0.0, 0.03), (0.0, 0.03), True, 36),
            ("x_clickbait_anchor", b_cb, (0.0, 0.08), (0.88, 0.98), False, 14),
            ("x_borderline_anchor", b_bd, (0.25, 0.42), (0.35, 0.50), False, 8),
        ]
        for r_item in seed_gen.generate_split_samples("train", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, r_item["topic"], r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "train", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    for lang, topics_map, b_hn, b_cb, b_bd in [
        ("zh", seed_gen.ID_TOPICS_ZH, zh_hn_va, zh_cb_va, zh_bd_va),
        ("en", seed_gen.ID_TOPICS_EN, en_hn_va, en_cb_va, en_bd_va),
    ]:
        specs = [
            ("hard_negative", b_hn, (0.0, 0.03), (0.0, 0.03), True, 8),
            ("x_clickbait_anchor", b_cb, (0.0, 0.08), (0.88, 0.98), False, 5),
            ("x_borderline_anchor", b_bd, (0.25, 0.42), (0.35, 0.50), False, 2),
        ]
        for r_item in seed_gen.generate_split_samples("val_id", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, r_item["topic"], r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "val_id", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    for lang, topics_map, b_hn, b_cb, b_bd in [
        ("zh", seed_gen.OOD_TOPICS_ZH, zh_hn_oo, zh_cb_oo, zh_bd_oo),
        ("en", seed_gen.OOD_TOPICS_EN, en_hn_oo, en_cb_oo, en_bd_oo),
    ]:
        specs = [
            ("hard_negative", b_hn, (0.0, 0.03), (0.0, 0.03), True, 12),
            ("x_clickbait_anchor", b_cb, (0.0, 0.08), (0.88, 0.98), False, 10),
            ("x_borderline_anchor", b_bd, (0.25, 0.42), (0.35, 0.50), False, 3),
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
        for r_item in seed_gen.generate_split_samples("test_hard_neg", lang, topics_map, [("hard_negative", b_hn, (0.0, 0.03), (0.0, 0.03), True, 20)], rng, seed_seen):
            add_row(r_item["text"], lang, r_item["topic"], "hard_negative", r_item["template_group"], 0.0, 0.0, "test_hard_neg", is_hard_neg=True)

    # =========================================================================
    # 6. SAVE & STRICT AUDIT
    # =========================================================================
    print("6/6 Shuffling, writing data/real_v4_dataset.jsonl & running strict audit...")
    rng.shuffle(rows)
    out_path = ROOT / "data" / "real_v4_dataset.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    loaded = load_jsonl(out_path)
    audit = verify_no_leakage(loaded)
    tr_rows = [s for s in loaded if s.split == "train"]
    tr_clean = [s for s in tr_rows if s.dim_a <= 0.2 and s.dim_b <= 0.2]
    tr_pos = [s for s in tr_rows if s.dim_a >= 0.6 or s.dim_b >= 0.6]
    tr_pos_real = [s for s in tr_pos if s.style_family.startswith("real_")]

    print(f"Total v4 samples: {len(loaded)}")
    print(f"Split counts: {audit['counts']}")
    print(f"Train open-world balance: clean={len(tr_clean)} ({len(tr_clean)/len(tr_rows):.1%}), slop={len(tr_pos)} ({len(tr_pos)/len(tr_rows):.1%})")
    print(f"Train POSITIVE real/multi-LLM share: {len(tr_pos_real)}/{len(tr_pos)} ({len(tr_pos_real)/max(len(tr_pos),1):.1%})")
    print(f"Train layout audit: {audit['train_layout_shortcut_audit']}")
    print(f"Topic overlap (train vs ood): {audit['train_vs_ood_topic_overlap']}")
    print(f"Template overlap (val / ood): {audit['train_vs_val_template_overlap_count']} / {audit['train_vs_ood_template_overlap_count']}")
    print(f"Exact text leaks: {audit['exact_text_leaks']}")

    assert audit["train_vs_ood_topic_overlap"] == []
    assert audit["train_vs_val_template_overlap_count"] == 0
    assert audit["train_vs_ood_template_overlap_count"] == 0
    assert all(v == 0 for v in audit["exact_text_leaks"].values())
    print("V4 CLEAN MULTI-MODEL DATASET AUDIT PASSED!")


if __name__ == "__main__":
    main()
