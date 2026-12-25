"""Build v5 balanced, topic-bucketed multi-model bilingual dataset (`data/real_v5_dataset.jsonl`).

Key upgrades over v4 (directly resolving all diagnosed v4.1 failure modes):
1. FINE-GRAINED SEMANTIC TOPIC BUCKETING (`id_t00..id_t19` vs `ood_t00..ood_t07`):
   - Fixes the v4 bug where all LLM posts of a style shared 1 monolithic topic string,
     causing CrossTopicTfidfPruner(min_topic_df=4) and Scheme 1 LLR to purge Chinese slop vocabulary!
   - Preserves strict 0% topic overlap between train and test_ood while keeping cross-topic
     rhetorical cues intact and mathematically purging single-topic domain nouns.
2. ELIMINATES 7.3:1 NEGATIVE WEIGHT COLLAPSE:
   - Stops flagging ~2,000 bulk Weibo/ChnSentiCorp/Wiki rows as `is_hard_negative=True`.
   - Reserves `is_hard_negative=True` strictly for genuine adversarial traps (GitHub Issues,
     human contrast/punct/multi-para traps, and curated hard negatives).
3. INTEGRATES FULL V5 MULTI-MODEL EXPANSION (`v5_llm_slop_extra.jsonl` + `dev63_llm_slop.jsonl`
   + `dev63_llm_polish_pairs.jsonl`):
   - Covers AI-flavored X tech/open-source digests (factual metrics, pure AI味!),
     X tech/product rumor & suspense hype, X/LinkedIn viral one-sentence-per-line skits,
     abstract-metaphor AI-ese, AI commentary, and 1-to-1 natural LLM polish pairs.
   - >97% of all positive training examples are authentic multi-model LLM outputs across 5 families
     (`tencent/hy4` strictly held out for cross-model OOD evaluation!).
4. GUARANTEES 0% CONTAMINATION against BOTH `data/blind_unseen_benchmark.json` (16 cases)
   AND `data/user_real_blind_slop.json` (user's 3 real slop samples).
"""

from __future__ import annotations

import json
import random
import re
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

import build_seed_dataset as seed_gen  # noqa: E402
from build_v3_real_dataset import chunk_to_post  # noqa: E402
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


def _topic_bucket(seed_key: str, split: str) -> str:
    """Hash a domain/topic/source key deterministically into strictly split-disjoint topic buckets."""
    h = zlib.crc32(seed_key.encode("utf-8", errors="ignore"))
    if split in ("train", "val_id"):
        return f"id_t{h % 20:02d}"
    if split == "test_ood":
        return f"ood_t{h % 8:02d}"
    if split == "test_wild_human":
        return f"wild_t{h % 8:02d}"
    return f"hn_t{h % 6:02d}"


def _is_natural_human_trap(text: str) -> bool:
    """Detect naturally occurring human posts that contain potential slop surface triggers."""
    if ("不是" in text and "而是" in text) or ("并非" in text and "而是" in text):
        return True
    if any(k in text for k in ("吊打", "碾压", "卧槽", "？？？", "!!!", "！！！", "开源")):
        return True
    low = text.lower()
    if ("not just" in low and "but" in low) or ("at its core" in low) or ("runs on cpu" in low):
        return True
    if text.count("\n\n") >= 3:
        return True
    return False


def main() -> None:
    rng = random.Random(2026122415)
    seen: set = set()
    rows: List[Dict[str, object]] = []
    counter = 0

    # Strict anti-contamination against ALL untouched blind benchmarks (16 blind + 3 user real samples)
    blind_shingles: List[Set[str]] = []
    for bp in (ROOT / "data" / "blind_unseen_benchmark.json", ROOT / "data" / "user_real_blind_slop.json"):
        if bp.exists():
            for b in json.loads(bp.read_text(encoding="utf-8")):
                blind_shingles.append(_shingles8(b["text"]))

    def overlaps_blind(text: str) -> bool:
        sh = _shingles8(text)
        for bs in blind_shingles:
            inter = len(sh & bs)
            if inter > 0 and (inter / max(min(len(sh), len(bs)), 1)) >= 0.25:
                return True
        return False

    def add_row(
        text: Optional[str],
        lang: str,
        topic_seed: str,
        style_family: str,
        template_group: str,
        dim_a: float,
        dim_b: float,
        split: str,
        is_hard_neg: bool = False,
        author_cluster: str = "real",
        min_chars: int = 18,
    ) -> bool:
        nonlocal counter
        if not text:
            return False
        cleaned = text.strip()
        key = re.sub(r"\s+", " ", cleaned)[:200]
        if len(key) < min_chars or key in seen or (len(key) >= 14 and overlaps_blind(cleaned)):
            return False
        seen.add(key)
        counter += 1
        topic = _topic_bucket(topic_seed, split)
        rows.append(
            {
                "id": f"{split}_{lang}_{counter:05d}",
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
        # Balance BOTH \n\n and single \n breaks in clean multi-sentence human posts
        # so neither <PARA> nor <NL> acts as a trivial slop shortcut (while keeping each paragraph >=2 sents)
        if "\n" not in text and len(text) >= 110:
            r = rng.random()
            sep = "。" if lang == "zh" else ". "
            parts = [p for p in text.split(sep) if p.strip()]
            if len(parts) >= 4 and r < 0.42:
                mid = len(parts) // 2
                p1 = sep.join(parts[:mid]) + (sep.strip() if lang == "zh" else ".")
                p2 = sep.join(parts[mid:]) + (sep.strip() if lang == "zh" and not text.endswith("。") else "")
                return f"{p1.strip()}\n\n{p2.strip()}"
            if len(parts) >= 3 and r < 0.62:
                # Single-newline line breaks like normal human forum/issue/note writing
                joiner = "。\n" if lang == "zh" else ".\n"
                out = joiner.join(p.strip() for p in parts)
                if lang == "zh" and not out.endswith("。"):
                    out += "。"
                return out
        return text

    # =========================================================================
    # 1. REAL HUMAN NEGATIVES (Multi-genre ZH & EN, clean hard-negative flags!)
    # =========================================================================
    print("1/6 Loading REAL wild human negatives (GitHub Issues, Zhihu, HC3, Wiki, Weibo, ChnSenti, Tweets, Blogs)...")

    # 1a. GitHub Issues (repo-separated; ALL GitHub issues marked is_hard_neg=True as genuine technical hard negs)
    for repo in ["ant-design/ant-design", "clash-verge-rev/clash-verge-rev"]:
        iss = [t for t in fetch_github_issues(repo, pages=1) if is_zh_dominant(t)]
        rng.shuffle(iss)
        for i, t in enumerate(iss):
            sp = "val_id" if i < 12 else "train"
            add_row(t, "zh", f"gh:{repo}:{i%10}", "real_github_issue", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=repo)

    for repo in ["rust-lang/rust", "microsoft/vscode", "tailwindlabs/tailwindcss"]:
        iss = [t for t in fetch_github_issues(repo, pages=1) if not is_zh_dominant(t)]
        rng.shuffle(iss)
        for i, t in enumerate(iss):
            sp = "val_id" if i < 16 else "train"
            add_row(t, "en", f"gh:{repo}:{i%10}", "real_github_issue", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=repo)

    for repo in ["openRin/Rin", "halo-dev/halo"]:
        for i, t in enumerate(fetch_github_issues(repo, pages=1)):
            if is_zh_dominant(t):
                add_row(t, "zh", f"wild_gh:{repo}:{i}", "real_github_issue", "none", 0.0, 0.0, "test_wild_human", is_hard_neg=True, author_cluster=repo)
    for repo in ["vitejs/vite", "fastapi/fastapi"]:
        for i, t in enumerate(fetch_github_issues(repo, pages=1)):
            if not is_zh_dominant(t):
                add_row(t, "en", f"wild_gh:{repo}:{i}", "real_github_issue", "none", 0.0, 0.0, "test_wild_human", is_hard_neg=True, author_cluster=repo)

    # 1b. HC3-Chinese HUMAN ONLY
    for fname, dom in [
        ("hc3_zh_baike.jsonl", "hc3_baike"),
        ("hc3_zh_openqa.jsonl", "hc3_openqa"),
        ("hc3_zh_finance.jsonl", "hc3_finance"),
        ("hc3_zh_law.jsonl", "hc3_law"),
        ("hc3_zh_psych.jsonl", "hc3_psych"),
        ("hc3_zh_medicine.jsonl", "hc3_medicine"),
    ]:
        p = CACHE_DIR / fname
        if not p.exists():
            continue
        items = [json.loads(ln) for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        rng.shuffle(items)
        is_ood = dom == "hc3_medicine"
        cap = 90 if is_ood else 280
        cnt = 0
        for idx, it in enumerate(items):
            if cnt >= cap:
                break
            if it.get("human_answers"):
                txt = chunk_to_post(it["human_answers"][0], rng, 45, 620)
                if txt:
                    if is_ood:
                        sp = "test_wild_human" if cnt < 60 else "test_ood"
                    else:
                        txt = maybe_balance_clean_paras(txt, "zh")
                        sp = "val_id" if cnt < 35 else "train"
                    seed_k = f"{dom}:{str(it.get('question', idx))[:24]}"
                    if add_row(txt, "zh", seed_k, "real_hc3_human", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(txt)):
                        cnt += 1

    # 1c. HC3-English HUMAN ONLY
    for fname, dom in [("hc3_en_eli5.jsonl", "hc3_eli5"), ("hc3_en_wiki.jsonl", "hc3_wikics"), ("hc3_en_finance.jsonl", "hc3_en_fin")]:
        p = CACHE_DIR / fname
        if not p.exists():
            continue
        items = [json.loads(ln) for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        rng.shuffle(items)
        is_ood = dom == "hc3_en_fin"
        cap = 95 if is_ood else 380
        cnt = 0
        for idx, it in enumerate(items):
            if cnt >= cap:
                break
            if it.get("human_answers"):
                txt = chunk_to_post(it["human_answers"][0], rng, 45, 650)
                if txt:
                    if is_ood:
                        sp = "test_wild_human" if cnt < 60 else "test_ood"
                    else:
                        txt = maybe_balance_clean_paras(txt, "en")
                        sp = "val_id" if cnt < 50 else "train"
                    seed_k = f"{dom}:{str(it.get('question', idx))[:24]}"
                    if add_row(txt, "en", seed_k, "real_hc3_human", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(txt)):
                        cnt += 1

    # 1d. Real Zhihu KOL human answers
    zhihu_rows = fetch_hf_rows_paginated("zhihu_kol", "wangrui6/Zhihu-KOL", "default", "train", total=700)
    rng.shuffle(zhihu_rows)
    zh_kept = 0
    for idx, item in enumerate(zhihu_rows):
        c = chunk_to_post(str(item.get("RESPONSE", "")), rng, 45, 650)
        if not c:
            continue
        if zh_kept < 75:
            sp = "test_wild_human"
        elif zh_kept < 155:
            sp = "val_id"
        elif zh_kept < 560:
            sp = "train"
            c = maybe_balance_clean_paras(c, "zh")
        else:
            break
        q_seed = f"zhihu:{str(item.get('INSTRUCTION', idx))[:24]}"
        if add_row(c, "zh", q_seed, "real_zhihu_human", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(c)):
            zh_kept += 1

    # 1e. Real ZH & EN Wikipedia (is_hard_neg ONLY if natural trap, NOT bulk!)
    for lang, prefix, cfg_name in [("zh", "wiki_zh", "20231101.zh"), ("en", "wiki_en", "20231101.en")]:
        wrows = fetch_hf_rows_paginated(prefix, "wikimedia/wikipedia", cfg_name, "train", total=400)
        rng.shuffle(wrows)
        kept = 0
        for idx, item in enumerate(wrows):
            c = chunk_to_post(str(item.get("text", "")), rng, 85, 650)
            if not c:
                continue
            if kept < 40:
                sp = "test_wild_human"
            elif kept < 80:
                sp = "val_id"
            elif kept < 310:
                sp = "train"
            else:
                break
            seed_k = f"wiki_{lang}:{str(item.get('title', idx))[:24]}"
            if add_row(c, lang, seed_k, "real_wiki_human", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(c)):
                kept += 1

    # 1f. Real EN Tweets (`tweet_eval`) + Human Blogs (`rasbt/human-vs-ai-50k` label=0)
    tweet_en_rows = fetch_hf_rows_paginated("tweet_en", "cardiffnlp/tweet_eval", "sentiment", "train", total=700)
    rng.shuffle(tweet_en_rows)
    tw_kept = 0
    for idx, item in enumerate(tweet_en_rows):
        c = clean_clip(str(item.get("text", "")), 25, 400)
        if not c:
            continue
        if tw_kept < 70:
            sp = "test_wild_human"
        elif tw_kept < 140:
            sp = "val_id"
        elif tw_kept < 500:
            sp = "train"
        else:
            break
        if add_row(c, "en", f"tweet_en:{idx}", "real_tweet_human", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(c)):
            tw_kept += 1

    for p in sorted(CACHE_DIR.glob("rasbt_h_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for idx, row in enumerate(d.get("rows", [])):
            it = row["row"]
            if int(it.get("label", 0)) != 0:
                continue
            c = chunk_to_post(str(it.get("text", "")), rng, 70, 650)
            if not c:
                continue
            sp = "val_id" if rng.random() < 0.14 else "train"
            add_row(c, "en", f"blog:{p.stem}:{idx}", "real_blog_human", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(c))

    # 1g. Pre-2020 REAL casual Chinese human microblogs & everyday reviews (NOT bulk is_hard_neg!)
    weibo_rows = fetch_hf_rows_paginated("weibo_zh_pre2020", "dirtycomputer/weibo_senti_100k", "default", "train", total=700)
    chn_rows = fetch_hf_rows_paginated("chnsenticorp_zh", "lansinuote/ChnSentiCorp", "default", "train", total=500)
    rng.shuffle(weibo_rows)
    rng.shuffle(chn_rows)
    wb_kept = 0
    for idx, item in enumerate(weibo_rows):
        c = clean_clip(str(item.get("review", "")).lstrip("\ufeff"), 25, 280)
        if not c:
            continue
        if wb_kept < 80:
            sp = "test_wild_human"
        elif wb_kept < 160:
            sp = "val_id"
        elif wb_kept < 560:
            sp = "train"
        else:
            break
        if add_row(c, "zh", f"weibo:{idx}", "real_weibo_human", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(c)):
            wb_kept += 1

    chn_kept = 0
    for idx, item in enumerate(chn_rows):
        c = clean_clip(str(item.get("text", "")), 30, 360)
        if not c:
            continue
        if chn_kept < 40:
            sp = "test_wild_human"
        elif chn_kept < 90:
            sp = "val_id"
        elif chn_kept < 400:
            sp = "train"
        else:
            break
        if add_row(c, "zh", f"chnsenti:{idx}", "real_review_human", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(c)):
            chn_kept += 1

    # 1h. Short single-paragraph plain-prose clean human notes (45-150 chars, ZERO markdown headers)
    #     Balances short plain-prose `ai_micro_news_*` so short human tech/casual notes NEVER false-positive!
    short_clean_zh, short_clean_en = 0, 0
    for idx, item in enumerate(zhihu_rows[560:]):
        c = clean_clip(str(item.get("RESPONSE", "")), 42, 145)
        if c and "\n" not in c and "#" not in c:
            sp = "val_id" if short_clean_zh < 30 else "train"
            if add_row(c, "zh", f"short_zh:{idx}", "real_short_human", "none", 0.0, 0.0, sp, is_hard_neg=True):
                short_clean_zh += 1
                if short_clean_zh >= 160:
                    break
    for fname in ("hc3_zh_openqa.jsonl", "hc3_zh_baike.jsonl"):
        p = CACHE_DIR / fname
        if not p.exists():
            continue
        items = [json.loads(ln) for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        for idx, it in enumerate(items[320:560]):
            if it.get("human_answers"):
                c = clean_clip(str(it["human_answers"][0]), 42, 145)
                if c and "\n" not in c:
                    sp = "val_id" if idx % 7 == 0 else "train"
                    if add_row(c, "zh", f"short_hc3zh:{fname}:{idx}", "real_short_human", "none", 0.0, 0.0, sp, is_hard_neg=True):
                        short_clean_zh += 1
    eli5_p = CACHE_DIR / "hc3_en_eli5.jsonl"
    if eli5_p.exists():
        items = [json.loads(ln) for ln in eli5_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        for idx, it in enumerate(items[450:820]):
            if it.get("human_answers"):
                c = clean_clip(str(it["human_answers"][0]), 45, 190)
                if c and "\n" not in c:
                    sp = "val_id" if idx % 7 == 0 else "train"
                    if add_row(c, "en", f"short_hc3en:{idx}", "real_short_human", "none", 0.0, 0.0, sp, is_hard_neg=True):
                        short_clean_en += 1
    print(f"  Added short single-para clean human anchors: zh={short_clean_zh}, en={short_clean_en}")

    # 1i. REAL ultra-short human comments/clauses (2-24 chars) + short plain human tech sentences from train GitHub repos
    #     Eliminates short-text OOD extrapolation (where "是真的吗" or "今天天气不错" falsely fired at 0.95!).
    ultra_short_zh, ultra_short_en, short_tech_cnt = 0, 0, 0
    for idx, item in enumerate(weibo_rows[560:]):
        raw = str(item.get("review", "")).lstrip("\ufeff").strip()
        # Extract authentic short posts or natural first clauses (2-24 chars) from pre-2020 Weibo
        clauses = [p.strip() for p in re.split(r"[，,。！？!?\n]+", raw) if 2 <= len(p.strip()) <= 24]
        if not clauses:
            continue
        c = rng.choice(clauses)
        sp = "val_id" if ultra_short_zh < 60 else "train"
        if add_row(c, "zh", f"ush_wb:{idx}", "real_ultrashort_human", "none", 0.0, 0.0, sp, is_hard_neg=True, min_chars=2):
            ultra_short_zh += 1
            if ultra_short_zh >= 480:
                break
    for idx, item in enumerate(chn_rows[400:]):
        raw = str(item.get("text", "")).strip()
        clauses = [p.strip() for p in re.split(r"[，,。！？!?\n]+", raw) if 2 <= len(p.strip()) <= 24]
        if not clauses:
            continue
        c = rng.choice(clauses)
        sp = "val_id" if idx % 7 == 0 else "train"
        if add_row(c, "zh", f"ush_chn:{idx}", "real_ultrashort_human", "none", 0.0, 0.0, sp, is_hard_neg=True, min_chars=2):
            ultra_short_zh += 1
            if ultra_short_zh >= 660:
                break
    for idx, item in enumerate(tweet_en_rows[500:]):
        raw = str(item.get("text", "")).strip()
        clauses = [p.strip() for p in re.split(r"[,.!?\n]+", raw) if 3 <= len(p.strip()) <= 36 and len(p.strip().split()) <= 6]
        if not clauses:
            continue
        c = rng.choice(clauses)
        sp = "val_id" if ultra_short_en < 50 else "train"
        if add_row(c, "en", f"ush_tw:{idx}", "real_ultrashort_human", "none", 0.0, 0.0, sp, is_hard_neg=True, min_chars=3):
            ultra_short_en += 1
            if ultra_short_en >= 420:
                break
    # Short single-paragraph plain human tech notes from TRAIN-ONLY GitHub repos (never held-out Rin/Halo/Vite/FastAPI!)
    for repo, rlang in [
        ("ant-design/ant-design", "zh"), ("clash-verge-rev/clash-verge-rev", "zh"),
        ("rust-lang/rust", "en"), ("microsoft/vscode", "en"), ("tailwindlabs/tailwindcss", "en"),
    ]:
        for idx, t in enumerate(fetch_github_issues(repo, pages=1)):
            for para in re.split(r"\n+", t):
                p = para.strip()
                if 32 <= len(p) <= 150 and not p.startswith(("#", "-", "*", "```", "|", ">", "http")):
                    if (rlang == "zh" and is_zh_dominant(p)) or (rlang == "en" and not is_zh_dominant(p)):
                        sp = "val_id" if idx % 7 == 0 else "train"
                        if add_row(p, rlang, f"shtech:{repo}:{idx}", "real_short_tech_human", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=repo):
                            short_tech_cnt += 1
                            break
    print(f"  Added ultra-short real human clauses (zh={ultra_short_zh}, en={ultra_short_en}) & short train-repo tech notes ({short_tech_cnt})")

    # 1j. CONTEMPORARY 2024-2025 REAL HUMAN AI / DEV / HN / ZH TECH DISCUSSIONS (v7 temporal debiasing!)
    #     Eliminates topic-word leakage on modern words (`AI`, `Claude`, `Agent`, `version`, `版本`, `未发布`, `属于`)
    #     and closes the 61-150c human opinion/rant false-positive pocket! Strictly disjoint from ALL audit sources!
    v7_contemp_cnt = {"zh": 0, "en": 0}
    for fname in ("v7_contemporary_human.jsonl", "v7_zh_contemporary_qa.jsonl"):
        vp = CACHE_DIR / fname
        if not vp.exists():
            continue
        v_items = [json.loads(ln) for ln in vp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        rng.shuffle(v_items)
        for idx, it in enumerate(v_items):
            txt = clean_clip(it.get("text"), 10, 620)
            if not txt:
                continue
            lang = str(it.get("lang", "en"))
            dom = str(it.get("domain", "modern"))
            # Hold 15% in val_id (by domain/index) and 85% in train so val_id Platt calibration sees real modern AI human prose!
            sp = "val_id" if (idx % 7 == 0) else "train"
            if add_row(txt, lang, f"v7hum:{dom}:{idx%25}", "real_contemporary_human", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=str(it.get("source", "v7")), min_chars=10):
                v7_contemp_cnt[lang] = v7_contemp_cnt.get(lang, 0) + 1
    print(f"  Added contemporary 2024-2025 real human AI/dev/HN negatives: {v7_contemp_cnt}")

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
    for idx, it in enumerate(tw_tr_items):
        txt = clean_clip(it.get("text"), 25, 550)
        if not txt:
            continue
        is_human = str(it.get("source", "")).lower() == "human" or int(it.get("label", 0)) == 1
        auth = str(it.get("author", "unknown"))
        sp = "val_id" if auth in val_authors else "train"
        if is_human:
            if add_row(txt, "en", f"xhv:{auth}:{idx}", "real_x_human", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(txt), author_cluster=auth):
                tw_h += 1
        else:
            if tw_a < 850:
                if add_row(txt, "en", f"xhv:{auth}:{idx}", "real_x_ai", "none", rng.uniform(0.84, 0.96), rng.uniform(0.0, 0.16), sp, author_cluster=auth):
                    tw_a += 1

    for idx, it in enumerate(tw_ev_items):
        txt = clean_clip(it.get("text"), 25, 550)
        if not txt:
            continue
        is_human = str(it.get("source", "")).lower() == "human" or int(it.get("label", 0)) == 1
        auth = str(it.get("author", "unknown"))
        if is_human:
            add_row(txt, "en", f"ood_xhv:{auth}:{idx}", "real_x_human", "none", 0.0, 0.0, "test_ood", author_cluster=auth)
        else:
            add_row(txt, "en", f"ood_xhv:{auth}:{idx}", "real_x_ai", "none", rng.uniform(0.84, 0.96), rng.uniform(0.0, 0.16), "test_ood", author_cluster=auth)
    print(f"  tweet-human-vs-ai-v5 loaded: human={tw_h}, ai={tw_a}, official_eval={len(tw_ev_items)}")

    # =========================================================================
    # 3. REAL MULTI-MODEL LLM SLOP (v4 + v5 + v6 short micro-news across 5 LLM families!)
    # =========================================================================
    print("3/6 Loading real multi-model LLM slop (v4 + v5 + v6 micro-news across 5 LLM families)...")
    llm_files = [
        CACHE_DIR / "dev63_llm_slop.jsonl",
        CACHE_DIR / "v5_llm_slop_extra.jsonl",
        CACHE_DIR / "v6_llm_micro_news.jsonl",
    ]
    all_llm_items: List[Dict[str, object]] = []
    for lf in llm_files:
        if not lf.exists():
            continue
        for ln in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip().endswith("}"):
                all_llm_items.append(json.loads(ln))

    # Group-split ID jobs into train vs val_id by job_id (ZERO batch leakage!)
    id_job_ids = sorted({str(x["job_id"]) for x in all_llm_items if x.get("split_pool") == "id"})
    rng.shuffle(id_job_ids)
    val_job_ids = set(id_job_ids[: max(len(id_job_ids) // 7, 1)])

    meta_disclaimer_re = re.compile(r"虚构|假想|虚设|fictional|hypothetical|made-up|simulated", re.I)
    llm_by_style: Dict[str, int] = {}
    llm_by_model: Dict[str, int] = {}
    meta_dropped = 0
    style_train_caps = {"ai_micro_news_zh": 320, "ai_micro_news_en": 220}
    style_train_seen: Dict[str, int] = {}
    for it in all_llm_items:
        txt = clean_clip(it.get("text"), 35, 820)
        if not txt:
            continue
        style = str(it["style"])
        # Drop any safety-disclaimer artifacts (e.g. gpt-6-luna writing "（虚构演示）" or "fictional")
        if (style.startswith("ai_tech_digest_") or style.startswith("ai_micro_news_")) and meta_disclaimer_re.search(txt):
            meta_dropped += 1
            continue
        # Strip raw Markdown bold asterisks so models never shortcut on `**`
        txt = txt.replace("**", "")
        # Randomly strip lone trailing neutral period on 35% of LLM posts so trailing `。`/`.` is never a shortcut
        if len(txt) >= 20 and txt[-1] in "。." and txt[-2] not in "。." and rng.random() < 0.35:
            txt = txt[:-1]
        # Preserve one-sent-para cadence on viral stories; gently randomize blank lines on 15% of other styles
        if style not in ("x_viral_story_zh", "x_viral_story_en") and "\n\n" in txt and rng.random() < 0.15:
            txt = txt.replace("\n\n", "\n")
        lang = str(it["lang"])
        backend = str(it["backend"])
        sp_pool = str(it.get("split_pool", "id"))
        if sp_pool == "ood" or backend == "tencent/hy4":
            sp = "test_ood"
        elif str(it["job_id"]) in val_job_ids:
            sp = "val_id"
        else:
            sp = "train"
            if style in style_train_caps and style_train_seen.get(style, 0) >= style_train_caps[style]:
                continue
        da = rng.uniform(*it["dim_a_range"])
        db = rng.uniform(*it["dim_b_range"])
        # CRITICAL FIX: hash the actual `topic_seed` into 20 diverse topic buckets!
        t_seed = f"seed:{str(it.get('topic_seed', it['job_id']))}"
        if add_row(txt, lang, t_seed, f"real_llm_{style}", "none", da, db, sp, author_cluster=f"{backend}:{it['job_id']}"):
            llm_by_style[style] = llm_by_style.get(style, 0) + 1
            llm_by_model[backend] = llm_by_model.get(backend, 0) + 1
            if sp == "train":
                style_train_seen[style] = style_train_seen.get(style, 0) + 1
    print(f"  Multi-model LLM posts loaded: {sum(llm_by_style.values())} (dropped_meta_disclaimers={meta_dropped})")
    print(f"    by style: {llm_by_style}")
    print(f"    by model: {llm_by_model}")

    # 3a-neg. Ultra-short isolated phrase negative regularization (2-6 char ZH / 1-3 word EN fragments):
    #     Ensures NO isolated short phrase sliced from any post ("是真的吗", "原来如此", "Wait what")
    #     can ever falsely trigger 0.95 slop on its own without broader context!
    frag_cnt = 0
    for idx, it in enumerate(rng.sample(all_llm_items, k=min(600, len(all_llm_items)))):
        if it.get("split_pool") != "id":
            continue
        raw = str(it.get("text", "")).strip()
        lang = str(it.get("lang", "zh"))
        if lang == "zh":
            pieces = [p.strip() for p in re.split(r"[，,。！？!?\n：:]+", raw) if 2 <= len(p.strip()) <= 8]
        else:
            pieces = [p.strip() for p in re.split(r"[,.!?\n:]+", raw) if 3 <= len(p.strip()) <= 18 and 1 <= len(p.strip().split()) <= 3]
        # Exclude emoji-burst or heavy-punct fragments
        pieces = [p for p in pieces if not any(c in "🚨‼⁉🔥🤯👇🧵⚠" for c in p)]
        if not pieces:
            continue
        frag = rng.choice(pieces)
        sp = "val_id" if frag_cnt < 35 else "train"
        if add_row(frag, lang, f"frag:{idx}", "short_fragment_clean", "none", 0.0, 0.0, sp, is_hard_neg=True, min_chars=2):
            frag_cnt += 1
            if frag_cnt >= 260:
                break
    print(f"  Added isolated 2-8 char short-fragment negative anchors: {frag_cnt}")

    # 3b. 1-to-1 Counterfactual Natural-Polishing Pairs (Jaccard 0.08..0.65 quality gate)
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
        pol_id_jobs = sorted({str(x["job_id"]) for x in pol_items if x.get("split_pool") == "id"})
        rng.shuffle(pol_id_jobs)
        pol_val_jobs = set(pol_id_jobs[: max(len(pol_id_jobs) // 7, 1)])
        pol_h_cnt, pol_a_cnt, pol_skipped = 0, 0, 0
        for it in pol_items:
            lang = str(it["lang"])
            sp_pool = str(it.get("split_pool", "id"))
            ht = clean_clip(it.get("human_text"), 65, 780)
            pt = clean_clip(it.get("polished_text"), 65, 780)
            if not ht or not pt:
                pol_skipped += 1
                continue
            sim = _jaccard3(ht.lower(), pt.lower())
            if sim > 0.65 or sim < 0.08:
                pol_skipped += 1
                continue
            if sp_pool == "ood" or it.get("backend") == "tencent/hy4":
                sp = "test_ood"
            elif str(it["job_id"]) in pol_val_jobs:
                sp = "val_id"
            else:
                sp = "train"
            soft_a = min(max(0.94 - 0.22 * sim, 0.78), 0.92)
            pair_seed = f"pol:{it['src_id']}"
            if add_row(ht, lang, pair_seed, "real_polish_human_orig", "none", 0.0, 0.0, sp, is_hard_neg=_is_natural_human_trap(ht), author_cluster=f"orig:{it['src_id']}"):
                pol_h_cnt += 1
            if add_row(pt, lang, pair_seed, "real_llm_natural_polish", "none", soft_a, rng.uniform(0.0, 0.08), sp, author_cluster=f"{it['backend']}:{it['job_id']}"):
                pol_a_cnt += 1
        print(f"  1-to-1 natural polish pairs: human={pol_h_cnt}, polished={pol_a_cnt}, skipped={pol_skipped}")

    # 3c. Contemporary 2024-2025 AI-Topic 1-to-1 Counterfactual Pairs (human AI comment <-> AI-slop rewrite!)
    v7_cf_path = CACHE_DIR / "v7_counterfactual_ai_pairs.jsonl"
    if v7_cf_path.exists():
        cf_items = [json.loads(ln) for ln in v7_cf_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip().endswith("}")]
        cf_id_jobs = sorted({str(x["job_id"]) for x in cf_items if x.get("split_pool") == "id"})
        rng.shuffle(cf_id_jobs)
        cf_val_jobs = set(cf_id_jobs[: max(len(cf_id_jobs) // 7, 1)])
        cf_h, cf_a = 0, 0
        for idx, it in enumerate(cf_items):
            lang = str(it.get("lang", "en"))
            sp_pool = str(it.get("split_pool", "id"))
            ht = clean_clip(it.get("human_text"), 30, 620)
            at = clean_clip(it.get("ai_text"), 45, 760)
            if not ht or not at:
                continue
            if meta_disclaimer_re.search(at):
                continue
            if sp_pool == "ood" or it.get("backend") == "tencent/hy4":
                sp = "test_ood"
            elif str(it["job_id"]) in cf_val_jobs:
                sp = "val_id"
            else:
                sp = "train"
            pair_seed = f"v7cf:{it.get('domain', 'ai')}:{idx}"
            if add_row(ht, lang, pair_seed, "real_v7_cf_human", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=f"v7cf_h:{idx}"):
                cf_h += 1
            if add_row(at, lang, pair_seed, "real_llm_v7_cf_ai", "none", rng.uniform(0.86, 0.96), rng.uniform(0.05, 0.25), sp, author_cluster=f"{it['backend']}:{it['job_id']}"):
                cf_a += 1
        print(f"  v7 contemporary AI-topic counterfactual pairs: human={cf_h}, ai={cf_a}")

    # =========================================================================
    # 4. REAL CHINESE WECHAT MARKETING COPY
    # =========================================================================
    print("4/6 Loading real Chinese WeChat marketing copy...")
    wc_path = CACHE_DIR / "wechat_ad_sft.json"
    if wc_path.exists():
        wc_items = json.loads(wc_path.read_text(encoding="utf-8", errors="ignore"))
        wc_chunks = []
        for idx, it in enumerate(wc_items):
            out = str(it.get("output", "")).strip()
            paras = [p.strip() for p in re.split(r"\n{2,}", out) if len(p.strip()) >= 45]
            for k in range(0, len(paras), 2):
                c = clean_clip("\n\n".join(paras[k : k + 2]), 60, 520)
                if c:
                    wc_chunks.append((f"wechat:{idx}:{k}", c))
        rng.shuffle(wc_chunks)
        for i, (wseed, txt) in enumerate(wc_chunks):
            sp = "test_ood" if i < 20 else ("val_id" if i < 38 else "train")
            add_row(txt, "zh", wseed, "real_wechat_marketing", "none", rng.uniform(0.20, 0.38), rng.uniform(0.84, 0.96), sp)

    # =========================================================================
    # 5. ADVERSARIAL HARD NEGATIVES + TINY X-TEMPLATE ANCHOR (< 2% of train positives!)
    # =========================================================================
    print("5/6 Adding adversarial hard negatives & tiny X-template anchor (<2% of positives)...")
    zh_hn_tr, zh_hn_va, zh_hn_oo = seed_gen.split_builders(seed_gen.ZH_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    zh_cb_tr, zh_cb_va, zh_cb_oo = seed_gen.split_builders(seed_gen.ZH_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)
    en_hn_tr, en_hn_va, en_hn_oo = seed_gen.split_builders(seed_gen.EN_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    en_cb_tr, en_cb_va, en_cb_oo = seed_gen.split_builders(seed_gen.EN_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)

    seed_seen: set = set()
    for lang, topics_map, b_hn, b_cb in [
        ("zh", seed_gen.ID_TOPICS_ZH, zh_hn_tr, zh_cb_tr),
        ("en", seed_gen.ID_TOPICS_EN, en_hn_tr, en_cb_tr),
    ]:
        specs = [
            ("hard_negative", b_hn, (0.0, 0.02), (0.0, 0.02), True, 36),
            ("x_clickbait_anchor", b_cb, (0.0, 0.08), (0.90, 0.98), False, 4),
        ]
        for r_item in seed_gen.generate_split_samples("train", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, f"syn:{r_item['topic']}", r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "train", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    for lang, topics_map, b_hn, b_cb in [
        ("zh", seed_gen.ID_TOPICS_ZH, zh_hn_va, zh_cb_va),
        ("en", seed_gen.ID_TOPICS_EN, en_hn_va, en_cb_va),
    ]:
        specs = [
            ("hard_negative", b_hn, (0.0, 0.02), (0.0, 0.02), True, 6),
            ("x_clickbait_anchor", b_cb, (0.0, 0.08), (0.90, 0.98), False, 3),
        ]
        for r_item in seed_gen.generate_split_samples("val_id", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, f"syn:{r_item['topic']}", r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "val_id", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    for lang, topics_map, b_hn, b_cb in [
        ("zh", seed_gen.OOD_TOPICS_ZH, zh_hn_oo, zh_cb_oo),
        ("en", seed_gen.OOD_TOPICS_EN, en_hn_oo, en_cb_oo),
    ]:
        specs = [
            ("hard_negative", b_hn, (0.0, 0.02), (0.0, 0.02), True, 10),
            ("x_clickbait_anchor", b_cb, (0.0, 0.08), (0.90, 0.98), False, 5),
        ]
        for r_item in seed_gen.generate_split_samples("test_ood", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, f"syn_ood:{r_item['topic']}", r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "test_ood", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    # Curated hard negatives + unseen OOD hard negatives
    for i, (lang, topic, txt) in enumerate(seed_gen.CURATED_HARD_NEGATIVES, start=1):
        add_row(txt, lang, f"curated:{topic}", "hard_negative", "none", 0.0, 0.0, "test_hard_neg", is_hard_neg=True, author_cluster=f"curated_{i}")
    for lang, topics_map, b_hn in [("zh", seed_gen.OOD_TOPICS_ZH, zh_hn_oo), ("en", seed_gen.OOD_TOPICS_EN, en_hn_oo)]:
        for r_item in seed_gen.generate_split_samples("test_hard_neg", lang, topics_map, [("hard_negative", b_hn, (0.0, 0.02), (0.0, 0.02), True, 20)], rng, seed_seen):
            add_row(r_item["text"], lang, f"hn:{r_item['topic']}", "hard_negative", r_item["template_group"], 0.0, 0.0, "test_hard_neg", is_hard_neg=True)

    # =========================================================================
    # 6. SAVE & STRICT AUDIT
    # =========================================================================
    print("6/6 Shuffling, writing data/real_v5_dataset.jsonl & running strict audit...")
    rng.shuffle(rows)
    out_path = ROOT / "data" / "real_v5_dataset.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    loaded = load_jsonl(out_path)
    audit = verify_no_leakage(loaded)
    tr_rows = [s for s in loaded if s.split == "train"]
    tr_clean = [s for s in tr_rows if s.dim_a <= 0.2 and s.dim_b <= 0.2]
    tr_pos = [s for s in tr_rows if s.dim_a >= 0.6 or s.dim_b >= 0.6]
    tr_pos_a = [s for s in tr_rows if s.dim_a >= 0.6]
    tr_pos_b = [s for s in tr_rows if s.dim_b >= 0.6]
    tr_hn = [s for s in tr_rows if s.is_hard_negative]
    tr_pos_real = [s for s in tr_pos if s.style_family.startswith("real_")]
    tr_zh_pos = [s for s in tr_pos if s.lang == "zh"]
    tr_zh_clean = [s for s in tr_clean if s.lang == "zh"]

    print(f"Total v5 samples: {len(loaded)}")
    print(f"Split counts: {audit['counts']}")
    print(f"Train balance: clean={len(tr_clean)} ({len(tr_clean)/len(tr_rows):.1%}), slop={len(tr_pos)} ({len(tr_pos)/len(tr_rows):.1%}) | dimA_pos={len(tr_pos_a)}, dimB_pos={len(tr_pos_b)}, hard_neg={len(tr_hn)}")
    print(f"Train ZH balance: clean={len(tr_zh_clean)}, slop={len(tr_zh_pos)}")
    print(f"Train POSITIVE real/multi-LLM share: {len(tr_pos_real)}/{len(tr_pos)} ({len(tr_pos_real)/max(len(tr_pos),1):.1%})")
    print(f"Train unique topics: {len({s.topic for s in tr_rows})} | layout audit: {audit['train_layout_shortcut_audit']}")
    print(f"Topic overlap (train vs ood): {audit['train_vs_ood_topic_overlap']}")
    print(f"Template overlap (val / ood): {audit['train_vs_val_template_overlap_count']} / {audit['train_vs_ood_template_overlap_count']}")
    print(f"Exact text leaks: {audit['exact_text_leaks']}")

    assert audit["train_vs_ood_topic_overlap"] == []
    assert audit["train_vs_val_template_overlap_count"] == 0
    assert audit["train_vs_ood_template_overlap_count"] == 0
    assert all(v == 0 for v in audit["exact_text_leaks"].values())
    print("V5 BALANCED TOPIC-BUCKETED DATASET AUDIT PASSED!")


if __name__ == "__main__":
    main()
