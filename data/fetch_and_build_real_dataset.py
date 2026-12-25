"""Fetch real open-source ZH/EN corpora (GitHub Issues, HC3, Zhihu, Wiki, Tweets, Clickbait)
and build an open-world, anti-overfitting dataset (`data/real_dataset.jsonl`).

Design principles:
1. REAL WILD HUMAN NEGATIVES dominate (~65% of train) across 8+ real genres:
   - Real Chinese & English GitHub Issues (split by REPO so unseen repos like openRin/Rin
     are held out strictly in `test_wild_human`!)
   - Real Zhihu KOL answers (long & short)
   - Real Chinese & English Wikipedia excerpts
   - Real HC3-Chinese human answers (baike, open_qa, finance, medicine)
   - Real HC3-English Reddit ELI5 & Wiki human answers
   - Real English Twitter posts (`cardiffnlp/tweet_eval`)
   - Real Chinese News (`clue/tnews`)
   - Real English non-clickbait headlines (`marksverdhei/clickbait_title_classification`)
2. REAL POSITIVES + COUNTERFACTUAL X-STYLE SLOP:
   - Real HC3-Chinese & HC3-English ChatGPT answers filtered specifically for observable
     AI-ese rhetorical clusters (honoring "filter AI behaviors, not all AI text").
   - Real English clickbait (`marksverdhei/clickbait_title_classification`, label=1).
   - Compositional ZH/EN X-style AI-commentary & newsroom clickbait (disjoint templates &
     topics across train / val_id / test_ood) to cover X-specific Chinese/English patterns
     not present in HC3/headlines.
3. DEDICATED REAL WILD FALSE-POSITIVE GATE (`test_wild_human`, 0% synthetic):
   - Unseen Chinese GitHub repos (`openRin/Rin`, `halo-dev/halo`)
   - Unseen English GitHub repos (`vitejs/vite`, `fastapi/fastapi`)
   - Held-out real Zhihu answers, real Reddit ELI5, real Wiki, real Tweets.
"""

from __future__ import annotations

import json
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

import build_seed_dataset as seed_gen  # noqa: E402
from slop_filter.splits import load_jsonl, verify_no_leakage  # noqa: E402


HEADERS = {"User-Agent": "slop-filter-research/1.0"}


def fetch_json_cached(cache_name: str, url: str, timeout: int = 20) -> object:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = CACHE_DIR / cache_name
    if cpath.exists():
        return json.loads(cpath.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="ignore")
    cpath.write_text(raw, encoding="utf-8")
    return json.loads(raw)


def fetch_jsonl_head_cached(cache_name: str, url: str, max_bytes: int = 4_500_000) -> List[Dict]:
    """Download the first `max_bytes` of a large public JSONL file and parse complete lines."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = CACHE_DIR / cache_name
    if not cpath.exists():
        req = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes=0-{max_bytes - 1}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        cpath.write_text(raw, encoding="utf-8")
    else:
        raw = cpath.read_text(encoding="utf-8", errors="ignore")

    rows: List[Dict] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or not line.endswith("}"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def fetch_hf_rows_paginated(
    prefix: str,
    dataset: str,
    config: str,
    split: str,
    total: int,
    page_size: int = 100,
) -> List[Dict]:
    out: List[Dict] = []
    for offset in range(0, total, page_size):
        length = min(page_size, total - offset)
        cname = f"{prefix}_{offset}_{length}.json"
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        try:
            data = fetch_json_cached(cname, url, timeout=25)
            for item in data.get("rows", []):
                out.append(item["row"])
        except Exception as e:
            print(f"  [warn] HF fetch {cname} failed: {e}")
            break
    return out


def fetch_github_issues(repo: str, pages: int = 2) -> List[str]:
    """Fetch pure real public GitHub issues (excluding PRs via Search API)."""
    texts: List[str] = []
    safe_repo = repo.replace("/", "__")
    for page in range(1, pages + 1):
        cname = f"gh_search_{safe_repo}_p{page}.json"
        url = (
            f"https://api.github.com/search/issues"
            f"?q=repo:{repo}+is:issue&sort=created&order=desc&per_page=100&page={page}"
        )
        try:
            payload = fetch_json_cached(cname, url, timeout=20)
            items = payload.get("items", []) if isinstance(payload, dict) else []
        except Exception as e:
            print(f"  [warn] GitHub search {repo} p{page} failed: {e}")
            break
        for it in items:
            title = (it.get("title") or "").strip()
            body = (it.get("body") or "").strip()
            body = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", body)
            body = re.sub(r"```[\s\S]{300,}?```", "[code block]", body)
            combined = f"{title}\n{body}".strip() if body else title
            if 35 <= len(combined) <= 1500:
                texts.append(combined)
    return texts


def clean_clip(text: object, min_len: int = 30, max_len: int = 1200) -> str | None:
    if not isinstance(text, str):
        return None
    t = text.strip()
    if len(t) < min_len:
        return None
    if len(t) > max_len:
        # Cut cleanly near a sentence boundary
        cut = t[:max_len]
        for sep in ("。", "\n", ". ", "！", "？"):
            idx = cut.rfind(sep)
            if idx >= max_len // 2:
                cut = cut[: idx + len(sep)]
                break
        t = cut.strip()
    return t if len(t) >= min_len else None


# Observable AI-ese marker counters used ONLY to filter real HC3 ChatGPT answers
# so we label genuinely AI-ese ChatGPT prose as high dim_a, NOT concise plain factual answers!
_ZH_AI_CUES = [
    "总的来说", "综上所述", "总而言之", "需要注意的是", "值得注意的是", "另一方面",
    "一方面", "首先", "其次", "最后", "此外", "因此", "不仅", "而且", "而是",
    "本质上", "具有重要意义", "至关重要", "扮演着重要角色", "不可或缺", "希望这些信息对你有所帮助",
    "作为一个人工智能", "作为人工智能", "综上所述，", "具体来说",
]
_EN_AI_CUES = [
    "in summary", "in conclusion", "overall,", "it's important to note", "it is important to note",
    "on the other hand", "furthermore", "moreover", "additionally", "first,", "second,", "finally,",
    "crucial", "significant", "essential", "plays a vital role", "plays an important role",
    "not only", "in general,", "specifically,", "as an ai", "in essence", "at its core",
]


def count_ai_cues(text: str, lang: str) -> int:
    low = text.lower()
    cues = _ZH_AI_CUES if lang == "zh" else _EN_AI_CUES
    return sum(1 for c in cues if c in low)


def is_zh_dominant(text: str) -> bool:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk >= max(8, int(len(text) * 0.15))


def main() -> None:
    rng = random.Random(20261224)
    seen: set = set()
    rows: List[Dict[str, object]] = []
    counter = 0

    def add_row(
        text: str,
        lang: str,
        topic: str,
        style_family: str,
        template_group: str,
        dim_a: float,
        dim_b: float,
        split: str,
        is_hard_neg: bool = False,
        author_cluster: str = "wild",
    ) -> bool:
        nonlocal counter
        key = re.sub(r"\s+", " ", text.strip())[:240]
        if len(key) < 18 or key in seen:
            return False
        seen.add(key)
        counter += 1
        rows.append(
            {
                "id": f"{split}_{lang}_{topic}_{counter:05d}",
                "text": text.strip(),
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

    print("1/6 Fetching real GitHub Issues (ZH + EN, repo-separated for strict OOD holdout)...")
    # Train/Val GitHub repos (never in test_wild_human!)
    gh_zh_train_repos = ["ant-design/ant-design", "clash-verge-rev/clash-verge-rev", "lobehub/lobe-chat"]
    gh_en_train_repos = ["rust-lang/rust", "microsoft/vscode", "tailwindlabs/tailwindcss"]
    # STRICTLY HELD-OUT wild GitHub repos (NEVER seen in train or val!)
    gh_zh_wild_repos = ["openRin/Rin", "halo-dev/halo"]
    gh_en_wild_repos = ["vitejs/vite", "fastapi/fastapi"]

    # Ensure clean_clip uses clean single-page fetches on wild repos to stay well within GitHub Search rate limit
    gh_zh_tr, gh_en_tr, gh_zh_wild, gh_en_wild = [], [], [], []
    for r in gh_zh_train_repos:
        for t in fetch_github_issues(r, pages=1):
            if is_zh_dominant(t):
                gh_zh_tr.append((r, t))
    for r in gh_en_train_repos:
        for t in fetch_github_issues(r, pages=1):
            if not is_zh_dominant(t):
                gh_en_tr.append((r, t))
    for r in gh_zh_wild_repos:
        for t in fetch_github_issues(r, pages=1):
            if is_zh_dominant(t):
                gh_zh_wild.append((r, t))
    for r in gh_en_wild_repos:
        for t in fetch_github_issues(r, pages=1):
            if not is_zh_dominant(t):
                gh_en_wild.append((r, t))

    print(f"  GitHub Issues fetched: zh_tr={len(gh_zh_tr)}, en_tr={len(gh_en_tr)}, zh_wild={len(gh_zh_wild)}, en_wild={len(gh_en_wild)}")
    rng.shuffle(gh_zh_tr)
    rng.shuffle(gh_en_tr)
    rng.shuffle(gh_zh_wild)
    rng.shuffle(gh_en_wild)

    # Split train/val_id by repo/sample for train GitHub issues
    for i, (repo, txt) in enumerate(gh_zh_tr[:360]):
        sp = "val_id" if i < 55 else "train"
        add_row(txt, "zh", "github_issue", "real_github_issue", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=repo)
    for i, (repo, txt) in enumerate(gh_en_tr[:360]):
        sp = "val_id" if i < 55 else "train"
        add_row(txt, "en", "github_issue", "real_github_issue", "none", 0.0, 0.0, sp, is_hard_neg=True, author_cluster=repo)
    # Wild holdout GitHub issues (including openRin/Rin!)
    for repo, txt in gh_zh_wild[:110]:
        add_row(txt, "zh", "wild_github_rin_halo", "real_github_issue", "none", 0.0, 0.0, "test_wild_human", is_hard_neg=True, author_cluster=repo)
    for repo, txt in gh_en_wild[:80]:
        add_row(txt, "en", "wild_github_vite_fastapi", "real_github_issue", "none", 0.0, 0.0, "test_wild_human", is_hard_neg=True, author_cluster=repo)

    print("2/6 Fetching real HC3-Chinese & HC3-English (human answers + AI-ese ChatGPT answers)...")
    hc3_zh_sources = [
        ("hc3_zh_baike.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/baike.jsonl", "real_baike"),
        ("hc3_zh_openqa.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/open_qa.jsonl", "real_openqa"),
        ("hc3_zh_finance.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/finance.jsonl", "real_finance"),
        ("hc3_zh_medicine.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/medicine.jsonl", "real_medicine"),
    ]
    hc3_zh_human, hc3_zh_ai = [], []
    for fname, url, dom in hc3_zh_sources:
        items = fetch_jsonl_head_cached(fname, url, max_bytes=3_000_000)
        for it in items:
            for ans in it.get("human_answers", [])[:1]:
                c = clean_clip(ans, 35, 950)
                if c:
                    hc3_zh_human.append((dom, c))
            for ans in it.get("chatgpt_answers", [])[:1]:
                c = clean_clip(ans, 80, 950)
                if c and count_ai_cues(c, "zh") >= 3:
                    hc3_zh_ai.append((dom, c))

    hc3_en_sources = [
        ("hc3_en_eli5.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/reddit_eli5.jsonl", "real_reddit_eli5"),
        ("hc3_en_wiki.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/wiki_csai.jsonl", "real_wiki_csai"),
        ("hc3_en_finance.jsonl", "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/finance.jsonl", "real_finance_en"),
    ]
    hc3_en_human, hc3_en_ai = [], []
    for fname, url, dom in hc3_en_sources:
        items = fetch_jsonl_head_cached(fname, url, max_bytes=3_500_000)
        for it in items:
            for ans in it.get("human_answers", [])[:1]:
                c = clean_clip(ans, 40, 1000)
                if c:
                    hc3_en_human.append((dom, c))
            for ans in it.get("chatgpt_answers", [])[:1]:
                c = clean_clip(ans, 100, 1000)
                if c and count_ai_cues(c, "en") >= 3:
                    hc3_en_ai.append((dom, c))

    print(f"  HC3 fetched: zh_human={len(hc3_zh_human)}, zh_ai_slop={len(hc3_zh_ai)}, en_human={len(hc3_en_human)}, en_ai_slop={len(hc3_en_ai)}")
    rng.shuffle(hc3_zh_human)
    rng.shuffle(hc3_zh_ai)
    rng.shuffle(hc3_en_human)
    rng.shuffle(hc3_en_ai)

    # Hold out `real_medicine` (ZH) and `real_finance_en` (EN) strictly for OOD / wild tests!
    for dom, txt in hc3_zh_human:
        if dom == "real_medicine":
            if sum(1 for r in rows if r["split"] == "test_wild_human" and r["topic"] == "wild_hc3_zh_med") < 60:
                add_row(txt, "zh", "wild_hc3_zh_med", "real_human_qa", "none", 0.0, 0.0, "test_wild_human")
        else:
            cnt = sum(1 for r in rows if r["lang"] == "zh" and r["style_family"] == "real_human_qa" and r["split"] in ("train", "val_id"))
            if cnt < 900:
                sp = "val_id" if cnt < 120 else "train"
                add_row(txt, "zh", dom, "real_human_qa", "none", 0.0, 0.0, sp, is_hard_neg=("不是" in txt or "而是" in txt))

    for dom, txt in hc3_en_human:
        if dom == "real_finance_en":
            if sum(1 for r in rows if r["split"] == "test_wild_human" and r["topic"] == "wild_hc3_en_fin") < 60:
                add_row(txt, "en", "wild_hc3_en_fin", "real_human_qa", "none", 0.0, 0.0, "test_wild_human")
        else:
            cnt = sum(1 for r in rows if r["lang"] == "en" and r["style_family"] == "real_human_qa" and r["split"] in ("train", "val_id"))
            if cnt < 900:
                sp = "val_id" if cnt < 120 else "train"
                add_row(txt, "en", dom, "real_human_qa", "none", 0.0, 0.0, sp, is_hard_neg=("not " in txt.lower() and "but " in txt.lower()))

    # Real HC3 AI-ese positives (strictly filtered to >=3 observable AI-ese markers!)
    zh_ai_tr_cnt, zh_ai_va_cnt, zh_ai_oo_cnt = 0, 0, 0
    for dom, txt in hc3_zh_ai:
        if dom == "real_medicine":
            if zh_ai_oo_cnt < 90:
                if add_row(txt, "zh", "ood_hc3_zh_med", "real_hc3_ai_ese", "none", rng.uniform(0.82, 0.96), rng.uniform(0.0, 0.08), "test_ood"):
                    zh_ai_oo_cnt += 1
        elif zh_ai_va_cnt < 70:
            if add_row(txt, "zh", dom, "real_hc3_ai_ese", "none", rng.uniform(0.82, 0.96), rng.uniform(0.0, 0.08), "val_id"):
                zh_ai_va_cnt += 1
        elif zh_ai_tr_cnt < 420:
            if add_row(txt, "zh", dom, "real_hc3_ai_ese", "none", rng.uniform(0.82, 0.96), rng.uniform(0.0, 0.08), "train"):
                zh_ai_tr_cnt += 1

    en_ai_tr_cnt, en_ai_va_cnt, en_ai_oo_cnt = 0, 0, 0
    for dom, txt in hc3_en_ai:
        if dom == "real_finance_en":
            if en_ai_oo_cnt < 90:
                if add_row(txt, "en", "ood_hc3_en_fin", "real_hc3_ai_ese", "none", rng.uniform(0.82, 0.96), rng.uniform(0.0, 0.08), "test_ood"):
                    en_ai_oo_cnt += 1
        elif en_ai_va_cnt < 70:
            if add_row(txt, "en", dom, "real_hc3_ai_ese", "none", rng.uniform(0.82, 0.96), rng.uniform(0.0, 0.08), "val_id"):
                en_ai_va_cnt += 1
        elif en_ai_tr_cnt < 420:
            if add_row(txt, "en", dom, "real_hc3_ai_ese", "none", rng.uniform(0.82, 0.96), rng.uniform(0.0, 0.08), "train"):
                en_ai_tr_cnt += 1

    print("3/6 Fetching real Zhihu-KOL, ZH/EN Wikipedia, EN Tweets, and EN Clickbait...")
    zhihu_rows = fetch_hf_rows_paginated("zhihu_kol", "wangrui6/Zhihu-KOL", "default", "train", total=700)
    wiki_zh_rows = fetch_hf_rows_paginated("wiki_zh", "wikimedia/wikipedia", "20231101.zh", "train", total=400)
    wiki_en_rows = fetch_hf_rows_paginated("wiki_en", "wikimedia/wikipedia", "20231101.en", "train", total=400)
    tweet_en_rows = fetch_hf_rows_paginated("tweet_en", "cardiffnlp/tweet_eval", "sentiment", "train", total=700)
    clickbait_rows = fetch_hf_rows_paginated("clickbait_en", "marksverdhei/clickbait_title_classification", "default", "train", total=800)

    # Real Zhihu KOL human long/medium answers (note: skip rare Zhihu posts with >=3 AI-ese cues just in case)
    rng.shuffle(zhihu_rows)
    zh_kept = 0
    for item in zhihu_rows:
        c = clean_clip(str(item.get("RESPONSE", "")), 40, 1100)
        if not c or count_ai_cues(c, "zh") >= 3:
            continue
        if zh_kept < 75:
            sp, top = "test_wild_human", "wild_zhihu"
        elif zh_kept < 145:
            sp, top = "val_id", "real_zhihu"
        elif zh_kept < 560:
            sp, top = "train", "real_zhihu"
        else:
            break
        if add_row(c, "zh", top, "real_zhihu_human", "none", 0.0, 0.0, sp, is_hard_neg=("不是" in c or "而是" in c or "1." in c)):
            zh_kept += 1

    # Real ZH & EN Wikipedia paragraphs (long neutral factual prose -> cures long-text false positives!)
    for lang, wrows in [("zh", wiki_zh_rows), ("en", wiki_en_rows)]:
        rng.shuffle(wrows)
        kept = 0
        for item in wrows:
            c = clean_clip(str(item.get("text", "")), 120, 1100)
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

    # Real EN Tweets (short casual human X/Twitter posts!)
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
        elif tw_kept < 550:
            sp, top = "train", "real_tweet_en"
        else:
            break
        if add_row(c, "en", top, "real_tweet_human", "none", 0.0, 0.0, sp):
            tw_kept += 1

    # Real EN Clickbait vs Normal Headlines (adds real-world Dim B clickbait diversity!)
    rng.shuffle(clickbait_rows)
    cb_pos, cb_neg = 0, 0
    for item in clickbait_rows:
        c = clean_clip(str(item.get("title", "")), 20, 260)
        if not c:
            continue
        is_cb = int(item.get("clickbait", 0)) == 1
        if is_cb:
            if cb_pos < 60:
                sp, top = "test_ood", "ood_real_clickbait_en"
            elif cb_pos < 110:
                sp, top = "val_id", "real_clickbait_en"
            elif cb_pos < 320:
                sp, top = "train", "real_clickbait_en"
            else:
                continue
            if add_row(c, "en", top, "real_clickbait_headline", "none", 0.0, rng.uniform(0.80, 0.95), sp):
                cb_pos += 1
        else:
            if cb_neg < 50:
                sp, top = "val_id", "real_news_en"
            elif cb_neg < 220:
                sp, top = "train", "real_news_en"
            else:
                continue
            if add_row(c, "en", top, "real_news_headline", "none", 0.0, 0.0, sp):
                cb_neg += 1

    print("4/6 Adding counterfactual ZH/EN X-style AI-slop, newsroom clickbait & adversarial hard negatives...")
    # Reuse our strictly topic/template-disjoint compositional X-style builders so X-specific
    # Chinese/English patterns (Screenshots 1/2/3/4, threads, emojis) are deeply represented
    # alongside the real wild corpora, while keeping real human negatives dominant (~65%!).
    zh_cl_tr, zh_cl_va, zh_cl_oo = seed_gen.split_builders(seed_gen.ZH_CLEAN_BUILDERS, val_count=2, ood_count=3)
    zh_hn_tr, zh_hn_va, zh_hn_oo = seed_gen.split_builders(seed_gen.ZH_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    zh_ai_tr, zh_ai_va, zh_ai_oo = seed_gen.split_builders(seed_gen.ZH_AI_BUILDERS, val_count=2, ood_count=3)
    zh_cb_tr, zh_cb_va, zh_cb_oo = seed_gen.split_builders(seed_gen.ZH_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)
    zh_hy_tr, zh_hy_va, zh_hy_oo = seed_gen.split_builders(seed_gen.ZH_HYBRID_BUILDERS, val_count=1, ood_count=1)
    zh_bd_tr, zh_bd_va, zh_bd_oo = seed_gen.split_builders(seed_gen.ZH_BORDERLINE_BUILDERS, val_count=1, ood_count=1)

    en_cl_tr, en_cl_va, en_cl_oo = seed_gen.split_builders(seed_gen.EN_CLEAN_BUILDERS, val_count=2, ood_count=3)
    en_hn_tr, en_hn_va, en_hn_oo = seed_gen.split_builders(seed_gen.EN_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    en_ai_tr, en_ai_va, en_ai_oo = seed_gen.split_builders(seed_gen.EN_AI_BUILDERS, val_count=2, ood_count=3)
    en_cb_tr, en_cb_va, en_cb_oo = seed_gen.split_builders(seed_gen.EN_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)
    en_hy_tr, en_hy_va, en_hy_oo = seed_gen.split_builders(seed_gen.EN_HYBRID_BUILDERS, val_count=1, ood_count=1)
    en_bd_tr, en_bd_va, en_bd_oo = seed_gen.split_builders(seed_gen.EN_BORDERLINE_BUILDERS, val_count=1, ood_count=1)

    zh_cl_tr = zh_cl_tr + [("zh_cl_comp", seed_gen._comp_zh_clean)] * 4
    zh_ai_tr = zh_ai_tr + [("zh_ai_comp", seed_gen._comp_zh_ai)] * 4
    zh_cb_tr = zh_cb_tr + [("zh_cb_comp", seed_gen._comp_zh_cb)] * 4
    en_cl_tr = en_cl_tr + [("en_cl_comp", seed_gen._comp_en_clean)] * 4
    en_ai_tr = en_ai_tr + [("en_ai_comp", seed_gen._comp_en_ai)] * 4
    en_cb_tr = en_cb_tr + [("en_cb_comp", seed_gen._comp_en_cb)] * 4

    seed_seen: set = set()
    # Counterfactual train pairs (matched per topic!)
    for lang, topics_map, b_cl, b_hn, b_ai, b_cb, b_hy, b_bd in [
        ("zh", seed_gen.ID_TOPICS_ZH, zh_cl_tr, zh_hn_tr, zh_ai_tr, zh_cb_tr, zh_hy_tr, zh_bd_tr),
        ("en", seed_gen.ID_TOPICS_EN, en_cl_tr, en_hn_tr, en_ai_tr, en_cb_tr, en_hy_tr, en_bd_tr),
    ]:
        specs = [
            ("clean_human", b_cl, (0.0, 0.04), (0.0, 0.04), False, 40),
            ("hard_negative", b_hn, (0.0, 0.05), (0.0, 0.05), True, 35),
            ("ai_rhetoric", b_ai, (0.88, 1.0), (0.0, 0.08), False, 42),
            ("clickbait_template", b_cb, (0.0, 0.08), (0.88, 1.0), False, 48),
            ("hybrid_slop", b_hy, (0.85, 1.0), (0.85, 1.0), False, 18),
            ("borderline_hook", b_bd, (0.25, 0.42), (0.40, 0.55), False, 14),
        ]
        for r_item in seed_gen.generate_split_samples("train", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, r_item["topic"], r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "train", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    # Counterfactual val_id (unseen template families!)
    for lang, topics_map, b_cl, b_hn, b_ai, b_cb, b_hy, b_bd in [
        ("zh", seed_gen.ID_TOPICS_ZH, zh_cl_va, zh_hn_va, zh_ai_va, zh_cb_va, zh_hy_va, zh_bd_va),
        ("en", seed_gen.ID_TOPICS_EN, en_cl_va, en_hn_va, en_ai_va, en_cb_va, en_hy_va, en_bd_va),
    ]:
        specs = [
            ("clean_human", b_cl, (0.0, 0.04), (0.0, 0.04), False, 10),
            ("hard_negative", b_hn, (0.0, 0.05), (0.0, 0.05), True, 8),
            ("ai_rhetoric", b_ai, (0.88, 1.0), (0.0, 0.08), False, 10),
            ("clickbait_template", b_cb, (0.0, 0.08), (0.88, 1.0), False, 10),
            ("hybrid_slop", b_hy, (0.85, 1.0), (0.85, 1.0), False, 4),
            ("borderline_hook", b_bd, (0.25, 0.42), (0.40, 0.55), False, 3),
        ]
        for r_item in seed_gen.generate_split_samples("val_id", lang, topics_map, specs, rng, seed_seen):
            add_row(
                r_item["text"], lang, r_item["topic"], r_item["style_family"],
                r_item["template_group"], r_item["dim_a"], r_item["dim_b"],
                "val_id", is_hard_neg=r_item["is_hard_negative"], author_cluster=r_item["author_cluster"],
            )

    # Counterfactual test_ood (4 unseen topics + unseen templates)
    for lang, topics_map, b_cl, b_hn, b_ai, b_cb, b_hy, b_bd in [
        ("zh", seed_gen.OOD_TOPICS_ZH, zh_cl_oo, zh_hn_oo, zh_ai_oo, zh_cb_oo, zh_hy_oo, zh_bd_oo),
        ("en", seed_gen.OOD_TOPICS_EN, en_cl_oo, en_hn_oo, en_ai_oo, en_cb_oo, en_hy_oo, en_bd_oo),
    ]:
        specs = [
            ("clean_human", b_cl, (0.0, 0.04), (0.0, 0.04), False, 24),
            ("hard_negative", b_hn, (0.0, 0.05), (0.0, 0.05), True, 16),
            ("ai_rhetoric", b_ai, (0.88, 1.0), (0.0, 0.08), False, 24),
            ("clickbait_template", b_cb, (0.0, 0.08), (0.88, 1.0), False, 24),
            ("hybrid_slop", b_hy, (0.85, 1.0), (0.85, 1.0), False, 8),
            ("borderline_hook", b_bd, (0.25, 0.42), (0.40, 0.55), False, 6),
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

    print("5/6 Shuffling & writing data/real_dataset.jsonl...")
    rng.shuffle(rows)
    out_path = ROOT / "data" / "real_dataset.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("6/6 Running strict anti-leakage & distribution audit...")
    loaded = load_jsonl(out_path)
    audit = verify_no_leakage(loaded)
    tr_rows = [s for s in loaded if s.split == "train"]
    tr_clean = [s for s in tr_rows if s.dim_a <= 0.2 and s.dim_b <= 0.2]
    tr_slop = [s for s in tr_rows if s.dim_a >= 0.6 or s.dim_b >= 0.6]
    wild_rows = [s for s in loaded if s.split == "test_wild_human"]
    print(f"Total samples: {len(loaded)}")
    print(f"Split counts: {audit['counts']}")
    print(f"Train open-world balance: clean={len(tr_clean)} ({len(tr_clean)/len(tr_rows):.1%}), slop={len(tr_slop)} ({len(tr_slop)/len(tr_rows):.1%})")
    print(f"Train layout audit: {audit['train_layout_shortcut_audit']}")
    print(f"Wild human holdout (100% real, 0% synthetic): {len(wild_rows)} posts across {sorted({s.topic for s in wild_rows})}")
    print(f"Topic overlap (train vs test_ood): {audit['train_vs_ood_topic_overlap']}")
    print(f"Template overlap (val / ood): {audit['train_vs_val_template_overlap_count']} / {audit['train_vs_ood_template_overlap_count']}")
    print(f"Exact text leaks: {audit['exact_text_leaks']}")

    assert audit["train_vs_ood_topic_overlap"] == []
    assert audit["train_vs_val_template_overlap_count"] == 0
    assert audit["train_vs_ood_template_overlap_count"] == 0
    assert all(v == 0 for v in audit["exact_text_leaks"].values())
    print("REAL-WORLD DATASET AUDIT PASSED!")


if __name__ == "__main__":
    main()
