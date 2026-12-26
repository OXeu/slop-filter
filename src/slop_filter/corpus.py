"""Stage 0: Unified mixed-domain corpus builder with hard Leave-Source-Out OOD split.

Never treats source dataset identity as a ground-truth label! Sources are pooled strictly
for diversity (including bilingual hard-example corpora), sanitized of platform-specific
fingerprints, deduplicated on exact + prefix80 + mid50 hashes (OOD takes priority), and
handed to Stage 1 full 8-dim LLM annotation.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .preprocess import normalize_text

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = ROOT / "data" / "raw_cache"
DEFAULT_WORK_DIR = ROOT / "work"

# Strict Leave-Source-Out separation: OOD_SOURCES NEVER enter train, val, or distill_unlabeled!
# Single-text JSONL sources: (filename, canonical_source, max_pool_rows, strip_md_prob)
TRAIN_CACHE_FILES: Tuple[Tuple[str, str, int, float], ...] = (
    # High-value hard bilingual corpora (noise, slops, micro-news, contemporary ZH QA)
    ("dev63_llm_slop.jsonl", "hard_slop_en_zh", 2400, 0.0),
    ("v5_llm_slop_extra.jsonl", "hard_slop_extra", 2700, 0.0),
    ("v6_llm_micro_news.jsonl", "hard_micro_news", 1000, 0.0),
    ("v8_llm_multidim_extra.jsonl", "hard_multidim_extra", 2800, 0.0),
    ("v7_zh_contemporary_qa.jsonl", "zh_contemporary_qa", 200, 0.0),
    # Balanced general-domain pools (platform-sanitized)
    ("stackoverflow_en.jsonl", "stackoverflow_en", 5000, 0.0),
    ("v8hf_stackoverflow_en.jsonl", "stackoverflow_en", 5000, 0.0),
    ("v8hf_zhihu_kol.jsonl", "zhihu_kol", 10000, 0.0),
    ("v8hf_weibo_zh.jsonl", "weibo_zh", 10000, 0.0),
    ("v8hf_tweet_eval_en.jsonl", "tweet_eval_en", 10000, 0.0),
    ("v8hf_ag_news_en.jsonl", "ag_news_en", 8000, 0.0),
    ("v8hf_tnews_zh.jsonl", "tnews_zh", 4000, 0.0),
    ("v8hf_yelp_en.jsonl", "yelp_en", 8000, 0.0),
    ("v8hf_chnsenticorp_zh.jsonl", "chnsenticorp_zh", 8000, 0.0),
    ("v8hf_wiki_en.jsonl", "wiki_en", 7000, 0.0),
    ("v8hf_wiki_zh.jsonl", "wiki_zh", 7000, 0.0),
    ("v8hf_coig_xhs.jsonl", "coig_xhs", 4000, 0.0),
    ("v8hf_coig_douban.jsonl", "coig_douban", 4000, 0.0),
    ("v8hf_coig_wiki.jsonl", "coig_wiki", 4000, 0.5),
    ("v8hf_clickbait_en.jsonl", "clickbait_en", 2500, 0.0),
    ("v8hf_advertisegen_zh.jsonl", "advertisegen_zh", 1500, 0.0),
    ("v8hf_coling.jsonl", "coling", 8000, 0.0),
    ("v8hf_mage.jsonl", "mage", 8000, 0.0),
    ("v8hf_dsr1_zh.jsonl", "dsr1_zh", 4000, 0.5),
)

# Paired counterfactual corpora: both sides assigned to the SAME train/val split!
# (filename, canonical_source, left_key, right_key, max_pairs)
PAIRED_CACHE_FILES: Tuple[Tuple[str, str, str, str, int], ...] = (
    ("v7_counterfactual_ai_pairs.jsonl", "counterfactual_ai_pairs", "human_text", "ai_text", 400),
    ("dev63_llm_polish_pairs.jsonl", "polish_pairs", "human_text", "polished_text", 1300),
)

# Always prioritize all hard bilingual corpora into the Stage 1 annotation set
PRIORITY_ANNOTATE_SOURCES: Tuple[str, ...] = (
    "hard_slop_en_zh",
    "hard_slop_extra",
    "hard_micro_news",
    "hard_multidim_extra",
    "zh_contemporary_qa",
    "counterfactual_ai_pairs",
    "polish_pairs",
)

OOD_CACHE_FILES: Tuple[Tuple[str, str, int], ...] = (
    ("v8hf_coig_segmentfault.jsonl", "coig_segmentfault", 1000),
    ("v8hf_raid.jsonl", "raid", 1000),
    ("v8hf_rasbt.jsonl", "rasbt", 1000),
    ("v7_contemporary_human.jsonl", "contemporary_human", 1500),
)

MIN_TEXT_CHARS = 16
MAX_TEXT_CHARS = 2400

_RE_DATELINE = re.compile(
    r"^\s*[A-Z][A-Za-z ,.'-]{1,35}\((?:Reuters|AP|AFP|Bloomberg|UPI)\)\s*(?:[-—]+\s*)?",
)
_RE_WIRE_TAG = re.compile(r"\((?:Reuters|AP|AFP|Bloomberg)\)\s*(?:[-—]+\s*)?")
_RE_REUTERS_LEAD = re.compile(r"^\s*(?:Reuters|AP|AFP|Bloomberg)\s*[-—:]\s*")
_RE_WEIBO_REPOST = re.compile(r"//@[^\s:：]{1,32}[:：]?")
_RE_WEIBO_TAIL = re.compile(r"(?:\.{2,}|…)?\s*(?:展开全文|全文)\s*[cC]?\s*$")
_RE_AT_USER = re.compile(r"(?<!\w)@[Uu][Ss][Ee][Rr]\b\s*")
_RE_MD_HEADING = re.compile(r"(?m)^\s*#{1,6}\s+")
_RE_MD_BOLD = re.compile(r"\*\*([^*]+)\*\*")


def _clean_text(raw: str, strip_md_prob: float = 0.0) -> str:
    """Clean platform-specific fingerprints without altering genuine semantics or style."""
    s = raw.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n").replace("\\t", " ")
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    # Strip wire-service datelines, Weibo repost headers, and synthetic @user tags
    s = _RE_DATELINE.sub("", s)
    s = _RE_REUTERS_LEAD.sub("", s)
    s = _RE_WIRE_TAG.sub("", s)
    s = _RE_WEIBO_REPOST.sub(" ", s)
    s = _RE_WEIBO_TAIL.sub("", s)
    s = _RE_AT_USER.sub("", s)

    # Deterministically strip Markdown headings/bold on non-code prose so Markdown isn't a shortcut
    if strip_md_prob > 0.0:
        h = int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        if h < strip_md_prob:
            s = _RE_MD_HEADING.sub("", s)
            s = _RE_MD_BOLD.sub(r"\1", s)

    # Collapse excess spaces on single lines while preserving intentional paragraph breaks
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in s.split("\n")]
    out = "\n".join(lines).strip()
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out


def _detect_lang(text: str, hinted: str = "") -> str:
    if hinted in ("zh", "en"):
        return hinted
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return "zh" if cjk >= max(4, len(text) // 10) else "en"


def _dedup_keys(text: str) -> Tuple[str, str, str]:
    """Return `(exact_sha1, prefix80_sha1, mid50_sha1)` for strict near-duplicate blocking."""
    norm = normalize_text(text).lower().replace("\n", " ").replace(" ", "")
    exact = hashlib.sha1(norm.encode("utf-8")).hexdigest()
    prefix = hashlib.sha1(norm[:80].encode("utf-8")).hexdigest() if len(norm) >= 48 else exact
    if len(norm) >= 80:
        mid_start = (len(norm) - 50) // 2
        mid = hashlib.sha1(norm[mid_start : mid_start + 50].encode("utf-8")).hexdigest()
    else:
        mid = exact
    return exact, prefix, mid


def _read_jsonl_texts(
    path: Path,
    source: str,
    limit: int,
    rng: random.Random,
    strip_md_prob: float = 0.0,
) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, str]] = []
    bad_lines = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            text = _clean_text(str(obj.get("text") or ""), strip_md_prob=strip_md_prob)
            if len(text) < MIN_TEXT_CHARS:
                continue
            if len(text) > MAX_TEXT_CHARS:
                text = text[:MAX_TEXT_CHARS]
            lang = _detect_lang(text, str(obj.get("lang") or ""))
            rows.append({"text": text, "lang": lang, "source": source})
    if bad_lines:
        print(f"  [warn] skipped {bad_lines} malformed lines in {path.name}")
    rng.shuffle(rows)
    return rows[:limit]


def _read_paired_jsonl(
    path: Path,
    source: str,
    left_key: str,
    right_key: str,
    max_pairs: int,
    rng: random.Random,
) -> List[Tuple[str, Dict[str, str], Dict[str, str]]]:
    if not path.is_file():
        return []
    pairs: List[Tuple[str, Dict[str, str], Dict[str, str]]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            lt = _clean_text(str(obj.get(left_key) or ""))
            rt = _clean_text(str(obj.get(right_key) or ""))
            if len(lt) < MIN_TEXT_CHARS or len(rt) < MIN_TEXT_CHARS:
                continue
            pair_hash = hashlib.sha1(f"{source}:{idx}:{lt[:40]}".encode("utf-8")).hexdigest()
            lang = str(obj.get("lang") or "")
            pairs.append(
                (
                    pair_hash,
                    {"text": lt[:MAX_TEXT_CHARS], "lang": _detect_lang(lt, lang), "source": source},
                    {"text": rt[:MAX_TEXT_CHARS], "lang": _detect_lang(rt, lang), "source": source},
                )
            )
    rng.shuffle(pairs)
    return pairs[:max_pairs]


def _sample_id(source: str, exact_hash: str) -> str:
    return f"{source}:{exact_hash[:16]}"


def _split_from_hash(h: str, val_ratio: float = 0.10) -> str:
    bucket = int(h[:8], 16) / 0xFFFFFFFF
    return "val" if bucket < val_ratio else "train"


def _stratified_sample(
    records: List[Dict[str, object]],
    target_total: int,
    rng: random.Random,
    priority_sources: Tuple[str, ...] = (),
) -> List[Dict[str, object]]:
    by_src: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in records:
        by_src[str(r["source"])].append(r)
    for items in by_src.values():
        rng.shuffle(items)

    chosen: List[Dict[str, object]] = []
    remaining = {s: list(items) for s, items in by_src.items()}

    # 1. Include all priority hard-example sources first (rebalances ai_slop/skit_digest/promo_ad EN/tech_dev ZH)
    for s in priority_sources:
        if s in remaining and remaining[s] and len(chosen) < target_total:
            take = min(len(remaining[s]), target_total - len(chosen))
            chosen.extend(remaining[s][:take])
            del remaining[s][:take]

    # 2. Round-robin stratified fill across remaining general sources
    sources = sorted(remaining.keys())
    while len(chosen) < target_total:
        active = [s for s in sources if remaining[s]]
        if not active:
            break
        per_src = max(1, (target_total - len(chosen)) // len(active))
        progressed = False
        for s in active:
            take = min(per_src, len(remaining[s]), target_total - len(chosen))
            if take > 0:
                chosen.extend(remaining[s][:take])
                del remaining[s][:take]
                progressed = True
            if len(chosen) >= target_total:
                break
        if not progressed:
            break
    rng.shuffle(chosen)
    return chosen


def build_corpus_pool(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    work_dir: Path = DEFAULT_WORK_DIR,
    annotate_train_val: int = 36000,
    annotate_ood: int = 2000,
    distill_limit: int = 160000,
    seed: int = 42,
    val_ratio: float = 0.10,
) -> Dict[str, object]:
    """Build platform-sanitized mixed-domain pool with strict Leave-Source-Out & mid50 isolation."""
    rng = random.Random(seed)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load OOD sources FIRST so any matching exact/prefix/mid50 text is stripped from train/val.
    ood_exact: set[str] = set()
    ood_prefix: set[str] = set()
    ood_mid: set[str] = set()
    ood_records: List[Dict[str, object]] = []
    for fname, source, limit in OOD_CACHE_FILES:
        path = cache_dir / fname
        for item in _read_jsonl_texts(path, source, limit, rng, strip_md_prob=0.25):
            ek, pk, mk = _dedup_keys(item["text"])
            if ek in ood_exact or pk in ood_prefix or mk in ood_mid:
                continue
            ood_exact.add(ek)
            ood_prefix.add(pk)
            ood_mid.add(mk)
            ood_records.append(
                {
                    "id": _sample_id(source, ek),
                    "text": item["text"],
                    "lang": item["lang"],
                    "source": source,
                    "split": "ood",
                }
            )

    seen_exact = set(ood_exact)
    seen_prefix = set(ood_prefix)
    seen_mid = set(ood_mid)
    train_val_records: List[Dict[str, object]] = []
    leaked_stripped = 0
    seen_sources_loaded: set[str] = set()

    # 2. Load paired counterfactual corpora (both sides locked into same split hash!)
    for fname, source, lk, rk, max_pairs in PAIRED_CACHE_FILES:
        path = cache_dir / fname
        for pair_hash, left, right in _read_paired_jsonl(path, source, lk, rk, max_pairs, rng):
            split = _split_from_hash(pair_hash, val_ratio=val_ratio)
            for side in (left, right):
                ek, pk, mk = _dedup_keys(side["text"])
                if ek in ood_exact or pk in ood_prefix or mk in ood_mid:
                    leaked_stripped += 1
                    continue
                if ek in seen_exact or pk in seen_prefix or mk in seen_mid:
                    continue
                seen_exact.add(ek)
                seen_prefix.add(pk)
                seen_mid.add(mk)
                train_val_records.append(
                    {
                        "id": _sample_id(source, ek),
                        "text": side["text"],
                        "lang": side["lang"],
                        "source": source,
                        "split": split,
                    }
                )

    # 3. Load single-text train/val sources (avoiding duplicate filename aliases)
    for fname, source, limit, strip_md_prob in TRAIN_CACHE_FILES:
        path = cache_dir / fname
        if not path.is_file() or fname in seen_sources_loaded:
            continue
        seen_sources_loaded.add(fname)
        for item in _read_jsonl_texts(path, source, limit, rng, strip_md_prob=strip_md_prob):
            ek, pk, mk = _dedup_keys(item["text"])
            if ek in ood_exact or pk in ood_prefix or mk in ood_mid:
                leaked_stripped += 1
                continue
            if ek in seen_exact or pk in seen_prefix or mk in seen_mid:
                continue
            seen_exact.add(ek)
            seen_prefix.add(pk)
            seen_mid.add(mk)
            split = _split_from_hash(ek, val_ratio=val_ratio)
            train_val_records.append(
                {
                    "id": _sample_id(source, ek),
                    "text": item["text"],
                    "lang": item["lang"],
                    "source": source,
                    "split": split,
                }
            )

    if not train_val_records:
        raise FileNotFoundError(
            f"No cached corpus files found in {cache_dir}. "
            "Place cached JSONL files (each line with a 'text' field) in `data/raw_cache/`."
        )

    # 4. Priority + stratified balanced selection for Stage 1 LLM annotation
    ann_tv = _stratified_sample(
        train_val_records, annotate_train_val, rng, priority_sources=PRIORITY_ANNOTATE_SOURCES
    )
    ann_ood = _stratified_sample(ood_records, annotate_ood, rng)
    to_annotate = ann_tv + ann_ood
    ann_ids = {str(r["id"]) for r in to_annotate}

    # 5. Unlabeled train-only pool for Stage 2 Teacher soft labeling
    distill_candidates = [
        r for r in train_val_records if r["split"] == "train" and str(r["id"]) not in ann_ids
    ]
    rng.shuffle(distill_candidates)
    distill_unlabeled = distill_candidates[:distill_limit]

    all_pool = train_val_records + ood_records

    def write_jsonl(path: Path, rows: List[Dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(work_dir / "pool.jsonl", all_pool)
    write_jsonl(work_dir / "to_annotate.jsonl", to_annotate)
    write_jsonl(work_dir / "distill_unlabeled.jsonl", distill_unlabeled)

    summary: Dict[str, object] = {
        "pool_total": len(all_pool),
        "train_pool": sum(1 for r in train_val_records if r["split"] == "train"),
        "val_pool": sum(1 for r in train_val_records if r["split"] == "val"),
        "ood_pool": len(ood_records),
        "leaked_stripped_from_train": leaked_stripped,
        "to_annotate_total": len(to_annotate),
        "to_annotate_train_val": len(ann_tv),
        "to_annotate_ood": len(ann_ood),
        "distill_unlabeled_total": len(distill_unlabeled),
        "ood_sources": dict(sorted(Counter(str(r["source"]) for r in ood_records).items())),
        "train_sources": dict(sorted(Counter(str(r["source"]) for r in train_val_records).items())),
        "annotate_lang": dict(sorted(Counter(str(r["lang"]) for r in to_annotate).items())),
    }
    (work_dir / "pool_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def load_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows
