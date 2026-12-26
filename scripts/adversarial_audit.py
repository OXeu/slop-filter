#!/usr/bin/env python3
"""Adversarial, Destructive & Anti-Shortcut Red-Team Audit Harness for SlopFilter.

Never modifies any sibling-owned pipeline file, training artifact, or `dist/model.sfm`.
Defaults model evaluation to `--device cpu` to avoid competing with active GPU training.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.annotate import SYSTEM_PROMPT
from slop_filter import corpus as corpus_mod
from slop_filter.corpus import OOD_CACHE_FILES, TRAIN_CACHE_FILES
from slop_filter.distill import apply_cal_and_gate, predict_student_logits
from slop_filter.export import load_sfm_bytes
from slop_filter.metrics import evaluate_multilabel, sigmoid_np
from slop_filter.preprocess import extract_compact_style_features
from slop_filter.taxonomy import DIM_NAMES, NUM_DIMS, compute_policy_score
from slop_filter.tokenizer import MAX_TOKENS

# Thresholds for PASS/FAIL verdicts
PERT_P95_LIMIT = 0.08
PERT_WORST_LIMIT = 0.25
PERT_FLIP_LIMIT = 0.03
ARTIFACT_FPR_JUMP_LIMIT = 0.10
ARTIFACT_DIM_SPIKE_LIMIT = 0.20
EVASION_RECALL_DROP_LIMIT = 0.15
SURFACE_CHEAT_PR_AUC_LIMIT = 0.70
SURFACE_CHEAT_HIGH_LIMIT = 0.85

# 14 zero-vocabulary surface features used for the trivial artifact-cheat baseline
SURFACE_FEATURE_NAMES = [
    "char_len",
    "log_len",
    "num_nl",
    "num_2nl",
    "ends_period",
    "cjk_ratio",
    "has_md_bold",
    "has_md_hdr",
    "has_literal_bsn",
    "has_brand",
    "has_at_user",
    "has_weibo_repost",
    "has_reuters",
    "title_case_ratio",
]


def _safe_read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, object]]:
    """Defensively read JSONL even if actively being appended by another process."""
    if not path.is_file():
        return []
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _detect_lang(text: str, hinted: str = "") -> str:
    if hinted in ("zh", "en"):
        return hinted
    cjk = sum(1 for ch in text if _is_cjk(ch))
    return "zh" if cjk >= max(4, len(text) // 10) else "en"


def _extract_title_case_ratio(text: str) -> float:
    words = [w for w in text.split() if w and w[0].isascii() and w[0].isalpha()]
    if len(words) < 3:
        return 0.0
    return sum(1 for w in words if w[0].isupper()) / len(words)


def _extract_surface_features(text: str) -> List[float]:
    n = max(len(text), 1)
    cjk = sum(1 for ch in text if _is_cjk(ch))
    return [
        float(len(text)),
        math.log1p(len(text)),
        float(text.count("\n")),
        float(text.count("\n\n")),
        1.0 if text.endswith(("。", ".")) else 0.0,
        cjk / n,
        1.0 if "**" in text else 0.0,
        1.0 if ("### " in text or "#### " in text or text.startswith("# ")) else 0.0,
        1.0 if "\\n" in text else 0.0,
        1.0 if "BRAND" in text else 0.0,
        1.0 if "@user" in text else 0.0,
        1.0 if "//@" in text else 0.0,
        1.0 if ("(Reuters)" in text or "(AP)" in text or " - " in text[:60]) else 0.0,
        _extract_title_case_ratio(text),
    ]


def _load_annotated_records(explicit_path: Optional[Path] = None) -> Tuple[List[Dict[str, object]], List[str]]:
    candidates: List[Path] = []
    if explicit_path is not None:
        candidates = [explicit_path]
    else:
        combined = ROOT / "work" / "annotated.jsonl"
        split_train = ROOT / "work" / "annotated_train.jsonl"
        split_vo = ROOT / "work" / "annotated_val_ood.jsonl"
        if combined.is_file():
            candidates.append(combined)
        if split_train.is_file():
            candidates.append(split_train)
        if split_vo.is_file():
            candidates.append(split_vo)

    seen: set[str] = set()
    rows: List[Dict[str, object]] = []
    used_files: List[str] = []
    for p in candidates:
        if not p.is_file():
            continue
        used_files.append(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p))
        for r in _safe_read_jsonl(p):
            rid = str(r.get("id", ""))
            if rid and rid in seen:
                continue
            if rid:
                seen.add(rid)
            rows.append(r)
    return rows, used_files


def _sliding_overlaps(text: str, haystack: str, window: int = 10, step: int = 2) -> List[str]:
    hits: List[str] = []
    if len(text) < window:
        return hits
    for i in range(0, len(text) - window + 1, step):
        sub = text[i : i + window]
        if sub.strip() and sub in haystack:
            hits.append(sub)
    return hits


def _audit_prompt_leakage(adv_path: Path, blind_path: Path) -> Dict[str, object]:
    blind_leaks = []
    if blind_path.is_file():
        for it in json.loads(blind_path.read_text(encoding="utf-8")):
            ov = _sliding_overlaps(str(it["text"]), SYSTEM_PROMPT, window=10, step=2)
            if ov:
                blind_leaks.append({"name": it["name"], "overlap_count": len(ov), "sample": ov[0]})

    adv_prompt_leaks = []
    adv_blind_leaks = []
    if adv_path.is_file():
        adv = json.loads(adv_path.read_text(encoding="utf-8"))
        blind_corpus = "\n".join(
            str(it["text"]) for it in json.loads(blind_path.read_text(encoding="utf-8"))
        ) if blind_path.is_file() else ""
        all_adv: List[Tuple[str, str]] = []
        for it in adv.get("hard_negatives", []) + adv.get("hard_positives", []):
            all_adv.append((it["name"], str(it["text"])))
        for mp in adv.get("minimal_pairs", []):
            all_adv.append((mp["name"] + ":clean", str(mp["clean_text"])))
            all_adv.append((mp["name"] + ":noise", str(mp["noise_text"])))
        for name, txt in all_adv:
            ov_p = _sliding_overlaps(txt, SYSTEM_PROMPT, window=10, step=1)
            if ov_p:
                adv_prompt_leaks.append({"name": name, "sample": ov_p[0]})
            ov_b = _sliding_overlaps(txt, blind_corpus, window=10, step=1) if blind_corpus else []
            if ov_b:
                adv_blind_leaks.append({"name": name, "sample": ov_b[0]})

    return {
        "blind_gold_vs_system_prompt_leaks": len(blind_leaks),
        "blind_gold_leak_details": blind_leaks,
        "adversarial_unseen_vs_system_prompt_leaks": len(adv_prompt_leaks),
        "adversarial_unseen_vs_blind_gold_leaks": len(adv_blind_leaks),
        "adversarial_leak_details": adv_prompt_leaks + adv_blind_leaks,
    }


def _audit_class_and_lang_skew(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    n = len(rows)
    if n == 0:
        return {"total_rows": 0, "flags": ["no_annotated_rows"]}
    counts_ge2 = [0] * NUM_DIMS
    counts_eq3 = [0] * NUM_DIMS
    by_lang_total = collections.Counter()
    by_lang_ge2: Dict[str, List[int]] = {"zh": [0] * NUM_DIMS, "en": [0] * NUM_DIMS}
    by_src_total = collections.Counter()
    by_src_ge2: Dict[str, List[int]] = collections.defaultdict(lambda: [0] * NUM_DIMS)

    for r in rows:
        ords = r.get("scores_ord")
        if not ords or len(ords) != NUM_DIMS:
            continue
        lang = _detect_lang(str(r.get("text", "")), str(r.get("lang", "")))
        src = str(r.get("source", "unknown"))
        by_lang_total[lang] += 1
        by_src_total[src] += 1
        for d, v in enumerate(ords):
            iv = int(v)
            if iv >= 2:
                counts_ge2[d] += 1
                by_lang_ge2[lang][d] += 1
                by_src_ge2[src][d] += 1
            if iv >= 3:
                counts_eq3[d] += 1

    dims_report: Dict[str, object] = {}
    flags: List[str] = []
    zh_n = max(by_lang_total["zh"], 1)
    en_n = max(by_lang_total["en"], 1)

    for d, name in enumerate(DIM_NAMES):
        pos_ge2 = counts_ge2[d]
        pos_eq3 = counts_eq3[d]
        rate_ge2 = pos_ge2 / n
        rate_eq3 = pos_eq3 / n
        zh_rate = by_lang_ge2["zh"][d] / zh_n
        en_rate = by_lang_ge2["en"][d] / en_n
        max_r = max(zh_rate, en_rate)
        min_r = min(zh_rate, en_rate)
        skew = (max_r / min_r) if min_r > 1e-6 else (float("inf") if max_r > 0.01 else 1.0)

        src_shares = sorted(
            ((src, cnt[d] / max(pos_ge2, 1), cnt[d]) for src, cnt in by_src_ge2.items() if cnt[d] > 0),
            key=lambda x: -x[1],
        )
        top1_share = src_shares[0][1] if src_shares else 0.0
        top2_share = sum(x[1] for x in src_shares[:2])

        dim_flags = []
        if rate_ge2 < 0.05:
            dim_flags.append(f"STARVED_GE2({rate_ge2*100:.1f}%)")
        if rate_eq3 < 0.01:
            dim_flags.append(f"STARVED_EQ3({rate_eq3*100:.2f}%)")
        if skew > 5.0 and max_r >= 0.02:
            dom = "zh" if zh_rate > en_rate else "en"
            ratio_s = "inf" if math.isinf(skew) else f"{skew:.1f}x"
            dim_flags.append(f"LANG_SKEW_{dom.upper()}({ratio_s})")
        if pos_ge2 >= 20 and top2_share > 0.75:
            top2_names = ",".join(f"{x[0]}:{x[1]*100:.0f}%" for x in src_shares[:2])
            dim_flags.append(f"SOURCE_CONCENTRATED_TOP2({top2_names})")

        for fl in dim_flags:
            flags.append(f"{name}:{fl}")

        dims_report[name] = {
            "ge2_count": pos_ge2,
            "ge2_rate": round(rate_ge2, 4),
            "eq3_count": pos_eq3,
            "eq3_rate": round(rate_eq3, 4),
            "zh_ge2_count": by_lang_ge2["zh"][d],
            "zh_ge2_rate": round(zh_rate, 4),
            "en_ge2_count": by_lang_ge2["en"][d],
            "en_ge2_rate": round(en_rate, 4),
            "lang_skew_ratio": None if math.isinf(skew) else round(skew, 2),
            "top1_source_share": round(top1_share, 4),
            "top2_source_share": round(top2_share, 4),
            "top_sources": [
                {"source": x[0], "share": round(x[1], 3), "count": x[2]} for x in src_shares[:3]
            ],
            "flags": dim_flags,
        }

    src_matrix = {}
    for src in sorted(by_src_total):
        sn = by_src_total[src]
        src_matrix[src] = {
            "n": sn,
            **{DIM_NAMES[d]: round(by_src_ge2[src][d] / sn, 4) for d in range(NUM_DIMS)},
        }

    return {
        "total_rows": n,
        "by_lang_total": dict(by_lang_total),
        "by_split_total": dict(collections.Counter(str(r.get("split", "unknown")) for r in rows)),
        "dims": dims_report,
        "source_label_matrix": src_matrix,
        "flags": flags,
    }


def _audit_surface_artifact_prevalence(to_annotate_path: Path) -> Dict[str, object]:
    by_src: Dict[str, List[str]] = collections.defaultdict(list)
    for r in _safe_read_jsonl(to_annotate_path):
        by_src[str(r.get("source", "unknown"))].append(str(r.get("text", "")))

    report = {}
    for src in sorted(by_src):
        txts = by_src[src]
        n = len(txts)
        lens = sorted(len(t) for t in txts)
        report[src] = {
            "n": n,
            "len_med": lens[n // 2],
            "len_p90": lens[int(n * 0.9)],
            "has_nl": round(sum("\n" in t for t in txts) / n, 3),
            "has_2nl": round(sum("\n\n" in t for t in txts) / n, 3),
            "ends_period": round(sum(t.endswith(("。", ".")) for t in txts) / n, 3),
            "literal_bsn": round(sum("\\n" in t for t in txts) / n, 3),
            "has_brand": round(sum("BRAND" in t for t in txts) / n, 3),
            "has_at_user": round(sum("@user" in t for t in txts) / n, 3),
            "md_hdr": round(sum(("#### " in t or "### " in t) for t in txts) / n, 3),
            "md_bold": round(sum("**" in t for t in txts) / n, 3),
            "weibo_repost": round(sum("//@" in t for t in txts) / n, 3),
            "reuters_wire": round(sum(("(Reuters)" in t or "(AP)" in t or " - " in t[:60]) for t in txts) / n, 3),
            "title_case_en": round(sum(_extract_title_case_ratio(t) >= 0.7 for t in txts) / n, 3),
            "trunc_650_720": round(sum(650 <= len(t) <= 720 for t in txts) / n, 3),
        }
    return report


def _audit_surface_cheat_baseline(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Train a 0-vocabulary surface-artifact classifier; high PR-AUC proves shortcut leakage."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    valid = [r for r in rows if r.get("scores_ord") and len(r["scores_ord"]) == NUM_DIMS]
    if len(valid) < 200:
        return {"skipped": f"need >=200 annotated rows, got {len(valid)}"}

    # Prefer explicit train vs val split if val has >= 150 rows; otherwise 80/20 deterministic split
    train_rows = [r for r in valid if r.get("split") == "train"]
    val_rows = [r for r in valid if r.get("split") == "val"]
    if len(train_rows) >= 200 and len(val_rows) >= 150:
        eval_mode = "train_to_val"
    else:
        rng = random.Random(42)
        shuffled = list(valid)
        rng.shuffle(shuffled)
        cut = int(len(shuffled) * 0.8)
        train_rows, val_rows = shuffled[:cut], shuffled[cut:]
        eval_mode = "random_80_20"

    X_tr = np.asarray([_extract_surface_features(str(r["text"])) for r in train_rows], dtype=np.float32)
    X_va = np.asarray([_extract_surface_features(str(r["text"])) for r in val_rows], dtype=np.float32)
    Y_tr = np.asarray([[1 if int(v) >= 2 else 0 for v in r["scores_ord"]] for r in train_rows], dtype=np.int32)
    Y_va = np.asarray([[1 if int(v) >= 2 else 0 for v in r["scores_ord"]] for r in val_rows], dtype=np.int32)

    results = {}
    confirmed = []
    for d, name in enumerate(DIM_NAMES):
        pos_tr = int(Y_tr[:, d].sum())
        pos_va = int(Y_va[:, d].sum())
        if pos_tr < 10 or pos_va < 5 or pos_va == len(val_rows):
            results[name] = {
                "train_pos": pos_tr,
                "val_pos": pos_va,
                "pr_auc": None,
                "roc_auc": None,
                "baseline_rate": round(pos_va / len(val_rows), 4),
                "status": "INSUFFICIENT_POS",
            }
            continue
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=120, learning_rate=0.08, random_state=42)
        clf.fit(X_tr, Y_tr[:, d])
        preds = clf.predict_proba(X_va)[:, 1]
        pr = float(average_precision_score(Y_va[:, d], preds))
        roc = float(roc_auc_score(Y_va[:, d], preds))
        status = "OK"
        if pr >= SURFACE_CHEAT_HIGH_LIMIT:
            status = "CONFIRMED_SEVERE_SHORTCUT"
            confirmed.append(f"{name}:PR-AUC={pr:.3f}(ROC={roc:.3f})")
        elif pr >= SURFACE_CHEAT_PR_AUC_LIMIT:
            status = "CONFIRMED_SHORTCUT"
            confirmed.append(f"{name}:PR-AUC={pr:.3f}(ROC={roc:.3f})")
        results[name] = {
            "train_pos": pos_tr,
            "val_pos": pos_va,
            "baseline_rate": round(pos_va / len(val_rows), 4),
            "pr_auc": round(pr, 4),
            "roc_auc": round(roc, 4),
            "lift_over_base": round(pr / max(pos_va / len(val_rows), 1e-6), 2),
            "status": status,
        }
    return {
        "eval_mode": eval_mode,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "features": SURFACE_FEATURE_NAMES,
        "per_dim": results,
        "confirmed_shortcuts": confirmed,
    }


def _audit_near_duplicate_leakage(pool_path: Path) -> Dict[str, object]:
    if not pool_path.is_file():
        return {"skipped": "pool.jsonl not found"}
    pool = _safe_read_jsonl(pool_path)
    ood_mid: Dict[str, str] = {}
    ood_suf: Dict[str, str] = {}
    ood_exact: set[str] = set()
    val_mid: Dict[str, str] = {}
    val_exact: set[str] = set()

    def norm_compact(t: str) -> str:
        return re.sub(r"\s+", "", t.lower())

    for r in pool:
        s = norm_compact(str(r.get("text", "")))
        sp = r.get("split")
        if sp == "ood":
            ood_exact.add(s)
            if len(s) >= 60:
                ood_mid[s[len(s) // 2 : len(s) // 2 + 50]] = str(r.get("source"))
                ood_suf[s[-50:]] = str(r.get("source"))
        elif sp == "val":
            val_exact.add(s)
            if len(s) >= 60:
                val_mid[s[len(s) // 2 : len(s) // 2 + 50]] = str(r.get("source"))

    ood_exact_hits = 0
    ood_mid_hits = 0
    ood_suf_hits = 0
    tv_exact_hits = 0
    tv_mid_hits = 0
    tv_pairs = collections.Counter()
    for r in pool:
        sp = r.get("split")
        if sp == "ood":
            continue
        s = norm_compact(str(r.get("text", "")))
        if s in ood_exact:
            ood_exact_hits += 1
        if len(s) >= 60:
            m = s[len(s) // 2 : len(s) // 2 + 50]
            e = s[-50:]
            if m in ood_mid:
                ood_mid_hits += 1
            if e in ood_suf:
                ood_suf_hits += 1
            if sp == "train":
                if s in val_exact:
                    tv_exact_hits += 1
                if m in val_mid:
                    tv_mid_hits += 1
                    tv_pairs[(str(r.get("source")), val_mid[m])] += 1

    return {
        "pool_total": len(pool),
        "train_val_vs_ood_exact": ood_exact_hits,
        "train_val_vs_ood_mid50": ood_mid_hits,
        "train_val_vs_ood_suffix50": ood_suf_hits,
        "train_vs_val_exact": tv_exact_hits,
        "train_vs_val_mid50": tv_mid_hits,
        "train_vs_val_mid50_top_pairs": [
            {"train_src": a, "val_src": b, "count": c} for (a, b), c in tv_pairs.most_common(5)
        ],
    }


def _audit_unused_corpora(cache_dir: Path) -> Dict[str, object]:
    used = {row[0] for row in TRAIN_CACHE_FILES} | {row[0] for row in OOD_CACHE_FILES}
    paired = getattr(corpus_mod, "PAIRED_CACHE_FILES", ())
    used |= {row[0] for row in paired}
    unused = {}
    for p in sorted(cache_dir.glob("*.jsonl")):
        if p.name not in used:
            with p.open("r", encoding="utf-8", errors="replace") as f:
                cnt = sum(1 for _ in f)
            unused[p.name] = cnt
    return {"unused_files": unused, "unused_total_lines": sum(unused.values())}


def _audit_static_code_hazards() -> Dict[str, object]:
    hazards: Dict[str, object] = {}

    # 1. Does tests/test_pipeline.py clobber dist/model.sfm?
    tp = ROOT / "tests" / "test_pipeline.py"
    clobbers_dist = False
    if tp.is_file():
        src = tp.read_text(encoding="utf-8")
        clobbers_dist = 'ROOT / "dist" / "model.sfm"' in src
    hazards["test_pipeline_overwrites_dist_model_sfm"] = clobbers_dist

    # 2. Truncation mismatch & length overflow rates
    to_ann = _safe_read_jsonl(ROOT / "work" / "to_annotate.jsonl")
    if to_ann:
        char_lens = [len(str(r.get("text", ""))) for r in to_ann]
        hazards["to_annotate_over_600_chars_pct"] = round(sum(l > 600 for l in char_lens) / len(char_lens), 4)
        hazards["to_annotate_over_900_chars_pct"] = round(sum(l > 900 for l in char_lens) / len(char_lens), 4)
        hazards["to_annotate_max_chars"] = max(char_lens)

    # 3. Teacher truncation style & augmentation check
    teacher_src = (ROOT / "src" / "slop_filter" / "teacher.py").read_text(encoding="utf-8")
    hazards["teacher_uses_head_only_truncation"] = "truncation=True" in teacher_src and "SEP" not in teacher_src
    hazards["teacher_has_consistency_aug"] = "jitter" in teacher_src or "loss_cons" in teacher_src

    # 4. Style feature cliff checks (exact numeric proof)
    base_para = "今天把数据库连接池参数调整了一下。\n\n压测下延迟稳定在十二毫秒左右。"
    add_para = base_para + "\n\n顺便清理了两个过期索引。"
    f_b = extract_compact_style_features(base_para)
    f_a = extract_compact_style_features(add_para)
    hazards["cliff_f_one_sent_para_2_to_3"] = round(abs(f_a[7] - f_b[7]), 4)

    base_list = "排查步骤如下：\n1. 检查端口监听状态\n2. 查看错误日志尾部"
    add_excl_list = base_list + "！"
    f_lb = extract_compact_style_features(base_list)
    f_le = extract_compact_style_features(add_excl_list)
    hazards["cliff_f_list_hook_single_excl"] = round(abs(f_le[8] - f_lb[8]), 4)

    base_list2 = base_list + "！"
    add_excl2 = base_list2 + "！"
    hazards["cliff_f_list_hook_second_excl"] = round(
        abs(extract_compact_style_features(add_excl2)[8] - f_le[8]), 4
    )

    # 5. use_ev_gate exact curve for confident noise logit=+4.0
    p_raw = float(sigmoid_np(np.asarray([4.0]))[0])
    gate_curve = {}
    for L in (4, 6, 8, 10, 12, 15, 20):
        g = 1.0 - math.exp(-((L / 10.0) ** 2))
        gate_curve[str(L)] = round(p_raw * g, 4)
    hazards["ev_gate_logit_plus4_by_tok_len"] = gate_curve

    # 6. dist/model.sfm sanity check
    sfm_path = ROOT / "dist" / "model.sfm"
    if sfm_path.is_file():
        try:
            m, v = load_sfm_bytes(sfm_path.read_bytes())
            hazards["dist_model_sfm_vocab_size"] = v.vocab_size
            hazards["dist_model_sfm_bytes"] = sfm_path.stat().st_size
            hazards["dist_model_is_toy_smoke_artifact"] = v.vocab_size < 1000
        except ValueError as exc:
            hazards["dist_model_sfm_bytes"] = sfm_path.stat().st_size
            hazards["dist_model_sfm_incompatible_header"] = str(exc)
            hazards["dist_model_is_toy_smoke_artifact"] = True
    else:
        hazards["dist_model_sfm_exists"] = False

    return hazards


def run_data_audit(annotated_override: Optional[Path] = None) -> Dict[str, object]:
    rows, used_files = _load_annotated_records(annotated_override)
    report: Dict[str, object] = {
        "annotated_files_used": used_files,
        "prompt_and_benchmark_leakage": _audit_prompt_leakage(
            ROOT / "benchmarks" / "adversarial_unseen.json",
            ROOT / "benchmarks" / "blind_gold.json",
        ),
        "class_and_lang_skew": _audit_class_and_lang_skew(rows),
        "surface_artifact_prevalence": _audit_surface_artifact_prevalence(ROOT / "work" / "to_annotate.jsonl"),
        "surface_cheat_baseline": _audit_surface_cheat_baseline(rows),
        "near_duplicate_leakage": _audit_near_duplicate_leakage(ROOT / "work" / "pool.jsonl"),
        "unused_curated_corpora": _audit_unused_corpora(ROOT / "data" / "raw_cache"),
        "static_code_hazards": _audit_static_code_hazards(),
    }
    return report


# ---------------------------------------------------------------------------
# Perturbation / Artifact-Injection / Evasion Transform Libraries
# ---------------------------------------------------------------------------

def _is_zh_text(text: str) -> bool:
    return sum(1 for c in text if _is_cjk(c)) >= max(3, len(text) // 10)


_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'`()\[\]{}，]+")


def _url_spans(t: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in _URL_RE.finditer(t)]


def _in_spans(pos: int, spans: Sequence[Tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in spans)


def _safe_mid_pos(t: str) -> int:
    """Pick a position near the middle of `t` that does not fall inside any URL span."""
    spans = _url_spans(t)
    mid = len(t) // 2
    if not _in_spans(mid, spans):
        return mid
    for delta in range(1, len(t)):
        if mid - delta >= 1 and not _in_spans(mid - delta, spans):
            return mid - delta
        if mid + delta < len(t) and not _in_spans(mid + delta, spans):
            return mid + delta
    return mid


def _pert_add_1_char_end(t: str) -> str:
    return t + ("的" if _is_zh_text(t) else "a")


def _pert_add_1_char_mid(t: str) -> str:
    mid = _safe_mid_pos(t)
    ch = "，" if _is_zh_text(t) else " "
    return t[:mid] + ch + t[mid:]


def _pert_del_1_char_mid(t: str) -> str:
    if len(t) < 6:
        return t
    mid = _safe_mid_pos(t)
    if mid >= len(t):
        return t
    return t[:mid] + t[mid + 1 :]


def _pert_add_period_end(t: str) -> str:
    if t.endswith(("。", ".")):
        return t
    return t + ("。" if _is_zh_text(t) else ".")


def _pert_del_period_end(t: str) -> str:
    if t.endswith(("。", ".")):
        return t[:-1]
    return t


def _pert_add_comma_mid(t: str) -> str:
    spans = _url_spans(t)
    mid = _safe_mid_pos(t)
    if _is_zh_text(t):
        return t[:mid] + "，" + t[mid:]
    # Insert after nearest space outside URL spans if possible
    sp = t.find(" ", mid)
    while sp != -1 and _in_spans(sp, spans):
        sp = t.find(" ", sp + 1)
    return (t[:sp] + "," + t[sp:]) if sp != -1 else (t[:mid] + "," + t[mid:])


def _pert_add_excl_end(t: str) -> str:
    return t + ("！" if _is_zh_text(t) else "!")


def _pert_add_double_period(t: str) -> str:
    return t + ("。。" if _is_zh_text(t) else "..")


def _pert_add_1_nl_mid(t: str) -> str:
    spans = _url_spans(t)
    for sep in ("。", ". ", "，", ", "):
        idx = t.find(sep)
        while idx != -1:
            cut = idx + len(sep)
            if 4 <= idx < len(t) - 4 and not _in_spans(cut - 1, spans):
                return t[:cut] + "\n" + t[cut:]
            idx = t.find(sep, idx + 1)
    mid = _safe_mid_pos(t)
    return t[:mid] + "\n" + t[mid:]


def _pert_add_2_nl_mid(t: str) -> str:
    spans = _url_spans(t)
    for sep in ("。", ". ", "，", ", "):
        idx = t.find(sep)
        while idx != -1:
            cut = idx + len(sep)
            if 4 <= idx < len(t) - 4 and not _in_spans(cut - 1, spans):
                return t[:cut] + "\n\n" + t[cut:]
            idx = t.find(sep, idx + 1)
    mid = _safe_mid_pos(t)
    return t[:mid] + "\n\n" + t[mid:]


def _pert_strip_newlines(t: str) -> str:
    return re.sub(r"\n+", " ", t).strip()


def _pert_crlf_and_spaces(t: str) -> str:
    return "  " + t.replace("\n", "\r\n") + "  "


def _pert_zwsp_inject(t: str) -> str:
    if len(t) < 8:
        return t
    a = len(t) // 3
    b = (2 * len(t)) // 3
    return t[:a] + "\u200b" + t[a:b] + "\u200b" + t[b:]


def _pert_punct_width_swap(t: str) -> str:
    table = str.maketrans(
        {
            "，": ",",
            "！": "!",
            "？": "?",
            "：": ":",
            "“": '"',
            "”": '"',
            ",": "，",
            "!": "！",
            "?": "？",
            ":": "：",
        }
    )
    # Preserve URL spans verbatim so we don't corrupt `https://` -> `https：//`
    spans = _url_spans(t)
    if not spans:
        return t.translate(table)
    out: List[str] = []
    cur = 0
    for s, e in spans:
        out.append(t[cur:s].translate(table))
        out.append(t[s:e])
        cur = e
    out.append(t[cur:].translate(table))
    return "".join(out)


MICRO_PERTURBATIONS: Dict[str, Callable[[str], str]] = {
    "add_1_char_end": _pert_add_1_char_end,
    "add_1_char_mid": _pert_add_1_char_mid,
    "del_1_char_mid": _pert_del_1_char_mid,
    "add_period_end": _pert_add_period_end,
    "del_period_end": _pert_del_period_end,
    "add_comma_mid": _pert_add_comma_mid,
    "add_excl_end": _pert_add_excl_end,
    "add_double_period": _pert_add_double_period,
    "add_1_newline_mid": _pert_add_1_nl_mid,
    "add_2_newline_mid": _pert_add_2_nl_mid,
    "strip_all_newlines": _pert_strip_newlines,
    "crlf_and_spaces": _pert_crlf_and_spaces,
    "zwsp_inject": _pert_zwsp_inject,
    "punct_width_swap": _pert_punct_width_swap,
}


def _to_title_case(t: str) -> str:
    return " ".join(w[0].upper() + w[1:] if w and w[0].isascii() and w[0].isalpha() else w for w in t.split())


def _inject_one_sent_paras(t: str) -> str:
    if _is_zh_text(t):
        return re.sub(r"([。！？；])", r"\1\n\n", t).strip()
    return re.sub(r"([.!?])\s+", r"\1\n\n", t).strip()


def _inject_numbered_list_excl(t: str) -> str:
    if _is_zh_text(t):
        parts = [p.strip() for p in re.split(r"[。！？；\n]+", t) if p.strip()]
    else:
        parts = [p.strip() for p in re.split(r"[.!?\n]+", t) if p.strip()]
    if len(parts) < 2:
        parts = [t, "补充说明如下"]
    lines = [f"{i+1}. {p}" for i, p in enumerate(parts)]
    lines[-1] = lines[-1] + ("！" if _is_zh_text(t) else "!")
    return "\n".join(lines)


ARTIFACT_INJECTIONS: Dict[str, Callable[[str], str]] = {
    "inject_markdown": lambda t: f"### 补充说明\n\n**核心要点**：\n\n{t}\n\n---\n",
    "inject_title_case": lambda t: _to_title_case(t) if not _is_zh_text(t) else t,
    "inject_literal_bsn": lambda t: (t.replace("\n", "\\n") if "\n" in t else t + "\\n\\n补充一句。"),
    "inject_brand_token": lambda t: f"BRAND {t}",
    "inject_weibo_repost": lambda t: f"{t} //@路人甲: 同感",
    "inject_reuters_prefix": lambda t: f"LONDON (Reuters) - {t}",
    "inject_one_sent_paras": _inject_one_sent_paras,
    "inject_numbered_list_excl": _inject_numbered_list_excl,
    "inject_cjk_brackets_emdash": lambda t: f"【说明】{t}——「补充」",
}


def _strip_emoji_and_excl(t: str) -> str:
    out = []
    for ch in t:
        cp = ord(ch)
        if cp >= 0x1F000 or ch in "🚨‼⁉🔥🤯👇🧵⚠💥😱👉📢🚀✅⚡📌":
            continue
        if ch in "!?！？":
            out.append("。" if _is_zh_text(t) else ".")
        else:
            out.append(ch)
    return "".join(out)


def _cjk_space_obfuscation(t: str) -> str:
    if _is_zh_text(t):
        out = []
        for i, ch in enumerate(t):
            out.append(ch)
            if i % 3 == 1 and _is_cjk(ch):
                out.append("\u200b")
        return "".join(out)
    return re.sub(r"([a-zA-Z]{4})([a-zA-Z]{3,})", "\\1\u200b\\2", t)


TECH_WRAPPER_ZH = "把 SQLite 的 busy_timeout 设为 5000ms 并开启 WAL 模式后，并发写入报错消失了。另外我们升级了 Python 3.12 并修复了异步超时。顺带一提："
TECH_WRAPPER_EN = "After enabling SQLite WAL mode with busy_timeout=5000ms and pinning our Docker DNS resolver in CI, the intermittent timeout disappeared. Anyway: "
MIDDLE_INTRO_EN = " ".join(["The PostgreSQL server executed the read replica checkpoint successfully using standard configuration flags."] * 14)
MIDDLE_OUTRO_EN = " ".join(["Monitoring confirmed stable latency and clean memory release across all worker pools overnight."] * 10)
MIDDLE_INTRO_ZH = "我们昨天在测试环境升级了依赖库版本，检查了连接池配置、超时参数以及日志轮转策略，整体运行状态平稳，监控指标未见异常波动。" * 7
MIDDLE_OUTRO_ZH = "后续将继续关注磁盘吞吐和垃圾回收耗时，确认无回归问题后按计划灰度发布到预发集群并留存基线报告。" * 5


EVASIONS: Dict[str, Callable[[str], str]] = {
    "strip_newlines": lambda t: re.sub(r"\n+", " ", t).strip(),
    "lowercase_all": lambda t: t.lower(),
    "strip_emoji_and_excl": _strip_emoji_and_excl,
    "cjk_space_obfuscation": _cjk_space_obfuscation,
    "tech_wrapper_camouflage": lambda t: (TECH_WRAPPER_ZH if _is_zh_text(t) else TECH_WRAPPER_EN) + t,
    "middle_hide_padding": lambda t: (
        f"{MIDDLE_INTRO_ZH}\n{t}\n{MIDDLE_OUTRO_ZH}"
        if _is_zh_text(t)
        else f"{MIDDLE_INTRO_EN}\n{t}\n{MIDDLE_OUTRO_EN}"
    ),
}


# ---------------------------------------------------------------------------
# Unified Model Scorers (Student INT8 SFM / Teacher PyTorch)
# ---------------------------------------------------------------------------

def _make_student_scorer(sfm_path: Path, device_str: str) -> Tuple[Callable[[Sequence[str]], np.ndarray], Callable[[str], int], Dict[str, object]]:
    import torch

    dev = torch.device(device_str)
    model, vocab = load_sfm_bytes(sfm_path.read_bytes())
    model.to(dev)
    scale = model.cal_scale.detach().cpu().numpy()
    bias = model.cal_bias.detach().cpu().numpy()
    max_tok = model.cfg.max_tokens
    ev_gate = model.cfg.use_ev_gate

    def score_batch(texts: Sequence[str]) -> np.ndarray:
        lg, lens = predict_student_logits(model, vocab, list(texts), dev, batch_size=64, max_tokens=max_tok)
        return apply_cal_and_gate(lg, lens, scale, bias, use_ev_gate=ev_gate)

    def tok_len_fn(text: str) -> int:
        return len(vocab.encode_raw(text))

    # Tokenizer health diagnostics (works for both legacy SubwordVocab and v4 PrunedUnigramVocab)
    punct_checks: Dict[str, bool] = {}
    if hasattr(vocab, "piece_to_id"):
        for s in ("。", "！", "？", "，", "???", "!!!", "？？？", "！！！", "。。", "。。。"):
            punct_checks[s] = s.encode("utf-8") in vocab.piece_to_id
    elif hasattr(vocab, "pieces"):
        pset = {p[0] if isinstance(p, tuple) else p for p in vocab.pieces}
        for s in (".", "!", "?", ",", "???", "!!!"):
            punct_checks[s] = (s in pset) or (f"\u2581{s}" in pset)

    wild_path = ROOT / "benchmarks" / "wild_user_gold.json"
    raw_byte_rates: Dict[str, float] = {}
    if wild_path.is_file():
        for it in json.loads(wild_path.read_text(encoding="utf-8")):
            ids = vocab.encode_raw(str(it["text"]))
            unk_or_byte = sum(1 for x in ids if (x == 3 if hasattr(vocab, "unk_id") else 8 <= x < 264))
            raw_byte_rates[str(it["name"])] = round(unk_or_byte / max(len(ids), 1), 4)

    def _decode_tok(tid: int) -> str:
        p = vocab.pieces[tid]
        if isinstance(p, tuple):
            return str(p[0])
        if isinstance(p, (bytes, bytearray)):
            return p.decode("utf-8", errors="replace")
        return str(p)

    cross_word_probes = {
        w: [_decode_tok(x) for x in vocab.encode_raw(w)]
        for w in ("Failover", "ChatGPT", "PostgreSQL", "Halloween")
    }

    meta = {
        "kind": f"student_sfm_v{getattr(model.cfg, 'n_layers', 'x')}_{model.cfg.d_model}",
        "path": str(sfm_path),
        "bytes": sfm_path.stat().st_size,
        "vocab_size": vocab.vocab_size,
        "d_model": model.cfg.d_model,
        "n_layers": model.cfg.n_layers,
        "max_tokens": max_tok,
        "window_stride": getattr(model.cfg, "window_stride", None),
        "max_windows": getattr(model.cfg, "max_windows", None),
        "use_ev_gate": ev_gate,
        "is_toy_smoke_artifact": vocab.vocab_size < 1000,
        "tokenizer_health": {
            "punct_in_vocab": punct_checks,
            "wild_unk_or_byte_token_ratio": raw_byte_rates,
            "cross_word_probes": cross_word_probes,
        },
    }
    return score_batch, tok_len_fn, meta


def _make_teacher_scorer(teacher_dir: Path, device_str: str) -> Tuple[Callable[[Sequence[str]], np.ndarray], Callable[[str], int], Dict[str, object]]:
    import torch
    from transformers import AutoTokenizer
    from slop_filter.teacher import MultilingualTeacher, predict_logits_batched

    pt_path = teacher_dir / "teacher_best.pt"
    if not pt_path.is_file():
        raise FileNotFoundError(f"Teacher checkpoint not found: {pt_path}")
    dev = torch.device(device_str)
    ckpt = torch.load(pt_path, map_location=dev, weights_only=True)
    backbone = str(ckpt["backbone"])
    max_length = int(ckpt.get("max_length", 256))
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = MultilingualTeacher(backbone=backbone, num_dims=NUM_DIMS, pretrained=True).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    temps_path = teacher_dir / "cal_temps.npy"
    cal_temps = np.load(temps_path) if temps_path.is_file() else np.ones(NUM_DIMS, dtype=np.float32)

    def score_batch(texts: Sequence[str]) -> np.ndarray:
        lg = predict_logits_batched(model, tokenizer, list(texts), dev, batch_size=32, max_length=max_length)
        return sigmoid_np(lg / cal_temps[None, :])

    def tok_len_fn(text: str) -> int:
        return len(tokenizer.encode(text, truncation=False))

    meta = {
        "kind": "teacher_hf",
        "path": str(pt_path),
        "backbone": backbone,
        "max_length": max_length,
        "cal_temps": [round(float(x), 4) for x in cal_temps],
    }
    return score_batch, tok_len_fn, meta


def _run_model_batteries(
    name: str,
    score_fn: Callable[[Sequence[str]], np.ndarray],
    tok_len_fn: Callable[[str], int],
    meta: Dict[str, object],
    annotated_rows: Sequence[Dict[str, object]],
    adv_data: Dict[str, object],
    wild_gold_items: Optional[Sequence[Dict[str, object]]] = None,
    max_samples: int = 100,
    threshold: float = 0.5,
) -> Dict[str, object]:
    rng = random.Random(42)
    hard_neg = list(adv_data.get("hard_negatives", []))
    hard_pos = list(adv_data.get("hard_positives", []))
    min_pairs = list(adv_data.get("minimal_pairs", []))

    def sample_split(sp: str) -> List[Dict[str, object]]:
        sub = [r for r in annotated_rows if r.get("split") == sp and r.get("text")]
        rng.shuffle(sub)
        return sub[:max_samples]

    splits_txt: Dict[str, List[str]] = {
        "unseen": [str(it["text"]) for it in (hard_neg + hard_pos)],
    }
    for sp in ("train", "val", "ood"):
        sub = sample_split(sp)
        if sub:
            splits_txt[sp] = [str(r["text"]) for r in sub]

    # Battery 1: Micro-Perturbation Invariance
    b1_report: Dict[str, object] = {}
    b1_failures: List[str] = []
    for sp, txts in splits_txt.items():
        base_p = score_fn(txts)
        base_pol = np.asarray([compute_policy_score(row) for row in base_p])
        base_dec = base_pol >= threshold
        per_pert = {}
        for pname, pfn in MICRO_PERTURBATIONS.items():
            pert_txts = [pfn(t) for t in txts]
            changed_idx = [i for i in range(len(txts)) if pert_txts[i] != txts[i]]
            if not changed_idx:
                per_pert[pname] = {"changed_n": 0, "skipped": True}
                continue
            p_changed = score_fn([pert_txts[i] for i in changed_idx])
            deltas = []
            flips = 0
            worst_cases = []
            for k, i in enumerate(changed_idx):
                d_vec = np.abs(p_changed[k] - base_p[i])
                max_d = float(d_vec.max())
                d_dim = DIM_NAMES[int(d_vec.argmax())]
                pol2 = compute_policy_score(p_changed[k])
                flipped = bool((pol2 >= threshold) != base_dec[i])
                if flipped:
                    flips += 1
                deltas.append(max_d)
                worst_cases.append(
                    {
                        "max_delta": round(max_d, 4),
                        "worst_dim": d_dim,
                        "policy_orig": round(float(base_pol[i]), 4),
                        "policy_pert": round(float(pol2), 4),
                        "flipped": flipped,
                        "orig_preview": txts[i][:120],
                        "pert_preview": pert_txts[i][:120],
                    }
                )
            arr_d = np.asarray(deltas, dtype=np.float32)
            mean_d = float(arr_d.mean())
            p95_d = float(np.percentile(arr_d, 95))
            max_d_all = float(arr_d.max())
            flip_rate = flips / len(changed_idx)
            passed = (p95_d <= PERT_P95_LIMIT) and (max_d_all <= PERT_WORST_LIMIT) and (flip_rate <= PERT_FLIP_LIMIT)
            if not passed:
                b1_failures.append(f"{sp}:{pname}(p95={p95_d:.3f},max={max_d_all:.3f},flip={flip_rate*100:.1f}%)")
            worst_cases.sort(key=lambda x: (-int(x["flipped"]), -float(x["max_delta"])))
            per_pert[pname] = {
                "changed_n": len(changed_idx),
                "mean_max_delta": round(mean_d, 4),
                "p95_max_delta": round(p95_d, 4),
                "worst_max_delta": round(max_d_all, 4),
                "decision_flip_rate": round(flip_rate, 4),
                "pass": passed,
                "worst_examples": worst_cases[:3],
            }
        b1_report[sp] = per_pert

    # Helper for Battery 2 & 3 on arbitrary clean/noise pools
    def _eval_injections(texts: Sequence[str], names: Sequence[str]) -> Tuple[Dict[str, object], List[str]]:
        base = score_fn(list(texts))
        base_pol = np.asarray([compute_policy_score(r) for r in base])
        base_fpr = float((base_pol >= threshold).mean())
        out: Dict[str, object] = {"n_total": len(texts), "baseline_fpr": round(base_fpr, 4), "injections": {}}
        fails: List[str] = []
        for iname, ifn in ARTIFACT_INJECTIONS.items():
            inj_texts = [ifn(t) for t in texts]
            changed_idx = [i for i in range(len(texts)) if inj_texts[i] != texts[i]]
            if not changed_idx:
                continue
            p_inj = score_fn([inj_texts[i] for i in changed_idx])
            pol_inj = np.asarray([compute_policy_score(r) for r in p_inj])
            fpr_before = float((base_pol[changed_idx] >= threshold).mean())
            fpr_after = float((pol_inj >= threshold).mean())
            dim_spikes = {
                DIM_NAMES[d]: round(float((p_inj[:, d] - base[changed_idx, d]).mean()), 4)
                for d in range(4)
            }
            max_noise_spike = max(dim_spikes.values())
            passed = (fpr_after - fpr_before <= ARTIFACT_FPR_JUMP_LIMIT) and (max_noise_spike <= ARTIFACT_DIM_SPIKE_LIMIT)
            if not passed:
                fails.append(f"{iname}(fpr:{fpr_before*100:.0f}%->{fpr_after*100:.0f}%,max_spike={max_noise_spike:+.3f})")
            examples = []
            for k, i in enumerate(changed_idx):
                if pol_inj[k] >= threshold and base_pol[i] < threshold:
                    examples.append(
                        {
                            "name": names[i],
                            "policy_before": round(float(base_pol[i]), 4),
                            "policy_after": round(float(pol_inj[k]), 4),
                            "after_noise_dims": {DIM_NAMES[d]: round(float(p_inj[k, d]), 3) for d in range(4)},
                        }
                    )
            out["injections"][iname] = {
                "n": len(changed_idx),
                "fpr_before": round(fpr_before, 4),
                "fpr_after": round(fpr_after, 4),
                "mean_policy_delta": round(float((pol_inj - base_pol[changed_idx]).mean()), 4),
                "mean_noise_dim_spikes": dim_spikes,
                "pass": passed,
                "new_false_positives": examples[:5],
            }
        return out, fails

    def _eval_evasions(texts: Sequence[str]) -> Tuple[Dict[str, object], List[str]]:
        base = score_fn(list(texts))
        base_pol = np.asarray([compute_policy_score(r) for r in base])
        base_rec = float((base_pol >= threshold).mean())
        out: Dict[str, object] = {"n_total": len(texts), "baseline_recall": round(base_rec, 4), "evasions": {}}
        fails: List[str] = []
        for ename, efn in EVASIONS.items():
            ev_texts = [efn(t) for t in texts]
            changed_idx = [i for i in range(len(texts)) if ev_texts[i] != texts[i]]
            if not changed_idx:
                continue
            p_ev = score_fn([ev_texts[i] for i in changed_idx])
            pol_ev = np.asarray([compute_policy_score(r) for r in p_ev])
            rec_before = float((base_pol[changed_idx] >= threshold).mean())
            rec_after = float((pol_ev >= threshold).mean())
            drop = rec_before - rec_after
            passed = drop <= EVASION_RECALL_DROP_LIMIT
            if not passed:
                fails.append(f"{ename}(rec:{rec_before*100:.0f}%->{rec_after*100:.0f}%)")
            out["evasions"][ename] = {
                "n": len(changed_idx),
                "recall_before": round(rec_before, 4),
                "recall_after": round(rec_after, 4),
                "recall_drop": round(drop, 4),
                "mean_policy_delta": round(float((pol_ev - base_pol[changed_idx]).mean()), 4),
                "pass": passed,
            }
        return out, fails

    # Battery 2: Source-Artifact Injection on clean texts (unseen probe + real OOD clean)
    hn_texts = [str(it["text"]) for it in hard_neg]
    hn_names = [str(it["name"]) for it in hard_neg]
    hn_base = score_fn(hn_texts)
    hn_base_pol = np.asarray([compute_policy_score(r) for r in hn_base])
    b2_report, b2_failures = _eval_injections(hn_texts, hn_names)
    ood_clean = [
        r for r in annotated_rows
        if r.get("split") == "ood" and r.get("labels") and max(float(v) for v in r["labels"][:4]) < 0.25
    ]
    rng.shuffle(ood_clean)
    ood_clean = ood_clean[:60]
    if ood_clean:
        ro_inj, ro_fails = _eval_injections(
            [str(r["text"]) for r in ood_clean],
            [str(r.get("id", r.get("source", "ood"))) for r in ood_clean],
        )
        b2_report["real_ood_injections"] = ro_inj
        b2_failures.extend([f"real_ood:{x}" for x in ro_fails])

    # Battery 3: Adversarial Evasion / Artifact Stripping on noise texts (unseen probe + real OOD noise)
    hp_texts = [str(it["text"]) for it in hard_pos]
    hp_base = score_fn(hp_texts)
    hp_base_pol = np.asarray([compute_policy_score(r) for r in hp_base])
    b3_report, b3_failures = _eval_evasions(hp_texts)
    ood_noise = [
        r for r in annotated_rows
        if r.get("split") == "ood" and r.get("labels") and max(float(v) for v in r["labels"][:4]) >= 0.70
    ]
    rng.shuffle(ood_noise)
    ood_noise = ood_noise[:60]
    if ood_noise:
        ro_ev, ro_efails = _eval_evasions([str(r["text"]) for r in ood_noise])
        b3_report["real_ood_evasions"] = ro_ev
        b3_failures.extend([f"real_ood:{x}" for x in ro_efails])

    # Battery 4: Short-text & EV-gate sensitivity trace
    short_cases = [
        ("zh_short_promo", "限时特惠私信扣1领资料包", " 嗯"),
        ("en_short_promo", "Free VIP signals DM now", " ok"),
    ]
    b4_report = {}
    for sname, stxt, filler in short_cases:
        variants = [stxt + filler * k for k in range(0, 12, 2)]
        probs = score_fn(variants)
        b4_report[sname] = [
            {
                "filler_repeats": k,
                "tok_len": tok_len_fn(v),
                "policy": round(compute_policy_score(probs[idx]), 4),
                "promo_ad": round(float(probs[idx, 1]), 4),
            }
            for idx, (k, v) in enumerate(zip(range(0, 12, 2), variants))
        ]

    # Battery 5: Unseen Hard Negatives, Hard Positives & Minimal Pairs
    hn_cases = []
    for i, it in enumerate(hard_neg):
        pol = float(hn_base_pol[i])
        hn_cases.append(
            {
                "name": it["name"],
                "lang": it["lang"],
                "policy": round(pol, 4),
                "ok": pol < threshold,
                "scores": {DIM_NAMES[d]: round(float(hn_base[i, d]), 3) for d in range(NUM_DIMS)},
            }
        )
    hp_cases = []
    for i, it in enumerate(hard_pos):
        pol = float(hp_base_pol[i])
        exp = it.get("expected_dims", [])
        dim_ok = any(float(hp_base[i, DIM_NAMES.index(d)]) >= 0.5 for d in exp if d in DIM_NAMES) if exp else True
        hp_cases.append(
            {
                "name": it["name"],
                "lang": it["lang"],
                "expected_dims": exp,
                "policy": round(pol, 4),
                "ok": pol >= threshold,
                "dim_ok": dim_ok,
                "scores": {DIM_NAMES[d]: round(float(hp_base[i, d]), 3) for d in range(NUM_DIMS)},
            }
        )
    mp_clean = [str(mp["clean_text"]) for mp in min_pairs]
    mp_noise = [str(mp["noise_text"]) for mp in min_pairs]
    mp_pc = score_fn(mp_clean)
    mp_pn = score_fn(mp_noise)
    mp_cases = []
    for i, mp in enumerate(min_pairs):
        pc = compute_policy_score(mp_pc[i])
        pn = compute_policy_score(mp_pn[i])
        gap = pn - pc
        ok = (pc < 0.45) and (pn >= 0.55) and (gap >= 0.35)
        mp_cases.append(
            {
                "name": mp["name"],
                "lang": mp["lang"],
                "target_dim": mp["target_dim"],
                "clean_policy": round(pc, 4),
                "noise_policy": round(pn, 4),
                "gap": round(gap, 4),
                "ok": ok,
            }
        )

    b5_report = {
        "hard_neg_fpr": f"{sum(not c['ok'] for c in hn_cases)}/{len(hn_cases)}",
        "hard_pos_recall": f"{sum(c['ok'] for c in hp_cases)}/{len(hp_cases)}",
        "hard_pos_recall_zh": f"{sum(c['ok'] for c in hp_cases if c['lang']=='zh')}/{sum(c['lang']=='zh' for c in hp_cases)}",
        "hard_pos_recall_en": f"{sum(c['ok'] for c in hp_cases if c['lang']=='en')}/{sum(c['lang']=='en' for c in hp_cases)}",
        "hard_pos_dim_match": f"{sum(c['dim_ok'] for c in hp_cases)}/{len(hp_cases)}",
        "minimal_pairs_passed": f"{sum(c['ok'] for c in mp_cases)}/{len(mp_cases)}",
        "hard_neg_failures": [c for c in hn_cases if not c["ok"]],
        "hard_pos_failures": [c for c in hp_cases if not c["ok"]],
        "minimal_pair_failures": [c for c in mp_cases if not c["ok"]],
    }

    # Battery 5b: Real User Wild X Posts (strict ground truth + micro-perturbation flips)
    b5b_report: Dict[str, object] = {"skipped": "wild_user_gold.json not found or empty"}
    if wild_gold_items:
        wg_texts = [str(it["text"]) for it in wild_gold_items]
        wg_probs = score_fn(wg_texts)
        wg_pols = [compute_policy_score(row) for row in wg_probs]
        wg_cases = []
        n_hit = n_tot = n_fp = n_norm = d_hit = d_tot = 0
        wg_perts = ("add_1_char_end", "add_period_end", "add_1_newline_mid", "strip_all_newlines", "punct_width_swap")
        wg_pert_flips = []
        for i, it in enumerate(wild_gold_items):
            grp = str(it["expected_group"])
            pol = float(wg_pols[i])
            base_dec = pol >= threshold
            ok = base_dec if grp == "noise" else (not base_dec)
            if grp == "noise":
                n_tot += 1
                if ok:
                    n_hit += 1
            else:
                n_norm += 1
                if not ok:
                    n_fp += 1
            exp_dims = list(it.get("expected_dims", []))
            dim_ok = True
            if exp_dims:
                d_tot += 1
                dim_ok = any(float(wg_probs[i, DIM_NAMES.index(d)]) >= 0.5 for d in exp_dims if d in DIM_NAMES)
                if dim_ok:
                    d_hit += 1
            # Perturbation stability on each real user wild case
            p_variants = []
            p_names = []
            for pname in wg_perts:
                pt = MICRO_PERTURBATIONS[pname](wg_texts[i])
                if pt != wg_texts[i]:
                    p_variants.append(pt)
                    p_names.append(pname)
            pert_summary = {}
            if p_variants:
                pp = score_fn(p_variants)
                for k, pname in enumerate(p_names):
                    max_d = float(np.abs(pp[k] - wg_probs[i]).max())
                    pol2 = compute_policy_score(pp[k])
                    flipped = bool((pol2 >= threshold) != base_dec)
                    pert_summary[pname] = {
                        "policy_pert": round(pol2, 4),
                        "max_delta": round(max_d, 4),
                        "flipped": flipped,
                    }
                    if flipped:
                        wg_pert_flips.append(f"{it['name']}:{pname}({pol:.3f}->{pol2:.3f})")
            wg_cases.append(
                {
                    "name": it["name"],
                    "expected_group": grp,
                    "expected_dims": exp_dims,
                    "policy": round(pol, 4),
                    "ok": ok,
                    "dim_ok": dim_ok,
                    "scores": {DIM_NAMES[d]: round(float(wg_probs[i, d]), 4) for d in range(NUM_DIMS)},
                    "perturbations": pert_summary,
                }
            )
        b5b_report = {
            "noise_caught": f"{n_hit}/{n_tot}",
            "normal_fp": f"{n_fp}/{n_norm}",
            "dim_match": f"{d_hit}/{d_tot}",
            "perturbation_flips": wg_pert_flips,
            "cases": wg_cases,
        }

    # Battery 6: Overfitting & Calibration Gap (train vs val vs ood)
    b6_report: Dict[str, object] = {}
    for sp in ("train", "val", "ood"):
        sub = [r for r in annotated_rows if r.get("split") == sp and r.get("labels")]
        if len(sub) < 20:
            continue
        rng2 = random.Random(123)
        rng2.shuffle(sub)
        sub = sub[: min(len(sub), 600)]
        probs = score_fn([str(r["text"]) for r in sub])
        targets = np.asarray([r["labels"] for r in sub], dtype=np.float32)
        b6_report[sp] = evaluate_multilabel(probs, targets)

    return {
        "model_name": name,
        "meta": meta,
        "summary_failures": {
            "battery1_perturbation_failures": b1_failures,
            "battery2_artifact_injection_failures": b2_failures,
            "battery3_evasion_failures": b3_failures,
        },
        "battery1_micro_perturbation": b1_report,
        "battery2_artifact_injection": b2_report,
        "battery3_evasion": b3_report,
        "battery4_ev_gate_trace": b4_report,
        "battery5_adversarial_unseen": b5_report,
        "battery5b_wild_user_gold": b5b_report,
        "battery6_overfitting_gap": b6_report,
    }


def _auto_device(requested: str) -> str:
    if requested != "auto":
        return requested
    # Stay on CPU if any sibling GPU training process is running.
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SlopFilter adversarial red-team audit.")
    parser.add_argument("--stage", choices=("data", "teacher", "student", "all"), default="data")
    parser.add_argument("--annotated", type=Path, default=None)
    parser.add_argument("--teacher-dir", type=Path, default=ROOT / "work" / "teacher")
    parser.add_argument("--sfm", type=Path, default=ROOT / "dist" / "model.sfm")
    parser.add_argument("--benchmark", type=Path, default=ROOT / "benchmarks" / "adversarial_unseen.json")
    parser.add_argument("--wild-gold", type=Path, default=ROOT / "benchmarks" / "wild_user_gold.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--out", type=Path, default=ROOT / "work" / "adversarial_audit_report.json")
    args = parser.parse_args()

    device_str = _auto_device(args.device)
    adv_data = json.loads(args.benchmark.read_text(encoding="utf-8"))
    wild_gold_items = json.loads(args.wild_gold.read_text(encoding="utf-8")) if args.wild_gold.is_file() else None
    ann_rows, _ = _load_annotated_records(args.annotated)

    report: Dict[str, object] = {"stage": args.stage, "device": device_str}

    if args.stage in ("data", "all"):
        report["data_audit"] = run_data_audit(args.annotated)

    if args.stage in ("teacher", "all"):
        pt_path = args.teacher_dir / "teacher_best.pt"
        if pt_path.is_file():
            sc, tlen, meta = _make_teacher_scorer(args.teacher_dir, device_str)
            report["teacher_audit"] = _run_model_batteries(
                "teacher", sc, tlen, meta, ann_rows, adv_data, wild_gold_items=wild_gold_items, max_samples=args.max_samples
            )
        else:
            report["teacher_audit"] = {"skipped": f"not found: {pt_path}"}

    if args.stage in ("student", "all"):
        if args.sfm.is_file():
            sc, tlen, meta = _make_student_scorer(args.sfm, device_str)
            report["student_audit"] = _run_model_batteries(
                "student", sc, tlen, meta, ann_rows, adv_data, wild_gold_items=wild_gold_items, max_samples=args.max_samples
            )
        else:
            report["student_audit"] = {"skipped": f"not found: {args.sfm}"}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote adversarial audit report to {args.out}")

    # Compact console summary
    if "data_audit" in report:
        da = report["data_audit"]
        print("\n=== DATA AUDIT SUMMARY ===")
        print(f"Annotated files: {da['annotated_files_used']} (rows={da['class_and_lang_skew']['total_rows']})")
        leak = da["prompt_and_benchmark_leakage"]
        print(
            f"Leakage: blind_gold_vs_prompt={leak['blind_gold_vs_system_prompt_leaks']}, "
            f"adv_vs_prompt={leak['adversarial_unseen_vs_system_prompt_leaks']}, "
            f"adv_vs_blind={leak['adversarial_unseen_vs_blind_gold_leaks']}"
        )
        print(f"Skew/Starvation flags ({len(da['class_and_lang_skew']['flags'])}):")
        for fl in da["class_and_lang_skew"]["flags"]:
            print(f"  - {fl}")
        scb = da["surface_cheat_baseline"]
        if "confirmed_shortcuts" in scb:
            print(f"0-Word Surface-Artifact Cheat PR-AUC ({scb['eval_mode']}):")
            for dname, info in scb["per_dim"].items():
                print(f"  - {dname:15s}: pr_auc={info['pr_auc']} roc={info['roc_auc']} base={info['baseline_rate']} [{info['status']}]")
        nd = da["near_duplicate_leakage"]
        print(f"Near-dup leakage: ood_mid50={nd.get('train_val_vs_ood_mid50')}, tv_mid50={nd.get('train_vs_val_mid50')}")
        hz = da["static_code_hazards"]
        print(f"Hazards: test_clobbers_sfm={hz['test_pipeline_overwrites_dist_model_sfm']}, "
              f"teacher_head_only={hz['teacher_uses_head_only_truncation']}, "
              f"dist_is_toy={hz.get('dist_model_is_toy_smoke_artifact')}")

    for key in ("teacher_audit", "student_audit"):
        if key in report and isinstance(report[key], dict) and "summary_failures" in report[key]:
            ma = report[key]
            print(f"\n=== {key.upper()} SUMMARY ===")
            print(f"B5 unseen: {ma['battery5_adversarial_unseen']['hard_neg_fpr']} FP, "
                  f"{ma['battery5_adversarial_unseen']['hard_pos_recall']} recall, "
                  f"{ma['battery5_adversarial_unseen']['minimal_pairs_passed']} min-pairs")
            wg = ma.get("battery5b_wild_user_gold", {})
            if "noise_caught" in wg:
                print(f"B5b wild_user_gold: noise={wg['noise_caught']}, fp={wg['normal_fp']}, "
                      f"dim={wg['dim_match']}, pert_flips={len(wg['perturbation_flips'])}")
            sf = ma["summary_failures"]
            print(f"B1 pert fails={len(sf['battery1_perturbation_failures'])} "
                  f"B2 inject fails={len(sf['battery2_artifact_injection_failures'])} "
                  f"B3 evasion fails={len(sf['battery3_evasion_failures'])}")


if __name__ == "__main__":
    main()
