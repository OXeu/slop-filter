"""Evaluation metrics for the orthogonal 8-dimension multi-label classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .taxonomy import DIM_NAMES, NORMAL_DIM_INDICES, NOISE_DIM_INDICES, NUM_DIMS, compute_policy_score


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(y_prob[mask]) - np.mean(y_true[mask])))
    return float(ece)


def evaluate_multilabel(
    probs: np.ndarray,
    targets: np.ndarray,
    pos_threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute per-dimension and macro metrics; `targets` may be soft probs in [0, 1]."""
    assert probs.shape == targets.shape and probs.shape[1] == NUM_DIMS
    per_dim: Dict[str, Dict[str, Optional[float]]] = {}
    pr_all: List[float] = []
    pr_noise: List[float] = []
    pr_normal: List[float] = []

    for d, name in enumerate(DIM_NAMES):
        p = np.clip(probs[:, d].astype(np.float64), 0.0, 1.0)
        y_soft = np.clip(targets[:, d].astype(np.float64), 0.0, 1.0)
        y_bin = (y_soft >= pos_threshold).astype(np.int32)
        brier = float(np.mean((p - y_soft) ** 2))
        ece = expected_calibration_error(y_bin.astype(np.float64), p)
        n_pos = int(np.sum(y_bin))
        n_neg = int(len(y_bin) - n_pos)
        if n_pos > 0 and n_neg > 0:
            pr = float(average_precision_score(y_bin, p))
            roc = float(roc_auc_score(y_bin, p))
            pr_all.append(pr)
            if d in NOISE_DIM_INDICES:
                pr_noise.append(pr)
            else:
                pr_normal.append(pr)
        else:
            pr = None
            roc = None
        per_dim[name] = {
            "n_pos": float(n_pos),
            "pr_auc": None if pr is None else round(pr, 4),
            "roc_auc": None if roc is None else round(roc, 4),
            "brier": round(brier, 4),
            "ece": round(ece, 4),
        }

    return {
        "n_samples": int(len(probs)),
        "macro_pr_auc_all8": round(float(np.mean(pr_all)), 4) if pr_all else None,
        "macro_pr_auc_noise4": round(float(np.mean(pr_noise)), 4) if pr_noise else None,
        "macro_pr_auc_normal4": round(float(np.mean(pr_normal)), 4) if pr_normal else None,
        "per_dim": per_dim,
    }


def evaluate_blind_gold(
    score_fn: Callable[[str], Sequence[float]],
    benchmark_path: Path,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Evaluate against `benchmarks/blind_gold.json` plus format-invariance perturbations."""
    items = json.loads(benchmark_path.read_text(encoding="utf-8"))
    noise_hit = 0
    noise_total = 0
    normal_fp = 0
    normal_total = 0
    max_period_delta = 0.0
    max_nl_delta = 0.0
    details: List[Dict[str, object]] = []

    for item in items:
        text = str(item["text"])
        probs = [float(v) for v in score_fn(text)]
        policy = compute_policy_score(probs)
        grp = str(item["expected_group"])
        ok = (policy >= threshold) if grp == "noise" else (policy < threshold)
        if grp == "noise":
            noise_total += 1
            if ok:
                noise_hit += 1
        else:
            normal_total += 1
            if not ok:
                normal_fp += 1

        # Shift/format invariance checks
        alt_period = text + ("" if text.endswith(("。", ".")) else "。")
        probs_p = [float(v) for v in score_fn(alt_period)]
        d_period = max(abs(a - b) for a, b in zip(probs, probs_p))
        max_period_delta = max(max_period_delta, d_period)

        alt_nl = text.replace("。", "。\n", 1) if "。" in text else text + "\n"
        probs_nl = [float(v) for v in score_fn(alt_nl)]
        d_nl = max(abs(a - b) for a, b in zip(probs, probs_nl))
        max_nl_delta = max(max_nl_delta, d_nl)

        details.append(
            {
                "name": item["name"],
                "expected_group": grp,
                "policy_score": round(policy, 4),
                "ok": ok,
                "scores": {DIM_NAMES[i]: round(probs[i], 4) for i in range(NUM_DIMS)},
            }
        )

    return {
        "threshold": threshold,
        "noise_caught": f"{noise_hit}/{noise_total}",
        "normal_false_positives": f"{normal_fp}/{normal_total}",
        "max_period_delta": round(max_period_delta, 5),
        "max_newline_delta": round(max_nl_delta, 5),
        "cases": details,
    }


def evaluate_adversarial_unseen(
    score_fn: Callable[[str], Sequence[float]],
    adv_path: Path,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Evaluate against disjoint `benchmarks/adversarial_unseen.json` (hard neg/pos + minimal pairs)."""
    adv = json.loads(adv_path.read_text(encoding="utf-8"))
    hn_fp = 0
    hn_cases: List[Dict[str, object]] = []
    for it in adv.get("hard_negatives", []):
        p = [float(v) for v in score_fn(str(it["text"]))]
        pol = compute_policy_score(p)
        if pol >= threshold:
            hn_fp += 1
        hn_cases.append({"name": it["name"], "policy": round(pol, 4)})

    hp_hit = 0
    hp_cases: List[Dict[str, object]] = []
    for it in adv.get("hard_positives", []):
        p = [float(v) for v in score_fn(str(it["text"]))]
        pol = compute_policy_score(p)
        if pol >= threshold:
            hp_hit += 1
        hp_cases.append({"name": it["name"], "policy": round(pol, 4)})

    mp_pass = 0
    mp_cases: List[Dict[str, object]] = []
    for mp in adv.get("minimal_pairs", []):
        pc = compute_policy_score([float(v) for v in score_fn(str(mp["clean_text"]))])
        pn = compute_policy_score([float(v) for v in score_fn(str(mp["noise_text"]))])
        ok = pc < 0.45 and pn >= 0.55 and (pn - pc) >= 0.35
        if ok:
            mp_pass += 1
        mp_cases.append({"name": mp["name"], "clean": round(pc, 4), "noise": round(pn, 4), "ok": ok})

    return {
        "threshold": threshold,
        "hard_neg_fp": f"{hn_fp}/{len(adv.get('hard_negatives', []))}",
        "hard_pos_caught": f"{hp_hit}/{len(adv.get('hard_positives', []))}",
        "minimal_pairs_passed": f"{mp_pass}/{len(adv.get('minimal_pairs', []))}",
        "hard_neg_misses": [c for c in hn_cases if float(c["policy"]) >= threshold],
        "hard_pos_misses": [c for c in hp_cases if float(c["policy"]) < threshold],
        "minimal_pair_details": mp_cases,
    }
