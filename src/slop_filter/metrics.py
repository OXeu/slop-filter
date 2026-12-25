"""Evaluation metrics focused on anti-overfitting, low-FPR precision, and calibration."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def fit_soft_platt_calibrator(
    logits: Sequence[float],
    y_cont: Sequence[float],
    sample_weights: Sequence[float] | None = None,
    scale_bounds: Tuple[float, float] = (0.35, 2.2),
    bias_bounds: Tuple[float, float] = (-2.0, 2.0),
) -> Tuple[float, float]:
    """Fit bounded 2-parameter soft-BCE calibration (scale * z + bias) on ALL continuous labels.

    Unlike binary LogisticRegression calibration:
    - Keeps borderline samples (0.3~0.55) calibrated instead of pushing them to 0/1 extremes.
    - Bounded scale prevents logit blowup on small validation splits.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.clip(np.asarray(y_cont, dtype=np.float64), 0.0, 1.0)
    w = np.ones_like(y) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    w = w / np.maximum(w.mean(), 1e-8)

    def obj(params: np.ndarray) -> float:
        a, b = params[0], params[1]
        s = np.clip(a * z + b, -20.0, 20.0)
        # Numerically stable soft BCE + gentle L2 anchor toward (1, 0)
        loss = np.maximum(s, 0.0) - s * y + np.log1p(np.exp(-np.abs(s)))
        reg = 0.003 * ((a - 1.0) ** 2 + 0.5 * (b ** 2))
        return float(np.mean(w * loss) + reg)

    res = minimize(
        obj,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[scale_bounds, bias_bounds],
    )
    return float(res.x[0]), float(res.x[1])


def expected_calibration_error(y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(y_true_bin[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def recall_at_max_fpr(y_true_bin: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.05) -> Tuple[float, float]:
    """Find the lowest threshold achieving FPR <= max_fpr and return (recall, threshold)."""
    neg_scores = y_prob[y_true_bin == 0]
    pos_scores = y_prob[y_true_bin == 1]
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return 0.0, 0.5
    # Threshold at (1 - max_fpr) quantile of negative scores
    thr = float(np.quantile(neg_scores, 1.0 - max_fpr))
    # Ensure strict <= max_fpr on ties
    if (neg_scores >= thr).mean() > max_fpr:
        thr = float(np.nextafter(thr, 1.0))
    recall = float((pos_scores >= thr).mean())
    return recall, thr


def evaluate_dimension(
    y_true_cont: Sequence[float],
    y_prob: Sequence[float],
    pos_threshold: float = 0.55,
    neg_threshold: float = 0.25,
) -> Dict[str, float]:
    """Evaluate one continuous dimension (ignoring borderline middle band for binary AUC)."""
    yt = np.asarray(y_true_cont, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)

    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))

    # Binary metrics on clear positives (>= pos_threshold) vs clear negatives (<= neg_threshold)
    clear_mask = (yt >= pos_threshold) | (yt <= neg_threshold)
    y_bin = (yt[clear_mask] >= pos_threshold).astype(np.int32)
    p_clear = yp[clear_mask]

    if len(np.unique(y_bin)) < 2:
        return {
            "mae": mae,
            "rmse": rmse,
            "pr_auc": 0.0,
            "roc_auc": 0.0,
            "brier": float(np.mean((yt - yp) ** 2)),
            "ece": 0.0,
            "recall_at_5pct_fpr": 0.0,
            "thr_at_5pct_fpr": 0.5,
            "fpr_at_0_5": float((yp[yt <= neg_threshold] >= 0.5).mean()) if (yt <= neg_threshold).any() else 0.0,
            "precision_at_0_5": 0.0,
            "recall_at_0_5": 0.0,
        }

    pr_auc = float(average_precision_score(y_bin, p_clear))
    roc_auc = float(roc_auc_score(y_bin, p_clear))
    brier = float(brier_score_loss(y_bin, p_clear))
    ece = expected_calibration_error(y_bin, p_clear)
    rec5, thr5 = recall_at_max_fpr(y_bin, p_clear, max_fpr=0.05)

    pred_pos = p_clear >= 0.5
    tp = int(((pred_pos) & (y_bin == 1)).sum())
    fp = int(((pred_pos) & (y_bin == 0)).sum())
    fn = int(((~pred_pos) & (y_bin == 1)).sum())
    tn = int(((~pred_pos) & (y_bin == 0)).sum())

    precision_05 = tp / max(tp + fp, 1)
    recall_05 = tp / max(tp + fn, 1)
    fpr_05 = fp / max(fp + tn, 1)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "recall_at_5pct_fpr": round(rec5, 4),
        "thr_at_5pct_fpr": round(thr5, 4),
        "precision_at_0_5": round(precision_05, 4),
        "recall_at_0_5": round(recall_05, 4),
        "fpr_at_0_5": round(fpr_05, 4),
    }


def evaluate_hard_negatives(
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    pred_comb: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute False Positive Rate on pure hard negatives (lower is strictly better)."""
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    pc = np.asarray(pred_comb, dtype=np.float64)
    return {
        "count": int(len(pc)),
        "fpr_dim_a": round(float((pa >= threshold).mean()), 4),
        "fpr_dim_b": round(float((pb >= threshold).mean()), 4),
        "fpr_combined": round(float((pc >= threshold).mean()), 4),
        "mean_combined_score": round(float(pc.mean()), 4),
        "p95_combined_score": round(float(np.quantile(pc, 0.95)), 4),
    }
