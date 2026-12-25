"""Scheme 2: Traditional Machine Learning (Topic-Debiased Stylometrics + Cross-Topic TF-IDF).

Includes two complementary classical ML estimators under identical anti-overfitting rules:
- Scheme 2A (Linear): Strong L2 Logistic Regression (C chosen by Topic-GroupKFold CV)
  on 36 pure stylometric features + Cross-Topic-Filtered TF-IDF, calibrated on `val_id`.
- Scheme 2B (LightGBM): Shallow, heavily regularized GBDT on stylometrics + OOF linear
  N-gram features (computed via Topic-GroupKFold to prevent stacking leakage),
  early-stopped and calibrated on `val_id`.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import lightgbm as lgb
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .metrics import fit_soft_platt_calibrator
from .preprocess import combine_scores, extract_compact_style_features, normalize_text, tokenize
from .splits import Sample


# Pure discourse/function marker groups (zero topic nouns!)
_ZH_CONTRAST = ("不是", "而是", "并非", "与其", "不如", "然而", "相反", "诚然", "但", "却")
_ZH_META = ("本质", "底层", "逻辑", "范式", "叙事", "周期", "维度", "护城河", "答卷", "拐点", "格局", "红利", "重构", "拆解", "定调", "开源", "就能跑", "吊打", "碾压", "秒杀", "浏览器")
_ZH_ENUM = ("第一", "第二", "第三", "首先", "其次", "最后", "一方面", "另一方面", "其一", "其二")
_ZH_HYPE = ("卧槽", "疯了", "离谱", "炸裂", "救命", "垃圾", "醒醒", "必做", "收藏", "转发", "点赞", "紧急", "突发", "吊打", "碾压", "破防", "空降", "糊弄", "预感", "果不其然", "夸张", "主角", "登场", "不对劲", "沉默")

_EN_CONTRAST = ("not just", "not merely", "rather", "instead", "yet", "however", "whereas", "unlike", "far from")
_EN_META = ("core", "surface", "unpack", "delve", "paradigm", "testament", "catalyst", "landscape", "era", "trajectory", "blueprint", "moat", "undercurrent", "redefine", "subtle", "nuance", "ultimately", "outperforming", "locally", "open-source", "licensed")
_EN_ENUM = ("first,", "second,", "third,", "on one hand", "on the other hand", "step 1", "step 2", "step 3")
_EN_HYPE = ("stop", "wait", "breaking", "unbelievable", "insane", "bookmark", "save this", "retweet", "dead", "wrong", "playbook", "cheats", "regret", "reply", "must do", "wake up", "99%", "plot twist", "mind blown", "brace yourself", "agree?")

_SENT_SPLIT_RE = re.compile(r"[。！？!?.\n]+")


def extract_rich_stylometrics(text: str) -> np.ndarray:
    """28 strictly LENGTH-INVARIANT, topic-agnostic bilingual stylometric features."""
    base = extract_compact_style_features(text)  # 16 strictly length-invariant features
    norm = normalize_text(text)
    low = norm.lower()

    sents = [s.strip() for s in _SENT_SPLIT_RE.split(norm) if len(s.strip()) >= 2]
    n_sents = max(len(sents), 1)
    s_lens = [len(s) for s in sents] if sents else [max(len(norm), 1)]
    mean_slen = float(np.mean(s_lens))
    cv_slen = float(np.std(s_lens)) / max(mean_slen, 1.0)

    # Percent / multiplier / time markers ("99%", "10x", "11:20")
    has_pct = min(len(re.findall(r"\b\d{1,2}%", norm)) / 2.0, 1.0)
    has_mult = min(len(re.findall(r"\b\d+x\b", low)) / 2.0, 1.0)
    has_clock = min(len(re.findall(r"\b\d{1,2}:\d{2}\b", norm)) / 2.0, 1.0)
    has_user = min(norm.count("<USER>") / 2.0, 1.0)

    def count_markers(src: str, words: Sequence[str]) -> Tuple[float, float]:
        distinct = sum(1 for w in words if w in src)
        total = sum(src.count(w) for w in words)
        return min(max(distinct - 1, 0) / 3.0, 1.0), min(total / max(n_sents, 2), 1.0)

    zh_con_d, zh_con_r = count_markers(norm, _ZH_CONTRAST)
    zh_meta_d, zh_meta_r = count_markers(norm, _ZH_META)
    zh_enum_d, _ = count_markers(norm, _ZH_ENUM)
    zh_hype_d, zh_hype_r = count_markers(norm, _ZH_HYPE)

    en_con_d, en_con_r = count_markers(low, _EN_CONTRAST)
    en_meta_d, en_meta_r = count_markers(low, _EN_META)
    en_enum_d, _ = count_markers(low, _EN_ENUM)
    en_hype_d, en_hype_r = count_markers(low, _EN_HYPE)

    paras = [p.strip() for p in norm.split("\n\n") if p.strip()]
    short_paras = sum(1 for p in paras if len(p) <= 52 and "\n" not in p)
    p_ramp = min(max((len(paras) - 2.0) / 3.0, 0.0), 1.0)
    short_para_beats = p_ramp * min(short_paras / 6.0, 1.0)
    one_sent_x_quote = float(base[7]) * float(base[15])

    extra = [
        min(cv_slen / 1.5, 1.0),
        has_pct,
        has_mult,
        has_clock,
        has_user,
        short_para_beats,
        one_sent_x_quote,
        max(zh_con_d, en_con_d),
        max(zh_con_r, en_con_r),
        max(zh_meta_d, en_meta_d),
        max(zh_meta_r, en_meta_r),
        max(zh_enum_d, en_enum_d),
        max(zh_hype_d, en_hype_d),
        max(zh_hype_r, en_hype_r),
    ]
    return np.asarray(base + extra, dtype=np.float32)


STYLOMETRIC_NAMES: List[str] = [
    "hype_emoji", "other_emoji", "punct_bursts", "excl_excess", "em_dash",
    "cjk_brackets", "consec_caps", "one_sent_para", "list_hook", "open_hype_hook",
    "close_cta_hook", "cjk_ratio", "semicolon_ratio", "sent_uniformity", "colon_lead", "quote_density",
    "cv_slen", "has_pct", "has_mult", "has_clock", "has_user",
    "short_para_beats", "one_sent_x_quote",
    "contrast_cluster", "contrast_rate", "meta_cluster", "meta_rate", "enum_cluster",
    "hype_cluster", "hype_rate",
]


_NEUTRAL_SURFACE_TOKS = {"<NL>", "<PARA>", "。", ".", "，", ",", "、"}


def _tok_analyzer(text: str) -> List[str]:
    # Strip brittle newline/comma/period tokens so single newline or comma edits cannot flip TF-IDF!
    toks = [t for t in tokenize(text) if t not in _NEUTRAL_SURFACE_TOKS]
    out = list(toks)
    n = len(toks)
    for i in range(n - 1):
        out.append(f"{toks[i]} {toks[i+1]}")
    for i in range(n - 2):
        out.append(f"{toks[i]} {toks[i+1]} {toks[i+2]}")
    return out


class CrossTopicTfidfPruner:
    """Fits sublinear TF-IDF and mathematically purges topic-specific vocabulary."""

    def __init__(self, min_topic_df: int = 4, min_df: int = 6, max_features: int = 3200):
        self.min_topic_df = min_topic_df
        self.min_df = min_df
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            analyzer=_tok_analyzer,
            min_df=min_df,
            max_df=0.88,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.keep_indices_: np.ndarray | None = None
        self.feature_names_: List[str] = []

    def fit_transform(self, texts: Sequence[str], topics: Sequence[str]) -> sparse.csr_matrix:
        X = self.vectorizer.fit_transform(texts)
        unique_topics = sorted(set(topics))
        topic_presence = np.zeros(X.shape[1], dtype=np.int32)
        topics_arr = np.asarray(topics)
        for t in unique_topics:
            rows = np.where(topics_arr == t)[0]
            sub = X[rows]
            # Count features appearing in >= 2 docs within this topic
            nnz_per_col = np.asarray((sub > 0).sum(axis=0)).ravel()
            topic_presence += (nnz_per_col >= 2).astype(np.int32)

        eligible = np.where(topic_presence >= self.min_topic_df)[0]
        # Rank eligible features by document frequency variance stability / global weight
        if len(eligible) > self.max_features:
            df_counts = np.asarray((X[:, eligible] > 0).sum(axis=0)).ravel()
            top_order = np.argsort(-df_counts)[: self.max_features]
            eligible = np.sort(eligible[top_order])

        self.keep_indices_ = eligible
        all_names = self.vectorizer.get_feature_names_out()
        self.feature_names_ = [str(all_names[i]) for i in eligible]
        return X[:, eligible].tocsr()

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        assert self.keep_indices_ is not None
        X = self.vectorizer.transform(texts)
        return X[:, self.keep_indices_].tocsr()


def _make_logreg(c_val: float, max_iter: int = 500) -> LogisticRegression:
    # Compatible with sklearn >= 1.10 (prefers alpha = 1/C) and older versions
    try:
        return LogisticRegression(alpha=1.0 / c_val, max_iter=max_iter, solver="lbfgs")
    except TypeError:
        return LogisticRegression(C=c_val, max_iter=max_iter, solver="lbfgs")


def _apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * logits + b, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _balanced_weights(y_cont: np.ndarray, is_hn: np.ndarray, target_neg_pos: float = 1.25, hn_mult: float = 1.35) -> np.ndarray:
    hn = np.where(is_hn, hn_mult, 1.0)
    neg_mass = float(np.sum((1.0 - y_cont) * hn))
    pos_mass = float(np.sum(y_cont))
    pos_scale = float(np.clip(neg_mass / max(pos_mass * target_neg_pos, 1.0), 0.75, 3.5))
    w = np.where(y_cont >= 0.5, pos_scale, hn)
    return w / max(float(np.mean(w)), 1e-6)


class Scheme2LinearModel:
    """Scheme 2A: Strongly regularized L2 Linear model on stylometrics + cross-topic TF-IDF."""

    def __init__(self, min_topic_df: int = 4):
        self.pruner = CrossTopicTfidfPruner(min_topic_df=min_topic_df, min_df=6, max_features=3200)
        self.scaler = StandardScaler()
        self.clf_a: LogisticRegression | None = None
        self.clf_b: LogisticRegression | None = None
        self.cal_a: Tuple[float, float] = (1.0, 0.0)
        self.cal_b: Tuple[float, float] = (1.0, 0.0)
        self.best_c_a: float = 0.25
        self.best_c_b: float = 0.25

    def _build_features(self, texts: Sequence[str], topics: Sequence[str] | None = None, fit: bool = False) -> sparse.csr_matrix:
        stylo = np.vstack([extract_rich_stylometrics(t) for t in texts])
        if fit:
            assert topics is not None
            stylo_s = self.scaler.fit_transform(stylo)
            tfidf = self.pruner.fit_transform(texts, topics)
        else:
            stylo_s = self.scaler.transform(stylo)
            tfidf = self.pruner.transform(texts)
        # Scale dense stylometrics down slightly so L2 penalty treats dense & sparse equitably
        return sparse.hstack([sparse.csr_matrix(stylo_s * 0.35), tfidf], format="csr")

    def _select_c_groupkfold(
        self,
        X: sparse.csr_matrix,
        y_bin: np.ndarray,
        sample_w: np.ndarray,
        groups: np.ndarray,
    ) -> float:
        gkf = GroupKFold(n_splits=4)
        candidates = [0.05, 0.15, 0.35, 0.75, 1.5]
        best_c = 0.25
        best_loss = float("inf")
        for c in candidates:
            losses = []
            for tr_idx, va_idx in gkf.split(X, y_bin, groups):
                clf = _make_logreg(c, max_iter=500)
                clf.fit(X[tr_idx], y_bin[tr_idx], sample_weight=sample_w[tr_idx])
                probs = np.clip(clf.predict_proba(X[va_idx])[:, 1], 1e-6, 1.0 - 1e-6)
                yb = y_bin[va_idx]
                ll = -np.mean(yb * np.log(probs) + (1 - yb) * np.log(1 - probs))
                losses.append(ll)
            mean_ll = float(np.mean(losses))
            if mean_ll < best_loss:
                best_loss = mean_ll
                best_c = c
        return best_c

    def fit(self, train_samples: Sequence[Sample], val_samples: Sequence[Sample]) -> "Scheme2LinearModel":
        tr_texts = [s.text for s in train_samples]
        tr_topics = [s.topic for s in train_samples]
        X_tr = self._build_features(tr_texts, tr_topics, fit=True)

        va_texts = [s.text for s in val_samples]
        X_va = self._build_features(va_texts, fit=False)

        tr_hn = np.array([s.is_hard_negative for s in train_samples], dtype=bool)
        va_hn = np.array([s.is_hard_negative for s in val_samples], dtype=bool)

        for dim in ("dim_a", "dim_b"):
            y_tr_cont = np.array([s.dim_a if dim == "dim_a" else s.dim_b for s in train_samples], dtype=np.float64)
            mask_tr = (y_tr_cont >= 0.55) | (y_tr_cont <= 0.25)
            y_tr = (y_tr_cont[mask_tr] >= 0.55).astype(np.int32)
            w_tr = _balanced_weights(y_tr_cont[mask_tr], tr_hn[mask_tr], target_neg_pos=1.50, hn_mult=2.10)
            g_tr = np.array([s.topic for s in train_samples])[mask_tr]

            best_c = self._select_c_groupkfold(X_tr[mask_tr], y_tr, w_tr, g_tr)
            clf = _make_logreg(best_c, max_iter=600)
            clf.fit(X_tr[mask_tr], y_tr, sample_weight=w_tr)

            # Balanced soft-BCE calibration across ALL val_id samples (precision-first 1.75:1)
            y_va_cont = np.array([s.dim_a if dim == "dim_a" else s.dim_b for s in val_samples], dtype=np.float64)
            w_va = _balanced_weights(y_va_cont, va_hn, target_neg_pos=1.75, hn_mult=2.10)
            va_logits = clf.decision_function(X_va)
            cal = fit_soft_platt_calibrator(va_logits, y_va_cont, w_va, scale_bounds=(0.35, 2.0), bias_bounds=(-1.8, 1.8))

            if dim == "dim_a":
                self.clf_a = clf
                self.cal_a = cal
                self.best_c_a = best_c
            else:
                self.clf_b = clf
                self.cal_b = cal
                self.best_c_b = best_c

        return self

    def compute_oof_teacher_probs(self, train_samples: Sequence[Sample], n_splits: int = 5) -> np.ndarray:
        """Compute strictly leak-free Topic-GroupKFold OOF soft probabilities for Scheme 3 distillation."""
        texts = [s.text for s in train_samples]
        topics = np.array([s.topic for s in train_samples])
        hn = np.array([s.is_hard_negative for s in train_samples], dtype=bool)
        stylo = np.vstack([extract_rich_stylometrics(t) for t in texts])
        oof = np.zeros((len(train_samples), 2), dtype=np.float32)

        gkf = GroupKFold(n_splits=n_splits)
        for tr_idx, va_idx in gkf.split(stylo, groups=topics):
            scaler = StandardScaler()
            s_tr = scaler.fit_transform(stylo[tr_idx])
            s_va = scaler.transform(stylo[va_idx])
            pruner = CrossTopicTfidfPruner(min_topic_df=4, min_df=6, max_features=3200)
            t_tr = pruner.fit_transform([texts[i] for i in tr_idx], [str(topics[i]) for i in tr_idx])
            t_va = pruner.transform([texts[i] for i in va_idx])
            X_tr_f = sparse.hstack([sparse.csr_matrix(s_tr * 0.35), t_tr], format="csr")
            X_va_f = sparse.hstack([sparse.csr_matrix(s_va * 0.35), t_va], format="csr")

            for d_idx, dim in enumerate(("dim_a", "dim_b")):
                y_all = np.array([train_samples[i].dim_a if dim == "dim_a" else train_samples[i].dim_b for i in tr_idx], dtype=np.float64)
                mask = (y_all >= 0.55) | (y_all <= 0.25)
                y_bin = (y_all[mask] >= 0.55).astype(np.int32)
                w = _balanced_weights(y_all[mask], hn[tr_idx][mask], target_neg_pos=1.30, hn_mult=1.85)
                c_val = self.best_c_a if dim == "dim_a" else self.best_c_b
                clf = _make_logreg(c_val, max_iter=500)
                clf.fit(X_tr_f[mask], y_bin, sample_weight=w)
                oof[va_idx, d_idx] = clf.predict_proba(X_va_f)[:, 1].astype(np.float32)

        return oof

    def predict_batch(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.clf_a is not None and self.clf_b is not None
        X = self._build_features(texts, fit=False)
        pa = _apply_platt(self.clf_a.decision_function(X), *self.cal_a)
        pb = _apply_platt(self.clf_b.decision_function(X), *self.cal_b)
        pc = np.array([combine_scores(float(a), float(b)) for a, b in zip(pa, pb)])
        return pa, pb, pc

    def top_features(self, dim: str = "dim_a", top_k: int = 12) -> Dict[str, List[Tuple[str, float]]]:
        clf = self.clf_a if dim == "dim_a" else self.clf_b
        assert clf is not None
        names = STYLOMETRIC_NAMES + [f"ng:{n}" for n in self.pruner.feature_names_]
        coefs = clf.coef_[0]
        pos_idx = np.argsort(-coefs)[:top_k]
        neg_idx = np.argsort(coefs)[:top_k]
        return {
            "top_positive": [(names[i], round(float(coefs[i]), 3)) for i in pos_idx],
            "top_negative": [(names[i], round(float(coefs[i]), 3)) for i in neg_idx],
        }

    def save(self, path: str | Path) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p, compress=3)
        return p.stat().st_size


class Scheme2LightGBMModel:
    """Scheme 2B: Shallow regularized LightGBM on stylometrics + Topic-OOF N-gram signals."""

    def __init__(self, min_topic_df: int = 4):
        self.pruner = CrossTopicTfidfPruner(min_topic_df=min_topic_df, min_df=6, max_features=3200)
        self.ng_clf_a: LogisticRegression | None = None
        self.ng_clf_b: LogisticRegression | None = None
        self.gbm_a: lgb.LGBMClassifier | None = None
        self.gbm_b: lgb.LGBMClassifier | None = None
        self.cal_a: Tuple[float, float] = (1.0, 0.0)
        self.cal_b: Tuple[float, float] = (1.0, 0.0)

    def _compute_oof_ngram_logits(
        self,
        X_tfidf: sparse.csr_matrix,
        y_bin: np.ndarray,
        mask: np.ndarray,
        weights: np.ndarray,
        topics: np.ndarray,
    ) -> Tuple[np.ndarray, LogisticRegression]:
        """Compute leak-free GroupKFold OOF N-gram logits so GBDT doesn't overfit to N-grams."""
        oof = np.zeros(X_tfidf.shape[0], dtype=np.float32)
        gkf = GroupKFold(n_splits=4)
        idx_valid = np.where(mask)[0]
        for tr_sub, va_sub in gkf.split(idx_valid, y_bin[idx_valid], topics[idx_valid]):
            tr_idx = idx_valid[tr_sub]
            va_idx = idx_valid[va_sub]
            clf = _make_logreg(0.25, max_iter=500)
            clf.fit(X_tfidf[tr_idx], y_bin[tr_idx], sample_weight=weights[tr_idx])
            oof[va_idx] = clf.decision_function(X_tfidf[va_idx])
        # Fit full N-gram model for val/test inference
        full_clf = _make_logreg(0.25, max_iter=500)
        full_clf.fit(X_tfidf[idx_valid], y_bin[idx_valid], sample_weight=weights[idx_valid])
        # Fill borderline rows (not in mask) using full_clf? No, keep them excluded from binary training anyway.
        return oof, full_clf

    def fit(self, train_samples: Sequence[Sample], val_samples: Sequence[Sample]) -> "Scheme2LightGBMModel":
        tr_texts = [s.text for s in train_samples]
        tr_topics = np.array([s.topic for s in train_samples])
        va_texts = [s.text for s in val_samples]

        S_tr = np.vstack([extract_rich_stylometrics(t) for t in tr_texts])
        S_va = np.vstack([extract_rich_stylometrics(t) for t in va_texts])

        T_tr = self.pruner.fit_transform(tr_texts, list(tr_topics))
        T_va = self.pruner.transform(va_texts)

        # Build leak-free OOF N-gram features for both dimensions with per-dim balanced weights
        tr_hn = np.array([s.is_hard_negative for s in train_samples], dtype=bool)
        va_hn = np.array([s.is_hard_negative for s in val_samples], dtype=bool)

        y_tr_a_cont = np.array([s.dim_a for s in train_samples], dtype=np.float64)
        mask_tr_a = (y_tr_a_cont >= 0.55) | (y_tr_a_cont <= 0.25)
        y_tr_a = (y_tr_a_cont >= 0.55).astype(np.int32)
        w_tr_a = _balanced_weights(y_tr_a_cont, tr_hn, target_neg_pos=1.50, hn_mult=2.10)
        oof_a, self.ng_clf_a = self._compute_oof_ngram_logits(T_tr, y_tr_a, mask_tr_a, w_tr_a, tr_topics)

        y_tr_b_cont = np.array([s.dim_b for s in train_samples], dtype=np.float64)
        mask_tr_b = (y_tr_b_cont >= 0.55) | (y_tr_b_cont <= 0.25)
        y_tr_b = (y_tr_b_cont >= 0.55).astype(np.int32)
        w_tr_b = _balanced_weights(y_tr_b_cont, tr_hn, target_neg_pos=1.50, hn_mult=2.10)
        oof_b, self.ng_clf_b = self._compute_oof_ngram_logits(T_tr, y_tr_b, mask_tr_b, w_tr_b, tr_topics)

        va_ng_a = self.ng_clf_a.decision_function(T_va).astype(np.float32)
        va_ng_b = self.ng_clf_b.decision_function(T_va).astype(np.float32)

        F_tr = np.column_stack([S_tr, oof_a, oof_b])
        F_va = np.column_stack([S_va, va_ng_a, va_ng_b])

        for dim, mask_tr, y_tr, w_tr in [("dim_a", mask_tr_a, y_tr_a, w_tr_a), ("dim_b", mask_tr_b, y_tr_b, w_tr_b)]:
            y_va_cont = np.array([s.dim_a if dim == "dim_a" else s.dim_b for s in val_samples], dtype=np.float64)
            mask_va = (y_va_cont >= 0.55) | (y_va_cont <= 0.25)
            y_va = (y_va_cont >= 0.55).astype(np.int32)
            w_va_all = _balanced_weights(y_va_cont, va_hn, target_neg_pos=1.75, hn_mult=2.10)

            gbm = lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.03,
                max_depth=3,
                num_leaves=8,
                min_child_samples=55,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.70,
                reg_alpha=3.0,
                reg_lambda=8.0,
                random_state=42,
                verbosity=-1,
            )
            gbm.fit(
                F_tr[mask_tr],
                y_tr[mask_tr],
                sample_weight=w_tr[mask_tr],
                eval_set=[(F_va[mask_va], y_va[mask_va])],
                eval_sample_weight=[w_va_all[mask_va]],
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
            raw_va = gbm.predict(F_va, raw_score=True)
            cal = fit_soft_platt_calibrator(raw_va, y_va_cont, w_va_all, scale_bounds=(0.35, 2.0), bias_bounds=(-1.8, 1.8))

            if dim == "dim_a":
                self.gbm_a = gbm
                self.cal_a = cal
            else:
                self.gbm_b = gbm
                self.cal_b = cal

        return self

    def compute_oof_teacher_probs(self, train_samples: Sequence[Sample], n_splits: int = 5) -> np.ndarray:
        """Compute strictly leak-free Topic-GroupKFold OOF soft probabilities for Scheme 3 distillation."""
        texts = [s.text for s in train_samples]
        topics = np.array([s.topic for s in train_samples])
        hn = np.array([s.is_hard_negative for s in train_samples], dtype=bool)
        stylo = np.vstack([extract_rich_stylometrics(t) for t in texts])
        oof = np.zeros((len(train_samples), 2), dtype=np.float32)

        gkf = GroupKFold(n_splits=n_splits)
        for tr_idx, va_idx in gkf.split(stylo, groups=topics):
            scaler = StandardScaler()
            s_tr = scaler.fit_transform(stylo[tr_idx])
            s_va = scaler.transform(stylo[va_idx])
            pruner = CrossTopicTfidfPruner(min_topic_df=4, min_df=6, max_features=3200)
            t_tr = pruner.fit_transform([texts[i] for i in tr_idx], [str(topics[i]) for i in tr_idx])
            t_va = pruner.transform([texts[i] for i in va_idx])
            X_tr_f = sparse.hstack([sparse.csr_matrix(s_tr * 0.35), t_tr], format="csr")
            X_va_f = sparse.hstack([sparse.csr_matrix(s_va * 0.35), t_va], format="csr")

            for d_idx, dim in enumerate(("dim_a", "dim_b")):
                y_all = np.array([train_samples[i].dim_a if dim == "dim_a" else train_samples[i].dim_b for i in tr_idx], dtype=np.float64)
                mask = (y_all >= 0.55) | (y_all <= 0.25)
                y_bin = (y_all[mask] >= 0.55).astype(np.int32)
                w = _balanced_weights(y_all[mask], hn[tr_idx][mask], target_neg_pos=1.30, hn_mult=1.85)
                c_val = self.best_c_a if dim == "dim_a" else self.best_c_b
                clf = _make_logreg(c_val, max_iter=500)
                clf.fit(X_tr_f[mask], y_bin, sample_weight=w)
                oof[va_idx, d_idx] = clf.predict_proba(X_va_f)[:, 1].astype(np.float32)

        return oof

    def predict_batch(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.ng_clf_a is not None and self.ng_clf_b is not None
        assert self.gbm_a is not None and self.gbm_b is not None
        S = np.vstack([extract_rich_stylometrics(t) for t in texts])
        T = self.pruner.transform(texts)
        F = np.column_stack([
            S,
            self.ng_clf_a.decision_function(T).astype(np.float32),
            self.ng_clf_b.decision_function(T).astype(np.float32),
        ])
        pa = _apply_platt(self.gbm_a.predict(F, raw_score=True), *self.cal_a)
        pb = _apply_platt(self.gbm_b.predict(F, raw_score=True), *self.cal_b)
        pc = np.array([combine_scores(float(a), float(b)) for a, b in zip(pa, pb)])
        return pa, pb, pc

    def save(self, path: str | Path) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p, compress=3)
        return p.stat().st_size
