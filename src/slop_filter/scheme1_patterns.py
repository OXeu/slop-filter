"""Scheme 1: Traditional String-Matching (Bilingual Pattern Clusters with Spans) + Smoothed N-gram LLR.

Anti-overfitting design:
1. Pattern clusters cap single-category hits so an isolated "不是…而是…" or
   "It's not X, it's Y" NEVER triggers a high score on its own; multi-category
   co-occurrence is required for high confidence.
2. N-gram LLR applies a Cross-Topic Consistency Filter: only N-grams appearing
   in >= min_topic_df distinct training topics with consistent polarity survive,
   mathematically pruning topic nouns (e.g., Gemini, SQLite, GPU).
3. Post-hoc 3-parameter logistic calibration on `val_id` keeps ECE low and avoids
   overfitting thresholds.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .preprocess import combine_scores, extract_compact_style_features, normalize_text, tokenize
from .splits import Sample


@dataclass(frozen=True)
class PatternRule:
    rule_id: str
    dim: str  # "dim_a" or "dim_b"
    category: str
    weight: float
    regex: re.Pattern


def _compile_rules() -> List[PatternRule]:
    raw_specs = [
        # ---------------- DIM A: Chinese AI-ese / commentary slop ----------------
        ("zh_a_contrast", "dim_a", "contrast_frame", 0.22,
         r"(?:从来)?不(?:仅|只|单纯)?是[^。！？\n]{2,28}[，,;；—\- ]{1,3}而(?:是|在于)"),
        ("zh_a_no_but", "dim_a", "contrast_frame", 0.20,
         r"(?:并)?没有(?:只|单纯)?[^。！？\n]{2,24}[，, ]{1,2}而是"),
        ("zh_a_rather", "dim_a", "contrast_frame", 0.24,
         r"与其说[^。！？\n]{2,26}[，, ]{1,2}不如说"),
        ("zh_a_not_mean", "dim_a", "contrast_frame", 0.24,
         r"(?:没|不)[^。！？\n]{1,12}(?:不代表|并不代表|不意味着|并不意味着)[^。！？\n]{2,18}[，,;； ]{1,2}(?:而是|只是|其实是|是)"),
        ("zh_a_micro_rollup", "dim_a", "ai_digest_card", 0.22,
         r"(?:(?:悄悄|小范围)(?:灰度|上线|推送|放量|更新)了一批|属于分批(?:放量|推送|开放|灰度)|后续(?:才会|将)全面铺开)"),
        ("zh_a_essence", "dim_a", "pseudo_depth", 0.28,
         r"(?:本质上(?:来说|来看|还是|是)?|归根结底|底层逻辑|底层规律|价值锚点|价值链条|游戏规则|核心命题|护城河)"),
        ("zh_a_macro", "dim_a", "abstract_metaphor", 0.30,
         r"(?:宏大叙事|范式跃迁|范式转移|静默重构|温和重构|降维打击|隔着(?:这)?几道墙|潮水退去|一面镜子|集体焦虑|水到渠成|穿透周期)"),
        ("zh_a_transition", "dim_a", "essay_transition", 0.24,
         r"(?:先看这次真正硬的部分|更值得细看的是|但冷静下来看|两件事依然得分开|换个维度来看|拨开迷雾|跳出[^。！？\n]{1,10}惯性思维|值得肯定的是|回到现实维度|越是热闹的时候)"),
        ("zh_a_closing", "dim_a", "essay_closing", 0.26,
         r"(?:接下来真正定调的|最终决定走势的|决定胜负的从来不是|历史一再证明|真正拉开差距的|真正稀缺的[，,]|交出了一份[^。！？\n]{1,10}答卷)"),
        ("zh_a_two_sides", "dim_a", "balanced_cliche", 0.22,
         r"(?:一方面[^。！？\n]{4,40}另一方面|既要看到[^。！？\n]{4,30}也要正视|诚然[，,]|其一[，,]|其二[，,]|总的来说[，,]|综上所述[，,]|总而言之[，,]|需要注意的是[，,]|值得注意的是[，,]|扮演着重要角色|至关重要|不可或缺)"),
        ("zh_a_digest_compare", "dim_a", "ai_digest_hook", 0.26,
         r"(?:精度|速度|性能|体积|延迟|内存|成本|效率|效果)(?:直接)?(?:吊打|碾压|秒杀|完胜|反超|干翻)"),
        ("zh_a_digest_card", "dim_a", "ai_digest_card", 0.26,
         r"(?:(?:CPU|本地|单卡|笔记本|手机)就能跑|(?:MIT|Apache[\- ]?2\.0|GPL|BSD)\s*开源|模型(?:已)?(?:在|放上)\s*(?:GitHub|Hugging\s*Face)|浏览器(?:里|中)?(?:直接)?(?:能|可)试|零依赖|开箱即用)"),

        # ---------------- DIM A: English AI-ese / commentary slop ----------------
        ("en_a_contrast", "dim_a", "contrast_frame", 0.22,
         r"\b(?:is(?:n't| not)|was(?:n't| not)|does(?:n't| not))\s+(?:just|merely|only|simply)\b[^.!?\n]{2,45}(?:—|--|;|,)\s*(?:it(?:'s| is)|rather|but)\b"),
        ("en_a_real_story", "dim_a", "pseudo_depth", 0.28,
         r"\b(?:the real story isn't|at its core|beneath the surface|let's unpack|delve into|testament to|paradigm shift|game[- ]changer|misses the forest for the trees|strip away the noise|strip back the|zooming out)\b"),
        ("en_a_macro", "dim_a", "abstract_metaphor", 0.28,
         r"\b(?:quietly redefin|quietly unravel|quiet revolution|quiet culmination|collective hunger|recalibration of standards|in an era (?:where|defined by)|in a landscape crowded|two truths at once|two undercurrents|long-arc study)\b"),
        ("en_a_balanced", "dim_a", "balanced_cliche", 0.22,
         r"\b(?:on one hand\b[^.!?\n]{4,55}\bon the other hand|of course, nuance matters|to be clear,|ultimately,|history teaches us that|what endures after|in summary,|in conclusion,|overall,|it(?:'s| is) important to note|furthermore,|moreover,|plays a (?:vital|important) role)\b"),
        ("en_a_digest", "dim_a", "ai_digest_card", 0.26,
         r"\b(?:outperforming|crushing|beating)\s+(?:a\s+)?\d+(?:\.\d+)?\s*[xXmbkGB]+|\b(?:runs\s+(?:locally|on\s+cpu)|weights\s+on\s+hugging\s*face|live\s+demo\s+in\s+(?:the\s+)?browser|(?:mit|apache[\- ]?2\.0)\s+(?:open[- ]source|licensed))\b"),

        # ---------------- DIM B: Chinese clickbait / newsroom / viral templates ----------------
        ("zh_b_hype_open", "dim_b", "hype_opener", 0.34,
         r"(?:做好心理准备|都是垃圾|彻底凉了|天塌了|疯了吧|离谱！|救命[，,]|醒醒吧|全网(?:刷屏|都在|炸锅)|直接封神|直接碾压|直接变天|彻底破防|割韭菜)"),
        ("zh_b_rumor_bait", "dim_b", "rumor_bait", 0.34,
         r"(?:不是[，,]怎么都在传|卧槽[，,]?|赶紧核实一下|是真的吗[？?]|还以为[^。！？\n]{2,20}(?:糊弄|只是谣言)|怎么就传成|现在冲还来得及吗)"),
        ("zh_b_suspense", "dim_b", "suspense_tease", 0.32,
         r"(?:熟悉的预感|大的(?:真的)?要来了|主角(?:快|要)登场|果不其然|这次更夸张|不对劲[，,！!]|细思极恐|为什么突然这么(?:着急|密集|急着)|懂的都懂|坐等好戏|时代抛弃你)"),
        ("zh_b_cta", "dim_b", "engagement_cta", 0.36,
         r"(?:收藏这条|劝你立刻收藏|强烈建议转发收藏|先赞后看|点赞转发|迟早被删|评论区聊聊|信我[，,].{1,8}回来谢我|看完不点赞|半年后回来验证|直接抄作业)"),
        ("zh_b_list_hook", "dim_b", "list_hook", 0.32,
         r"(?:[三四五345]步(?:解决|彻底|玩转)|99%\s*的人|保姆级清单|[0-9]+个(?:狠招|核心真相)|（必做）|紧急提醒|⚠️\s*突发|🚨)"),
        ("zh_b_punct_burst", "dim_b", "punct_burst", 0.28,
         r"(?:[！!]{2,}|[？?]{2,}|[？?][！!]|[！!][？?]|‼️|⁉️)"),
        ("zh_b_timeline", "dim_b", "timeline_bait", 0.24,
         r"(?:\b\d{1,2}:\d{2}\b[^。\n]{4,40}\n+\s*\b\d{1,2}:\d{2}\b)"),

        # ---------------- DIM B: English clickbait / X thread slop ----------------
        ("en_b_hype_open", "dim_b", "hype_opener", 0.34,
         r"\b(?:stop everything|stop scrolling|wait a second|are you kidding me|no way!!|unbelievable!!|insane!!|wake up!!|officially dead|jaw is on the floor|losing its mind|breaking!|mind (?:is )?(?:completely )?blown)\b"),
        ("en_b_suspense", "dim_b", "suspense_tease", 0.30,
         r"\b(?:something (?:big|huge|massive) is (?:about to|coming)|brace yourself|plot twist|here(?:'s| is) the kicker|everyone told me i was crazy|agree\?\s*thoughts|already behind)\b"),
        ("en_b_cta", "dim_b", "engagement_cta", 0.38,
         r"\b(?:bookmark (?:this|before)|save this (?:now|thread)|like\s*&\s*(?:rt|save)|retweet to warn|drop your take below|reply ['\"]?send['\"]?|thank me in \d+ days|you will regret scrolling|fact-check this right now)\b"),
        ("en_b_list_hook", "dim_b", "list_hook", 0.32,
         r"(?:\b99%\s*of\s*people\b|\b\d+\s*(?:steps to|insane cheats|hidden truths|dead-simple steps)\b|\bplaybook\b|\(must do\)|🧵\s*👇|🚨)"),
    ]
    return [
        PatternRule(rid, dim, cat, w, re.compile(pat, flags=re.IGNORECASE | re.MULTILINE))
        for rid, dim, cat, w, pat in raw_specs
    ]


RULES: List[PatternRule] = _compile_rules()


_NEUTRAL_SURFACE_TOKS = {"<NL>", "<PARA>", "。", ".", "，", ",", "、"}


def _extract_ngrams(text: str) -> List[str]:
    """Extract surface-stable token 1-3 grams (excluding brittle newline/period/comma shortcuts)."""
    toks = [t for t in tokenize(text) if t not in _NEUTRAL_SURFACE_TOKS]
    feats: List[str] = []
    n = len(toks)
    for i in range(n):
        t = toks[i]
        feats.append(f"t1:{t}")
        if i + 1 < n:
            feats.append(f"t2:{t}_{toks[i+1]}")
        if i + 2 < n:
            feats.append(f"t3:{t}_{toks[i+1]}_{toks[i+2]}")
    return feats


class Scheme1PatternNgramModel:
    """Bilingual Pattern-Cluster (with char spans) + Cross-Topic Smoothed N-gram LLR."""

    def __init__(self, alpha: float = 2.0, min_topic_df: int = 4, min_sign_agreement: float = 0.75):
        self.alpha = alpha
        self.min_topic_df = min_topic_df
        self.min_sign_agreement = min_sign_agreement
        self.llr_dim_a: Dict[str, float] = {}
        self.llr_dim_b: Dict[str, float] = {}
        # Calibrator coefficients: [w_pattern, w_llr, w_layout, bias]
        self.cal_a: List[float] = [3.5, 1.5, 0.5, -1.8]
        self.cal_b: List[float] = [3.5, 1.5, 1.0, -1.8]

    def match_patterns(self, text: str) -> Tuple[float, float, List[Dict[str, object]]]:
        """Run bilingual pattern cluster matcher and return (score_a, score_b, spans)."""
        spans: List[Dict[str, object]] = []
        cat_scores: Dict[str, Dict[str, float]] = {"dim_a": defaultdict(float), "dim_b": defaultdict(float)}

        for rule in RULES:
            for m in rule.regex.finditer(text):
                # Cap repeated hits inside the same category to prevent spam-word inflation
                prev = cat_scores[rule.dim][rule.category]
                added = rule.weight if prev == 0.0 else rule.weight * 0.35
                cat_scores[rule.dim][rule.category] = min(prev + added, rule.weight * 1.45)
                spans.append(
                    {
                        "start": m.start(),
                        "end": m.end(),
                        "dim": rule.dim,
                        "category": rule.category,
                        "rule_id": rule.rule_id,
                        "text": m.group(0),
                    }
                )

        def aggregate(dim_cats: Dict[str, float], text_len: int) -> float:
            if not dim_cats:
                return 0.0
            total = sum(dim_cats.values())
            n_cats = len(dim_cats)
            # CRITICAL anti-FP rule: single category hit is softly damped so isolated
            # "不是…而是…" or single "!" cannot jump above threshold on its own.
            if n_cats == 1:
                total *= 0.60
            else:
                # Multi-category rhetorical co-occurrence synergy
                total += 0.14 * min(n_cats - 1, 3)
            # Mild length damping for very long posts
            len_damp = 1.0 / (1.0 + 0.0005 * max(text_len - 220, 0))
            return float(1.0 - math.exp(-1.35 * total * len_damp))

        score_a = aggregate(cat_scores["dim_a"], len(text))
        score_b = aggregate(cat_scores["dim_b"], len(text))
        spans.sort(key=lambda x: (x["start"], x["end"]))
        return score_a, score_b, spans

    def _fit_topic_debiased_llr(
        self,
        samples: Sequence[Sample],
        dim: str,
        max_features: int = 1200,
    ) -> Dict[str, float]:
        """Compute cross-topic-consistent Smoothed Log-Likelihood Ratios."""
        by_topic: Dict[str, List[Sample]] = defaultdict(list)
        for s in samples:
            by_topic[s.topic].append(s)

        topic_llrs: Dict[str, List[float]] = defaultdict(list)
        global_pos = Counter()
        global_neg = Counter()
        tot_pos_docs = 0.0
        tot_neg_docs = 0.0

        for topic, t_samples in by_topic.items():
            pos_c = Counter()
            neg_c = Counter()
            p_docs = 0.0
            n_docs = 0.0
            for s in t_samples:
                y = s.dim_a if dim == "dim_a" else s.dim_b
                if y >= 0.6:
                    w_pos, w_neg = 1.0, 0.0
                elif y <= 0.2:
                    w_pos, w_neg = 0.0, 1.0
                else:
                    continue
                p_docs += w_pos
                n_docs += w_neg
                uniq_ng = set(_extract_ngrams(s.text))
                if w_pos > 0:
                    for g in uniq_ng:
                        pos_c[g] += 1
                        global_pos[g] += 1
                else:
                    for g in uniq_ng:
                        neg_c[g] += 1
                        global_neg[g] += 1
            tot_pos_docs += p_docs
            tot_neg_docs += n_docs

            vocab_t = set(pos_c.keys()) | set(neg_c.keys())
            for g in vocab_t:
                if pos_c[g] + neg_c[g] < 2:
                    continue
                p_rate = (pos_c[g] + self.alpha) / (p_docs + 2.0 * self.alpha)
                n_rate = (neg_c[g] + self.alpha) / (n_docs + 2.0 * self.alpha)
                topic_llrs[g].append(math.log(p_rate / n_rate))

        # Keep only n-grams that appear in >= min_topic_df topics with consistent polarity
        kept: List[Tuple[str, float]] = []
        for g, vals in topic_llrs.items():
            if len(vals) < self.min_topic_df:
                continue
            pos_votes = sum(1 for v in vals if v > 0.05)
            neg_votes = sum(1 for v in vals if v < -0.05)
            agreement = max(pos_votes, neg_votes) / len(vals)
            if agreement < self.min_sign_agreement:
                continue
            p_g = (global_pos[g] + self.alpha) / (tot_pos_docs + 2.0 * self.alpha)
            n_g = (global_neg[g] + self.alpha) / (tot_neg_docs + 2.0 * self.alpha)
            llr = max(min(math.log(p_g / n_g), 1.4), -1.4)
            if abs(llr) >= 0.25:
                kept.append((g, llr))

        kept.sort(key=lambda kv: abs(kv[1]), reverse=True)
        return dict(kept[:max_features])

    def _score_llr(self, text: str, table: Dict[str, float]) -> float:
        if not table:
            return 0.0
        uniq = set(_extract_ngrams(text))
        hits = [table[g] for g in uniq if g in table]
        if not hits:
            return 0.0
        # Length-stabilized sum damped by sqrt(len) so long posts don't explode
        raw = sum(hits) / math.sqrt(len(hits) + 4.0)
        return float(1.0 / (1.0 + math.exp(-raw)))

    def _raw_signals(self, text: str) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]]]:
        pat_a, pat_b, spans = self.match_patterns(text)
        llr_a = self._score_llr(text, self.llr_dim_a)
        llr_b = self._score_llr(text, self.llr_dim_b)
        sf = extract_compact_style_features(text)
        # Purely structural (zero-keyword) layout cues:
        layout_a = 0.22 * sf[4] + 0.18 * sf[5] + 0.22 * sf[12] + 0.20 * sf[13] + 0.18 * sf[14]
        layout_b = 0.22 * sf[0] + 0.22 * sf[2] + 0.16 * sf[9] + 0.12 * sf[10] + 0.28 * sf[7]
        xa = np.array([pat_a, llr_a, layout_a], dtype=np.float64)
        xb = np.array([pat_b, llr_b, layout_b], dtype=np.float64)
        return xa, xb, spans

    def fit(self, train_samples: Sequence[Sample], val_samples: Sequence[Sample]) -> "Scheme1PatternNgramModel":
        self.llr_dim_a = self._fit_topic_debiased_llr(train_samples, "dim_a", max_features=2000)
        self.llr_dim_b = self._fit_topic_debiased_llr(train_samples, "dim_b", max_features=2000)

        # Fit bounded 4-parameter soft-BCE calibrator on ALL val_id samples with balanced neg:pos=1.35:1
        xa_all, xb_all, ya_all, yb_all, hn_all = [], [], [], [], []
        for s in val_samples:
            xa, xb, _ = self._raw_signals(s.text)
            xa_all.append(xa)
            xb_all.append(xb)
            ya_all.append(s.dim_a)
            yb_all.append(s.dim_b)
            hn_all.append(1.85 if s.is_hard_negative else 1.0)

        Xa = np.vstack(xa_all)
        Xb = np.vstack(xb_all)
        ya = np.array(ya_all, dtype=np.float64)
        yb = np.array(yb_all, dtype=np.float64)
        hn = np.array(hn_all, dtype=np.float64)

        def fit_3d(X: np.ndarray, y: np.ndarray) -> List[float]:
            neg_mass = float(np.sum((1.0 - y) * hn))
            pos_mass = float(np.sum(y))
            pos_scale = float(np.clip(neg_mass / max(pos_mass * 1.65, 1.0), 0.65, 3.0))
            w = np.where(y >= 0.5, pos_scale, hn)
            w = w / max(float(np.mean(w)), 1e-6)

            def obj(p: np.ndarray) -> float:
                z = np.clip(X @ p[:3] + p[3], -20.0, 20.0)
                loss = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
                reg = 0.001 * float(np.sum(p[:3] ** 2)) + 0.0005 * float(p[3] ** 2)
                return float(np.mean(w * loss) + reg)

            res = minimize(
                obj,
                x0=np.array([4.0, 4.0, 0.8, -3.0], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(0.0, 10.0), (0.0, 10.0), (-2.0, 4.5), (-10.0, 2.0)],
            )
            return [float(v) for v in res.x]

        self.cal_a = fit_3d(Xa, ya)
        self.cal_b = fit_3d(Xb, yb)
        return self

    @staticmethod
    def _apply_cal(x: np.ndarray, params: List[float]) -> float:
        z = float(x[0] * params[0] + x[1] * params[1] + x[2] * params[2] + params[3])
        z = max(min(z, 20.0), -20.0)
        return float(1.0 / (1.0 + math.exp(-z)))

    def predict_one(self, text: str) -> Dict[str, object]:
        xa, xb, spans = self._raw_signals(text)
        pa = self._apply_cal(xa, self.cal_a)
        pb = self._apply_cal(xb, self.cal_b)
        return {
            "dim_a": pa,
            "dim_b": pb,
            "combined": combine_scores(pa, pb),
            "raw_pattern_a": float(xa[0]),
            "raw_pattern_b": float(xb[0]),
            "raw_llr_a": float(xa[1]),
            "raw_llr_b": float(xb[1]),
            "spans": spans,
        }

    def predict_batch(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pa, pb, pc = [], [], []
        for t in texts:
            out = self.predict_one(t)
            pa.append(out["dim_a"])
            pb.append(out["dim_b"])
            pc.append(out["combined"])
        return np.array(pa), np.array(pb), np.array(pc)

    def save(self, path: str | Path) -> int:
        payload = {
            "alpha": self.alpha,
            "min_topic_df": self.min_topic_df,
            "min_sign_agreement": self.min_sign_agreement,
            "llr_dim_a": {k: round(v, 4) for k, v in self.llr_dim_a.items()},
            "llr_dim_b": {k: round(v, 4) for k, v in self.llr_dim_b.items()},
            "cal_a": [round(v, 5) for v in self.cal_a],
            "cal_b": [round(v, 5) for v in self.cal_b],
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return p.stat().st_size

    @classmethod
    def load(cls, path: str | Path) -> "Scheme1PatternNgramModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        m = cls(
            alpha=data["alpha"],
            min_topic_df=data["min_topic_df"],
            min_sign_agreement=data["min_sign_agreement"],
        )
        m.llr_dim_a = data["llr_dim_a"]
        m.llr_dim_b = data["llr_dim_b"]
        m.cal_a = data["cal_a"]
        m.cal_b = data["cal_b"]
        return m
