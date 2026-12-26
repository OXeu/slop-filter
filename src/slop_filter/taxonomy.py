"""Canonical 8-dimension orthogonal bilingual taxonomy (Single Source of Truth).

Separates low-signal/noise style signals (0..3) from normal human content genres (4..7).
Crucially, `ai_slop` captures hollow, trope-heavy, inflated *style* ONLY — NOT whether a
text happens to be drafted or polished by an AI assistant.

Dimension order `0..7` MUST match across:
- `src/slop_filter/` (corpus, annotate, teacher, student, distill, export, metrics)
- `rust-wasm/src/model.rs` & `lib.rs`
- `userscript/slop-filter.user.js`
- `web-demo/`
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

NUM_DIMS: int = 8

DIM_NAMES: Tuple[str, ...] = (
    # Group A: Low-signal / noise signals (0..3)
    "ai_slop",
    "promo_ad",
    "clickbait_hype",
    "skit_digest",
    # Group B: Normal human content genres (4..7)
    "tech_dev",
    "knowledge_qa",
    "factual_news",
    "human_social",
)

DIM_INDEX: Dict[str, int] = {name: i for i, name in enumerate(DIM_NAMES)}
NOISE_DIM_INDICES: Tuple[int, ...] = (0, 1, 2, 3)
NORMAL_DIM_INDICES: Tuple[int, ...] = (4, 5, 6, 7)

# Ordinal 0..3 LLM rubric score -> calibrated soft probability target
ORDINAL_TO_PROB: Tuple[float, float, float, float] = (0.0, 0.25, 0.70, 1.0)

DIM_LABELS_ZH: Dict[str, str] = {
    "ai_slop": "AI 腔 / 注水套话",
    "promo_ad": "营销推广 / 软文引流",
    "clickbait_hype": "标题党 / 情绪引战",
    "skit_digest": "段子剧场 / 搬运速报",
    "tech_dev": "技术工程 / 排错实践",
    "knowledge_qa": "知识科普 / 深度问答",
    "factual_news": "客观资讯 / 事实公告",
    "human_social": "真实讨论 / 生活体验",
}

DIM_LABELS_EN: Dict[str, str] = {
    "ai_slop": "AI Slop / Fluff",
    "promo_ad": "Promo / Soft Ad",
    "clickbait_hype": "Clickbait / Hype",
    "skit_digest": "Skit / Digest",
    "tech_dev": "Tech / Engineering",
    "knowledge_qa": "Knowledge / Q&A",
    "factual_news": "Factual News",
    "human_social": "Human / Social",
}

DIM_RUBRIC_ZH: Dict[str, str] = {
    "ai_slop": (
        "空洞宏大的 AI 味注水文风（高频“不是……而是……”升华排比、过度比喻、模板化鸡汤、"
        "无实质信息却强行总结/改写）。注意：只评文风是否空洞注水！客观准确的 AI 辅助技术文档、"
        "排错步骤、百科说明或正常新闻一律评 0。"
    ),
    "promo_ad": (
        "商业推广、带货种草、课程售卖、Affiliate 返佣、软文广告、私域/公众号/群聊引流、"
        "“评论区扣1领取”等营销意图。正常个人客观评测且无导流/推销意图的评 0。"
    ),
    "clickbait_hype": (
        "标题党、震惊体、贩卖焦虑（“不学就淘汰/转行”）、夸张情绪煽动、无实据传言悬念、"
        "刻意挑起对立或强行引导互动站队。"
    ),
    "skit_digest": (
        "模板化职场/生活段子剧场（一声一行的对话演戏、LinkedIn bro-etry 鸡汤故事），"
        "或拼盘式搬运资讯速报/更新日志压缩包（缺乏作者原创验证或一手思考）。"
    ),
    "tech_dev": (
        "软件工程、代码实现、Bug 排错日志、系统调优、架构讨论、开源 Issue/PR、科研工具实践。"
    ),
    "knowledge_qa": (
        "知识科普、概念原理解析、百科词条、理性严谨的深度问答或方法论教程。"
    ),
    "factual_news": (
        "克制客观的新闻报道、事实陈述、官方公告、版本发布说明（不含煽动/夸张评价）。"
    ),
    "human_social": (
        "自然真实的日常碎碎念、情绪吐槽、生活记录、无引流消费体验评测、普通人与人之间的观点交流。"
    ),
}

# Weights in [-1.0, +1.0]: >0 filters/blocks, 0 ignores, <0 protects/dampens risk
DEFAULT_WEIGHTS: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, -0.35, -0.25, 0.0, 0.0)

POLICY_PRESETS: Dict[str, Dict[str, object]] = {
    "balanced": {
        "label_zh": "均衡去噪（默认）",
        "weights": [1.0, 1.0, 1.0, 1.0, -0.35, -0.25, 0.0, 0.0],
    },
    "geek": {
        "label_zh": "极客阅读",
        "weights": [1.0, 1.0, 1.0, 0.6, -0.60, -0.40, -0.30, 0.0],
    },
    "signal_only": {
        "label_zh": "只看干货",
        "weights": [1.0, 1.0, 1.0, 1.0, -0.50, -0.40, -0.30, 0.75],
    },
    "ads_bait_only": {
        "label_zh": "只去广告/标题党",
        "weights": [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "observe": {
        "label_zh": "仅标签观察",
        "weights": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
}


def compute_policy_score(
    scores: Sequence[float],
    weights: Sequence[float] = DEFAULT_WEIGHTS,
) -> float:
    """Combine 8-dim probabilities with signed user preference weights into [0, 1].

    Mirrored identically in Userscript JS and Web Demo JS.
    """
    risk_max = 0.0
    one_minus_prod = 1.0
    prot_max = 0.0
    for s_raw, w_raw in zip(scores, weights):
        s = min(max(float(s_raw), 0.0), 1.0)
        w = min(max(float(w_raw), -1.0), 1.0)
        if w > 0.0:
            p = min(max(w * s, 0.0), 1.0)
            if p > risk_max:
                risk_max = p
            one_minus_prod *= 1.0 - p
        elif w < 0.0:
            pr = min(max(-w * s, 0.0), 1.0)
            if pr > prot_max:
                prot_max = pr
    raw_risk = 0.5 * risk_max + 0.5 * (1.0 - one_minus_prod)
    eff = raw_risk * (1.0 - 0.55 * prot_max)
    return min(max(eff, 0.0), 1.0)


def top_k_dims(scores: Sequence[float], k: int = 2) -> List[Tuple[str, float]]:
    order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:k]
    return [(DIM_NAMES[i], float(scores[i])) for i in order]
