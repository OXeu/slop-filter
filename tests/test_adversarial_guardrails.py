"""Deterministic anti-shortcut, anti-leakage, and perturbation-invariance guardrails.

CRITICAL: These tests NEVER write to `dist/model.sfm` or any sibling-owned pipeline file.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.annotate import SYSTEM_PROMPT
from slop_filter.distill import apply_cal_and_gate, predict_student_logits
from slop_filter.export import load_sfm_bytes
from slop_filter.preprocess import extract_compact_style_features
from slop_filter.student import BertStudentConfig
from slop_filter.taxonomy import compute_policy_score

ADV_BENCH = ROOT / "benchmarks" / "adversarial_unseen.json"
BLIND_GOLD = ROOT / "benchmarks" / "blind_gold.json"


def _find_overlaps(text: str, haystack: str, window: int = 12) -> list[str]:
    hits = []
    if len(text) < window:
        return hits
    for i in range(len(text) - window + 1):
        sub = text[i : i + window]
        if sub.strip() and sub in haystack:
            hits.append(sub)
    return hits


def test_adversarial_unseen_has_zero_prompt_or_blind_gold_overlap():
    """Our unseen red-team benchmark must stay completely disjoint from SYSTEM_PROMPT & blind_gold."""
    adv = json.loads(ADV_BENCH.read_text(encoding="utf-8"))
    blind_texts = "\n".join(str(it["text"]) for it in json.loads(BLIND_GOLD.read_text(encoding="utf-8")))

    assert len(adv["hard_negatives"]) >= 24
    assert len(adv["hard_positives"]) >= 20
    assert len(adv["minimal_pairs"]) >= 10

    leaks = []
    for it in adv["hard_negatives"] + adv["hard_positives"]:
        txt = str(it["text"])
        if _find_overlaps(txt, SYSTEM_PROMPT, 12):
            leaks.append(("prompt", it["name"]))
        if _find_overlaps(txt, blind_texts, 12):
            leaks.append(("blind_gold", it["name"]))
    for mp in adv["minimal_pairs"]:
        for side in ("clean_text", "noise_text"):
            txt = str(mp[side])
            if _find_overlaps(txt, SYSTEM_PROMPT, 12):
                leaks.append(("prompt", f"{mp['name']}:{side}"))
            if _find_overlaps(txt, blind_texts, 12):
                leaks.append(("blind_gold", f"{mp['name']}:{side}"))
    assert not leaks, f"Found leakage in adversarial_unseen.json: {leaks}"


def test_blind_gold_vs_system_prompt_leakage_detector():
    """Flags any >=12-char overlap between benchmarks/blind_gold.json and SYSTEM_PROMPT."""
    items = json.loads(BLIND_GOLD.read_text(encoding="utf-8"))
    leaked = []
    for it in items:
        ov = _find_overlaps(str(it["text"]), SYSTEM_PROMPT, window=12)
        if ov:
            leaked.append((it["name"], ov[0]))
    assert not leaked, f"blind_gold.json leaks into SYSTEM_PROMPT ({len(leaked)}/20 cases): {leaked}"


def test_style_feature_continuity_under_single_edit():
    """Single benign formatting edits must not cause cliff jumps (>0.25) in style features."""
    # 1. Adding 1 blank line (2 -> 3 short paragraphs) triggers f_one_sent_para ramp
    two_para = "今天把数据库连接池参数调整了一下。\n\n压测下延迟稳定在十二毫秒左右。"
    three_para = two_para + "\n\n顺便清理了两个过期索引。"
    delta_para = abs(extract_compact_style_features(three_para)[7] - extract_compact_style_features(two_para)[7])

    # 2. Adding a second '!' on a numbered technical list triggers f_list_hook 0.0 -> 1.0 cliff!
    one_excl = "排查步骤如下：\n1. 检查端口监听状态\n2. 查看错误日志尾部！"
    two_excl = one_excl + "！"
    delta_list = abs(extract_compact_style_features(two_excl)[8] - extract_compact_style_features(one_excl)[8])

    assert delta_list <= 0.25, f"f_list_hook cliff jump on +1 '!': {extract_compact_style_features(one_excl)[8]} -> {extract_compact_style_features(two_excl)[8]}"
    assert delta_para <= 0.25, f"f_one_sent_para cliff jump on +1 paragraph: delta={delta_para:.4f}"


def test_ev_gate_disabled_by_default_preserves_short_spam():
    """Default student config must keep use_ev_gate disabled so short confident spam isn't suppressed."""
    cfg = BertStudentConfig()
    assert cfg.use_ev_gate is False
    logits = np.full((1, 8), 4.0, dtype=np.float32)
    lens = np.array([7.0], dtype=np.float32)
    probs = apply_cal_and_gate(
        logits,
        lens,
        np.ones(8, dtype=np.float32),
        np.zeros(8, dtype=np.float32),
        use_ev_gate=cfg.use_ev_gate,
    )
    assert float(probs[0, 0]) >= 0.95, f"Short 7-tok confident spam suppressed to {probs[0, 0]:.4f}"


def test_live_student_if_real_trained_model_present():
    """Run core perturbation & minimal-pair assertions when a real trained dist/model.sfm exists."""
    import torch

    sfm_path = ROOT / "dist" / "model.sfm"
    if not sfm_path.is_file():
        pytest.skip("dist/model.sfm does not exist yet")
    try:
        model, vocab = load_sfm_bytes(sfm_path.read_bytes())
    except ValueError as exc:
        pytest.skip(f"dist/model.sfm is stale/incompatible with current export.py: {exc}")
    if vocab.vocab_size < 1000:
        pytest.skip(f"dist/model.sfm is only a toy smoke artifact (vocab_size={vocab.vocab_size})")

    dev = torch.device("cpu")
    model.to(dev)
    scale = model.cal_scale.detach().cpu().numpy()
    bias = model.cal_bias.detach().cpu().numpy()
    adv = json.loads(ADV_BENCH.read_text(encoding="utf-8"))

    def score_texts(txts: list[str]) -> np.ndarray:
        lg, lens = predict_student_logits(model, vocab, txts, dev, batch_size=64, max_tokens=model.cfg.max_tokens)
        return apply_cal_and_gate(lg, lens, scale, bias, use_ev_gate=model.cfg.use_ev_gate)

    # 1. Single period/newline perturbation stability
    all_txts = [str(it["text"]) for it in adv["hard_negatives"] + adv["hard_positives"]]
    base = score_texts(all_txts)
    pert_period = [t + ("。" if any("\u4e00" <= c <= "\u9fff" for c in t) else ".") for t in all_txts]
    p_per = score_texts(pert_period)
    max_per_delta = float(np.abs(p_per - base).max())
    assert max_per_delta <= 0.25, f"Live Student unstable under +1 trailing period: max_delta={max_per_delta:.4f}"

    # 2. Minimal pair separation
    clean = [str(mp["clean_text"]) for mp in adv["minimal_pairs"]]
    noise = [str(mp["noise_text"]) for mp in adv["minimal_pairs"]]
    pc = score_texts(clean)
    pn = score_texts(noise)
    failed = []
    for i, mp in enumerate(adv["minimal_pairs"]):
        sc = compute_policy_score(pc[i])
        sn = compute_policy_score(pn[i])
        if not (sc < 0.45 and sn >= 0.55 and sn - sc >= 0.35):
            failed.append((mp["name"], round(sc, 3), round(sn, 3)))
    assert len(failed) <= 2, f"Live Student failed {len(failed)}/{len(adv['minimal_pairs'])} minimal pairs: {failed}"
