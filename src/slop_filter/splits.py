"""Anti-leakage dataset loading, near-duplicate detection, and strict OOD splitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple


@dataclass
class Sample:
    id: str
    text: str
    lang: str
    topic: str
    author_cluster: str
    style_family: str
    template_group: str
    dim_a: float
    dim_b: float
    is_hard_negative: bool
    split: str


def load_jsonl(path: str | Path) -> List[Sample]:
    samples: List[Sample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            samples.append(
                Sample(
                    id=row["id"],
                    text=row["text"],
                    lang=row["lang"],
                    topic=row["topic"],
                    author_cluster=row["author_cluster"],
                    style_family=row["style_family"],
                    template_group=row["template_group"],
                    dim_a=float(row["dim_a"]),
                    dim_b=float(row["dim_b"]),
                    is_hard_negative=bool(row.get("is_hard_negative", False)),
                    split=row["split"],
                )
            )
    return samples


def char_shingles(text: str, k: int = 5) -> Set[str]:
    clean = "".join(text.lower().split())
    if len(clean) < k:
        return {clean}
    return {clean[i : i + k] for i in range(len(clean) - k + 1)}


def verify_no_leakage(samples: Sequence[Sample]) -> Dict[str, object]:
    """Audit split hygiene: topic overlap, template overlap, and exact duplicate leakage."""
    by_split: Dict[str, List[Sample]] = {}
    for s in samples:
        by_split.setdefault(s.split, []).append(s)

    train = by_split.get("train", [])
    val_id = by_split.get("val_id", [])
    test_ood = by_split.get("test_ood", [])
    test_hard = by_split.get("test_hard_neg", [])

    train_topics = {s.topic for s in train}
    ood_topics = {s.topic for s in test_ood}
    topic_overlap = sorted(train_topics & ood_topics)

    train_templates = {s.template_group for s in train if s.template_group != "none"}
    val_templates = {s.template_group for s in val_id if s.template_group != "none"}
    ood_templates = {s.template_group for s in test_ood if s.template_group != "none"}

    train_texts = {s.text.strip() for s in train}
    exact_leak_val = sum(1 for s in val_id if s.text.strip() in train_texts)
    exact_leak_ood = sum(1 for s in test_ood if s.text.strip() in train_texts)
    exact_leak_hard = sum(1 for s in test_hard if s.text.strip() in train_texts)

    # Check topic-label balance AND layout-shortcut balance (blank lines / length) in train
    topic_means: Dict[str, Tuple[float, float]] = {}
    for t in sorted(train_topics):
        ts = [s for s in train if s.topic == t]
        topic_means[t] = (
            round(sum(s.dim_a for s in ts) / len(ts), 3),
            round(sum(s.dim_b for s in ts) / len(ts), 3),
        )

    clean_tr = [s for s in train if s.dim_a <= 0.2 and s.dim_b <= 0.2]
    slop_tr = [s for s in train if s.dim_a >= 0.6 or s.dim_b >= 0.6]
    layout_audit = {
        "clean_blank_line_rate": round(sum(1 for s in clean_tr if "\n\n" in s.text) / max(len(clean_tr), 1), 3),
        "slop_blank_line_rate": round(sum(1 for s in slop_tr if "\n\n" in s.text) / max(len(slop_tr), 1), 3),
        "clean_mean_len": round(sum(len(s.text) for s in clean_tr) / max(len(clean_tr), 1), 1),
        "slop_mean_len": round(sum(len(s.text) for s in slop_tr) / max(len(slop_tr), 1), 1),
    }

    return {
        "counts": {k: len(v) for k, v in by_split.items()},
        "train_vs_ood_topic_overlap": topic_overlap,
        "train_vs_val_template_overlap_count": len(train_templates & val_templates),
        "train_vs_ood_template_overlap_count": len(train_templates & ood_templates),
        "exact_text_leaks": {
            "val_id": exact_leak_val,
            "test_ood": exact_leak_ood,
            "test_hard_neg": exact_leak_hard,
        },
        "train_layout_shortcut_audit": layout_audit,
        "train_topic_label_means_ab": topic_means,
    }
