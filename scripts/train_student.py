#!/usr/bin/env python3
"""Stage 3: Distill Teacher soft labels + gold labels into pretrained 12L BERT SFM Student."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.distill import train_and_distill_student
from slop_filter.student import DEFAULT_KEEP_LAYERS, DEFAULT_STUDENT_BACKBONE
from slop_filter.unigram import (
    DEFAULT_MAX_WINDOWS,
    DEFAULT_VOCAB_SIZE,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STRIDE,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill and export compact BERT SFM Student model.")
    parser.add_argument("--annotated", type=Path, default=ROOT / "work" / "annotated.jsonl")
    parser.add_argument("--unlabeled", type=Path, default=ROOT / "work" / "distill_unlabeled.jsonl")
    parser.add_argument("--soft-labels", type=Path, default=ROOT / "work" / "teacher_soft_labels.npz")
    parser.add_argument("--gold-teacher-logits", type=Path, default=ROOT / "work" / "teacher_train_logits.npz")
    parser.add_argument("--out-sfm", type=Path, default=ROOT / "dist" / "model.sfm")
    parser.add_argument("--parity-out", type=Path, default=ROOT / "dist" / "parity_cases.json")
    parser.add_argument("--backbone", type=str, default=DEFAULT_STUDENT_BACKBONE)
    parser.add_argument("--keep-layers", type=str, default=",".join(str(x) for x in DEFAULT_KEEP_LAYERS))
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--window-stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    parser.add_argument("--max-windows", type=int, default=DEFAULT_MAX_WINDOWS)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--token-dropout", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ev-gate", action="store_true", help="Enable soft short-text gate on noise dims (default off).")
    args = parser.parse_args()

    keep_layers = [int(x.strip()) for x in args.keep_layers.split(",") if x.strip()]
    report = train_and_distill_student(
        annotated_path=args.annotated,
        unlabeled_path=args.unlabeled,
        soft_labels_path=args.soft_labels,
        out_sfm_path=args.out_sfm,
        parity_out_path=args.parity_out,
        gold_teacher_logits_path=args.gold_teacher_logits,
        backbone=args.backbone,
        keep_layers=keep_layers,
        vocab_size=args.vocab_size,
        window_size=args.window_size,
        window_stride=args.window_stride,
        max_windows=args.max_windows,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        token_dropout=args.token_dropout,
        seed=args.seed,
        use_ev_gate=args.ev_gate,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
