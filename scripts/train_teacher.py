#!/usr/bin/env python3
"""Stage 2: Fine-tune pretrained multilingual Teacher on local GPU & soft-label unlabeled pool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.teacher import DEFAULT_BACKBONE, train_teacher


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune pretrained Teacher and generate soft labels.")
    parser.add_argument("--annotated", type=Path, default=ROOT / "work" / "annotated.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "work" / "teacher")
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--unlabeled", type=Path, default=ROOT / "work" / "distill_unlabeled.jsonl")
    parser.add_argument("--train-logits-out", type=Path, default=None)
    parser.add_argument("--soft-labels-out", type=Path, default=ROOT / "work" / "teacher_soft_labels.npz")
    parser.add_argument("--short-slice-prob", type=float, default=0.25)
    parser.add_argument("--skip-soft-labels", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = train_teacher(
        annotated_path=args.annotated,
        out_dir=args.out_dir,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        max_length=args.max_length,
        short_slice_prob=args.short_slice_prob,
        seed=args.seed,
        train_logits_out=args.train_logits_out,
        unlabeled_path=None if args.skip_soft_labels else args.unlabeled,
        soft_labels_out=None if args.skip_soft_labels else args.soft_labels_out,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
