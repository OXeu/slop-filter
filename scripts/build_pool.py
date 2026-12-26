#!/usr/bin/env python3
"""Stage 0: Build deduplicated mixed-domain pool with hard Leave-Source-Out OOD split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.corpus import DEFAULT_CACHE_DIR, DEFAULT_WORK_DIR, build_corpus_pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mixed-domain corpus pool with true OOD separation.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--annotate-train-val", type=int, default=20000)
    parser.add_argument("--annotate-ood", type=int, default=1600)
    parser.add_argument("--distill-limit", type=int, default=180000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = build_corpus_pool(
        cache_dir=args.cache_dir,
        work_dir=args.work_dir,
        annotate_train_val=args.annotate_train_val,
        annotate_ood=args.annotate_ood,
        distill_limit=args.distill_limit,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
