#!/usr/bin/env python3
"""Stage 1: Run cache-friendly multi-model 8-dim LLM annotation via `.env` / env vars.

Supports `BASE_URL`, `MODEL_API_KEY`, `MODELS` (or `SLOP_LLM_*` aliases).
Never reads `DEEPSEEK_API_KEY`, and never prints secrets or base URLs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.annotate import (
    benchmark_models_on_blind_gold,
    run_annotation,
    run_consensus_annotation,
    summarize_annotations,
)
from slop_filter.config import ConfigError, load_llm_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate corpus pool with 8-dim LLM rubric.")
    parser.add_argument("--input", type=Path, default=ROOT / "work" / "to_annotate.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "work" / "annotated.jsonl")
    parser.add_argument("--failures", type=Path, default=ROOT / "work" / "annotate_failures.jsonl")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit rows (e.g. --limit 200 for pilot QA).")
    parser.add_argument("--model", type=str, default=None, help="Pin primary model by index or ID (maximizes KV cache).")
    parser.add_argument(
        "--fallback-models",
        type=str,
        default=None,
        help="Optional comma-separated healthy model indices/IDs allowed for retry failover.",
    )
    parser.add_argument("--round-robin", action="store_true", help="Rotate across configured MODELS per batch.")
    parser.add_argument("--splits", type=str, default=None, help="Optional comma-separated split filter (e.g. val,ood).")
    parser.add_argument(
        "--consensus-models",
        type=str,
        default=None,
        help="Comma-separated model indices/IDs (2+) to average into gold consensus labels.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate config & counts without calling API.")
    parser.add_argument("--stats", action="store_true", help="Print label distribution summary for --output.")
    parser.add_argument(
        "--benchmark-models",
        action="store_true",
        help="Benchmark every model in MODELS against benchmarks/blind_gold.json.",
    )
    args = parser.parse_args()

    if args.stats:
        print(json.dumps(summarize_annotations(args.output), ensure_ascii=False, indent=2))
        return

    try:
        cfg = load_llm_config(env_file=args.env_file)
    except ConfigError as exc:
        print(f"Configuration error:\n{exc}", file=sys.stderr)
        sys.exit(2)

    if args.benchmark_models:
        report = benchmark_models_on_blind_gold(
            cfg=cfg,
            benchmark_path=ROOT / "benchmarks" / "blind_gold.json",
            out_path=ROOT / "work" / "model_benchmark.json",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    splits_filter = [s.strip() for s in args.splits.split(",") if s.strip()] if args.splits else None

    if args.consensus_models:
        sels = [s.strip() for s in args.consensus_models.split(",") if s.strip()]
        summary = run_consensus_annotation(
            cfg=cfg,
            input_path=args.input,
            output_path=args.output,
            failures_path=args.failures,
            model_selectors=sels,
            work_dir=ROOT / "work",
            splits_filter=splits_filter,
            limit=args.limit,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    fallback_models = (
        [s.strip() for s in args.fallback_models.split(",") if s.strip()]
        if args.fallback_models
        else None
    )
    summary = run_annotation(
        cfg=cfg,
        input_path=args.input,
        output_path=args.output,
        failures_path=args.failures,
        limit=args.limit,
        dry_run=args.dry_run,
        pinned_model=args.model,
        fallback_models=fallback_models,
        round_robin=args.round_robin,
        splits_filter=splits_filter,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
