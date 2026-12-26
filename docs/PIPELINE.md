# Training & Release Pipeline

SlopFilter replaces brittle source-as-label heuristics and from-scratch hash models with a principled 3-stage distillation pipeline.

## Configuration (`.env` / `.env.local`)

Copy `.env.example` to `.env` or `.env.local` (both gitignored). Precedence is `os.environ > .env.local > .env`.

- `BASE_URL` (or `SLOP_LLM_BASE_URL`): OpenAI-compatible base URL (ending in `/v1`).
- `MODEL_API_KEY` (or `SLOP_LLM_API_KEY`): Bearer API key.
- `MODELS` (or `SLOP_LLM_MODELS` / `SLOP_LLM_MODEL`): comma-separated model IDs.
- Optional tuning: `SLOP_LLM_CONCURRENCY`, `SLOP_LLM_BATCH_SIZE`, `SLOP_LLM_TIMEOUT`, `SLOP_LLM_TEMPERATURE`, `SLOP_LLM_MAX_TOKENS`.

Logs and JSON summaries always redact `BASE_URL` (`<CONFIGURED>`) and `MODEL_API_KEY` (`<SET>`).

## Stage 0 — Unified Corpus & Leave-Source-Out OOD (`scripts/build_pool.py`)

- Pools real cached corpora from `data/raw_cache/` strictly for domain diversity — **source dataset name is never used as a label**.
- Holds out entire sources (`coig_segmentfault`, `raid`, `rasbt`, `contemporary_human`) as `ood`.
- Deduplicates OOD first, stripping any matching exact or prefix hashes from `train`/`val` to guarantee zero leakage.
- Outputs `work/pool.jsonl`, `work/to_annotate.jsonl`, and train-only `work/distill_unlabeled.jsonl`.

## Stage 1 — Cache-Friendly Multi-Model Annotation (`scripts/annotate.py`)

- Sends a strictly static, byte-identical few-shot bilingual `SYSTEM_PROMPT` to maximize KV prefix cache hit rate (80–90%+ when pinning a model with `--model`).
- Validates strict JSON schema (integer scores `0..3` for all 8 dims), retries malformed/missing items individually, and logs hard failures to `work/annotate_failures.jsonl` (never silently fills zeros).
- Tracks `prompt_tokens`, `cached_tokens`, `cache_hit_rate`, and `completion_tokens`.
- Supports `--benchmark-models` (scores all models in `MODELS` on `benchmarks/blind_gold.json`) and `--consensus-models` (averages 2+ models on gold splits).

## Stage 2 — Pretrained Multilingual Teacher (`scripts/train_teacher.py`)

- Fine-tunes `xlm-roberta-base` (or `--backbone BAAI/bge-m3`) on local GPU (ROCm/CUDA BF16/FP16).
- Fits per-dimension temperature scaling on `val` and evaluates on Leave-Source-Out `ood` + `benchmarks/blind_gold.json`.
- Infers calibrated float16 soft logits over `work/distill_unlabeled.jsonl` into `work/teacher_soft_labels.npz`.

## Stage 3 — Pruned Multilingual BERT Student (`scripts/train_student.py`)

- Prunes the `intfloat/multilingual-e5-small` SentencePiece Unigram vocabulary strictly on training texts (`~20K` active Chinese/English/symbol pieces, storing exact IEEE-754 `f32` Viterbi scores and whitespace-collapsed Metaspace `▁` pre-tokenization).
- Initializes the full 12-layer Post-LN BERT (`D=384, H=12, D_ff=1536`, `tanh-GELU`, mean pool, zero hand-crafted style features) with `token_type_embeddings[0]` pre-folded into `position_embeddings`.
- Distills on dense Teacher logits + gold consensus labels using differential learning rates (`6e-5` encoder / `3e-4` head), cross-lingual parallel pair consistency, real in-context clean+noise splicing, Hinton `T=1.5` KD + clamped logit MSE + probability consistency, BF16 AMP, and EMA tracking.
- Scores long texts with uniform overlapping 96-token short windows (`stride=48, max_windows=24`), max-pooling noise dimensions `0..3` and mean-pooling normal dimensions `4..7`.
- Fits regularized per-dim Platt scaling on `val`, exports self-contained INT8 **SFM** (`dist/model.sfm` & `dist/model.sfm.gz`), and emits strict FP32 `dist/parity_cases.{json,tsv}` for 4-runtime parity verification.

## Release Bundling (`scripts/build_release.py`)

Compiles `dist/slop_filter_wasm.wasm` with SIMD128, compresses `.wasm` and `.sfm` with gzip, copies `userscript/slop-filter.user.js`, and writes `dist/release/manifest.json` with SHA-256 checksums. Publish with:

```bash
gh release create v1.0.0 dist/release/* --title "SlopFilter v1.0.0"
```

## Dataset Backup & Restore (`scripts/sync_dataset.py`)

Large corpora and soft labels stay out of Git and can be backed up to a **private** Hugging Face Dataset repository using `HF_API_TOKEN` in `.env` (or `.env.local` / shell env):

```bash
# Upload annotated pool, unlabeled pool, calibrated Teacher logits, and optional raw JSONL cache
python scripts/sync_dataset.py push --repo <user>/slop-filter-dataset --private --include-raw-cache

# Restore and SHA-256 verify on another machine into work/ (and optionally data/raw_cache/)
python scripts/sync_dataset.py pull --repo <user>/slop-filter-dataset
python scripts/sync_dataset.py pull --repo <user>/slop-filter-dataset --include-raw-cache
```
