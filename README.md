# SlopFilter

Local, offline-first **8-dimension bilingual (Chinese/English) text classifier & preference filter** built for X, V2EX, Weibo, Zhihu, and Hacker News.

Built artifacts (`.sfm`, `.wasm`, compiled release bundles) are **never committed to Git** — they are generated into `dist/` and published via **GitHub Releases**.

## End-User Installation

1. Install Tampermonkey (or Violentmonkey).
2. Install [`slop-filter.user.js`](https://github.com/OXeu/slop-filter/releases/latest/download/slop-filter.user.js) (~46 KB clean source, no embedded Base64 binaries).
3. On first visit to a matched site, the userscript downloads `manifest.json`, `model.sfm.gz`, and `slop_filter_wasm.wasm.gz` from the latest GitHub Release, verifies SHA-256, and caches them locally across all matched sites using chunked `GM_setValue`. If a site's CSP blocks WASM, it transparently falls back to a bit-aligned Pure-JS engine.

## Orthogonal 8-Dimension Taxonomy

| Group | ID | Label |
| --- | --- | --- |
| Noise (0–3) | `ai_slop` | AI 腔 / 注水套话（仅评空洞文风，正常 AI 润色的干货评 0） |
| Noise (0–3) | `promo_ad` | 营销推广 / 软文引流 |
| Noise (0–3) | `clickbait_hype` | 标题党 / 情绪引战 |
| Noise (0–3) | `skit_digest` | 段子剧场 / 搬运速报 |
| Normal (4–7) | `tech_dev` | 技术工程 / 排错实践 |
| Normal (4–7) | `knowledge_qa` | 知识科普 / 深度问答 |
| Normal (4–7) | `factual_news` | 客观资讯 / 事实公告 |
| Normal (4–7) | `human_social` | 真实讨论 / 生活体验 |

## Developer Quickstart

See [docs/PIPELINE.md](docs/PIPELINE.md) for the full 3-stage distillation pipeline (`Leave-Source-Out OOD` → OpenAI-compatible 8-dim annotation → pretrained multilingual Teacher → 12-layer multilingual BERT Student).

```bash
# 1. Configure your OpenAI-compatible endpoint in .env (gitignored)
cp .env.example .env

# 2. Build unified corpus pool with strict Leave-Source-Out OOD isolation
python scripts/build_pool.py

# 3. Benchmark configured models on benchmarks/blind_gold.json, then annotate
python scripts/annotate.py --benchmark-models
python scripts/annotate.py --model 0 --limit 200

# 4. Train Teacher on GPU & generate soft labels
python scripts/train_teacher.py --backbone xlm-roberta-base

# 5. Distill compact INT8 SFM Student & export dist/model.sfm
python scripts/train_student.py

# 6. Build WASM SIMD128 & package release bundle in dist/release/
python scripts/build_release.py --version 1.0.0
```

## Verification

```bash
pytest -v
cd rust-wasm && cargo test && bash build_wasm.sh
node --check userscript/slop-filter.user.js web-demo/app.js web-demo/inference-worker.js
node web-demo/test_wasm_bun.mjs
node userscript/test_userscript_parity.mjs
```

## Repository Layout

```text
src/slop_filter/    # Pure Python package (taxonomy, config, corpus, annotate, teacher, student, distill, export)
rust-wasm/          # Zero-dependency Rust/WASM SIMD128 inference engine (SFM)
userscript/         # Lightweight source userscript + headless parity/cache test
web-demo/           # Local demo UI reading dist/ artifacts
benchmarks/         # Compact human blind-gold benchmark (20 bilingual cases)
scripts/            # CLI entrypoints for each pipeline stage & release bundling
tests/              # Automated unit & GPU smoke tests
.github/workflows/  # CI verification & GitHub Release automation
```
