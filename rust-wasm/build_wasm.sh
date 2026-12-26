#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$ROOT_DIR/dist"

mkdir -p "$OUT_DIR"

RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --manifest-path "$SCRIPT_DIR/Cargo.toml" \
  --release --lib --target wasm32-unknown-unknown

cp "$SCRIPT_DIR/target/wasm32-unknown-unknown/release/slop_filter_wasm.wasm" \
  "$OUT_DIR/slop_filter_wasm.wasm"

echo "Built $OUT_DIR/slop_filter_wasm.wasm ($(wc -c < "$OUT_DIR/slop_filter_wasm.wasm") bytes)"
