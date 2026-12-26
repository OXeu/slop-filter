#!/usr/bin/env python3
"""Package release deliverables into `dist/release/` (never committed to Git).

Outputs:
  dist/release/slop-filter.user.js
  dist/release/slop_filter_wasm.wasm.gz
  dist/release/model.sfm.gz      (if dist/model.sfm exists)
  dist/release/manifest.json     (version, sha256, byte sizes, dim schema)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.taxonomy import DIM_NAMES, NUM_DIMS


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GitHub Release bundle in dist/release/.")
    parser.add_argument("--version", type=str, default="1.0.0")
    parser.add_argument("--skip-wasm-build", action="store_true")
    parser.add_argument("--model", type=Path, default=ROOT / "dist" / "model.sfm")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist" / "release")
    args = parser.parse_args()

    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_wasm_build:
        build_sh = ROOT / "rust-wasm" / "build_wasm.sh"
        subprocess.run(["bash", str(build_sh)], check=True)

    wasm_path = dist_dir / "slop_filter_wasm.wasm"
    if not wasm_path.is_file():
        raise FileNotFoundError(f"WASM binary missing: {wasm_path}")

    wasm_raw = wasm_path.read_bytes()
    wasm_gz = gzip.compress(wasm_raw, compresslevel=9)
    (args.out_dir / "slop_filter_wasm.wasm.gz").write_bytes(wasm_gz)

    userscript_src = ROOT / "userscript" / "slop-filter.user.js"
    userscript_dst = args.out_dir / "slop-filter.user.js"
    shutil.copy2(userscript_src, userscript_dst)
    us_raw = userscript_dst.read_bytes()

    manifest: dict[str, object] = {
        "name": "slop-filter",
        "version": args.version,
        "format_version": 2,
        "num_dims": NUM_DIMS,
        "dims": list(DIM_NAMES),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wasm": {
            "file": "slop_filter_wasm.wasm.gz",
            "gz_bytes": len(wasm_gz),
            "raw_bytes": len(wasm_raw),
            "gz_sha256": _sha256(wasm_gz),
            "raw_sha256": _sha256(wasm_raw),
        },
        "userscript": {
            "file": "slop-filter.user.js",
            "bytes": len(us_raw),
            "sha256": _sha256(us_raw),
        },
    }

    if args.model.is_file():
        model_raw = args.model.read_bytes()
        model_gz = gzip.compress(model_raw, compresslevel=9)
        (args.out_dir / "model.sfm.gz").write_bytes(model_gz)
        manifest["model"] = {
            "file": "model.sfm.gz",
            "gz_bytes": len(model_gz),
            "raw_bytes": len(model_raw),
            "gz_sha256": _sha256(model_gz),
            "raw_sha256": _sha256(model_raw),
        }
    else:
        print(f"[warn] Model not found at {args.model}; manifest built without model entry.")

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Release bundle written to {args.out_dir}")
    print(f"  slop-filter.user.js       : {len(us_raw)/1024:.2f} KB")
    print(f"  slop_filter_wasm.wasm.gz  : {len(wasm_gz)/1024:.2f} KB (raw {len(wasm_raw)/1024:.2f} KB)")
    if "model" in manifest:
        m = manifest["model"]
        assert isinstance(m, dict)
        print(f"  model.sfm.gz              : {int(m['gz_bytes'])/1024:.2f} KB (raw {int(m['raw_bytes'])/1024:.2f} KB)")
    print(f"  manifest.json             : {manifest_path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
