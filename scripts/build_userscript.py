"""Build the self-contained single-file Tampermonkey userscript (`userscript/slop-filter.user.js`).

Embeds gzipped Base64 `artifacts/slop_filter_wasm.wasm` + `artifacts/scheme3_transformer.sfm`
directly inside `userscript/template.user.js` -> zero external network calls, zero CORS issues!
"""

from __future__ import annotations

import base64
import gzip
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    wasm_path = ROOT / "artifacts" / "slop_filter_wasm.wasm"
    sfm_path = ROOT / "artifacts" / "scheme3_transformer.sfm"
    tpl_path = ROOT / "userscript" / "template.user.js"
    out_path = ROOT / "userscript" / "slop-filter.user.js"

    wasm_raw = wasm_path.read_bytes()
    sfm_raw = sfm_path.read_bytes()
    wasm_b64 = base64.b64encode(gzip.compress(wasm_raw, compresslevel=9)).decode("ascii")
    sfm_b64 = base64.b64encode(gzip.compress(sfm_raw, compresslevel=9)).decode("ascii")

    tpl = tpl_path.read_text(encoding="utf-8")
    assert "__WASM_GZ_B64__" in tpl and "__SFM_GZ_B64__" in tpl
    built = tpl.replace("__WASM_GZ_B64__", wasm_b64).replace("__SFM_GZ_B64__", sfm_b64)
    out_path.write_text(built, encoding="utf-8")

    print(f"Built self-contained userscript: {out_path}")
    print(f"  Raw WASM + SFM : {(len(wasm_raw) + len(sfm_raw))/1024:.2f} KB ({len(wasm_raw)/1024:.2f} + {len(sfm_raw)/1024:.2f})")
    print(f"  Gzip+B64 payloads: {(len(wasm_b64) + len(sfm_b64))/1024:.2f} KB ({len(wasm_b64)/1024:.2f} + {len(sfm_b64)/1024:.2f})")
    print(f"  Final .user.js size: {out_path.stat().st_size / 1024:.2f} KB")


if __name__ == "__main__":
    main()
