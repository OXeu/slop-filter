#!/usr/bin/env python3
"""Push/pull SlopFilter training datasets to/from a Hugging Face Dataset repo.

Reads `HF_API_TOKEN` (or `HF_TOKEN`) and optional `HF_DATASET_REPO` from
`os.environ > .env.local > .env`. NEVER prints raw tokens.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.config import DEFAULT_ENV_FILES, parse_dotenv
from slop_filter.taxonomy import DIM_NAMES, NUM_DIMS


def _load_merged_env(
    env_files: Tuple[Path, ...] = DEFAULT_ENV_FILES,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    merged: Dict[str, str] = {}
    for path in env_files:
        merged.update(parse_dotenv(path))
    env_map = os.environ if environ is None else environ
    for k, v in env_map.items():
        if v is not None:
            merged[k] = v
    return merged


def load_hf_token(
    env_files: Tuple[Path, ...] = DEFAULT_ENV_FILES,
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve HF token with precedence os.environ > .env.local > .env."""
    merged = _load_merged_env(env_files=env_files, environ=environ)
    for key in ("HF_API_TOKEN", "HF_TOKEN"):
        val = merged.get(key, "").strip()
        if val and "replace-with-" not in val.lower():
            return val
    raise RuntimeError(
        "Missing HF_API_TOKEN (or HF_TOKEN). Set it in `.env`, `.env.local`, or shell environment."
    )


def resolve_repo_id(
    explicit_repo: Optional[str],
    api: Any,
    env_files: Tuple[Path, ...] = DEFAULT_ENV_FILES,
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    if explicit_repo and explicit_repo.strip():
        return explicit_repo.strip()
    merged = _load_merged_env(env_files=env_files, environ=environ)
    env_repo = merged.get("HF_DATASET_REPO", "").strip()
    if env_repo and "your-username/" not in env_repo.lower():
        return env_repo
    username = api.whoami().get("name")
    if not username:
        raise RuntimeError("Could not determine Hugging Face username from token.")
    return f"{username}/slop-filter-dataset"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _gzip_file(src: Path, dst: Path) -> Tuple[int, str, int, str]:
    raw_h = hashlib.sha256()
    raw_bytes = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin, dst.open("wb") as fout_raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fout_raw, compresslevel=6, mtime=0) as fg:
            for chunk in iter(lambda: fin.read(1024 * 1024), b""):
                raw_h.update(chunk)
                raw_bytes += len(chunk)
                fg.write(chunk)
    return raw_bytes, raw_h.hexdigest(), dst.stat().st_size, _sha256_file(dst)


def _gunzip_file(src: Path, dst: Path) -> Tuple[int, str]:
    raw_h = hashlib.sha256()
    raw_bytes = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rb") as fin, dst.open("wb") as fout:
        for chunk in iter(lambda: fin.read(1024 * 1024), b""):
            raw_h.update(chunk)
            raw_bytes += len(chunk)
            fout.write(chunk)
    return raw_bytes, raw_h.hexdigest()


def _count_annotated_splits(path: Path) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sp = str(json.loads(line).get("split", "unknown"))
            counts[sp] += 1
    out = dict(sorted(counts.items()))
    out["total"] = sum(counts.values())
    return out


def _count_lines(path: Path) -> int:
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _inspect_npz(path: Path) -> Dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    logits = data["logits"]
    return {
        "rows": int(logits.shape[0]),
        "dims": int(logits.shape[1]) if logits.ndim > 1 else 0,
        "dtype": str(logits.dtype),
    }


def _build_raw_cache_tar(raw_dir: Path, dst: Path) -> Tuple[int, int, str]:
    jsonl_files = sorted(p for p in raw_dir.glob("*.jsonl") if p.is_file())
    if not jsonl_files:
        raise FileNotFoundError(f"No *.jsonl files found in {raw_dir}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as fout_raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fout_raw, compresslevel=6, mtime=0) as fg:
            with tarfile.open(fileobj=fg, mode="w") as tf:
                for p in jsonl_files:
                    tf.add(p, arcname=p.name, recursive=False)
    return len(jsonl_files), dst.stat().st_size, _sha256_file(dst)


def _safe_extract_tar(src: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = dst_dir.resolve()
    extracted = 0
    with tarfile.open(src, mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or not member.isfile():
                raise ValueError(f"Unsafe tar entry rejected: {member.name}")
            target = (dst_dir / member.name).resolve()
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise ValueError(f"Unsafe tar path rejected: {member.name}")
            if target.parent != resolved_root and resolved_root not in target.parents:
                raise ValueError(f"Tar path escapes target directory: {member.name}")
            fin = tf.extractfile(member)
            if fin is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with fin, target.open("wb") as fout:
                shutil.copyfileobj(fin, fout)
            extracted += 1
    return extracted


def _build_dataset_card(repo_id: str, manifest: Dict[str, Any]) -> str:
    ann_splits = manifest["files"]["annotated"]["splits"]
    unl_rows = manifest["files"]["unlabeled"]["rows"]
    tr_meta = manifest["files"]["train_logits"]
    sl_meta = manifest["files"]["soft_labels"]
    raw_meta = manifest["files"].get("raw_cache")
    dims_list = ", ".join(f"`{d}`" for d in manifest["dims"])

    lines = [
        "---",
        "language:",
        "- zh",
        "- en",
        "task_categories:",
        "- text-classification",
        "tags:",
        "- slop-filter",
        "- multilabel",
        "- bilingual",
        "pretty_name: SlopFilter Bilingual 8-Dim Dataset",
        "---",
        "",
        "# SlopFilter Dataset",
        "",
        "Private backup of the annotated corpus, unlabeled distillation pool, and calibrated Teacher soft labels used to train the SlopFilter 8-dimension bilingual (`zh`/`en`) classifier.",
        "",
        "> Contains third-party source corpora for research/training diversity. Keep private unless source licensing is individually cleared.",
        "",
        "## Taxonomy (8 Orthogonal Dimensions)",
        "",
        dims_list,
        "",
        "## Contents",
        "",
        f"- `data/annotated.jsonl.gz`: `{ann_splits['total']:,}` rows (`train={ann_splits.get('train', 0):,}`, `val={ann_splits.get('val', 0):,}`, `ood={ann_splits.get('ood', 0):,}`)",
        f"- `data/distill_unlabeled.jsonl.gz`: `{unl_rows:,}` train-only unlabeled rows",
        f"- `teacher/teacher_train_logits.npz`: shape `({tr_meta['rows']:,}, {tr_meta['dims']})` (`{tr_meta['dtype']}`)",
        f"- `teacher/teacher_soft_labels.npz`: shape `({sl_meta['rows']:,}, {sl_meta['dims']})` (`{sl_meta['dtype']}`)",
    ]
    if "cal_temps" in manifest["files"]:
        lines.append("- `teacher/cal_temps.npy`: per-dimension Teacher calibration temperatures")
    if "teacher_report" in manifest["files"]:
        lines.append("- `teacher/teacher_report.json`: Teacher evaluation metrics")
    if raw_meta:
        lines.append(f"- `raw_cache.tar.gz`: `{raw_meta['file_count']}` raw corpus JSONL files")
    lines.extend([
        "",
        "## Restore",
        "",
        "```bash",
        f"python scripts/sync_dataset.py pull --repo {repo_id}",
        f"python scripts/sync_dataset.py pull --repo {repo_id} --include-raw-cache",
        "```",
        "",
    ])
    return "\n".join(lines)


def cmd_push(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    token = load_hf_token()
    api = HfApi(token=token)
    repo_id = resolve_repo_id(args.repo, api)
    private = not args.public

    required = [args.annotated, args.unlabeled, args.train_logits, args.soft_labels]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f"Required dataset file not found: {p}")

    stage_dir = ROOT / "work" / "_hf_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        files_meta: Dict[str, Any] = {}

        ann_dst = stage_dir / "data" / "annotated.jsonl.gz"
        raw_b, raw_sha, gz_b, gz_sha = _gzip_file(args.annotated, ann_dst)
        files_meta["annotated"] = {
            "path": "data/annotated.jsonl.gz",
            "raw_bytes": raw_b,
            "raw_sha256": raw_sha,
            "gz_bytes": gz_b,
            "gz_sha256": gz_sha,
            "splits": _count_annotated_splits(args.annotated),
        }

        unl_dst = stage_dir / "data" / "distill_unlabeled.jsonl.gz"
        raw_b, raw_sha, gz_b, gz_sha = _gzip_file(args.unlabeled, unl_dst)
        files_meta["unlabeled"] = {
            "path": "data/distill_unlabeled.jsonl.gz",
            "raw_bytes": raw_b,
            "raw_sha256": raw_sha,
            "gz_bytes": gz_b,
            "gz_sha256": gz_sha,
            "rows": _count_lines(args.unlabeled),
        }

        tr_dst = stage_dir / "teacher" / "teacher_train_logits.npz"
        tr_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.train_logits, tr_dst)
        files_meta["train_logits"] = {
            "path": "teacher/teacher_train_logits.npz",
            "bytes": tr_dst.stat().st_size,
            "sha256": _sha256_file(tr_dst),
            **_inspect_npz(tr_dst),
        }

        sl_dst = stage_dir / "teacher" / "teacher_soft_labels.npz"
        shutil.copy2(args.soft_labels, sl_dst)
        files_meta["soft_labels"] = {
            "path": "teacher/teacher_soft_labels.npz",
            "bytes": sl_dst.stat().st_size,
            "sha256": _sha256_file(sl_dst),
            **_inspect_npz(sl_dst),
        }

        if args.teacher_dir and args.teacher_dir.is_dir():
            ct = args.teacher_dir / "cal_temps.npy"
            if ct.is_file():
                ct_dst = stage_dir / "teacher" / "cal_temps.npy"
                shutil.copy2(ct, ct_dst)
                files_meta["cal_temps"] = {
                    "path": "teacher/cal_temps.npy",
                    "bytes": ct_dst.stat().st_size,
                    "sha256": _sha256_file(ct_dst),
                }
            tr_rep = args.teacher_dir / "teacher_report.json"
            if tr_rep.is_file():
                rep_dst = stage_dir / "teacher" / "teacher_report.json"
                shutil.copy2(tr_rep, rep_dst)
                files_meta["teacher_report"] = {
                    "path": "teacher/teacher_report.json",
                    "bytes": rep_dst.stat().st_size,
                    "sha256": _sha256_file(rep_dst),
                }
            if args.include_teacher_ckpt:
                ckpt = args.teacher_dir / "teacher_best.pt"
                if ckpt.is_file():
                    ckpt_dst = stage_dir / "teacher" / "teacher_best.pt"
                    shutil.copy2(ckpt, ckpt_dst)
                    files_meta["teacher_ckpt"] = {
                        "path": "teacher/teacher_best.pt",
                        "bytes": ckpt_dst.stat().st_size,
                        "sha256": _sha256_file(ckpt_dst),
                    }

        if args.include_raw_cache:
            raw_tar = stage_dir / "raw_cache.tar.gz"
            n_files, tar_b, tar_sha = _build_raw_cache_tar(args.raw_cache_dir, raw_tar)
            files_meta["raw_cache"] = {
                "path": "raw_cache.tar.gz",
                "file_count": n_files,
                "bytes": tar_b,
                "sha256": tar_sha,
            }

        manifest: Dict[str, Any] = {
            "name": "slop-filter-dataset",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "num_dims": NUM_DIMS,
            "dims": list(DIM_NAMES),
            "files": files_meta,
        }
        (stage_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (stage_dir / "README.md").write_text(_build_dataset_card(repo_id, manifest), encoding="utf-8")

        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=args.message,
        )

        summary = {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/datasets/{repo_id}",
            "private": private,
            "files": {
                k: {
                    "path": v["path"],
                    "bytes": v.get("gz_bytes", v.get("bytes")),
                    **({"splits": v["splits"]} if "splits" in v else {}),
                    **({"rows": v["rows"]} if "rows" in v else {}),
                    **({"file_count": v["file_count"]} if "file_count" in v else {}),
                }
                for k, v in files_meta.items()
            },
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def cmd_pull(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    token = load_hf_token()
    api = HfApi(token=token)
    repo_id = resolve_repo_id(args.repo, api)

    manifest_local = Path(
        hf_hub_download(repo_id=repo_id, repo_type="dataset", filename="manifest.json", token=token)
    )
    manifest = json.loads(manifest_local.read_text(encoding="utf-8"))
    files_meta = manifest["files"]

    work_dir = args.work_dir
    teacher_dir = work_dir / "teacher"
    work_dir.mkdir(parents=True, exist_ok=True)

    restored: Dict[str, Any] = {}

    def _fetch_verified(entry: Dict[str, Any], expected_sha_key: str) -> Path:
        local = Path(
            hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=entry["path"], token=token)
        )
        got = _sha256_file(local)
        exp = entry[expected_sha_key]
        if got != exp:
            raise ValueError(f"SHA-256 mismatch for {entry['path']}: expected {exp}, got {got}")
        return local

    ann_gz = _fetch_verified(files_meta["annotated"], "gz_sha256")
    ann_out = work_dir / "annotated.jsonl"
    raw_b, raw_sha = _gunzip_file(ann_gz, ann_out)
    if raw_sha != files_meta["annotated"]["raw_sha256"]:
        raise ValueError("Decompressed annotated.jsonl SHA-256 mismatch")
    restored["annotated"] = {"path": str(ann_out), "bytes": raw_b, "splits": _count_annotated_splits(ann_out)}

    unl_gz = _fetch_verified(files_meta["unlabeled"], "gz_sha256")
    unl_out = work_dir / "distill_unlabeled.jsonl"
    raw_b, raw_sha = _gunzip_file(unl_gz, unl_out)
    if raw_sha != files_meta["unlabeled"]["raw_sha256"]:
        raise ValueError("Decompressed distill_unlabeled.jsonl SHA-256 mismatch")
    restored["unlabeled"] = {"path": str(unl_out), "bytes": raw_b, "rows": _count_lines(unl_out)}

    tr_local = _fetch_verified(files_meta["train_logits"], "sha256")
    tr_out = work_dir / "teacher_train_logits.npz"
    shutil.copy2(tr_local, tr_out)
    restored["train_logits"] = {"path": str(tr_out), **_inspect_npz(tr_out)}

    sl_local = _fetch_verified(files_meta["soft_labels"], "sha256")
    sl_out = work_dir / "teacher_soft_labels.npz"
    shutil.copy2(sl_local, sl_out)
    restored["soft_labels"] = {"path": str(sl_out), **_inspect_npz(sl_out)}

    for key, fname in (
        ("cal_temps", "cal_temps.npy"),
        ("teacher_report", "teacher_report.json"),
        ("teacher_ckpt", "teacher_best.pt"),
    ):
        if key in files_meta:
            teacher_dir.mkdir(parents=True, exist_ok=True)
            local = _fetch_verified(files_meta[key], "sha256")
            out = teacher_dir / fname
            shutil.copy2(local, out)
            restored[key] = {"path": str(out), "bytes": out.stat().st_size}

    if args.include_raw_cache and "raw_cache" in files_meta:
        tar_local = _fetch_verified(files_meta["raw_cache"], "sha256")
        n_ext = _safe_extract_tar(tar_local, args.raw_cache_dir)
        restored["raw_cache"] = {"dir": str(args.raw_cache_dir), "extracted_files": n_ext}

    print(
        json.dumps(
            {"repo_id": repo_id, "url": f"https://huggingface.co/datasets/{repo_id}", "restored": restored},
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync SlopFilter datasets with Hugging Face Datasets.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_push = sub.add_parser("push", help="Upload dataset artifacts to Hugging Face Dataset repo.")
    p_push.add_argument("--repo", type=str, default=None, help="HF dataset repo ID (e.g. user/slop-filter-dataset).")
    p_push.add_argument("--public", action="store_true", help="Create/update repo as public (default private).")
    p_push.add_argument("--private", action="store_true", help="Create/update repo as private (default).")
    p_push.add_argument("--annotated", type=Path, default=ROOT / "work" / "annotated.jsonl")
    p_push.add_argument("--unlabeled", type=Path, default=ROOT / "work" / "distill_unlabeled.jsonl")
    p_push.add_argument("--train-logits", type=Path, default=ROOT / "work" / "teacher_train_logits.npz")
    p_push.add_argument("--soft-labels", type=Path, default=ROOT / "work" / "teacher_soft_labels.npz")
    p_push.add_argument("--teacher-dir", type=Path, default=ROOT / "work" / "teacher")
    p_push.add_argument("--raw-cache-dir", type=Path, default=ROOT / "data" / "raw_cache")
    p_push.add_argument("--include-raw-cache", action="store_true", help="Archive and upload data/raw_cache/*.jsonl.")
    p_push.add_argument("--include-teacher-ckpt", action="store_true", help="Also upload large teacher_best.pt.")
    p_push.add_argument("--message", type=str, default="Update SlopFilter dataset snapshot")
    p_push.set_defaults(func=cmd_push)

    p_pull = sub.add_parser("pull", help="Download and SHA-256 verify dataset artifacts from Hugging Face.")
    p_pull.add_argument("--repo", type=str, default=None, help="HF dataset repo ID (e.g. user/slop-filter-dataset).")
    p_pull.add_argument("--work-dir", type=Path, default=ROOT / "work")
    p_pull.add_argument("--raw-cache-dir", type=Path, default=ROOT / "data" / "raw_cache")
    p_pull.add_argument("--include-raw-cache", action="store_true", help="Also download and extract raw_cache.tar.gz.")
    p_pull.set_defaults(func=cmd_pull)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
