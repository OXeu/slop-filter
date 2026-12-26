"""Automated unit tests & GPU end-to-end smoke test for SlopFilter."""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.annotate import benchmark_models_on_blind_gold, run_annotation, summarize_annotations
from slop_filter.config import ConfigError, LLMConfig, load_llm_config
from slop_filter.corpus import build_corpus_pool
from slop_filter.distill import train_and_distill_student
from slop_filter.export import export_sfm_bytes, load_sfm_bytes
from slop_filter.preprocess import extract_compact_style_features, normalize_text
from slop_filter.student import BertStudentConfig, PretrainedBertStudent
from slop_filter.taxonomy import DIM_NAMES, NUM_DIMS, compute_policy_score
from slop_filter.teacher import MultilingualTeacher
from slop_filter.unigram import BOS_ID, EOS_ID, PrunedUnigramVocab


def test_taxonomy_and_policy_score():
    assert NUM_DIMS == 8 and len(DIM_NAMES) == 8
    high = compute_policy_score([0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    protected = compute_policy_score([0.9, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0])
    assert 0.0 <= protected < high <= 1.0
    assert compute_policy_score([0.0] * 8) == 0.0


def test_config_env_precedence_and_masking(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BASE_URL=https://secret-host.internal/v1\n"
        "MODEL_API_KEY=super-secret-value-123\n"
        "MODELS=model-a, model-b, model-c\n",
        encoding="utf-8",
    )
    # Must ignore DEEPSEEK_API_KEY even when set
    cfg = load_llm_config(env_file=env_file, environ={"DEEPSEEK_API_KEY": "should-never-be-read"})
    assert cfg.base_url == "https://secret-host.internal/v1"
    assert cfg.api_key == "super-secret-value-123"
    assert cfg.models == ("model-a", "model-b", "model-c")
    summary = json.dumps(cfg.safe_summary())
    assert "super-secret-value-123" not in summary
    assert "secret-host.internal" not in summary
    assert cfg.safe_summary()["api_key"] == "<SET>"
    assert cfg.safe_summary()["base_url"] == "<CONFIGURED>"
    assert cfg.safe_summary()["model_count"] == 3

    # Shell env / SLOP_LLM_* aliases override .env
    cfg2 = load_llm_config(
        env_file=env_file,
        environ={"SLOP_LLM_MODEL": "override-m", "SLOP_LLM_API_KEY": "override-k"},
    )
    assert cfg2.models == ("override-m",)
    assert cfg2.api_key == "override-k"

    # Missing config fails loudly with ConfigError
    with pytest.raises(ConfigError):
        load_llm_config(env_file=tmp_path / "missing.env", environ={"DEEPSEEK_API_KEY": "ignored"})


def test_corpus_leave_source_out_isolation(tmp_path: Path):
    cache = tmp_path / "cache"
    work = tmp_path / "work"
    cache.mkdir()
    dup_text = "This exact sentence is shared across train and OOD sources for leakage testing."
    (cache / "v8hf_stackoverflow_en.jsonl").write_text(
        json.dumps({"text": dup_text, "lang": "en"}) + "\n"
        + json.dumps({"text": "Unique SQLite WAL tuning tip for concurrent writes in Python.", "lang": "en"}) + "\n",
        encoding="utf-8",
    )
    (cache / "v8hf_raid.jsonl").write_text(
        json.dumps({"text": dup_text, "lang": "en"}) + "\n"
        + json.dumps({"text": "Strictly held-out OOD paragraph that must never enter training.", "lang": "en"}) + "\n",
        encoding="utf-8",
    )
    summary = build_corpus_pool(
        cache_dir=cache, work_dir=work, annotate_train_val=10, annotate_ood=10, distill_limit=10
    )
    assert summary["leaked_stripped_from_train"] == 1
    assert summary["ood_pool"] == 2
    assert summary["train_pool"] + summary["val_pool"] == 1

    pool = [json.loads(ln) for ln in (work / "pool.jsonl").read_text(encoding="utf-8").splitlines()]
    ood_texts = {r["text"] for r in pool if r["split"] == "ood"}
    tv_texts = {r["text"] for r in pool if r["split"] in ("train", "val")}
    assert ood_texts.isdisjoint(tv_texts)


def test_annotate_mock_server_cache_retry_and_resume(tmp_path: Path):
    state = {"calls": 0, "seen_models": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state["calls"] += 1
            state["seen_models"].append(body["model"])
            # First call simulates invalid JSON to trigger retry/failover
            if state["calls"] == 1:
                content = "not valid json"
            else:
                user_msg = body["messages"][1]["content"]
                payload = json.loads(user_msg.split("\n", 1)[1])
                items = [
                    {
                        "id": it["id"],
                        "scores": {name: (3 if name == "tech_dev" else 0) for name in DIM_NAMES},
                    }
                    for it in payload["items"]
                ]
                content = json.dumps({"items": items}, ensure_ascii=False)
            resp = {
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 900},
                },
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        cfg = LLMConfig(
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="test-key",
            models=("m0", "m1"),
            concurrency=1,
            batch_size=2,
            timeout=10.0,
        )
        inp = tmp_path / "in.jsonl"
        out = tmp_path / "out.jsonl"
        fail = tmp_path / "fail.jsonl"
        inp.write_text(
            json.dumps({"id": "a1", "text": "hello world", "lang": "en", "source": "s", "split": "train"}) + "\n"
            + json.dumps({"id": "a2", "text": "sqlite tip", "lang": "en", "source": "s", "split": "val"}) + "\n",
            encoding="utf-8",
        )
        dry = run_annotation(cfg, inp, out, fail, dry_run=True)
        assert dry["pending"] == 2 and state["calls"] == 0

        res = run_annotation(cfg, inp, out, fail, pinned_model="0")
        assert res["succeeded"] == 2 and res["failed"] == 0
        assert "m1" in state["seen_models"]  # failover triggered after bad JSON on m0
        assert res["usage"]["cache_hit_rate"] == 0.9
        stats = summarize_annotations(out)
        assert stats["total"] == 2

        # Resume should be a no-op with 0 additional calls
        prev_calls = state["calls"]
        res2 = run_annotation(cfg, inp, out, fail, pinned_model="0")
        assert res2["pending"] == 0 and state["calls"] == prev_calls

        # Benchmark helper smoke test
        bench_file = tmp_path / "gold.json"
        bench_file.write_text(
            json.dumps([{"name": "g1", "lang": "en", "expected_group": "normal", "expected_dims": ["tech_dev"], "text": "test"}]),
            encoding="utf-8",
        )
        b_res = benchmark_models_on_blind_gold(cfg, bench_file, tmp_path / "bench_out.json")
        assert len(b_res["models"]) == 2
    finally:
        server.shutdown()


def test_tokenizer_and_sfm_roundtrip():
    assert normalize_text("Hello https://x.com @alice 12345。") == "Hello <URL> <USER> <NUM>"
    assert normalize_text("这是测试。") == normalize_text("这是测试")
    assert len(extract_compact_style_features("测试一下！")) == 16

    vocab = PrunedUnigramVocab(
        pieces=["<s>", "<pad>", "</s>", "<unk>", "\u2581", "\u2581hello", "world", "你", "好", "!", "a", "b"],
        scores=[0.0, 0.0, 0.0, -100.0, -3.5, -2.1, -2.4, -2.8, -2.9, -1.5, -4.0, -4.0],
    )
    blob = vocab.to_bytes()
    vocab2, consumed = PrunedUnigramVocab.from_bytes(blob, vocab.vocab_size)
    assert consumed == len(blob)
    for t in ["hello world!", "你好", "emoji 🚀 中文 ab"]:
        assert vocab.encode(t) == vocab2.encode(t)
        assert vocab.encode_raw(t) == vocab2.encode_raw(t)
    assert vocab.encode("你好")[0] == BOS_ID and vocab.encode("你好")[-1] == EOS_ID

    cfg = BertStudentConfig(
        vocab_size=vocab.vocab_size, d_model=32, n_layers=2, n_heads=4, d_ff=64,
        max_seq_len=64, window_size=48, window_stride=24, max_windows=8, num_dims=8, dropout=0.0,
    )
    model = PretrainedBertStudent(cfg)
    model.eval()
    raw = export_sfm_bytes(model, vocab)
    model_dq, vocab_dq = load_sfm_bytes(raw)
    ids = torch.tensor([vocab_dq.encode("你好 hello world!")], dtype=torch.long)
    mask = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        p1 = model.predict_probs(ids, mask)
        p2 = model_dq.predict_probs(ids, mask)
    assert torch.max(torch.abs(p1 - p2)).item() < 0.05


def test_gpu_smoke_distill_and_export_parity_fixture(tmp_path: Path):
    # Tiny offline teacher forward/backward sanity on GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = MultilingualTeacher(backbone="xlm-roberta-base", pretrained=False, tiny_hidden=32).to(device)
    inp = torch.randint(0, 256, (2, 16), device=device)
    mask = torch.ones_like(inp)
    out = teacher(inp, mask)
    assert out.shape == (2, NUM_DIMS)
    out.sum().backward()

    # Tiny student distillation exporting smoke artifacts into tmp_path
    ann = tmp_path / "annotated.jsonl"
    unl = tmp_path / "unlabeled.jsonl"
    npz = tmp_path / "soft.npz"
    samples = [
        ("train", "空洞宏大的升华不是而是灵魂容器。", [1.0, 0, 0, 0, 0, 0, 0, 0]),
        ("train", "限时抢购评论区扣1免费领课程。", [0, 1.0, 0, 0, 0, 0, 0, 0]),
        ("train", "太夸张了震惊全网不看就淘汰了！", [0, 0, 1.0, 0, 0, 0, 0, 0]),
        ("train", "老板说降本增效，我说先砍周会。", [0, 0, 0, 1.0, 0, 0, 0, 0]),
        ("train", "SQLite busy_timeout 5000ms fixed write lock.", [0, 0, 0, 0, 1.0, 0, 0, 0]),
        ("train", "TCP three-way handshake confirms sequence numbers.", [0, 0, 0, 0, 0, 1.0, 0, 0]),
        ("train", "The central bank kept rates steady at 4.5%.", [0, 0, 0, 0, 0, 0, 1.0, 0]),
        ("train", "今天地铁空调太冷了回家喝热水。", [0, 0, 0, 0, 0, 0, 0, 1.0]),
        ("val", "这其实是一场关于成长的漫长修行。", [1.0, 0, 0, 0, 0, 0, 0, 0]),
        ("val", "Fixed Docker DNS timeout in CI pipeline.", [0, 0, 0, 0, 1.0, 0, 0, 0]),
        ("ood", "Unseen OOD hype post blowing minds today!", [0, 0, 1.0, 0, 0, 0, 0, 0]),
    ]
    with ann.open("w", encoding="utf-8") as f:
        for i, (sp, txt, lbl) in enumerate(samples):
            f.write(json.dumps({"id": f"id{i}", "text": txt, "split": sp, "labels": lbl}, ensure_ascii=False) + "\n")
    unl.write_text(json.dumps({"id": "u0", "text": "Unlabeled normal tech note about Rust WASM."}, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(npz, ids=np.asarray(["u0"]), logits=np.zeros((1, NUM_DIMS), dtype=np.float16))

    out_sfm = tmp_path / "model.sfm"
    parity_json = tmp_path / "parity_cases.json"
    report = train_and_distill_student(
        annotated_path=ann,
        unlabeled_path=unl,
        soft_labels_path=npz,
        out_sfm_path=out_sfm,
        parity_out_path=parity_json,
        window_size=48,
        window_stride=24,
        max_windows=8,
        epochs=2,
        batch_size=4,
        pretrained=False,
    )
    assert out_sfm.is_file() and parity_json.is_file() and (tmp_path / "parity_cases.tsv").is_file()
    assert report["vocab_size"] == 10


def test_sync_dataset_hf_token_precedence(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("sync_dataset", ROOT / "scripts" / "sync_dataset.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    env1 = tmp_path / ".env"
    env2 = tmp_path / ".env.local"
    env1.write_text("HF_API_TOKEN=tok-from-env\n", encoding="utf-8")
    env2.write_text("HF_API_TOKEN=tok-from-local\n", encoding="utf-8")
    assert mod.load_hf_token(env_files=(env1,), environ={}) == "tok-from-env"
    assert mod.load_hf_token(env_files=(env1, env2), environ={}) == "tok-from-local"
    assert mod.load_hf_token(env_files=(env1, env2), environ={"HF_API_TOKEN": "tok-from-shell"}) == "tok-from-shell"
    with pytest.raises(RuntimeError):
        mod.load_hf_token(env_files=(tmp_path / "missing.env",), environ={})
