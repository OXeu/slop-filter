"""SFM binary serializer/deserializer (self-contained Pruned Unigram vocab + INT8 6L BERT Student).

Layout (little-endian):
  - Header (64 bytes):
      magic          : 4B  b"SFM0"
      version        : u32 (2)
      vocab_size     : u32
      d_model        : u32
      n_layers       : u32
      n_heads        : u32
      d_ff           : u32
      max_seq_len    : u32
      window_size    : u32
      window_stride  : u32
      max_windows    : u32
      num_dims       : u32
      vocab_byte_len : u32
      flags          : u32 (bit 0 = apply short-text evidence gate on noise dims 0..3)
      reserved0      : u32 (0)
      reserved1      : u32 (0)
  - Vocab blob (`vocab_byte_len` bytes): `[u16 utf8_len][utf8_bytes][f32 score]` * `vocab_size`
  - Calibration vectors (f32): `cal_scale[num_dims]`, `cal_bias[num_dims]`
  - Position embeddings (f32): `pos_emb[max_seq_len, d_model]` (with token_type_emb[0] pre-folded)
  - Embedding LayerNorm (f32): `emb_ln_w[d_model]`, `emb_ln_b[d_model]`
  - Word embeddings (INT8 per-row quantized): `word_emb[vocab_size, d_model]`
  - Post-LN BERT blocks * `n_layers`:
      `qkv_w[3D, D]` (q_row), `qkv_b[3D]` (f32)
      `out_w[D, D]` (q_row), `out_b[D]` (f32)
      `ln1_w[D]`, `ln1_b[D]` (f32)
      `ff1_w[d_ff, D]` (q_row), `ff1_b[d_ff]` (f32)
      `ff2_w[D, d_ff]` (q_row), `ff2_b[D]` (f32)
      `ln2_w[D]`, `ln2_b[D]` (f32)
  - Classification head:
      `head_ln_w[D]`, `head_ln_b[D]` (f32)
      `head_fc_w[num_dims, D]` (f32), `head_fc_b[num_dims]` (f32)
"""

from __future__ import annotations

import gzip
import hashlib
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from .student import BertStudentConfig, PretrainedBertStudent
from .unigram import PrunedUnigramVocab

MAGIC = b"SFM0"
FORMAT_VERSION = 2
FLAG_EV_GATE = 1 << 0
HEADER_SIZE = 64


def _quant_row_i8(mat: np.ndarray) -> bytes:
    """Per-row symmetric INT8 quantization: `[f32 scale * rows][i8 * rows * cols]`."""
    m = np.asarray(mat, dtype=np.float32)
    assert m.ndim == 2
    max_abs = np.max(np.abs(m), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(m / scales[:, None]), -127, 127).astype(np.int8)
    return scales.tobytes() + q.tobytes()


def _dequant_row_i8(buf: memoryview, offset: int, rows: int, cols: int) -> Tuple[np.ndarray, int]:
    scales = np.frombuffer(buf, dtype="<f4", count=rows, offset=offset).copy()
    offset += rows * 4
    q = np.frombuffer(buf, dtype=np.int8, count=rows * cols, offset=offset).reshape(rows, cols)
    offset += rows * cols
    return (q.astype(np.float32) * scales[:, None]), offset


def _f32_bytes(arr: np.ndarray | torch.Tensor) -> bytes:
    if isinstance(arr, torch.Tensor):
        a = arr.detach().cpu().float().numpy()
    else:
        a = np.asarray(arr, dtype=np.float32)
    return a.astype("<f4", copy=False).tobytes()


def _read_f32(buf: memoryview, offset: int, shape: Tuple[int, ...]) -> Tuple[np.ndarray, int]:
    count = int(np.prod(shape))
    arr = np.frombuffer(buf, dtype="<f4", count=count, offset=offset).copy().reshape(shape)
    return arr, offset + count * 4


def export_sfm_bytes(model: PretrainedBertStudent, vocab: PrunedUnigramVocab) -> bytes:
    cfg = model.cfg
    if vocab.vocab_size != cfg.vocab_size:
        raise ValueError(f"vocab_size mismatch: model={cfg.vocab_size}, vocab={vocab.vocab_size}")
    vocab_blob = vocab.to_bytes()
    flags = FLAG_EV_GATE if cfg.use_ev_gate else 0
    header = struct.pack(
        "<4s15I",
        MAGIC,
        FORMAT_VERSION,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.d_ff,
        cfg.max_seq_len,
        cfg.window_size,
        cfg.window_stride,
        cfg.max_windows,
        cfg.num_dims,
        len(vocab_blob),
        flags,
        0,
        0,
    )
    assert len(header) == HEADER_SIZE

    chunks = [header, vocab_blob]
    chunks.append(_f32_bytes(model.cal_scale))
    chunks.append(_f32_bytes(model.cal_bias))
    chunks.append(_f32_bytes(model.pos_emb.weight))
    chunks.append(_f32_bytes(model.emb_ln.weight))
    chunks.append(_f32_bytes(model.emb_ln.bias))
    chunks.append(_quant_row_i8(model.word_emb.weight.detach().cpu().float().numpy()))

    for blk in model.blocks:
        chunks.append(_quant_row_i8(blk.qkv.weight.detach().cpu().float().numpy()))
        chunks.append(_f32_bytes(blk.qkv.bias))
        chunks.append(_quant_row_i8(blk.out_proj.weight.detach().cpu().float().numpy()))
        chunks.append(_f32_bytes(blk.out_proj.bias))
        chunks.append(_f32_bytes(blk.ln1.weight))
        chunks.append(_f32_bytes(blk.ln1.bias))
        chunks.append(_quant_row_i8(blk.ff1.weight.detach().cpu().float().numpy()))
        chunks.append(_f32_bytes(blk.ff1.bias))
        chunks.append(_quant_row_i8(blk.ff2.weight.detach().cpu().float().numpy()))
        chunks.append(_f32_bytes(blk.ff2.bias))
        chunks.append(_f32_bytes(blk.ln2.weight))
        chunks.append(_f32_bytes(blk.ln2.bias))

    chunks.append(_f32_bytes(model.head_ln.weight))
    chunks.append(_f32_bytes(model.head_ln.bias))
    chunks.append(_f32_bytes(model.head_fc.weight))
    chunks.append(_f32_bytes(model.head_fc.bias))
    return b"".join(chunks)


def export_sfm_files(
    model: PretrainedBertStudent,
    vocab: PrunedUnigramVocab,
    out_path: Path,
    write_gzip: bool = True,
) -> Dict[str, object]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = export_sfm_bytes(model, vocab)
    out_path.write_bytes(raw)
    info: Dict[str, object] = {
        "path": str(out_path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    if write_gzip:
        gz_path = out_path.with_suffix(out_path.suffix + ".gz")
        gz = gzip.compress(raw, compresslevel=9)
        gz_path.write_bytes(gz)
        info["gz_path"] = str(gz_path)
        info["gz_bytes"] = len(gz)
        info["gz_sha256"] = hashlib.sha256(gz).hexdigest()
    return info


def load_sfm_bytes(data: bytes) -> Tuple[PretrainedBertStudent, PrunedUnigramVocab]:
    """Round-trip deserialize SFM back into dequantized PyTorch Student + PrunedUnigramVocab."""
    if len(data) < HEADER_SIZE:
        raise ValueError("SFM file smaller than 64-byte header.")
    fields = struct.unpack_from("<4s15I", data, 0)
    magic, version = fields[0], fields[1]
    if magic != MAGIC or version != FORMAT_VERSION:
        raise ValueError(f"Unsupported SFM header: magic={magic!r}, version={version}")
    (
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        d_ff,
        max_seq_len,
        window_size,
        window_stride,
        max_windows,
        num_dims,
        vocab_byte_len,
        flags,
    ) = fields[2:14]

    offset = HEADER_SIZE
    vocab, consumed = PrunedUnigramVocab.from_bytes(data[offset : offset + vocab_byte_len], vocab_size)
    if consumed != vocab_byte_len:
        raise ValueError(f"Vocab byte length mismatch: expected {vocab_byte_len}, read {consumed}")
    offset += vocab_byte_len

    cfg = BertStudentConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        window_size=window_size,
        window_stride=window_stride,
        max_windows=max_windows,
        num_dims=num_dims,
        dropout=0.0,
        use_ev_gate=bool(flags & FLAG_EV_GATE),
    )
    model = PretrainedBertStudent(cfg)
    buf = memoryview(data)

    cs, offset = _read_f32(buf, offset, (num_dims,))
    cb, offset = _read_f32(buf, offset, (num_dims,))
    pos_w, offset = _read_f32(buf, offset, (max_seq_len, d_model))
    eln_w, offset = _read_f32(buf, offset, (d_model,))
    eln_b, offset = _read_f32(buf, offset, (d_model,))
    emb, offset = _dequant_row_i8(buf, offset, vocab_size, d_model)

    with torch.no_grad():
        model.cal_scale.copy_(torch.from_numpy(cs))
        model.cal_bias.copy_(torch.from_numpy(cb))
        model.pos_emb.weight.copy_(torch.from_numpy(pos_w))
        model.emb_ln.weight.copy_(torch.from_numpy(eln_w))
        model.emb_ln.bias.copy_(torch.from_numpy(eln_b))
        model.word_emb.weight.copy_(torch.from_numpy(emb))

        for blk in model.blocks:
            qw, offset = _dequant_row_i8(buf, offset, 3 * d_model, d_model)
            qb, offset = _read_f32(buf, offset, (3 * d_model,))
            blk.qkv.weight.copy_(torch.from_numpy(qw))
            blk.qkv.bias.copy_(torch.from_numpy(qb))

            ow, offset = _dequant_row_i8(buf, offset, d_model, d_model)
            ob, offset = _read_f32(buf, offset, (d_model,))
            blk.out_proj.weight.copy_(torch.from_numpy(ow))
            blk.out_proj.bias.copy_(torch.from_numpy(ob))

            w1, offset = _read_f32(buf, offset, (d_model,))
            b1, offset = _read_f32(buf, offset, (d_model,))
            blk.ln1.weight.copy_(torch.from_numpy(w1))
            blk.ln1.bias.copy_(torch.from_numpy(b1))

            f1w, offset = _dequant_row_i8(buf, offset, d_ff, d_model)
            f1b, offset = _read_f32(buf, offset, (d_ff,))
            blk.ff1.weight.copy_(torch.from_numpy(f1w))
            blk.ff1.bias.copy_(torch.from_numpy(f1b))

            f2w, offset = _dequant_row_i8(buf, offset, d_model, d_ff)
            f2b, offset = _read_f32(buf, offset, (d_model,))
            blk.ff2.weight.copy_(torch.from_numpy(f2w))
            blk.ff2.bias.copy_(torch.from_numpy(f2b))

            w2, offset = _read_f32(buf, offset, (d_model,))
            b2, offset = _read_f32(buf, offset, (d_model,))
            blk.ln2.weight.copy_(torch.from_numpy(w2))
            blk.ln2.bias.copy_(torch.from_numpy(b2))

        hw, offset = _read_f32(buf, offset, (d_model,))
        hb, offset = _read_f32(buf, offset, (d_model,))
        model.head_ln.weight.copy_(torch.from_numpy(hw))
        model.head_ln.bias.copy_(torch.from_numpy(hb))

        fcw, offset = _read_f32(buf, offset, (num_dims, d_model))
        fcb, offset = _read_f32(buf, offset, (num_dims,))
        model.head_fc.weight.copy_(torch.from_numpy(fcw))
        model.head_fc.bias.copy_(torch.from_numpy(fcb))

    if offset != len(data):
        raise ValueError(f"SFM trailing byte mismatch: parsed {offset} of {len(data)}")
    model.eval()
    return model, vocab
