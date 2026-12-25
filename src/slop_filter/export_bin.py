"""Compact per-channel int8 binary format (`.sfm` v3) exporter & quantized reference runner.

SFM v3 Architecture (Shift-Invariant Depthwise-Separable Conv + Edge-Renormalized BlurPool
+ Position-Free Transformer + Dual Per-Dimension Attention Pooling):
Header (48 bytes):
  - magic: 4 bytes ("SFM1")
  - version: u32 (3)
  - hash_buckets, embed_dim, d_model, n_layers, n_heads, d_ff, max_tokens, max_seq_len, style_dim, head_hidden

Sequential payload:
  1. style_mean[style_dim], style_std[style_dim], cal_scale[2], cal_bias[2] (f32)
  2. emb1[B, E] (q_col), emb2[B, E] (q_col)
  3. emb_proj.weight[D, E] (q_row), emb_proj.bias[D] (f32)
  4. dw_conv.weight[D, 3] (f32), dw_conv.bias[D] (f32)
  5. pw_conv.weight[D, D] (q_row), pw_conv.bias[D] (f32)
  6. For each layer in 0..n_layers:
     - ln1 (w, b f32), qkv (w q_row, b f32), out_proj (w q_row, b f32)
     - ln2 (w, b f32), ff1 (w q_row, b f32), ff2 (w q_row, b f32)
  7. ln_final (w, b f32)
  8. pool_attn.weight[2 * D] (f32), pool_attn.bias[2] (f32)
  9. head1.weight[head_hidden, 3*D + style_dim] (q_row), head1.bias[head_hidden] (f32)
 10. head2.weight[2 * head_hidden] (f32), head2.bias[2] (f32)
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from .scheme3_transformer import TinyDualHashTransformer


def _quantize_per_row(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    orig_shape = w.shape
    flat = w.reshape(orig_shape[0], -1).astype(np.float32)
    max_abs = np.max(np.abs(flat), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0 / 127.0).astype(np.float32)
    q = np.clip(np.round(flat / scales[:, None]), -127, 127).astype(np.int8)
    return scales, q.reshape(orig_shape)


def _quantize_per_col(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    assert w.ndim == 2
    w32 = w.astype(np.float32)
    max_abs = np.max(np.abs(w32), axis=0)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0 / 127.0).astype(np.float32)
    q = np.clip(np.round(w32 / scales[None, :]), -127, 127).astype(np.int8)
    return scales, q


def _write_f32(buf: bytearray, arr: np.ndarray) -> None:
    buf.extend(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def _write_q_row(buf: bytearray, w: np.ndarray) -> np.ndarray:
    scales, q = _quantize_per_row(w)
    _write_f32(buf, scales)
    buf.extend(np.ascontiguousarray(q, dtype=np.int8).tobytes())
    deq = (q.reshape(w.shape[0], -1).astype(np.float32) * scales[:, None]).reshape(w.shape)
    return deq


def _write_q_col(buf: bytearray, w: np.ndarray) -> np.ndarray:
    scales, q = _quantize_per_col(w)
    _write_f32(buf, scales)
    buf.extend(np.ascontiguousarray(q, dtype=np.int8).tobytes())
    return q.astype(np.float32) * scales[None, :]


def export_sfm_int8(
    model: TinyDualHashTransformer,
    out_path: str | Path,
) -> Tuple[int, TinyDualHashTransformer]:
    """Export SFM v3 model to compact int8 `.sfm` binary and return (byte_size, dequantized_torch_copy)."""
    model = model.cpu().eval()
    cfg = model.cfg
    buf = bytearray()

    # 48-byte Header (version 3 = Shift-Invariant DW+PW Conv + BlurPool + Dual-Head Attn Pool)
    buf.extend(b"SFM1")
    buf.extend(
        struct.pack(
            "<11I",
            3,  # version 3
            cfg.hash_buckets,
            cfg.embed_dim,
            cfg.d_model,
            cfg.n_layers,
            cfg.n_heads,
            cfg.d_ff,
            cfg.max_tokens,
            cfg.max_seq_len,
            cfg.style_dim,
            cfg.head_hidden,
        )
    )

    # Stats & calibration
    _write_f32(buf, model.style_mean.detach().numpy())
    _write_f32(buf, model.style_std.detach().numpy())
    _write_f32(buf, model.cal_scale.detach().numpy())
    _write_f32(buf, model.cal_bias.detach().numpy())

    deq_model = TinyDualHashTransformer(cfg).cpu().eval()
    deq_model.load_state_dict(model.state_dict())

    with torch.no_grad():
        deq_model.emb1.weight.copy_(torch.from_numpy(_write_q_col(buf, model.emb1.weight.numpy())))
        deq_model.emb2.weight.copy_(torch.from_numpy(_write_q_col(buf, model.emb2.weight.numpy())))

        deq_model.emb_proj.weight.copy_(torch.from_numpy(_write_q_row(buf, model.emb_proj.weight.numpy())))
        _write_f32(buf, model.emb_proj.bias.numpy())

        # Tiny depthwise conv kept in exact f32 (only 192 + 64 floats = 1 KB!)
        _write_f32(buf, model.dw_conv.weight.numpy().reshape(-1))
        _write_f32(buf, model.dw_conv.bias.numpy())

        deq_model.pw_conv.weight.copy_(torch.from_numpy(_write_q_row(buf, model.pw_conv.weight.numpy())))
        _write_f32(buf, model.pw_conv.bias.numpy())

        for blk, dblk in zip(model.blocks, deq_model.blocks):
            _write_f32(buf, blk.ln1.weight.numpy())
            _write_f32(buf, blk.ln1.bias.numpy())

            dblk.qkv.weight.copy_(torch.from_numpy(_write_q_row(buf, blk.qkv.weight.numpy())))
            _write_f32(buf, blk.qkv.bias.numpy())

            dblk.out_proj.weight.copy_(torch.from_numpy(_write_q_row(buf, blk.out_proj.weight.numpy())))
            _write_f32(buf, blk.out_proj.bias.numpy())

            _write_f32(buf, blk.ln2.weight.numpy())
            _write_f32(buf, blk.ln2.bias.numpy())

            dblk.ff1.weight.copy_(torch.from_numpy(_write_q_row(buf, blk.ff1.weight.numpy())))
            _write_f32(buf, blk.ff1.bias.numpy())

            dblk.ff2.weight.copy_(torch.from_numpy(_write_q_row(buf, blk.ff2.weight.numpy())))
            _write_f32(buf, blk.ff2.bias.numpy())

        _write_f32(buf, model.ln_final.weight.numpy())
        _write_f32(buf, model.ln_final.bias.numpy())

        _write_f32(buf, model.pool_attn.weight.numpy().reshape(-1))
        _write_f32(buf, model.pool_attn.bias.numpy().reshape(-1))

        deq_model.head1.weight.copy_(torch.from_numpy(_write_q_row(buf, model.head1.weight.numpy())))
        _write_f32(buf, model.head1.bias.numpy())

        _write_f32(buf, model.head2.weight.numpy().reshape(-1))
        _write_f32(buf, model.head2.bias.numpy().reshape(-1))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(buf))
    size_bytes = len(buf)
    assert size_bytes < 500 * 1024, f"Model exceeded 500KB limit: {size_bytes} bytes"
    return size_bytes, deq_model
