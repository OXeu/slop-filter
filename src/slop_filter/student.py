"""Pretrained 6-layer Post-LN BERT Student initialized from `intfloat/multilingual-e5-small`.

Exact math mirrored in `rust-wasm/src/model.rs` and `userscript/slop-filter.user.js`:
- Pruned XLM-R SentencePiece Unigram embeddings (`~28K x 384`, exact weight copy)
- Pre-folded `position_embeddings[t] = e5.pos_emb[t] + e5.token_type_emb[0]`
- Embedding LayerNorm (`eps = 1e-12`)
- 6 Post-LN BERT encoder layers copied from `e5` layers `(0, 2, 4, 6, 8, 11)`:
  - `qkv` fused `[3D, D]`, `out_proj` `[D, D]`, Post-LN `ln1(x + attn)`
  - `ff1` `[d_ff, D]` -> `tanh-GELU` -> `ff2` `[D, d_ff]`, Post-LN `ln2(x + ff)`
- Masked mean pooling over valid tokens -> `head_ln` (`eps = 1e-12`) -> `head_fc` `[8, D]`
- Per-dimension Platt calibration (`cal_scale`, `cal_bias`)
- Zero hand-crafted style features: 100% pure multilingual semantic representation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .taxonomy import NUM_DIMS
from .unigram import DEFAULT_MAX_WINDOWS, DEFAULT_WINDOW_SIZE, DEFAULT_WINDOW_STRIDE, PAD_ID

DEFAULT_STUDENT_BACKBONE = "intfloat/multilingual-e5-small"
DEFAULT_KEEP_LAYERS: Tuple[int, ...] = tuple(range(12))
LN_EPS = 1e-12


@dataclass(frozen=True)
class BertStudentConfig:
    vocab_size: int = 20000
    d_model: int = 384
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 1536
    max_seq_len: int = 128
    window_size: int = DEFAULT_WINDOW_SIZE
    window_stride: int = DEFAULT_WINDOW_STRIDE
    max_windows: int = DEFAULT_MAX_WINDOWS
    num_dims: int = NUM_DIMS
    dropout: float = 0.10
    use_ev_gate: bool = False

    @property
    def max_tokens(self) -> int:
        """Backward-compatible alias used by guardrail scripts."""
        return self.window_size


def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


class BertPostLNBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert d_model % n_heads == 0

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model, eps=LN_EPS)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.ln2 = nn.LayerNorm(d_model, eps=LN_EPS)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # attn_mask: [B, T] bool (True = valid)
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # [B, H, T, dh]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~attn_mask.unsqueeze(1).unsqueeze(2), -1e9)
        probs = torch.softmax(scores, dim=-1)
        probs = self.drop(probs)
        ctx = torch.matmul(probs, v).permute(0, 2, 1, 3).contiguous().view(B, T, D)
        x = self.ln1(x + self.drop(self.out_proj(ctx)))

        ff = self.ff2(self.drop(_gelu_tanh(self.ff1(x))))
        return self.ln2(x + self.drop(ff))


class PretrainedBertStudent(nn.Module):
    def __init__(self, cfg: BertStudentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.word_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_ln = nn.LayerNorm(cfg.d_model, eps=LN_EPS)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [BertPostLNBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )

        self.head_ln = nn.LayerNorm(cfg.d_model, eps=LN_EPS)
        self.head_drop = nn.Dropout(cfg.dropout)
        self.head_fc = nn.Linear(cfg.d_model, cfg.num_dims)

        self.register_buffer("cal_scale", torch.ones(cfg.num_dims, dtype=torch.float32))
        self.register_buffer("cal_bias", torch.zeros(cfg.num_dims, dtype=torch.float32))
        self.register_buffer("pos_ids", torch.arange(cfg.max_seq_len, dtype=torch.long), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.word_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.word_emb.weight[PAD_ID].zero_()
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    @classmethod
    def from_pretrained_e5(
        cls,
        orig_hf_ids: Sequence[int],
        backbone: str = DEFAULT_STUDENT_BACKBONE,
        keep_layers: Sequence[int] = DEFAULT_KEEP_LAYERS,
        max_seq_len: int = 128,
        window_size: int = DEFAULT_WINDOW_SIZE,
        window_stride: int = DEFAULT_WINDOW_STRIDE,
        max_windows: int = DEFAULT_MAX_WINDOWS,
        dropout: float = 0.15,
        use_ev_gate: bool = False,
    ) -> "PretrainedBertStudent":
        from transformers import AutoModel

        src = AutoModel.from_pretrained(backbone)
        scfg = src.config
        cfg = BertStudentConfig(
            vocab_size=len(orig_hf_ids),
            d_model=int(scfg.hidden_size),
            n_layers=len(keep_layers),
            n_heads=int(scfg.num_attention_heads),
            d_ff=int(scfg.intermediate_size),
            max_seq_len=max_seq_len,
            window_size=window_size,
            window_stride=window_stride,
            max_windows=max_windows,
            num_dims=NUM_DIMS,
            dropout=dropout,
            use_ev_gate=use_ev_gate,
        )
        student = cls(cfg)
        with torch.no_grad():
            idx_t = torch.tensor(list(orig_hf_ids), dtype=torch.long)
            student.word_emb.weight.copy_(src.embeddings.word_embeddings.weight.index_select(0, idx_t))
            # Pre-fold token_type_embeddings[0] into position_embeddings (all tokens are segment 0)
            tt0 = src.embeddings.token_type_embeddings.weight[0].unsqueeze(0)
            student.pos_emb.weight.copy_(src.embeddings.position_embeddings.weight[:max_seq_len] + tt0)
            student.emb_ln.weight.copy_(src.embeddings.LayerNorm.weight)
            student.emb_ln.bias.copy_(src.embeddings.LayerNorm.bias)

            for dst_i, src_i in enumerate(keep_layers):
                s_layer = src.encoder.layer[src_i]
                d_blk = student.blocks[dst_i]
                q = s_layer.attention.self.query
                k = s_layer.attention.self.key
                v = s_layer.attention.self.value
                d_blk.qkv.weight.copy_(torch.cat([q.weight, k.weight, v.weight], dim=0))
                d_blk.qkv.bias.copy_(torch.cat([q.bias, k.bias, v.bias], dim=0))
                d_blk.out_proj.weight.copy_(s_layer.attention.output.dense.weight)
                d_blk.out_proj.bias.copy_(s_layer.attention.output.dense.bias)
                d_blk.ln1.weight.copy_(s_layer.attention.output.LayerNorm.weight)
                d_blk.ln1.bias.copy_(s_layer.attention.output.LayerNorm.bias)
                d_blk.ff1.weight.copy_(s_layer.intermediate.dense.weight)
                d_blk.ff1.bias.copy_(s_layer.intermediate.dense.bias)
                d_blk.ff2.weight.copy_(s_layer.output.dense.weight)
                d_blk.ff2.bias.copy_(s_layer.output.dense.bias)
                d_blk.ln2.weight.copy_(s_layer.output.LayerNorm.weight)
                d_blk.ln2.bias.copy_(s_layer.output.LayerNorm.bias)
        return student

    def forward(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        # token_ids: [B, T], attn_mask: [B, T] bool (True = valid)
        T = token_ids.size(1)
        pos = self.pos_ids[:T].unsqueeze(0)
        x = self.emb_drop(self.emb_ln(self.word_emb(token_ids) + self.pos_emb(pos)))
        for blk in self.blocks:
            x = blk(x, attn_mask)
        mask_f = attn_mask.unsqueeze(-1).type_as(x)
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        return self.head_fc(self.head_drop(self.head_ln(pooled)))

    @torch.no_grad()
    def predict_probs(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        tok_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self.forward(token_ids, attn_mask)
        probs = torch.sigmoid(logits * self.cal_scale + self.cal_bias)
        if self.cfg.use_ev_gate:
            lens = attn_mask.sum(dim=1).float() if tok_lens is None else tok_lens.float()
            gate = (1.0 - torch.exp(-((lens / 4.0) ** 2))).unsqueeze(-1)
            probs = probs.clone()
            probs[:, :4] = probs[:, :4] * gate
        return probs


def fit_platt_calibration(logits: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit regularized per-dimension Platt scaling `(scale, bias)` minimizing BCE on val."""
    x = torch.from_numpy(logits.astype(np.float32))
    y = torch.from_numpy(np.clip(targets.astype(np.float32), 0.0, 1.0))
    scales = np.ones(x.shape[1], dtype=np.float32)
    biases = np.zeros(x.shape[1], dtype=np.float32)

    for d in range(x.shape[1]):
        xd, yd = x[:, d], y[:, d]
        if float(yd.var()) < 1e-6:
            continue
        log_a = torch.tensor(0.0, requires_grad=True)
        b = torch.tensor(0.0, requires_grad=True)
        opt = torch.optim.Adam([log_a, b], lr=0.05)
        for _ in range(180):
            opt.zero_grad()
            a = torch.clamp(torch.exp(log_a), 0.4, 2.5)
            loss = F.binary_cross_entropy_with_logits(a * xd + b, yd)
            loss = loss + 0.005 * (log_a ** 2) + 0.05 * (b ** 2)
            loss.backward()
            opt.step()
        scales[d] = float(torch.clamp(torch.exp(log_a), 0.4, 2.5).item())
        biases[d] = float(torch.clamp(b, -0.25, 0.25).item())
    return scales, biases
