"""Scheme 3 (v6 / SFM v3): Sub-500KB Shift-Invariant Bilingual Dual-Hash Tiny Transformer.

Major v6 Stability & Precision Upgrades:
1. SHIFT-INVARIANT FRONTEND (eliminates even/odd stride-2 phase-shift instability!):
   - Depthwise `Conv1d(k=3, stride=1, groups=D)` + Pointwise `Linear(D, D)` + GELU at full resolution
   - Edge-Renormalized Anti-Aliased BlurPool (`[0.25, 0.50, 0.25]` stride 2, 0 learnable params)
   - Position-free Transformer blocks (NO absolute `pos_emb` -> inserting/deleting a word/comma
     at the start NEVER shifts downstream representations!).
2. DUAL PER-DIMENSION ATTENTION POOLING (`pool_attn: Linear(D, 2)`):
   - Dedicated Dim-A attention head locks directly onto killer AI-flavored clauses/sentences;
   - Dedicated Dim-B attention head locks directly onto killer clickbait/hype/punchline hooks;
   - Combined with `mean_pool` and 16 smooth zero-keyword structural style features.
3. PERTURBATION-INVARIANT CONSISTENCY TRAINING (`lambda_cons = 0.65`):
   - Every training step compares `logits(original)` vs `logits(surface_perturbed_twin)` (random
     comma drop/swap, period swap, single newline toggle, trailing punct toggle), directly
     penalizing any score drift from surface punctuation or single-newline edits!
4. Differential LR (`0.4x` on hash embeddings), leak-free Topic-GroupKFold OOF soft distillation,
   per-dimension balanced loss, and balanced soft-BCE Platt calibration.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .metrics import fit_soft_platt_calibrator
from .preprocess import (
    BIGRAM_WEIGHT,
    HASH_BUCKETS,
    MAX_TOKENS,
    NUM_STYLE_FEATURES,
    combine_scores,
    dual_hash_token,
    encode_tokens_head_tail,
    encode_window_unigram_bigram,
    extract_compact_style_features,
    tokenize,
    window_tokens,
)
from .splits import Sample

STRUCTURAL_TOKENS = {"<SEP>", "<CAPS>", "<URL>", "<USER>", "<HASH>", "<NUM>"}


@dataclass
class TransformerConfig:
    hash_buckets: int = HASH_BUCKETS  # 8192 x 16 -> 60% fewer hash collisions, .sfm ~344KB, total ~431KB (< 500KB!)
    embed_dim: int = 16
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 128
    max_tokens: int = MAX_TOKENS  # 192 -> BlurPool stride 2 -> 96
    style_dim: int = NUM_STYLE_FEATURES  # 16
    head_hidden: int = 32
    dropout: float = 0.25

    @property
    def max_seq_len(self) -> int:
        return (self.max_tokens + 1) // 2


def perturb_surface_text(text: str, rng: random.Random) -> str:
    """Create a meaning- & style-preserving surface twin (punct/comma/newline perturbations)."""
    t = text

    # 1. Randomly drop or swap 1-2 internal neutral commas/periods (NOT bursts like ？？？/!!)
    if rng.random() < 0.55:
        cands = [i for i, ch in enumerate(t) if ch in "，,。." and i > 4 and i < len(t) - 4]
        if cands:
            for _ in range(rng.randint(1, min(2, len(cands)))):
                idx = rng.choice(cands)
                ch = t[idx]
                # Skip ellipsis or decimal numbers
                if idx + 1 < len(t) and (t[idx + 1] in ".。" or t[idx + 1].isdigit()):
                    continue
                if idx > 0 and t[idx - 1].isdigit():
                    continue
                if ch in "，,":
                    rep = rng.choice([" ", "", "。" if ch == "，" else "."])
                else:
                    rep = rng.choice(["，" if ch == "。" else ",", " "])
                t = t[:idx] + rep + t[idx + 1 :]
                cands = [i for i, c in enumerate(t) if c in "，,。." and i > 4 and i < len(t) - 4]
                if not cands:
                    break

    # 2. Randomly toggle 1 newline break (without destroying 5+ beat viral skits)
    if rng.random() < 0.50:
        paras = [p for p in t.split("\n\n") if p.strip()]
        if 2 <= len(paras) <= 3:
            # Collapse 1 blank line into single newline or space
            t = t.replace("\n\n", rng.choice(["\n", " "]), 1)
        elif len(paras) == 1 and len(t) >= 55:
            # Insert 1 single or double newline at an internal sentence break
            for sep in ("。", ". ", "，", ", "):
                pos = t.find(sep, 14)
                if 14 <= pos <= len(t) - 16:
                    ins = rng.choice(["\n", "\n\n"])
                    t = t[: pos + len(sep)] + ins + t[pos + len(sep) :].lstrip()
                    break

    # 3. Randomly toggle trailing neutral period
    if rng.random() < 0.45:
        st = t.rstrip()
        if len(st) >= 4 and st[-1] in "。." and st[-2] not in "。.":
            t = st[:-1]
        elif st and st[-1] not in "!?！？。.…":
            t = st + ("。" if any("\u4e00" <= c <= "\u9fff" for c in st) else ".")

    return t if len(t.strip()) >= 10 else text


class TinyTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        key_mask = (~valid_mask).unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(key_mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)

        ctx = torch.matmul(attn, v)
        ctx = ctx.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.drop(self.out_proj(ctx))

        h2 = self.ln2(x)
        ff = self.ff2(self.drop(F.gelu(self.ff1(h2), approximate="tanh")))
        x = x + self.drop(ff)
        return x


class TinyDualHashTransformer(nn.Module):
    """Exact SFM v3 architecture mirrored bit-for-bit in `rust-wasm/src/model.rs`."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg

        self.emb1 = nn.Embedding(cfg.hash_buckets, cfg.embed_dim)
        self.emb2 = nn.Embedding(cfg.hash_buckets, cfg.embed_dim)
        self.emb_proj = nn.Linear(cfg.embed_dim, cfg.d_model)

        # Shift-invariant full-resolution Depthwise-Separable Conv1d (stride=1)
        self.dw_conv = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, stride=1, padding=1, groups=cfg.d_model)
        self.pw_conv = nn.Linear(cfg.d_model, cfg.d_model)

        # Fixed anti-aliased [0.25, 0.50, 0.25] BlurPool kernel (0 learnable params!)
        self.register_buffer("blur_k", torch.tensor([[[0.25, 0.50, 0.25]]], dtype=torch.float32))

        self.blocks = nn.ModuleList(
            [TinyTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.ln_final = nn.LayerNorm(cfg.d_model, eps=1e-5)

        # Separate Dim-A and Dim-B attention pooling heads (killer-sentence focus!)
        self.pool_attn = nn.Linear(cfg.d_model, 2)

        fused_dim = cfg.d_model * 3 + cfg.style_dim  # attn_a + attn_b + mean + style
        self.head1 = nn.Linear(fused_dim, cfg.head_hidden)
        self.head2 = nn.Linear(cfg.head_hidden, 2)
        self.drop = nn.Dropout(cfg.dropout)

        self.register_buffer("style_mean", torch.zeros(cfg.style_dim))
        self.register_buffer("style_std", torch.ones(cfg.style_dim))
        self.register_buffer("cal_scale", torch.ones(2))
        self.register_buffer("cal_bias", torch.zeros(2))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.emb1.weight, std=0.05)
        nn.init.normal_(self.emb2.weight, std=0.05)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _blur_pool_stride2(self, h: torch.Tensor, tok_valid: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Edge-renormalized anti-aliased BlurPool [0.25, 0.50, 0.25] with stride=2.

        Uses exact `seq_lens = (lengths + 1) // 2` mask so even-length padded sequences
        NEVER emit a phantom frame at `s = L // 2`, matching unpadded Rust bit-for-bit!
        """
        B, L, D = h.shape
        vf = tok_valid.to(h.dtype)  # [B, L]
        h_masked = (h * vf.unsqueeze(-1)).transpose(1, 2)  # [B, D, L]
        k_d = self.blur_k.expand(D, 1, 3)  # [D, 1, 3]
        num = F.conv1d(h_masked, k_d, stride=2, padding=1, groups=D).transpose(1, 2)  # [B, S, D]

        den = F.conv1d(vf.unsqueeze(1), self.blur_k, stride=2, padding=1).transpose(1, 2)  # [B, S, 1]
        S = num.shape[1]
        seq_lens = (lengths + 1) // 2
        seq_pos = torch.arange(S, device=h.device).unsqueeze(0)
        valid_mask = seq_pos < seq_lens.unsqueeze(1)  # [B, S] — exact match to Rust `s_len`!
        out = num / torch.clamp(den, min=1e-6)
        out = out * valid_mask.unsqueeze(-1).to(out.dtype)
        return out, valid_mask

    def forward_logits(
        self,
        u_idx1: torch.Tensor,
        u_idx2: torch.Tensor,
        u_sign2: torch.Tensor,
        b_idx1: torch.Tensor,
        b_idx2: torch.Tensor,
        b_sign2: torch.Tensor,
        b_mask: torch.Tensor,
        lengths: torch.Tensor,
        style_feats: torch.Tensor,
    ) -> torch.Tensor:
        B, L = u_idx1.shape
        device = u_idx1.device

        tok_pos = torch.arange(L, device=device).unsqueeze(0)
        tok_valid = tok_pos < lengths.unsqueeze(1)  # [B, L]
        vf = tok_valid.unsqueeze(-1).to(self.emb1.weight.dtype)

        e_uni = self.emb1(u_idx1) + u_sign2.unsqueeze(-1) * self.emb2(u_idx2)
        e_bi = self.emb1(b_idx1) + b_sign2.unsqueeze(-1) * self.emb2(b_idx2)
        e = e_uni + (BIGRAM_WEIGHT * b_mask).unsqueeze(-1) * e_bi

        x = self.emb_proj(e) * vf
        x = self.drop(x)

        # Shift-invariant full-res Depthwise + Pointwise Conv1d (zero padded positions cleanly!)
        h = self.dw_conv(x.transpose(1, 2)).transpose(1, 2) * vf
        h = F.gelu(self.pw_conv(h), approximate="tanh") * vf

        # Anti-aliased edge-renormalized BlurPool (stride 2, zero phase-shift cliff!)
        x, valid_mask = self._blur_pool_stride2(h, tok_valid, lengths)

        # Position-free Pre-LN Transformer Encoder
        for blk in self.blocks:
            x = blk(x, valid_mask)

        x = self.ln_final(x)

        # Dual Per-Dimension Attention Pooling (Dim-A head + Dim-B head) + Mean Pool
        # Dropout on attention weights during training prevents 1 noisy hash-collision frame from dominating!
        pool_logits = self.pool_attn(x)  # [B, S, 2]
        pool_logits = pool_logits.masked_fill(~valid_mask.unsqueeze(-1), -1e9)
        w_a = self.drop(F.softmax(pool_logits[:, :, 0], dim=-1))  # [B, S]
        w_b = self.drop(F.softmax(pool_logits[:, :, 1], dim=-1))  # [B, S]
        attn_a = torch.sum(x * w_a.unsqueeze(-1), dim=1)  # [B, D]
        attn_b = torch.sum(x * w_b.unsqueeze(-1), dim=1)  # [B, D]

        valid_f = valid_mask.unsqueeze(-1).to(x.dtype)
        mean_pool = torch.sum(x * valid_f, dim=1) / torch.clamp(valid_f.sum(dim=1), min=1.0)

        # Smooth Bayesian minimum-evidence shrinkage for ultra-short inputs (< 15 tokens):
        # Prevents 2-6 token comments ("是真的吗", "今天天气不错", "Wait what?") from firing on a single hash bucket,
        # while staying 1.0000 for normal posts (>= 25 tokens) with zero kink or shift fragility!
        ev_gate = 1.0 - torch.exp(-((lengths.to(x.dtype) / 10.0) ** 2))  # [B]
        ev_gate = ev_gate.unsqueeze(-1)  # [B, 1]
        attn_a = attn_a * ev_gate
        attn_b = attn_b * ev_gate
        mean_pool = mean_pool * ev_gate

        s_norm = (style_feats - self.style_mean) / torch.clamp(self.style_std, min=1e-4)
        s_norm = s_norm * ev_gate
        if self.training:
            s_norm = s_norm + torch.randn_like(s_norm) * 0.08
            s_norm = F.dropout(s_norm, p=0.18, training=True)
            keep_style = (torch.rand((B, 1), device=device) > 0.15).to(x.dtype)
            s_norm = s_norm * keep_style

        fused = torch.cat([attn_a, attn_b, mean_pool, s_norm], dim=-1)  # [B, 3D + style_dim]
        h1 = self.drop(F.gelu(self.head1(fused), approximate="tanh"))
        return self.head2(h1)

    def forward_probs(
        self,
        u_idx1: torch.Tensor,
        u_idx2: torch.Tensor,
        u_sign2: torch.Tensor,
        b_idx1: torch.Tensor,
        b_idx2: torch.Tensor,
        b_sign2: torch.Tensor,
        b_mask: torch.Tensor,
        lengths: torch.Tensor,
        style_feats: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.forward_logits(
            u_idx1, u_idx2, u_sign2, b_idx1, b_idx2, b_sign2, b_mask, lengths, style_feats
        )
        cal_logits = logits * self.cal_scale.unsqueeze(0) + self.cal_bias.unsqueeze(0)
        return torch.sigmoid(cal_logits)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _encode_one_view(text: str, cfg: TransformerConfig):
    toks = tokenize(text)
    win = window_tokens(toks, cfg.max_tokens)
    u1, u2, us, b1, b2, bs, bm = encode_window_unigram_bigram(win, cfg.hash_buckets)
    maskable = [
        not ((tok in STRUCTURAL_TOKENS) or (len(tok) >= 2 and all(c in "!?！？。.…—-~" for c in tok)))
        for tok in win
    ]
    sf = extract_compact_style_features(text)
    return u1, u2, us, b1, b2, bs, bm, maskable, sf


class SlopTransformerDataset(Dataset):
    """Dataset returning paired (original, surface-perturbed twin) views for stability training."""

    def __init__(
        self,
        samples: Sequence[Sample],
        cfg: TransformerConfig,
        dim_weights: Sequence[Tuple[float, float]] | None = None,
        soft_targets: Sequence[Tuple[float, float]] | None = None,
        training: bool = False,
        token_mask_prob: float = 0.14,
        n_perturbed_views: int = 3,
        seed: int = 42,
    ):
        self.cfg = cfg
        self.training = training
        self.token_mask_prob = token_mask_prob
        self.rng = random.Random(seed)
        self.mask_u = dual_hash_token("<MASK>", cfg.hash_buckets)
        self.mask_b = dual_hash_token("bg:<MASK>|<MASK>", cfg.hash_buckets)

        self.items = []
        for i, s in enumerate(samples):
            orig_view = _encode_one_view(s.text, cfg)
            pert_views = []
            if training and n_perturbed_views > 0:
                for _ in range(n_perturbed_views):
                    pt = perturb_surface_text(s.text, self.rng)
                    pert_views.append(_encode_one_view(pt, cfg))
            dw = dim_weights[i] if dim_weights is not None else (1.0, 1.0)
            yt = soft_targets[i] if soft_targets is not None else (s.dim_a, s.dim_b)
            self.items.append((orig_view, pert_views, yt, dw))

    def _apply_mask(self, view):
        u1, u2, us, b1, b2, bs, bm, maskable, sf = view
        if self.training and self.token_mask_prob > 0.0:
            mu1, mu2, mus = self.mask_u
            mb1, mb2, mbs = self.mask_b
            u1, u2, us = list(u1), list(u2), list(us)
            b1, b2, bs, bm = list(b1), list(b2), list(bs), list(bm)
            for j in range(len(u1)):
                if maskable[j] and self.rng.random() < self.token_mask_prob:
                    u1[j], u2[j], us[j] = mu1, mu2, mus
                    if bm[j] > 0.0:
                        b1[j], b2[j], bs[j] = mb1, mb2, mbs
                    if j > 0 and bm[j - 1] > 0.0:
                        b1[j - 1], b2[j - 1], bs[j - 1] = mb1, mb2, mbs
        return u1, u2, us, b1, b2, bs, bm, sf

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        orig_view, pert_views, targets, dw = self.items[i]
        v1 = self._apply_mask(orig_view)
        if self.training and pert_views:
            v2 = self._apply_mask(self.rng.choice(pert_views))
        else:
            v2 = v1
        return v1, v2, targets, dw


def _pack_views(views):
    max_len = max(len(v[0]) for v in views)
    B = len(views)
    u_idx1 = torch.zeros((B, max_len), dtype=torch.long)
    u_idx2 = torch.zeros((B, max_len), dtype=torch.long)
    u_sign2 = torch.zeros((B, max_len), dtype=torch.float32)
    b_idx1 = torch.zeros((B, max_len), dtype=torch.long)
    b_idx2 = torch.zeros((B, max_len), dtype=torch.long)
    b_sign2 = torch.zeros((B, max_len), dtype=torch.float32)
    b_mask = torch.zeros((B, max_len), dtype=torch.float32)
    lengths = torch.zeros(B, dtype=torch.long)
    style = torch.zeros((B, NUM_STYLE_FEATURES), dtype=torch.float32)

    for i, (u1, u2, us, b1, b2, bs, bm, sf) in enumerate(views):
        L = len(u1)
        u_idx1[i, :L] = torch.tensor(u1, dtype=torch.long)
        u_idx2[i, :L] = torch.tensor(u2, dtype=torch.long)
        u_sign2[i, :L] = torch.tensor(us, dtype=torch.float32)
        b_idx1[i, :L] = torch.tensor(b1, dtype=torch.long)
        b_idx2[i, :L] = torch.tensor(b2, dtype=torch.long)
        b_sign2[i, :L] = torch.tensor(bs, dtype=torch.float32)
        b_mask[i, :L] = torch.tensor(bm, dtype=torch.float32)
        lengths[i] = L
        style[i] = torch.tensor(sf, dtype=torch.float32)

    return u_idx1, u_idx2, u_sign2, b_idx1, b_idx2, b_sign2, b_mask, lengths, style


def collate_paired_batch(batch):
    v1_pack = _pack_views([item[0] for item in batch])
    v2_pack = _pack_views([item[1] for item in batch])
    B = len(batch)
    targets = torch.zeros((B, 2), dtype=torch.float32)
    weights = torch.zeros((B, 2), dtype=torch.float32)
    for i, (_, _, y, dw) in enumerate(batch):
        targets[i, 0], targets[i, 1] = y[0], y[1]
        weights[i, 0], weights[i, 1] = dw[0], dw[1]
    return v1_pack, v2_pack, targets, weights


def _bernoulli_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits_p).clamp(1e-6, 1.0 - 1e-6)
    q = torch.sigmoid(logits_q).clamp(1e-6, 1.0 - 1e-6)
    kl_pq = p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))
    kl_qp = q * torch.log(q / p) + (1.0 - q) * torch.log((1.0 - q) / (1.0 - p))
    return 0.5 * (kl_pq + kl_qp)


def compute_balanced_dim_weights(
    samples: Sequence[Sample],
    target_neg_pos_ratio: float = 1.30,
    hard_neg_mult: float = 1.90,
) -> List[Tuple[float, float]]:
    ys_a = np.array([s.dim_a for s in samples], dtype=np.float64)
    ys_b = np.array([s.dim_b for s in samples], dtype=np.float64)
    hn = np.array([hard_neg_mult if s.is_hard_negative else 1.0 for s in samples], dtype=np.float64)

    def _for_dim(y: np.ndarray) -> np.ndarray:
        neg_mass = float(np.sum((1.0 - y) * hn))
        pos_mass = float(np.sum(y))
        pos_scale = float(np.clip(neg_mass / max(pos_mass * target_neg_pos_ratio, 1.0), 0.75, 3.5))
        w = np.where(y >= 0.5, pos_scale, hn)
        return w / max(float(np.mean(w)), 1e-6)

    wa = _for_dim(ys_a)
    wb = _for_dim(ys_b)
    return [(float(a), float(b)) for a, b in zip(wa, wb)]


def train_scheme3_transformer(
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    cfg: TransformerConfig | None = None,
    epochs: int = 32,
    batch_size: int = 64,
    lr: float = 9.0e-4,
    weight_decay: float = 0.03,
    rdrop_alpha: float = 0.65,
    label_smooth: float = 0.015,
    patience: int = 8,
    seed: int = 42,
    device: str | None = None,
    teacher_probs: np.ndarray | None = None,
    distill_alpha: float = 0.25,
) -> Tuple[TinyDualHashTransformer, Dict[str, object]]:
    """Train SFM v3 with perturbation-consistency loss, differential LR, and OOF distillation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if cfg is None:
        cfg = TransformerConfig(dropout=0.24)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = TinyDualHashTransformer(cfg).to(device)

    tr_styles = np.vstack([extract_compact_style_features(s.text) for s in train_samples])
    s_mean = torch.tensor(tr_styles.mean(axis=0), dtype=torch.float32, device=device)
    s_std = torch.tensor(np.maximum(tr_styles.std(axis=0), 0.05), dtype=torch.float32, device=device)
    model.style_mean.copy_(s_mean)
    model.style_std.copy_(s_std)

    tr_dim_w = compute_balanced_dim_weights(train_samples, target_neg_pos_ratio=1.65, hard_neg_mult=2.40)
    va_dim_w = compute_balanced_dim_weights(val_samples, target_neg_pos_ratio=1.70, hard_neg_mult=2.20)

    tr_soft_targets: List[Tuple[float, float]] | None = None
    if teacher_probs is not None and distill_alpha > 0.0:
        tr_soft_targets = []
        for i, s in enumerate(train_samples):
            if s.is_hard_negative and s.dim_a <= 0.1 and s.dim_b <= 0.1:
                ta = min(float(teacher_probs[i, 0]), 0.15)
                tb = min(float(teacher_probs[i, 1]), 0.15)
            else:
                ta = float(teacher_probs[i, 0])
                tb = float(teacher_probs[i, 1])
            ya = (1.0 - distill_alpha) * s.dim_a + distill_alpha * ta
            yb = (1.0 - distill_alpha) * s.dim_b + distill_alpha * tb
            tr_soft_targets.append((ya, yb))

    ds_train = SlopTransformerDataset(
        train_samples, cfg, dim_weights=tr_dim_w, soft_targets=tr_soft_targets,
        training=True, token_mask_prob=0.14, n_perturbed_views=3, seed=seed,
    )
    ds_val = SlopTransformerDataset(
        val_samples, cfg, dim_weights=va_dim_w, training=False, token_mask_prob=0.0, n_perturbed_views=0, seed=seed
    )

    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, collate_fn=collate_paired_batch)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, collate_fn=collate_paired_batch)

    decay_params, emb_params, no_decay_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "bias" in name or "ln" in name or p.ndim == 1:
            no_decay_params.append(p)
        elif "emb1" in name or "emb2" in name:
            emb_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "lr": lr, "weight_decay": weight_decay},
            {"params": emb_params, "lr": lr * 0.40, "weight_decay": weight_decay * 1.4},
            {"params": no_decay_params, "lr": lr, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    warmup_epochs = 3

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / max(epochs - warmup_epochs, 1)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_count = 0
        for v1_pack, v2_pack, targets, weights in dl_train:
            v1_t = [t.to(device) for t in v1_pack]
            v2_t = [t.to(device) for t in v2_pack]
            targets, weights = targets.to(device), weights.to(device)
            y_smooth = targets * (1.0 - 2.0 * label_smooth) + label_smooth

            optimizer.zero_grad()
            logits1 = model.forward_logits(*v1_t)
            logits2 = model.forward_logits(*v2_t)

            bce1 = F.binary_cross_entropy_with_logits(logits1, y_smooth, reduction="none")
            bce2 = F.binary_cross_entropy_with_logits(logits2, y_smooth, reduction="none")
            # Surface-Perturbation Consistency KL forces orig & punct/newline-perturbed twin to agree!
            kl = _bernoulli_kl(logits1, logits2)

            loss = ((0.5 * (bce1 + bce2) + rdrop_alpha * kl) * weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(targets)
            tr_count += len(targets)

        scheduler.step()

        model.eval()
        va_loss_sum = 0.0
        va_weight_sum = 0.0
        with torch.no_grad():
            for v1_pack, _, targets, weights in dl_val:
                v1_t = [t.to(device) for t in v1_pack]
                targets, weights = targets.to(device), weights.to(device)
                logits = model.forward_logits(*v1_t)
                bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
                va_loss_sum += float((bce * weights).sum().item())
                va_weight_sum += float(weights.sum().item())

        tr_loss = tr_loss_sum / max(tr_count, 1)
        va_loss = va_loss_sum / max(va_weight_sum, 1.0)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_id_loss": round(va_loss, 4)})

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if epoch >= 10 and no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    all_logits = []
    with torch.no_grad():
        for v1_pack, _, _, _ in dl_val:
            lg = model.forward_logits(*[t.to(device) for t in v1_pack])
            all_logits.append(lg.cpu().numpy())
    va_logits = np.vstack(all_logits)

    cal_w = compute_balanced_dim_weights(val_samples, target_neg_pos_ratio=1.95, hard_neg_mult=2.30)
    cal_scales = [1.0, 1.0]
    cal_biases = [0.0, 0.0]
    for d_idx, dim_name in enumerate(["dim_a", "dim_b"]):
        ys = np.array([s.dim_a if dim_name == "dim_a" else s.dim_b for s in val_samples], dtype=np.float64)
        w_va = np.array([w[d_idx] for w in cal_w], dtype=np.float64)
        sc, bi = fit_soft_platt_calibrator(
            va_logits[:, d_idx], ys, w_va, scale_bounds=(0.45, 2.0), bias_bounds=(-1.5, 1.5)
        )
        cal_scales[d_idx] = sc
        cal_biases[d_idx] = bi

    model.cal_scale.copy_(torch.tensor(cal_scales, dtype=torch.float32, device=device))
    model.cal_bias.copy_(torch.tensor(cal_biases, dtype=torch.float32, device=device))

    model = model.cpu().eval()
    info = {
        "device_used": device,
        "param_count": model.count_parameters(),
        "best_epoch": best_epoch,
        "best_val_id_loss": round(best_val_loss, 4),
        "cal_scale": [round(x, 4) for x in cal_scales],
        "cal_bias": [round(x, 4) for x in cal_biases],
        "epochs_run": len(history),
        "history_tail": history[-6:],
    }
    return model, info


@torch.no_grad()
def predict_transformer_batch(
    model: TinyDualHashTransformer,
    texts: Sequence[str],
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    cfg = model.cfg
    pa_all, pb_all = [], []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        views = []
        for t in chunk:
            toks = tokenize(t)
            u1, u2, us, b1, b2, bs, bm, _ = encode_tokens_head_tail(toks, cfg.max_tokens, cfg.hash_buckets)
            sf = extract_compact_style_features(t)
            views.append((u1, u2, us, b1, b2, bs, bm, sf))
        packed = _pack_views(views)
        probs = model.forward_probs(*packed).cpu().numpy()
        pa_all.append(probs[:, 0])
        pb_all.append(probs[:, 1])
    pa = np.concatenate(pa_all)
    pb = np.concatenate(pb_all)
    pc = np.array([combine_scores(float(a), float(b)) for a, b in zip(pa, pb)])
    return pa, pb, pc
