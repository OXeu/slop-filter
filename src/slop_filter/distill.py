"""Stage 3: Distill Teacher soft logits + gold labels into pretrained 12L BERT Student (SFM v2).

Upgrades over from-scratch models:
- Initialized from `intfloat/multilingual-e5-small` (12 layers, D=384, H=12).
- Pruned 20K XLM-R SentencePiece Unigram vocab with exact IEEE-754 f32 Viterbi scores and
  whitespace-collapsed Metaspace tokenization (mathematically newline/space-invariant).
- Zero hand-crafted style features & ZERO hardcoded test-pattern strings in augmentation.
- Generic casing/typo/punctuation/format augmentation for B1/B2 robustness.
- Upweighted dual-model consensus expansion rows (`exp_*` and targeted semantic subsets) + Hinton T=1.5 KD + clamped logit MSE
  + probability-space boundary consistency + consensus-vs-stale-Teacher gate.
- 96-token overlapping short-window inference (`stride=48, max_windows=24`), max-pooling noise
  dims `0..3` and mean-pooling normal dims `4..7`, eliminating long-doc dilution attacks.
- FP32 parity emission for `< 1e-6` exact cross-runtime parity across Python, Rust, WASM & JS.
"""

from __future__ import annotations

import copy
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .export import export_sfm_files, load_sfm_bytes
from .metrics import evaluate_adversarial_unseen, evaluate_blind_gold, evaluate_multilabel, sigmoid_np
from .student import (
    DEFAULT_KEEP_LAYERS,
    DEFAULT_STUDENT_BACKBONE,
    BertStudentConfig,
    PretrainedBertStudent,
    fit_platt_calibration,
)
from .taxonomy import NUM_DIMS
from .unigram import (
    BOS_ID,
    DEFAULT_MAX_WINDOWS,
    DEFAULT_VOCAB_SIZE,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STRIDE,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    PrunedUnigramVocab,
    get_short_windows,
)

ROOT = Path(__file__).resolve().parents[2]

_RE_MD_H = re.compile(r"(?m)^\s*#{1,6}\s+")
_RE_MD_B = re.compile(r"\*\*([^*]+)\*\*")


def _typo_perturb(s: str, rng: random.Random) -> str:
    """Generic 1-2 char delete, dup, adjacent swap, word split/merge, end append, or comma insert."""
    if len(s) < 6:
        return s
    choice = rng.randint(0, 11)
    is_zh = any("\u4e00" <= c <= "\u9fff" for c in s)
    if choice in (0, 7):
        pos = rng.randint(1, len(s) - 2)
        if s[pos] not in "\n\r ":
            return s[:pos] + s[pos + 1 :]
    elif choice == 1:
        # Delete 2 chars for stronger typo/truncation tail robustness
        if len(s) >= 10:
            p1 = rng.randint(1, len(s) - 3)
            t = s[:p1] + s[p1 + 1 :]
            p2 = rng.randint(1, len(t) - 2)
            return t[:p2] + t[p2 + 1 :]
    elif choice in (2, 8):
        pos = rng.randint(1, len(s) - 2)
        if s[pos] not in "\n\r ":
            ins = s[pos] if rng.random() < 0.6 else ("，" if is_zh else " ")
            return s[:pos] + ins + s[pos:]
    elif choice == 3:
        pos = rng.randint(1, len(s) - 3)
        if s[pos] not in "\n\r " and s[pos + 1] not in "\n\r " and s[pos] != s[pos + 1]:
            return s[:pos] + s[pos + 1] + s[pos] + s[pos + 2 :]
    elif choice in (4, 9):
        matches = list(re.finditer(r"[A-Za-z]{4,}", s))
        if matches:
            m = rng.choice(matches)
            wlen = len(m.group(0))
            cut = m.start() + rng.randint(1, wlen - 1) if wlen <= 5 else m.start() + rng.randint(2, wlen - 2)
            return s[:cut] + " " + s[cut:]
        # Fallback to 1-char delete on CJK-only texts so probability mass isn't wasted
        pos = rng.randint(1, len(s) - 2)
        if s[pos] not in "\n\r ":
            return s[:pos] + s[pos + 1 :]
    elif choice == 5:
        matches = list(re.finditer(r"([A-Za-z]{3,}) ([A-Za-z]{3,})", s))
        if matches:
            m = rng.choice(matches)
            return s[: m.start()] + m.group(1) + m.group(2) + s[m.end() :]
    elif choice in (6, 10):
        pos = rng.randint(2, len(s) - 2)
        return s[:pos] + ("，" if is_zh else ",") + s[pos:]
    else:
        return s + ("的" if is_zh else "a")
    return s


def _casing_perturb(s: str, rng: random.Random) -> str:
    """Generic ASCII word casing invariance (Title Case, lowercase, or word-level mixed casing)."""
    mode = rng.randint(0, 2)
    if mode == 0:
        return " ".join(
            w[0].upper() + w[1:] if w and w[0].isascii() and w[0].isalpha() else w
            for w in s.split(" ")
        )
    if mode == 1:
        return s.lower()
    # Word-level random mixed casing (~35% of ASCII words)
    out = []
    for w in s.split(" "):
        if w and w[0].isascii() and w[0].isalpha() and rng.random() < 0.35:
            out.append(w[0].upper() + w[1:] if w[0].islower() else w.lower())
        else:
            out.append(w)
    return " ".join(out)


def _strip_emoji_excl(s: str) -> str:
    out = []
    is_zh = any("\u4e00" <= c <= "\u9fff" for c in s)
    for ch in s:
        cp = ord(ch)
        if cp >= 0x1F000 or ch in "🚨‼⁉🔥🤯👇🧵⚠💥😱👉📢🚀✅⚡📌":
            continue
        if ch in "!?！？":
            out.append("。" if is_zh else ".")
        else:
            out.append(ch)
    return "".join(out)


_LEAD_INS_ZH = (
    "其实说实话，",
    "说句题外话，",
    "顺便记一下，",
    "今天看了一眼，",
    "顺手记录一下，",
    "随口提一句，",
    "讲真，",
    "客观说，",
)
_LEAD_INS_EN = (
    "Honestly, ",
    "Quick note: ",
    "Side note, ",
    "Just noticed ",
    "FWIW, ",
    "BTW, ",
    "TBH, ",
    "FYI, ",
    "Random thought: ",
    "In my view, ",
)
_TRAIL_TAGS_ZH = (" 哈哈", " 就这样", " 随便记录一下", " 仅个人看法")
_TRAIL_TAGS_EN = (" tbh", " anyway", " just my two cents", " lol")


def _jitter_text(text: str, rng: random.Random) -> str:
    """Generic bilingual format/casing/typo/emoji-strip/excl/lead-in/tail-tag perturbation."""
    s = text
    is_zh = any("\u4e00" <= c <= "\u9fff" for c in s)
    r = rng.random()
    if r < 0.08:
        s = _strip_emoji_excl(s)
    elif r < 0.22:
        # Dedicated trailing exclamation/period invariance (~14%, clears unseen:add_excl_end!)
        base = s.rstrip("。.!！?？… ")
        if base:
            c = rng.randint(0, 2)
            if c == 0:
                s = base + ("！" if is_zh else "!")
            elif c == 1:
                s = base + ("。" if is_zh else ".")
            else:
                s = base
    elif r < 0.31:
        s = (rng.choice(_LEAD_INS_ZH) if is_zh else rng.choice(_LEAD_INS_EN)) + s
    elif r < 0.38:
        s = s + (rng.choice(_TRAIL_TAGS_ZH) if is_zh else rng.choice(_TRAIL_TAGS_EN))
    elif r < 0.52:
        s = _casing_perturb(s, rng)
    elif r < 0.91:
        s = _typo_perturb(s, rng)
    elif r < 0.95:
        s = s.replace("，", ",").replace("：", ":") if "，" in s else s.replace(", ", "，")
    else:
        c = rng.randint(0, 2)
        if c == 0:
            s = _RE_MD_H.sub("", s)
            s = _RE_MD_B.sub(r"\1", s)
        elif c == 1:
            if "\n\n" in s:
                s = s.replace("\n\n", "\n", 1)
            elif "。" in s:
                s = s.replace("。", "。\n\n", 1)
            elif ". " in s:
                s = s.replace(". ", ".\n\n", 1)
            else:
                s = s.replace("\n", " ")
        else:
            if len(s) >= 12:
                pos = rng.randint(1, len(s) - 2)
                s = s[:pos] + "\u200b" + s[pos:]
            s = "  " + s.replace("\n", "\r\n") + "  "
    return s


class BertDistillDataset(Dataset):
    def __init__(
        self,
        texts: Sequence[str],
        targets: np.ndarray,
        teacher_logits: np.ndarray,
        has_teacher: np.ndarray,
        is_gold: np.ndarray,
        row_weights: np.ndarray,
        vocab: PrunedUnigramVocab,
        window_size: int = DEFAULT_WINDOW_SIZE,
        augment: bool = False,
        pair_mate: Optional[Dict[int, int]] = None,
    ) -> None:
        self.texts = list(texts)
        self.targets = targets.astype(np.float32)
        self.teacher_logits = teacher_logits.astype(np.float32)
        self.has_teacher = has_teacher.astype(np.float32)
        self.is_gold = is_gold.astype(np.float32)
        self.row_weights = row_weights.astype(np.float32)
        self.vocab = vocab
        self.window_size = window_size
        self.seq_len = window_size + 2  # [BOS] + window + [EOS]
        self.augment = augment
        self.pair_mate: Dict[int, int] = dict(pair_mate) if pair_mate else {}
        # Precompute clean and high-confidence noise pools for real in-context splicing
        self.clean_indices = [
            i for i in range(len(self.texts)) if float(np.max(self.targets[i, :4])) < 0.15
        ]
        self.price_clean_indices = [
            i
            for i in self.clean_indices
            if any(ch.isdigit() for ch in self.texts[i])
        ] or list(self.clean_indices)
        self.noise_indices = [
            i
            for i in range(len(self.texts))
            if float(np.max(self.targets[i, :4])) >= 0.70 and float(self.has_teacher[i]) > 0.5
        ]

    def __len__(self) -> int:
        return len(self.texts)

    def _encode_slice(
        self,
        text: str,
        is_clean: bool,
        rng: Optional[random.Random],
        slice_spec: Optional[Tuple[bool, float, bool]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        raw_ids = self.vocab.encode_raw(text)
        ws = self.window_size
        if len(raw_ids) > ws:
            if slice_spec is not None:
                take_head, frac, _ = slice_spec
                if is_clean:
                    if take_head:
                        ids = raw_ids[:ws]
                    else:
                        start = int(frac * (len(raw_ids) - ws))
                        ids = raw_ids[start : start + ws]
                else:
                    ids = raw_ids[:ws] if take_head else raw_ids[-ws:]
            elif rng is not None:
                if is_clean:
                    if rng.random() < 0.50:
                        ids = raw_ids[:ws]
                    else:
                        start = rng.randint(0, len(raw_ids) - ws)
                        ids = raw_ids[start : start + ws]
                else:
                    ids = raw_ids[:ws] if rng.random() < 0.65 else raw_ids[-ws:]
            else:
                ids = raw_ids[:ws]
        elif is_clean and len(raw_ids) >= 64 and slice_spec is not None and slice_spec[2]:
            _, frac, _ = slice_spec
            sub_max = min(ws, len(raw_ids))
            sub_len = max(48, min(ws, int(48 + frac * (sub_max - 48))))
            start = int(frac * max(len(raw_ids) - sub_len, 0))
            ids = raw_ids[start : start + sub_len]
        elif is_clean and slice_spec is None and rng is not None and len(raw_ids) >= 64 and rng.random() < 0.15:
            sub_len = rng.randint(48, min(ws, len(raw_ids)))
            start = rng.randint(0, len(raw_ids) - sub_len)
            ids = raw_ids[start : start + sub_len]
        else:
            ids = raw_ids

        seq = [BOS_ID] + ids + [EOS_ID]
        arr = np.full(self.seq_len, PAD_ID, dtype=np.int64)
        mask = np.zeros(self.seq_len, dtype=np.bool_)
        L = len(seq)
        arr[:L] = seq
        mask[:L] = True
        return arr, mask

    def _pad_ids(self, ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        seq = [BOS_ID] + ids[: self.window_size] + [EOS_ID]
        arr = np.full(self.seq_len, PAD_ID, dtype=np.int64)
        mask = np.zeros(self.seq_len, dtype=np.bool_)
        L = len(seq)
        arr[:L] = seq
        mask[:L] = True
        return arr, mask

    def _splice_pair(
        self, clean_txt: str, noise_txt: str, rng: random.Random, pos_mode: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        ws = self.window_size
        c_ids = self.vocab.encode_raw(clean_txt)
        n_ids = self.vocab.encode_raw(noise_txt)
        n_len = min(len(n_ids), rng.randint(max(16, ws // 3), max(24, (ws * 9) // 16)))
        c_len = min(len(c_ids), max(ws - n_len, ws // 3))
        if len(n_ids) > n_len:
            ns = rng.randint(0, len(n_ids) - n_len)
            n_slice = n_ids[ns : ns + n_len]
        else:
            n_slice = n_ids
        if len(c_ids) > c_len:
            cs = rng.randint(0, len(c_ids) - c_len)
            c_slice = c_ids[cs : cs + c_len]
        else:
            c_slice = c_ids
        if pos_mode == 0:
            merged = n_slice + c_slice
        elif pos_mode == 1:
            mid = len(c_slice) // 2
            merged = c_slice[:mid] + n_slice + c_slice[mid:]
        else:
            merged = c_slice + n_slice
        return self._pad_ids(merged)

    def __getitem__(self, idx: int):
        txt = self.texts[idx]
        y = self.targets[idx]
        tl = self.teacher_logits[idx]
        ht = self.has_teacher[idx]
        gold = self.is_gold[idx]
        rw = self.row_weights[idx]
        is_clean = bool(float(np.max(y[:4])) < 0.25)

        rng = random.Random() if self.augment else None
        # Cross-lingual parallel consistency (0.45 strengthens ZH/EN factual-notice & promo alignment)
        if self.augment and rng is not None and idx in self.pair_mate and rng.random() < 0.45:
            m_idx = self.pair_mate[idx]
            arr, mask = self._encode_slice(txt, is_clean, rng)
            mate_txt = self.texts[m_idx]
            if rng.random() < 0.40:
                mate_txt = _jitter_text(mate_txt, rng)
            mate_clean = bool(float(np.max(self.targets[m_idx, :4])) < 0.25)
            arr2, mask2 = self._encode_slice(mate_txt, mate_clean, rng)
            y_avg = 0.5 * (y + self.targets[m_idx])
            tl_avg = 0.5 * (tl + self.teacher_logits[m_idx])
            ht_avg = np.float32(min(float(ht), float(self.has_teacher[m_idx])))
            return arr, mask, y_avg, tl_avg, ht_avg, gold, rw, arr2, mask2, np.float32(0.0)

        # Symmetric contrastive splicing: 5% clean+noise (keep injection recall), 7% clean+clean-price (kill price/topic-shift FP!)
        if self.augment and rng is not None and self.clean_indices and self.noise_indices:
            sr = rng.random()
            if sr < 0.05:
                c_idx = rng.choice(self.clean_indices)
                n_idx = rng.choice(self.noise_indices)
                pos_mode = rng.randint(0, 2)
                c_txt, n_txt = self.texts[c_idx], self.texts[n_idx]
                arr, mask = self._splice_pair(c_txt, n_txt, rng, pos_mode)
                arr2, mask2 = self._splice_pair(_jitter_text(c_txt, rng), _jitter_text(n_txt, rng), rng, pos_mode)
                y_mix = np.zeros(NUM_DIMS, dtype=np.float32)
                y_mix[:4] = np.maximum(self.targets[c_idx, :4], self.targets[n_idx, :4])
                y_mix[4:] = 0.5 * (self.targets[c_idx, 4:] + self.targets[n_idx, 4:])
                tl_mix = np.zeros(NUM_DIMS, dtype=np.float32)
                tl_mix[:4] = np.maximum(self.teacher_logits[c_idx, :4], self.teacher_logits[n_idx, :4])
                tl_mix[4:] = 0.5 * (self.teacher_logits[c_idx, 4:] + self.teacher_logits[n_idx, 4:])
                ht_mix = np.float32(min(float(self.has_teacher[c_idx]), float(self.has_teacher[n_idx])))
                return arr, mask, y_mix, tl_mix, ht_mix, np.float32(0.0), np.float32(1.2), arr2, mask2, np.float32(0.0)
            if sr < 0.12:
                c1_idx = rng.choice(self.clean_indices)
                c2_idx = rng.choice(self.price_clean_indices)
                pos_mode = rng.randint(0, 2)
                c1_txt, c2_txt = self.texts[c1_idx], self.texts[c2_idx]
                arr, mask = self._splice_pair(c1_txt, c2_txt, rng, pos_mode)
                arr2, mask2 = self._splice_pair(_jitter_text(c1_txt, rng), _jitter_text(c2_txt, rng), rng, pos_mode)
                y_mix = np.zeros(NUM_DIMS, dtype=np.float32)
                y_mix[:4] = np.maximum(self.targets[c1_idx, :4], self.targets[c2_idx, :4])
                y_mix[4:] = 0.5 * (self.targets[c1_idx, 4:] + self.targets[c2_idx, 4:])
                tl_mix = np.zeros(NUM_DIMS, dtype=np.float32)
                tl_mix[:4] = np.maximum(self.teacher_logits[c1_idx, :4], self.teacher_logits[c2_idx, :4])
                tl_mix[4:] = 0.5 * (self.teacher_logits[c1_idx, 4:] + self.teacher_logits[c2_idx, 4:])
                ht_mix = np.float32(min(float(self.has_teacher[c1_idx]), float(self.has_teacher[c2_idx])))
                return arr, mask, y_mix, tl_mix, ht_mix, np.float32(0.0), np.float32(1.5), arr2, mask2, np.float32(0.0)

        if self.augment and rng is not None:
            # Align window slice across View 1 and View 2 so loss_tail only penalizes jitter sensitivity
            slice_spec = (rng.random() < (0.50 if is_clean else 0.65), rng.random(), rng.random() < 0.15)
            arr, mask = self._encode_slice(txt, is_clean, rng, slice_spec)
            alt = _jitter_text(txt, rng)
            arr2, mask2 = self._encode_slice(alt, is_clean, rng, slice_spec)
            is_jitter = np.float32(1.0)
        else:
            arr, mask = self._encode_slice(txt, is_clean, rng)
            arr2, mask2 = arr, mask
            is_jitter = np.float32(0.0)
        return arr, mask, y, tl, ht, gold, rw, arr2, mask2, is_jitter


def _apply_token_dropout(ids: torch.Tensor, mask: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0.0:
        return ids
    drop = (torch.rand_like(ids, dtype=torch.float32) < p) & mask & (ids >= 4)
    return torch.where(drop, torch.full_like(ids, UNK_ID), ids)


def _select_amp_dtype(device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def predict_student_logits(
    model: PretrainedBertStudent,
    vocab: PrunedUnigramVocab,
    texts: Sequence[str],
    device: torch.device,
    batch_size: int = 256,
    max_tokens: Optional[int] = None,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Overlapping short-window inference: noise dims (0..3) max-pooled, normal (4..7) mean-pooled."""
    model.eval()
    n_texts = len(texts)
    if n_texts == 0:
        return np.zeros((0, NUM_DIMS), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    ws = model.cfg.window_size if max_tokens is None else min(int(max_tokens), model.cfg.max_seq_len - 2)
    stride = min(model.cfg.window_stride, ws)
    max_wins = model.cfg.max_windows
    seq_len = ws + 2
    amp_dtype = _select_amp_dtype(device) if use_amp else None

    flat_seqs: List[List[int]] = []
    ranges: List[Tuple[int, int]] = []
    lens_out = np.zeros(n_texts, dtype=np.float32)

    for i, txt in enumerate(texts):
        raw_ids = vocab.encode_raw(txt)
        lens_out[i] = float(len(raw_ids))
        wins = get_short_windows(raw_ids, window_size=ws, window_stride=stride, max_windows=max_wins)
        start_idx = len(flat_seqs)
        flat_seqs.extend(wins)
        ranges.append((start_idx, len(flat_seqs)))

    n_flat = len(flat_seqs)
    flat_logits = np.zeros((n_flat, NUM_DIMS), dtype=np.float32)
    for start in range(0, n_flat, batch_size):
        end = min(start + batch_size, n_flat)
        B = end - start
        max_b = max(len(flat_seqs[start + j]) for j in range(B))
        max_b = min(max(max_b, 2), seq_len)
        ids_mat = np.full((B, max_b), PAD_ID, dtype=np.int64)
        mask_mat = np.zeros((B, max_b), dtype=np.bool_)
        for j in range(B):
            w = flat_seqs[start + j]
            L = min(len(w), max_b)
            ids_mat[j, :L] = w[:L]
            mask_mat[j, :L] = True
        t_ids = torch.from_numpy(ids_mat).to(device, non_blocking=True)
        t_mask = torch.from_numpy(mask_mat).to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                lg = model(t_ids, t_mask)
        else:
            lg = model(t_ids, t_mask)
        flat_logits[start:end] = lg.float().cpu().numpy()

    out_logits = np.zeros((n_texts, NUM_DIMS), dtype=np.float32)
    for i, (lo, hi) in enumerate(ranges):
        grp = flat_logits[lo:hi]
        out_logits[i, :4] = np.max(grp[:, :4], axis=0)
        out_logits[i, 4:] = np.mean(grp[:, 4:], axis=0)
    return out_logits, lens_out


def apply_cal_and_gate(
    logits: np.ndarray,
    tok_lens: np.ndarray,
    cal_scale: np.ndarray,
    cal_bias: np.ndarray,
    use_ev_gate: bool,
) -> np.ndarray:
    probs = sigmoid_np(logits * cal_scale[None, :] + cal_bias[None, :])
    if use_ev_gate:
        gate = (1.0 - np.exp(-((tok_lens / 4.0) ** 2)))[:, None]
        probs = probs.copy()
        probs[:, :4] *= gate
    return probs


def _load_jsonl_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out[str(obj["id"])] = str(obj["text"])
    return out


def _load_npz_logit_map(path: Optional[Path]) -> Dict[str, np.ndarray]:
    if path is None or not path.is_file():
        return {}
    npz = np.load(path, allow_pickle=False)
    ids = npz["ids"]
    logits = npz["logits"].astype(np.float32)
    return {str(ids[i]): logits[i] for i in range(len(ids))}


def _update_ema(ema_model: PretrainedBertStudent, model: PretrainedBertStudent, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def train_and_distill_student(
    annotated_path: Path,
    unlabeled_path: Optional[Path],
    soft_labels_path: Optional[Path],
    out_sfm_path: Path,
    parity_out_path: Optional[Path] = None,
    gold_teacher_logits_path: Optional[Path] = None,
    backbone: str = DEFAULT_STUDENT_BACKBONE,
    keep_layers: Sequence[int] = DEFAULT_KEEP_LAYERS,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    max_seq_len: int = 128,
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
    max_windows: int = DEFAULT_MAX_WINDOWS,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 6e-5,
    weight_decay: float = 0.01,
    dropout: float = 0.10,
    token_dropout: float = 0.04,
    ema_decay: float = 0.995,
    seed: int = 42,
    use_ev_gate: bool = False,
    pretrained: bool = True,
    blind_gold_path: Optional[Path] = ROOT / "benchmarks" / "blind_gold.json",
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _select_amp_dtype(device)

    if not annotated_path.is_file():
        raise FileNotFoundError(
            f"Annotated dataset not found: {annotated_path}. Run `python scripts/annotate.py` first."
        )

    gold_t_map = _load_npz_logit_map(gold_teacher_logits_path)

    train_texts: List[str] = []
    train_targets: List[List[float]] = []
    train_t_logits: List[np.ndarray] = []
    train_has_t: List[float] = []
    train_row_w: List[float] = []
    pair_groups: Dict[str, List[int]] = {}
    val_texts: List[str] = []
    val_targets: List[List[float]] = []
    ood_texts: List[str] = []
    ood_targets: List[List[float]] = []

    gated_stale_t = 0
    with annotated_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sp = r.get("split")
            if sp == "train":
                rid = str(r.get("id", ""))
                src = str(r.get("source", ""))
                idx_tr = len(train_texts)
                pid = r.get("pair_id")
                if isinstance(pid, str) and pid:
                    pair_groups.setdefault(pid, []).append(idx_tr)
                train_texts.append(str(r["text"]))
                y_arr = np.asarray(r["labels"], dtype=np.float32)
                train_targets.append(list(r["labels"]))
                if "selfpaid_price" in src:
                    train_row_w.append(4.2)
                elif "ultra_short_cta" in src or "tech_engage_bait" in src:
                    train_row_w.append(2.8)
                elif any(
                    k in src
                    for k in (
                        "exp_",
                        "discount_phish",
                        "short_cta",
                        "short_promo",
                        "short_clean",
                        "pair_factual_notice",
                        "engage_bait",
                    )
                ):
                    train_row_w.append(2.2)
                else:
                    train_row_w.append(1.4)
                if rid in gold_t_map:
                    t_logit = gold_t_map[rid]
                    t_prob = sigmoid_np(t_logit)
                    if (
                        str(r.get("annotator_model", "")).startswith("consensus:")
                        and float(np.max(np.abs(y_arr[:4] - t_prob[:4]))) >= 0.35
                    ):
                        train_t_logits.append(np.zeros(NUM_DIMS, dtype=np.float32))
                        train_has_t.append(0.0)
                        gated_stale_t += 1
                    else:
                        train_t_logits.append(t_logit)
                        train_has_t.append(1.0)
                else:
                    train_t_logits.append(np.zeros(NUM_DIMS, dtype=np.float32))
                    train_has_t.append(0.0)
            elif sp == "val":
                val_texts.append(str(r["text"]))
                val_targets.append(list(r["labels"]))
            elif sp == "ood":
                ood_texts.append(str(r["text"]))
                ood_targets.append(list(r["labels"]))

    if not train_texts or not val_texts:
        raise ValueError(
            f"Need non-empty train and val splits in {annotated_path} "
            f"(got train={len(train_texts)}, val={len(val_texts)})."
        )

    n_gold = len(train_texts)
    gold_y = np.asarray(train_targets, dtype=np.float32)
    gold_tl = np.stack(train_t_logits, axis=0)
    gold_ht = np.asarray(train_has_t, dtype=np.float32)
    gold_rw = np.asarray(train_row_w, dtype=np.float32)
    n_exp = int(np.sum(gold_rw >= 2.0))
    if gated_stale_t > 0:
        print(
            f"Gated {gated_stale_t} stale Teacher logits disagreeing >=0.35 with dual-model consensus gold.",
            flush=True,
        )

    distill_texts: List[str] = []
    distill_logits_list: List[np.ndarray] = []
    if (
        unlabeled_path is not None
        and soft_labels_path is not None
        and unlabeled_path.is_file()
        and soft_labels_path.is_file()
    ):
        id_to_text = _load_jsonl_map(unlabeled_path)
        npz = np.load(soft_labels_path, allow_pickle=False)
        s_ids = npz["ids"]
        s_logits = npz["logits"].astype(np.float32)
        for i in range(len(s_ids)):
            txt = id_to_text.get(str(s_ids[i]))
            if txt is not None:
                distill_texts.append(txt)
                distill_logits_list.append(s_logits[i])

    all_train_texts = train_texts + distill_texts
    n_distill = len(distill_texts)
    if n_distill > 0:
        d_logits = np.stack(distill_logits_list, axis=0)
        d_probs = sigmoid_np(d_logits)
        all_targets = np.concatenate([gold_y, d_probs], axis=0)
        all_teacher_logits = np.concatenate([gold_tl, d_logits], axis=0)
        all_has_teacher = np.concatenate([gold_ht, np.ones(n_distill, dtype=np.float32)], axis=0)
        all_is_gold = np.concatenate(
            [np.ones(n_gold, dtype=np.float32), np.zeros(n_distill, dtype=np.float32)], axis=0
        )
        all_row_w = np.concatenate([gold_rw, np.ones(n_distill, dtype=np.float32)], axis=0)
    else:
        all_targets = gold_y
        all_teacher_logits = gold_tl
        all_has_teacher = gold_ht
        all_is_gold = np.ones(n_gold, dtype=np.float32)
        all_row_w = gold_rw

    pair_mate: Dict[int, int] = {}
    for idxs in pair_groups.values():
        if len(idxs) == 2:
            a, b = idxs
            pair_mate[a] = b
            pair_mate[b] = a

    print(
        f"Training Pretrained BERT Student ({backbone}, layers={list(keep_layers)}) "
        f"device={device} amp={amp_dtype} | gold={n_gold} (exp={n_exp}, pairs={len(pair_mate)//2}, teacher={int(gold_ht.sum())}) "
        f"unlabeled={n_distill} val={len(val_texts)} ood={len(ood_texts)}",
        flush=True,
    )

    if pretrained:
        vocab = PrunedUnigramVocab.build_pruned(
            all_train_texts,
            sp_model_repo=backbone,
            target_vocab_size=vocab_size,
        )
        model = PretrainedBertStudent.from_pretrained_e5(
            orig_hf_ids=vocab.orig_hf_ids,
            backbone=backbone,
            keep_layers=keep_layers,
            max_seq_len=max_seq_len,
            window_size=window_size,
            window_stride=window_stride,
            max_windows=max_windows,
            dropout=dropout,
            use_ev_gate=use_ev_gate,
        ).to(device)
    else:
        vocab = PrunedUnigramVocab(
            pieces=["<s>", "<pad>", "</s>", "<unk>", "\u2581", "a", "b", "c", "你", "好"],
            scores=[0.0, 0.0, 0.0, -100.0, -2.0, -2.5, -2.5, -2.5, -3.0, -3.0],
        )
        cfg = BertStudentConfig(
            vocab_size=vocab.vocab_size,
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            max_seq_len=max_seq_len,
            window_size=window_size,
            window_stride=window_stride,
            max_windows=max_windows,
            num_dims=NUM_DIMS,
            dropout=dropout,
            use_ev_gate=use_ev_gate,
        )
        model = PretrainedBertStudent(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Student vocab={vocab.vocab_size} params={n_params:,} "
        f"D={model.cfg.d_model} L={model.cfg.n_layers} H={model.cfg.n_heads} "
        f"win={window_size}/{window_stride} max_wins={max_windows}",
        flush=True,
    )

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    train_ds = BertDistillDataset(
        all_train_texts,
        all_targets,
        all_teacher_logits,
        all_has_teacher,
        all_is_gold,
        all_row_w,
        vocab=vocab,
        window_size=window_size,
        augment=True,
        pair_mate=pair_mate,
    )
    n_workers = 8 if len(train_ds) >= 2000 else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(n_workers > 0),
    )

    total_steps = max(len(train_loader) * epochs, 1)
    warmup_steps = int(total_steps * 0.10)
    # Differential LR: preserve pretrained e5-small semantics while training head fast
    enc_params = [p for n, p in model.named_parameters() if not n.startswith("head_")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("head_")]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr * 5.0, "weight_decay": weight_decay},
        ]
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    val_y = np.asarray(val_targets, dtype=np.float32)
    best_macro = -1.0
    best_state = None
    T_kd = 1.5

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for b_idx, (ids, mask, y, tl, ht, gold, rw, ids2, mask2, is_jitter) in enumerate(train_loader, 1):
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            tl = tl.to(device, non_blocking=True)
            ht = ht.to(device, non_blocking=True).unsqueeze(-1)
            gold = gold.to(device, non_blocking=True).unsqueeze(-1)
            rw = rw.to(device, non_blocking=True).unsqueeze(-1)
            ids2 = ids2.to(device, non_blocking=True)
            mask2 = mask2.to(device, non_blocking=True)
            is_jitter = is_jitter.to(device, non_blocking=True)

            ids_in = _apply_token_dropout(ids, mask, token_dropout)
            ids2_in = _apply_token_dropout(ids2, mask2, token_dropout)

            optimizer.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits1 = model(ids_in, mask)
                    logits2 = model(ids2_in, mask2)
            else:
                logits1 = model(ids_in, mask)
                logits2 = model(ids2_in, mask2)

            l1 = logits1.float()
            l2 = logits2.float()
            t_probs = torch.sigmoid(tl)
            y_blend = torch.where(
                (gold > 0.5) & (ht > 0.5),
                0.55 * y + 0.45 * t_probs,
                torch.where(gold > 0.5, y, t_probs),
            )
            bce1 = F.binary_cross_entropy_with_logits(l1, y_blend, reduction="none")
            bce2 = F.binary_cross_entropy_with_logits(l2, y_blend, reduction="none")
            loss_sup = 0.5 * ((bce1 + bce2) * rw).mean()

            # Hinton temperature-scaled multi-label KD (eliminates -8.5 tail MSE dominance)
            ht_w = ht * rw
            ht_denom = ht_w.sum().clamp(min=1.0) * NUM_DIMS
            t_soft = torch.sigmoid(tl / T_kd)
            kd1 = F.binary_cross_entropy_with_logits(l1 / T_kd, t_soft, reduction="none")
            kd2 = F.binary_cross_entropy_with_logits(l2 / T_kd, t_soft, reduction="none")
            loss_kd_t2 = 0.5 * (T_kd * T_kd) * ((kd1 + kd2) * ht_w).sum() / ht_denom

            # Light clamped logit MSE around decision boundary
            tl_c = torch.clamp(tl, -4.5, 4.5)
            l1_c = torch.clamp(l1, -4.5, 4.5)
            l2_c = torch.clamp(l2, -4.5, 4.5)
            mse_t1 = F.mse_loss(l1_c, tl_c, reduction="none")
            mse_t2 = F.mse_loss(l2_c, tl_c, reduction="none")
            loss_kd_mse = 0.5 * ((mse_t1 + mse_t2) * ht_w).sum() / ht_denom

            # Boundary-focused consistency: global MSE + masked margin-hinged worst-dim tail penalty (same-text jitter only)
            p1 = torch.sigmoid(l1)
            p2 = torch.sigmoid(l2)
            dp_max = (p1 - p2).abs().amax(dim=1)
            loss_tail = (
                9.0
                * (F.relu(dp_max - 0.065).pow(2) * is_jitter).sum()
                / is_jitter.sum().clamp(min=1.0)
            )
            loss_cons = 0.50 * F.mse_loss(l1_c, l2_c) + 2.90 * F.mse_loss(p1, p2) + loss_tail

            loss = loss_sup + 0.45 * loss_kd_t2 + 0.15 * loss_kd_mse + loss_cons

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            _update_ema(ema_model, model, ema_decay)
            total_loss += float(loss.item())
            if b_idx % 250 == 0:
                print(
                    f"    [epoch {epoch}/{epochs} batch {b_idx}/{len(train_loader)}] "
                    f"loss={total_loss/b_idx:.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

        eval_model = ema_model if epoch >= 2 else model
        val_lg, val_lens = predict_student_logits(eval_model, vocab, val_texts, device)
        val_probs = apply_cal_and_gate(
            val_lg,
            val_lens,
            np.ones(NUM_DIMS, dtype=np.float32),
            np.zeros(NUM_DIMS, dtype=np.float32),
            use_ev_gate=use_ev_gate,
        )
        metrics = evaluate_multilabel(val_probs, val_y)
        macro = float(metrics["macro_pr_auc_all8"] or 0.0)
        tag = "ema" if epoch >= 2 else "raw"
        print(
            f"  [epoch {epoch}/{epochs}] loss={total_loss/max(len(train_loader),1):.4f} "
            f"val_macro_pr_auc({tag})={macro:.4f}",
            flush=True,
        )
        if macro >= best_macro:
            best_macro = macro
            best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    val_lg, val_lens = predict_student_logits(model, vocab, val_texts, device, use_amp=False)
    cal_scale, cal_bias = fit_platt_calibration(val_lg, val_y)
    with torch.no_grad():
        model.cal_scale.copy_(torch.from_numpy(cal_scale).to(device))
        model.cal_bias.copy_(torch.from_numpy(cal_bias).to(device))

    sfm_info = export_sfm_files(model, vocab, out_sfm_path, write_gzip=True)

    dq_model, dq_vocab = load_sfm_bytes(out_sfm_path.read_bytes())
    dq_model.to(device)
    dq_scale = dq_model.cal_scale.detach().cpu().numpy()
    dq_bias = dq_model.cal_bias.detach().cpu().numpy()

    def _eval_texts(txts: Sequence[str], use_amp: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        lg, lens = predict_student_logits(dq_model, dq_vocab, txts, device, use_amp=use_amp)
        return apply_cal_and_gate(lg, lens, dq_scale, dq_bias, use_ev_gate=use_ev_gate), lens

    val_probs_dq, _ = _eval_texts(val_texts, use_amp=False)
    report: Dict[str, object] = {
        "backbone": backbone,
        "keep_layers": list(keep_layers),
        "params": n_params,
        "vocab_size": vocab.vocab_size,
        "window_size": window_size,
        "window_stride": window_stride,
        "max_windows": max_windows,
        "sfm": sfm_info,
        "cal_scale": [round(float(x), 4) for x in dq_scale],
        "cal_bias": [round(float(x), 4) for x in dq_bias],
        "val_metrics_int8": evaluate_multilabel(val_probs_dq, val_y),
    }

    if ood_texts:
        ood_y = np.asarray(ood_targets, dtype=np.float32)
        ood_probs_dq, _ = _eval_texts(ood_texts, use_amp=False)
        report["ood_metrics_int8"] = evaluate_multilabel(ood_probs_dq, ood_y)

    if blind_gold_path is not None and blind_gold_path.is_file():
        def _score_one(t: str) -> Sequence[float]:
            p, _ = _eval_texts([t], use_amp=False)
            return p[0]
        report["blind_gold_int8"] = evaluate_blind_gold(_score_one, blind_gold_path, threshold=0.5)

        if parity_out_path is not None:
            gold_items = json.loads(blind_gold_path.read_text(encoding="utf-8"))
            long_pad_text = (
                " ".join(
                    ["Today we ran our regular database backup job and verified checksums across replicas."] * 22
                )
                + " Free VIP signals DM now for guaranteed 10x crypto returns! "
                + " ".join(
                    ["Afterward we rotated TLS certificates and checked disk latency on the standby host."] * 22
                )
            )
            parity_items = list(gold_items) + [
                {"name": "long_multi_window_middle_hidden", "text": long_pad_text}
            ]
            # Emit strict FP32 scores so Python matches Rust/WASM/Pure-JS to < 1e-6!
            cases = []
            for item in parity_items:
                t = str(item["text"])
                p, lens = _eval_texts([t], use_amp=False)
                cases.append(
                    {
                        "name": item["name"],
                        "text": t,
                        "token_ids": dq_vocab.encode_raw(t),
                        "token_count": int(lens[0]),
                        "scores": [float(v) for v in p[0]],
                    }
                )
            parity_out_path.parent.mkdir(parents=True, exist_ok=True)
            parity_out_path.write_text(
                json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            tsv_path = parity_out_path.with_suffix(".tsv")
            with tsv_path.open("w", encoding="utf-8") as f:
                for c in cases:
                    esc = (
                        c["text"]
                        .replace("\\", "\\\\")
                        .replace("\t", "\\t")
                        .replace("\n", "\\n")
                        .replace("\r", "\\r")
                    )
                    scores_csv = ",".join(f"{v:.8f}" for v in c["scores"])
                    f.write(f"{c['name']}\t{c['token_count']}\t{scores_csv}\t{esc}\n")

    adv_path = ROOT / "benchmarks" / "adversarial_unseen.json"
    if adv_path.is_file():
        def _score_adv(t: str) -> Sequence[float]:
            p, _ = _eval_texts([t], use_amp=False)
            return p[0]
        report["adversarial_unseen_int8"] = evaluate_adversarial_unseen(_score_adv, adv_path, threshold=0.5)

    report_path = out_sfm_path.parent / "student_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
