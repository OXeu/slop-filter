"""Pruned XLM-R / SentencePiece Unigram vocabulary with deterministic Viterbi DP.

Loads `sentencepiece.bpe.model` from `intfloat/multilingual-e5-small` (or any compatible
XLM-R SentencePiece model), prunes its 250K vocabulary down to the active ZH+EN+symbol subset
while preserving exact HuggingFace token-ID provenance (`orig_hf_id = sp_id + 1`) so pretrained
`word_embeddings` rows copy verbatim.

CRITICAL INVARIANT:
`normalize_text`, Metaspace `▁` pre-tokenization, Viterbi DP (`cand > best[j]` tie-break,
`<unk>` penalty `-100.0`, char-indexed), and `get_short_windows()` MUST stay bit-identical to:
- `rust-wasm/src/tokenizer.rs`
- `userscript/slop-filter.user.js`
"""

from __future__ import annotations

import struct
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .preprocess import normalize_text

DEFAULT_SP_MODEL_REPO = "intfloat/multilingual-e5-small"
DEFAULT_VOCAB_SIZE = 20000
DEFAULT_WINDOW_SIZE = 96
DEFAULT_WINDOW_STRIDE = 48
DEFAULT_MAX_WINDOWS = 24

# HF / XLM-R special token IDs (identical to multilingual-e5-small tokenizer)
BOS_ID = 0  # <s>
PAD_ID = 1  # <pad>
EOS_ID = 2  # </s>
UNK_ID = 3  # <unk>
FIRST_REAL_ID = 4

METASPACE = "\u2581"
UNK_PENALTY = -100.0

CJK_KEEP_PUNCT = "。！？，：；（）「」『』【】—…、·《》“”‘’～"


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
    )


_CJK_BOUNDARY_PUNCT = set(".,!?:;()[]\"'—~")


def _metaspace_pretokenize(text: str) -> str:
    """Apply `normalize_text`, collapsing whitespace into Metaspace `▁` except across CJK boundaries."""
    norm = normalize_text(text)
    if not norm:
        return ""
    parts = norm.split()
    if not parts:
        return ""
    out: List[str] = [METASPACE, parts[0]]
    prev_last = parts[0][-1]
    for part in parts[1:]:
        cur_first = part[0]
        omit_space = (
            _is_cjk_char(cur_first) and (_is_cjk_char(prev_last) or prev_last in _CJK_BOUNDARY_PUNCT)
        ) or (_is_cjk_char(prev_last) and cur_first in _CJK_BOUNDARY_PUNCT)
        if not omit_space:
            out.append(METASPACE)
        out.append(part)
        prev_last = part[-1]
    return "".join(out)


def get_short_windows(
    raw_ids: Sequence[int],
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
    max_windows: int = DEFAULT_MAX_WINDOWS,
) -> List[List[int]]:
    """Split raw body token IDs into uniform overlapping windows wrapped in `[<s>, ..., </s>]`."""
    n = len(raw_ids)
    if n == 0:
        return [[BOS_ID, EOS_ID]]
    if n <= window_size:
        return [[BOS_ID] + list(raw_ids) + [EOS_ID]]

    span = n - window_size
    stride = max(1, window_stride)
    if max_windows <= 1:
        starts = [0]
    elif span <= (max_windows - 1) * stride:
        starts = []
        pos = 0
        while pos < span:
            starts.append(pos)
            pos += stride
        if not starts or starts[-1] != span:
            starts.append(span)
    else:
        starts = [(w * span) // (max_windows - 1) for w in range(max_windows)]

    return [[BOS_ID] + list(raw_ids[s : s + window_size]) + [EOS_ID] for s in starts]


class PrunedUnigramVocab:
    """Compact SentencePiece Unigram vocab with exact f32 scores and Viterbi encoding."""

    def __init__(
        self,
        pieces: Sequence[str],
        scores: Sequence[float],
        orig_hf_ids: Optional[Sequence[int]] = None,
    ) -> None:
        if len(pieces) != len(scores):
            raise ValueError("pieces and scores must have the same length")
        if len(pieces) < FIRST_REAL_ID:
            raise ValueError("vocab must include BOS/PAD/EOS/UNK specials")
        self.pieces: List[str] = list(pieces)
        self.scores: List[float] = [float(np.float32(s)) for s in scores]
        self.orig_hf_ids: List[int] = (
            list(orig_hf_ids) if orig_hf_ids is not None else list(range(len(pieces)))
        )
        self.vocab_size: int = len(self.pieces)
        self.unk_id: int = UNK_ID
        self.piece_to_id: Dict[str, int] = {}
        self._piece_score_by_id: List[float] = list(self.scores)
        self.max_piece_chars: int = 1
        for tid in range(FIRST_REAL_ID, self.vocab_size):
            p = self.pieces[tid]
            if p and p not in self.piece_to_id:
                self.piece_to_id[p] = tid
                if len(p) > self.max_piece_chars:
                    self.max_piece_chars = len(p)

    @classmethod
    def build_pruned(
        cls,
        train_texts: Sequence[str],
        sp_model_repo: str = DEFAULT_SP_MODEL_REPO,
        target_vocab_size: int = DEFAULT_VOCAB_SIZE,
        sp_model_path: Optional[Path] = None,
    ) -> "PrunedUnigramVocab":
        """Prune XLM-R SentencePiece vocab strictly using `train_texts` (zero eval leakage)."""
        import sentencepiece as spm
        from huggingface_hub import hf_hub_download

        path = str(sp_model_path) if sp_model_path is not None else hf_hub_download(
            sp_model_repo, "sentencepiece.bpe.model"
        )
        sp = spm.SentencePieceProcessor(model_file=path)
        sp_total = sp.get_piece_size()

        # Always keep specials [<s>=0, <pad>=1, </s>=2, <unk>=3]
        keep_sp_ids: List[int] = []
        keep_set: set[int] = set()

        def add_sp(sp_id: int) -> None:
            if 3 <= sp_id < sp_total and sp_id not in keep_set:
                keep_set.add(sp_id)
                keep_sp_ids.append(sp_id)

        # 1. All single ASCII printable chars + ▁ + CJK punctuation
        must_chars = [METASPACE] + [chr(c) for c in range(0x21, 0x7F)] + list(CJK_KEEP_PUNCT)
        for ch in must_chars:
            sid = sp.piece_to_id(ch)
            if sid >= 3:
                add_sp(sid)
            sid_m = sp.piece_to_id(METASPACE + ch)
            if sid_m >= 3:
                add_sp(sid_m)

        # 2. Top 5,000 single-CJK-character pieces by SentencePiece score
        cjk_1_candidates: List[Tuple[float, int]] = []
        for sid in range(3, sp_total):
            p = sp.id_to_piece(sid)
            if len(p) == 1 and _is_cjk_char(p):
                cjk_1_candidates.append((float(sp.get_score(sid)), sid))
        cjk_1_candidates.sort(key=lambda x: -x[0])
        for _sc, sid in cjk_1_candidates[:5000]:
            add_sp(sid)

        # 3. Count full-vocab SentencePiece usage over train-only normalized texts
        freq: Counter[int] = Counter()
        for t in train_texts:
            pre = _metaspace_pretokenize(t)
            if not pre:
                continue
            # Encode without prepending another dummy prefix since we already added ▁
            norm_no_lead = pre[1:] if pre.startswith(METASPACE) else pre
            for sid in sp.encode(norm_no_lead.replace(METASPACE, " "), out_type=int):
                if sid >= 3:
                    freq[sid] += 1

        max_real = max(target_vocab_size - FIRST_REAL_ID, len(keep_sp_ids))
        for sid, _cnt in freq.most_common():
            if len(keep_sp_ids) >= max_real:
                break
            add_sp(sid)

        # 4. If still under target, backfill highest-score remaining ASCII/CJK pieces
        if len(keep_sp_ids) < max_real:
            rem: List[Tuple[float, int]] = []
            for sid in range(3, sp_total):
                if sid in keep_set:
                    continue
                p = sp.id_to_piece(sid)
                if not p:
                    continue
                if all(ord(c) < 128 or _is_cjk_char(c) or c == METASPACE or c in CJK_KEEP_PUNCT for c in p):
                    rem.append((float(sp.get_score(sid)), sid))
            rem.sort(key=lambda x: -x[0])
            for _sc, sid in rem:
                if len(keep_sp_ids) >= max_real:
                    break
                add_sp(sid)

        pieces = ["<s>", "<pad>", "</s>", "<unk>"]
        scores = [0.0, 0.0, 0.0, UNK_PENALTY]
        orig_hf_ids = [0, 1, 2, 3]
        for sid in keep_sp_ids:
            pieces.append(sp.id_to_piece(sid))
            scores.append(float(np.float32(sp.get_score(sid))))
            # Verified HF offset: hf_id == sp_id + 1 for every piece sp_id >= 3
            orig_hf_ids.append(sid + 1)

        return cls(pieces=pieces, scores=scores, orig_hf_ids=orig_hf_ids)

    def encode_raw(self, text: str) -> List[int]:
        """Deterministic char-indexed Viterbi DP matching Rust/WASM & Pure-JS bit-identically."""
        s = _metaspace_pretokenize(text)
        n = len(s)
        if n == 0:
            return []

        p2i = self.piece_to_id
        scores = self._piece_score_by_id
        max_l = self.max_piece_chars
        neg_inf = float("-inf")

        best_score = [neg_inf] * (n + 1)
        back_pos = [0] * (n + 1)
        back_tid = [UNK_ID] * (n + 1)
        best_score[0] = 0.0

        for i in range(n):
            base = best_score[i]
            if base == neg_inf:
                continue
            hi = min(max_l, n - i)
            for length in range(1, hi + 1):
                tid = p2i.get(s[i : i + length])
                if tid is not None:
                    cand = base + scores[tid]
                    j = i + length
                    if cand > best_score[j]:
                        best_score[j] = cand
                        back_pos[j] = i
                        back_tid[j] = tid
            # Always allow UNK single-char fallback at penalty UNK_PENALTY
            cand_unk = base + UNK_PENALTY
            if cand_unk > best_score[i + 1]:
                best_score[i + 1] = cand_unk
                back_pos[i + 1] = i
                back_tid[i + 1] = UNK_ID

        ids_rev: List[int] = []
        pos = n
        while pos > 0:
            ids_rev.append(back_tid[pos])
            pos = back_pos[pos]
        ids_rev.reverse()
        return ids_rev

    def encode(self, text: str, max_tokens: int = DEFAULT_WINDOW_SIZE + 2) -> List[int]:
        """Encode single truncated window `[<s>, body..., </s>]` (audit/test convenience)."""
        body = self.encode_raw(text)
        budget = max(max_tokens - 2, 0)
        if len(body) > budget:
            body = body[:budget]
        return [BOS_ID] + body + [EOS_ID]

    def to_bytes(self) -> bytes:
        """Serialize `[u16 utf8_len][utf8_bytes][f32 score]` * `vocab_size`."""
        chunks: List[bytes] = []
        for p, sc in zip(self.pieces, self.scores):
            raw = p.encode("utf-8")
            if len(raw) > 65535:
                raise ValueError(f"vocab piece exceeds u16 length: {len(raw)}")
            chunks.append(struct.pack("<H", len(raw)))
            chunks.append(raw)
            chunks.append(struct.pack("<f", float(np.float32(sc))))
        return b"".join(chunks)

    @classmethod
    def from_bytes(cls, data: bytes, vocab_size: int) -> Tuple["PrunedUnigramVocab", int]:
        """Deserialize `[u16 utf8_len][utf8_bytes][f32 score]` * `vocab_size`."""
        pieces: List[str] = []
        scores: List[float] = []
        pos = 0
        total = len(data)
        for _ in range(vocab_size):
            if pos + 2 > total:
                raise ValueError("truncated vocab piece length")
            (plen,) = struct.unpack_from("<H", data, pos)
            pos += 2
            if pos + plen + 4 > total:
                raise ValueError("truncated vocab piece payload/score")
            piece = data[pos : pos + plen].decode("utf-8")
            pos += plen
            (sc,) = struct.unpack_from("<f", data, pos)
            pos += 4
            pieces.append(piece)
            scores.append(sc)
        return cls(pieces=pieces, scores=scores), pos
