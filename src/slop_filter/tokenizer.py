"""Deterministic word-boundary-aware, byte-safe subword tokenizer + sliding multi-windowing.

CRITICAL INVARIANT:
Encoding & windowing in Python, Rust (`rust-wasm/src/tokenizer.rs`), and Pure-JS
(`userscript/slop-filter.user.js`) produce 100% identical token IDs:
1. Run `normalize_text(text)` and replace `\n` with `' '`.
2. Scan left-to-right (bare `' '` spaces skipped between tokens):
   - `<URL>`, `<USER>`, `<HASH>`, `<NUM>` -> special IDs 3..6.
   - ASCII alpha word (`[A-Za-z]+(?:'[A-Za-z]+)*`):
     * If `alpha_cnt >= 3` and all uppercase, emit `<CAPS>` (7).
     * Lowercase word bytes `wb` encoded STRICTLY within `wb`:
       - Position `0`: longest match `wb[0:len]` (`len >= 2`), else byte fallback `8 + wb[0]`.
       - Position `> 0`: longest match `b"##" + wb[pos:pos+len]` (`len >= 2`), else `8 + wb[pos]`.
       Prevents cross-word garbage (e.g. "Failover" can never match "love").
   - Contiguous CJK run: greedy longest-match strictly within the CJK run bytes (`len >= 2`),
     else raw byte fallback `8 + b`.
   - ASCII digit run (1-2 digits): emit raw bytes `8 + b`.
   - Punctuation burst (`!`, `?`, `-`, `~` up to 4 chars): exact match in vocab if `len >= 2`, else raw bytes.
   - Other non-space symbol (e.g. `—`, `「`, `」`, `【`, `】`, emoji): exact match if `len >= 2`, else raw bytes.
3. Vocab reserves top 5,000 single CJK chars FIRST (zero duplicate `' ' + word` entries!),
   leaving ~11,120 slots for CJK 2-3 char words, ASCII words, `##` subwords, bursts, and symbols.
4. Texts longer than `max_tokens` are covered via overlapping `get_windows()` (up to 6 windows,
   stride 192), never silently discarding middle payloads!
"""

from __future__ import annotations

import struct
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .preprocess import is_ascii_alpha, is_ascii_digit, is_ascii_upper, is_cjk, normalize_text

PAD_ID: int = 0
UNK_ID: int = 1
SEP_ID: int = 2
URL_ID: int = 3
USER_ID: int = 4
HASH_ID: int = 5
NUM_ID: int = 6
CAPS_ID: int = 7

SPECIAL_TOKENS: Tuple[bytes, ...] = (
    b"<PAD>",
    b"<UNK>",
    b"<SEP>",
    b"<URL>",
    b"<USER>",
    b"<HASH>",
    b"<NUM>",
    b"<CAPS>",
)

SPECIAL_TAG_MAP: Tuple[Tuple[str, int], ...] = (
    ("<URL>", URL_ID),
    ("<USER>", USER_ID),
    ("<HASH>", HASH_ID),
    ("<NUM>", NUM_ID),
)

BYTE_OFFSET: int = len(SPECIAL_TOKENS)  # 8
FIRST_LEARNED_ID: int = BYTE_OFFSET + 256  # 264
DEFAULT_VOCAB_SIZE: int = 16384
MAX_PIECE_BYTES: int = 24
CJK_1CHAR_RESERVE: int = 5000

MAX_TOKENS: int = 256
WINDOW_STRIDE: int = 192
MAX_WINDOWS: int = 6

BURST_CHARS = set("!?-~")


def get_windows(
    raw_ids: Sequence[int],
    max_tokens: int = MAX_TOKENS,
    stride: int = WINDOW_STRIDE,
    max_windows: int = MAX_WINDOWS,
) -> List[List[int]]:
    """Return overlapping deterministic token windows covering Head, Middle, and Tail."""
    n = len(raw_ids)
    if n <= max_tokens:
        return [list(raw_ids)]
    span = n - max_tokens
    n_win = min(max_windows, (span + stride - 1) // stride + 1)
    n_win = max(n_win, 2)
    windows: List[List[int]] = []
    for w in range(n_win):
        start = (w * span) // (n_win - 1)
        windows.append(list(raw_ids[start : start + max_tokens]))
    return windows


def _extract_candidate_pieces(
    text: str,
    cjk1_counter: Counter[bytes],
    other_counter: Counter[bytes],
) -> None:
    norm = normalize_text(text).replace("\n", " ")
    n = len(norm)
    i = 0
    while i < n:
        ch = norm[i]
        if ch == "<":
            matched = None
            for tag, _ in SPECIAL_TAG_MAP:
                if norm.startswith(tag, i):
                    matched = tag
                    break
            if matched is not None:
                i += len(matched)
                continue
        if ch == " ":
            i += 1
            continue
        if is_cjk(ord(ch)):
            j = i
            while j < n and is_cjk(ord(norm[j])):
                j += 1
            run = norm[i:j]
            rlen = len(run)
            for k in range(rlen):
                cjk1_counter[run[k].encode("utf-8")] += 1
                if k + 2 <= rlen:
                    other_counter[run[k : k + 2].encode("utf-8")] += 1
                if k + 3 <= rlen:
                    other_counter[run[k : k + 3].encode("utf-8")] += 1
            i = j
            continue
        if is_ascii_alpha(ch):
            j = i + 1
            while j < n and (
                is_ascii_alpha(norm[j])
                or (norm[j] == "'" and j + 1 < n and is_ascii_alpha(norm[j + 1]))
            ):
                j += 1
            word = norm[i:j].lower()
            wb = word.encode("utf-8")
            # Whole words & word-start prefixes (no ' ' + word duplicates!)
            if 2 <= len(wb) <= 20:
                other_counter[wb] += 2
            if len(wb) >= 5:
                other_counter[wb[:4]] += 1
                other_counter[wb[:3]] += 1
                # Continuation subwords prefixed with `##` so they only match inside words
                for slen in (2, 3, 4, 5, 6):
                    if len(wb) - slen >= 1 and 2 + slen <= MAX_PIECE_BYTES:
                        other_counter[b"##" + wb[-slen:]] += 1
                if len(wb) >= 8:
                    for pos in range(2, len(wb) - 3, 2):
                        sub = wb[pos : pos + 4]
                        if len(sub) >= 3 and 2 + len(sub) <= MAX_PIECE_BYTES:
                            other_counter[b"##" + sub] += 1
            i = j
            continue
        if is_ascii_digit(ch):
            j = i + 1
            while j < n and is_ascii_digit(norm[j]):
                j += 1
            i = j
            continue
        if ch in BURST_CHARS:
            j = i + 1
            while j < n and norm[j] in BURST_CHARS and (j - i) < 4:
                j += 1
            if j - i >= 2:
                pb = norm[i:j].encode("utf-8")
                if len(pb) <= MAX_PIECE_BYTES:
                    other_counter[pb] += 2
            i = j
            continue
        cb = ch.encode("utf-8")
        if 2 <= len(cb) <= MAX_PIECE_BYTES:
            other_counter[cb] += 1
        i += 1


class SubwordVocab:
    """Word-boundary-aware, byte-safe UTF-8 vocabulary."""

    def __init__(self, pieces: Sequence[bytes]) -> None:
        if len(pieces) < FIRST_LEARNED_ID:
            raise ValueError(
                f"SubwordVocab requires at least {FIRST_LEARNED_ID} entries, got {len(pieces)}."
            )
        self.pieces: List[bytes] = list(pieces)
        self.vocab_size: int = len(self.pieces)
        self.piece_to_id: Dict[bytes, int] = {}
        max_len = 1
        for tid in range(FIRST_LEARNED_ID, self.vocab_size):
            p = self.pieces[tid]
            if 2 <= len(p) <= MAX_PIECE_BYTES and p not in self.piece_to_id:
                self.piece_to_id[p] = tid
                if len(p) > max_len:
                    max_len = len(p)
        self.max_piece_bytes: int = max_len

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        min_freq: int = 2,
    ) -> "SubwordVocab":
        if vocab_size < FIRST_LEARNED_ID:
            raise ValueError(f"vocab_size must be >= {FIRST_LEARNED_ID}, got {vocab_size}")
        cjk1: Counter[bytes] = Counter()
        other: Counter[bytes] = Counter()
        for t in texts:
            if t:
                _extract_candidate_pieces(t, cjk1, other)

        budget = vocab_size - FIRST_LEARNED_ID
        chosen: List[bytes] = []
        chosen_set: set[bytes] = set()

        # 1. Reserve top CJK 1-char tokens FIRST so real Chinese text has <1% raw-byte fallback
        cjk1_items = sorted(
            ((freq, p) for p, freq in cjk1.items() if len(p) == 3 and freq >= 1),
            key=lambda x: (-x[0], x[1]),
        )
        cjk_cap = min(CJK_1CHAR_RESERVE, budget)
        for _freq, p in cjk1_items[:cjk_cap]:
            chosen.append(p)
            chosen_set.add(p)

        # 2. Fill remaining budget with CJK 2-3 char words, ASCII words, `##` continuations, bursts & symbols
        rem = budget - len(chosen)
        candidates: List[Tuple[float, int, bytes]] = []
        for piece, freq in other.items():
            plen = len(piece)
            if plen < 2 or plen > MAX_PIECE_BYTES or freq < min_freq or piece in chosen_set:
                continue
            bonus = 1.0
            if piece.startswith(b"##"):
                bonus = 0.85
            elif plen >= 6:
                bonus = 1.15
            candidates.append((freq * bonus, freq, piece))

        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        for _sc, _freq, piece in candidates[:rem]:
            chosen.append(piece)
            chosen_set.add(piece)

        pieces: List[bytes] = list(SPECIAL_TOKENS)
        pieces.extend(bytes([b]) for b in range(256))
        pieces.extend(chosen)
        return cls(pieces)

    def _encode_word_ascii(self, wb: bytes, out: List[int]) -> None:
        n = len(wb)
        pos = 0
        p2i = self.piece_to_id
        max_l = self.max_piece_bytes
        while pos < n:
            matched_id: Optional[int] = None
            matched_len = 1
            if pos == 0:
                hi = min(max_l, n)
                for length in range(hi, 1, -1):
                    tid = p2i.get(wb[:length])
                    if tid is not None:
                        matched_id = tid
                        matched_len = length
                        break
            else:
                hi = min(max_l - 2, n - pos)
                for length in range(hi, 1, -1):
                    tid = p2i.get(b"##" + wb[pos : pos + length])
                    if tid is not None:
                        matched_id = tid
                        matched_len = length
                        break
            if matched_id is not None:
                out.append(matched_id)
                pos += matched_len
            else:
                out.append(BYTE_OFFSET + wb[pos])
                pos += 1

    def _encode_bytes_contiguous(self, data: bytes, out: List[int]) -> None:
        n = len(data)
        i = 0
        p2i = self.piece_to_id
        max_l = self.max_piece_bytes
        while i < n:
            hi = min(max_l, n - i)
            matched_id: Optional[int] = None
            matched_len = 1
            for length in range(hi, 1, -1):
                tid = p2i.get(data[i : i + length])
                if tid is not None:
                    matched_id = tid
                    matched_len = length
                    break
            if matched_id is not None:
                out.append(matched_id)
                i += matched_len
            else:
                out.append(BYTE_OFFSET + data[i])
                i += 1

    def encode_raw(self, text: str) -> List[int]:
        """Word-boundary-aware deterministic encoding (bit-identical to Rust & JS)."""
        norm = normalize_text(text).replace("\n", " ")
        if not norm:
            return [PAD_ID]

        out: List[int] = []
        p2i = self.piece_to_id
        n = len(norm)
        i = 0
        while i < n:
            ch = norm[i]
            if ch == " ":
                i += 1
                continue
            if ch == "<":
                matched_tag = None
                matched_id = -1
                for tag, tid in SPECIAL_TAG_MAP:
                    if norm.startswith(tag, i):
                        matched_tag = tag
                        matched_id = tid
                        break
                if matched_tag is not None:
                    out.append(matched_id)
                    i += len(matched_tag)
                    continue

            if is_cjk(ord(ch)):
                j = i + 1
                while j < n and is_cjk(ord(norm[j])):
                    j += 1
                self._encode_bytes_contiguous(norm[i:j].encode("utf-8"), out)
                i = j
                continue

            if is_ascii_alpha(ch):
                j = i + 1
                while j < n and (
                    is_ascii_alpha(norm[j])
                    or (norm[j] == "'" and j + 1 < n and is_ascii_alpha(norm[j + 1]))
                ):
                    j += 1
                word = norm[i:j]
                alpha_cnt = 0
                all_upper = True
                for wc in word:
                    if is_ascii_alpha(wc):
                        alpha_cnt += 1
                        if not is_ascii_upper(wc):
                            all_upper = False
                if alpha_cnt >= 3 and all_upper:
                    out.append(CAPS_ID)
                self._encode_word_ascii(word.lower().encode("ascii"), out)
                i = j
                continue

            if is_ascii_digit(ch):
                j = i + 1
                while j < n and is_ascii_digit(norm[j]):
                    j += 1
                for b in norm[i:j].encode("ascii"):
                    out.append(BYTE_OFFSET + b)
                i = j
                continue

            if ch in BURST_CHARS:
                j = i + 1
                while j < n and norm[j] in BURST_CHARS and (j - i) < 4:
                    j += 1
                pb = norm[i:j].encode("ascii")
                tid = p2i.get(pb) if len(pb) >= 2 else None
                if tid is not None:
                    out.append(tid)
                else:
                    for b in pb:
                        out.append(BYTE_OFFSET + b)
                i = j
                continue

            cb = ch.encode("utf-8")
            tid = p2i.get(cb) if len(cb) >= 2 else None
            if tid is not None:
                out.append(tid)
            else:
                for b in cb:
                    out.append(BYTE_OFFSET + b)
            i += 1

        return out if out else [PAD_ID]

    def encode(self, text: str, max_tokens: int = MAX_TOKENS) -> List[int]:
        """Return first window capped at `max_tokens` (use `get_windows(encode_raw(...))` for full coverage)."""
        ids = self.encode_raw(text)
        return ids[:max_tokens] if len(ids) > max_tokens else ids

    def to_bytes(self) -> bytes:
        chunks: List[bytes] = []
        for p in self.pieces:
            if len(p) > 0xFFFF:
                raise ValueError(f"Piece too long for u16 length prefix: {len(p)}")
            chunks.append(struct.pack("<H", len(p)))
            chunks.append(p)
        return b"".join(chunks)

    @classmethod
    def from_bytes(cls, data: bytes, vocab_size: int) -> Tuple["SubwordVocab", int]:
        pos = 0
        n = len(data)
        pieces: List[bytes] = []
        for _ in range(vocab_size):
            if pos + 2 > n:
                raise ValueError("Truncated vocab length prefix in SFM binary.")
            (plen,) = struct.unpack_from("<H", data, pos)
            pos += 2
            if pos + plen > n:
                raise ValueError("Truncated vocab piece bytes in SFM binary.")
            pieces.append(data[pos : pos + plen])
            pos += plen
        return cls(pieces), pos
