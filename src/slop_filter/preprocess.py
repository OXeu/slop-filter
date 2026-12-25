"""Deterministic bilingual normalization, tokenization, dual-hashing, and style features.

CRITICAL INVARIANT:
Every function in this module (`normalize_text`, `tokenize`, `dual_hash_token`,
`encode_tokens_head_tail`, `extract_compact_style_features`) is mirrored
bit-for-bit in `rust-wasm/src/tokenizer.rs`. Do not use regexes or locale-dependent
operations that could diverge between Python and Rust.
"""

from __future__ import annotations

import math
from typing import List, Tuple

# Shared constants mirrored in rust-wasm/src/tokenizer.rs
HASH_BUCKETS: int = 8192
BIGRAM_WEIGHT: float = 0.55
MAX_TOKENS: int = 192
HEAD_TOKENS: int = 112
TAIL_TOKENS: int = 79  # 112 + 1 (<SEP>) + 79 = 192
NUM_STYLE_FEATURES: int = 16

FNV1A_OFFSET_1: int = 0xCBF29CE484222325
FNV1A_OFFSET_2: int = 0x84222325CBF29CE4
FNV1A_PRIME: int = 0x100000001B3
MASK64: int = 0xFFFFFFFFFFFFFFFF

BURST_PUNCT = set("!?！？。.…—-~")
CJK_PUNCT = set("，。！？；：、（）【】《》「」『』“”‘’—…·～")
ASCII_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def is_cjk(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
    )


def is_ascii_alpha(ch: str) -> bool:
    cp = ord(ch)
    return (0x41 <= cp <= 0x5A) or (0x61 <= cp <= 0x7A)


def is_ascii_upper(ch: str) -> bool:
    cp = ord(ch)
    return 0x41 <= cp <= 0x5A


def is_ascii_digit(ch: str) -> bool:
    cp = ord(ch)
    return 0x30 <= cp <= 0x39


def is_handle_char(ch: str) -> bool:
    return is_ascii_alpha(ch) or is_ascii_digit(ch) or ch == "_"


def is_url_char(ch: str) -> bool:
    cp = ord(ch)
    return (0x21 <= cp <= 0x7E) and ch not in "<>\"'`()[]{}，"


def is_emoji_modifier(cp: int) -> bool:
    return (
        cp in (0xFE0E, 0xFE0F, 0x200D)
        or (0x1F3FB <= cp <= 0x1F3FF)
    )


def is_emoji_like(cp: int) -> bool:
    if is_cjk(cp) or cp < 0x2000 or is_emoji_modifier(cp):
        return False
    if (0x3000 <= cp <= 0x303F) or (0xFF00 <= cp <= 0xFFEF):
        return False
    return (
        (0x203C <= cp <= 0x2049)  # ‼ ⁉
        or (0x2190 <= cp <= 0x2BFF)
        or (0x1F000 <= cp <= 0x1FAFF)
    )


def fnv1a_64(data: bytes, offset: int) -> int:
    h = offset
    for b in data:
        h ^= b
        h = (h * FNV1A_PRIME) & MASK64
    return h


def dual_hash_token(token: str, buckets: int = HASH_BUCKETS) -> Tuple[int, int, float]:
    """Return (idx1, idx2, sign2) bit-identical to Rust."""
    raw = token.encode("utf-8")
    h1 = fnv1a_64(raw, FNV1A_OFFSET_1)
    h2 = fnv1a_64(raw, FNV1A_OFFSET_2)
    idx1 = h1 % buckets
    idx2 = (h2 & 0x7FFFFFFFFFFFFFFF) % buckets
    sign2 = 1.0 if ((h2 >> 63) & 1) == 0 else -1.0
    return idx1, idx2, sign2


def normalize_text(text: str) -> str:
    """Normalize line endings, full-width alphanumerics, URLs, @mentions, #tags, long numbers."""
    # Step 1: normalize line endings & full-width ASCII alphanumerics
    chars: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        cp = ord(ch)
        if ch == "\r":
            if i + 1 < n and text[i + 1] == "\n":
                i += 1
            chars.append("\n")
        elif 0xFF10 <= cp <= 0xFF19:  # full-width 0-9
            chars.append(chr(cp - 0xFF10 + 0x30))
        elif 0xFF21 <= cp <= 0xFF3A:  # full-width A-Z
            chars.append(chr(cp - 0xFF21 + 0x41))
        elif 0xFF41 <= cp <= 0xFF5A:  # full-width a-z
            chars.append(chr(cp - 0xFF41 + 0x61))
        elif ch == "\u3000" or ch == "\t":
            chars.append(" ")
        else:
            chars.append(ch)
        i += 1

    s = "".join(chars)

    # Step 2: collapse 3+ newlines to 2 newlines
    out_nl: List[str] = []
    nl_run = 0
    for ch in s:
        if ch == "\n":
            nl_run += 1
            if nl_run <= 2:
                out_nl.append(ch)
        else:
            nl_run = 0
            out_nl.append(ch)
    s = "".join(out_nl)

    # Step 3: single-pass placeholder normalization (<URL>, <USER>, <HASH>, <NUM>)
    res: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        # URLs
        if s.startswith("http://", i) or s.startswith("https://", i) or s.startswith("www.", i):
            j = i
            while j < n and is_url_char(s[j]):
                j += 1
            res.append("<URL>")
            i = j
            continue

        # @mentions
        if s[i] == "@" and (i == 0 or not is_handle_char(s[i - 1])):
            j = i + 1
            while j < n and is_handle_char(s[j]):
                j += 1
            if j - (i + 1) >= 2:
                res.append("<USER>")
                i = j
                continue

        # #hashtags
        if s[i] == "#" and (i == 0 or s[i - 1] in " \n\t，。！？：:;()[]"):
            j = i + 1
            while j < n and s[j] not in " \n\t#，。！？：:;()[]\"'":
                j += 1
            if j - (i + 1) >= 1 and (j - (i + 1)) <= 32:
                res.append("<HASH>")
                i = j
                continue

        # Long numbers (3+ digits) -> <NUM>; keep 1-2 digits (lists 1. 2. 3., 99%, etc.)
        if is_ascii_digit(s[i]):
            j = i
            while j < n and is_ascii_digit(s[j]):
                j += 1
            if j - i >= 3:
                res.append("<NUM>")
            else:
                res.append(s[i:j])
            i = j
            continue

        res.append(s[i])
        i += 1

    # Step 4: strip a single lone trailing neutral period/comma (keeps ..., ……, !, ?, ？！ intact!)
    # Guarantees 0.000 delta when users omit/include a lone final period ("。" / ".").
    out = "".join(res).rstrip(" \t\n")
    if len(out) >= 2 and out[-1] in "。.，," and out[-2] not in "。.，,…!?！？":
        out = out[:-1]
    return out


def tokenize(text: str) -> List[str]:
    """Deterministic bilingual Unicode tokenizer (bit-identical to Rust)."""
    s = normalize_text(text)
    tokens: List[str] = []
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]
        cp = ord(ch)

        # Special placeholders emitted by normalize_text
        if ch == "<":
            matched = None
            for tag in ("<URL>", "<USER>", "<HASH>", "<NUM>"):
                if s.startswith(tag, i):
                    matched = tag
                    break
            if matched is not None:
                tokens.append(matched)
                i += len(matched)
                continue

        # Newlines (single vs paragraph break)
        if ch == "\n":
            if i + 1 < n and s[i + 1] == "\n":
                tokens.append("<PARA>")
                i += 2
            else:
                tokens.append("<NL>")
                i += 1
            continue

        # Spaces
        if ch == " ":
            i += 1
            continue

        # Skip invisible emoji modifiers
        if is_emoji_modifier(cp):
            i += 1
            continue

        # CJK character -> 1 token each
        if is_cjk(cp):
            tokens.append(ch)
            i += 1
            continue

        # ASCII English word (letters + internal apostrophe)
        if is_ascii_alpha(ch):
            j = i + 1
            while j < n and (is_ascii_alpha(s[j]) or (s[j] == "'" and j + 1 < n and is_ascii_alpha(s[j + 1]))):
                j += 1
            word = s[i:j]
            alpha_only = [c for c in word if is_ascii_alpha(c)]
            if len(alpha_only) >= 3 and all(is_ascii_upper(c) for c in alpha_only):
                tokens.append("<CAPS>")
            low = word.lower()
            if len(low) <= 6:
                tokens.append(low)
            else:
                # Deterministic subword slicing: prefix 4, middle 4, suffix (up to 3 pieces)
                tokens.append(low[:4])
                if len(low) <= 10:
                    tokens.append("##" + low[4:])
                else:
                    tokens.append("##" + low[4:8])
                    tokens.append("##" + low[-4:])
            i = j
            continue

        # Short digits (1-2 chars)
        if is_ascii_digit(ch):
            j = i + 1
            while j < n and is_ascii_digit(s[j]):
                j += 1
            tokens.append(s[i:j])
            i = j
            continue

        # Punctuation bursts (keep contiguous runs up to len 4 together: ？！, ？？？, !!, ...)
        if ch in BURST_PUNCT:
            j = i + 1
            while j < n and s[j] in BURST_PUNCT and (j - i) < 4:
                j += 1
            tokens.append(s[i:j])
            i = j
            continue

        # Emoji / other symbols / single punctuation
        tokens.append(ch)
        i += 1

    return tokens


def window_tokens(tokens: List[str], max_tokens: int = MAX_TOKENS) -> List[str]:
    """Filter brittle newline tokens (<NL>/<PARA>) and window long texts with Head+Tail preservation.

    Layout cadence (multi-paragraph rhythm, colons, lists) is captured smoothly by
    `extract_compact_style_features`, so removing raw `<NL>`/`<PARA>` from the token stream
    eliminates single-newline phase-shift and shortcut fragility. Bit-identical to Rust.
    """
    filtered = [t for t in tokens if t != "<NL>" and t != "<PARA>"]
    if not filtered:
        return ["<EMPTY>"]
    if len(filtered) > max_tokens:
        return filtered[:HEAD_TOKENS] + ["<SEP>"] + filtered[-TAIL_TOKENS:]
    return filtered


def encode_window_unigram_bigram(
    window: List[str],
    buckets: int = HASH_BUCKETS,
) -> Tuple[List[int], List[int], List[float], List[int], List[int], List[float], List[float]]:
    """Compute bit-identical unigram + token-bigram dual-hash indices over a windowed token list."""
    n = len(window)
    u_idx1: List[int] = []
    u_idx2: List[int] = []
    u_sign2: List[float] = []
    b_idx1: List[int] = []
    b_idx2: List[int] = []
    b_sign2: List[float] = []
    b_mask: List[float] = []

    for t in range(n):
        tok = window[t]
        a, b, s = dual_hash_token(tok, buckets)
        u_idx1.append(a)
        u_idx2.append(b)
        u_sign2.append(s)

        if t + 1 < n and tok != "<SEP>" and window[t + 1] != "<SEP>":
            ba, bb, bs = dual_hash_token(f"bg:{tok}|{window[t + 1]}", buckets)
            b_idx1.append(ba)
            b_idx2.append(bb)
            b_sign2.append(bs)
            b_mask.append(1.0)
        else:
            b_idx1.append(0)
            b_idx2.append(0)
            b_sign2.append(0.0)
            b_mask.append(0.0)

    return u_idx1, u_idx2, u_sign2, b_idx1, b_idx2, b_sign2, b_mask


def encode_tokens_head_tail(
    tokens: List[str],
    max_tokens: int = MAX_TOKENS,
    buckets: int = HASH_BUCKETS,
) -> Tuple[List[int], List[int], List[float], List[int], List[int], List[float], List[float], int]:
    """Window long texts with Head+Tail preservation and compute unigram+bigram dual-hash indices."""
    window = window_tokens(tokens, max_tokens)
    u1, u2, us, b1, b2, bs, bm = encode_window_unigram_bigram(window, buckets)
    return u1, u2, us, b1, b2, bs, bm, len(window)


HYPE_EMOJIS = set("🚨‼⁉🔥🤯👇🧵⚠💥😱👉📢🚀")


def _has_punct_burst(s: str) -> int:
    burst_count = 0
    i = 0
    n = len(s)
    while i < n:
        if s[i] in "!?！？‼⁉":
            j = i + 1
            p_in_run = 1
            while j < n and s[j] in "!?！？‼⁉ ":
                if s[j] != " ":
                    p_in_run += 1
                j += 1
            if p_in_run >= 2:
                burst_count += 1
            i = j
        else:
            i += 1
    return burst_count


def _split_sentence_lengths(norm: str) -> List[int]:
    # Split on real sentence terminators & paragraph breaks (\n\n), NOT single \n,
    # so inserting a single line break never creates artificial sentence-count cliffs.
    lens: List[int] = []
    cur = 0
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if ch == "\n" and i + 1 < n and norm[i + 1] == "\n":
            if cur >= 4:
                lens.append(cur)
            cur = 0
            i += 2
            continue
        if ch in "。！？!?.；;":
            if cur >= 4:
                lens.append(cur)
            cur = 0
        elif ch not in " \n":
            cur += 1
        i += 1
    if cur >= 4:
        lens.append(cur)
    return lens


def extract_compact_style_features(text: str) -> List[float]:
    """Extract 16 strictly ZERO-KEYWORD, LENGTH-INVARIANT structural & rhythm features.

    Bit-identical to `rust-wasm/src/tokenizer.rs::extract_compact_style_features`.
    Contains NO hardcoded keyword lists and NO raw text-length features so the
    Transformer MUST learn genuine bilingual syntax, cadence, and discourse signals.
    """
    norm = normalize_text(text)
    raw_len = max(len(norm), 1)
    tokens = tokenize(text)

    hype_emoji = 0
    other_emoji = 0
    cjk_count = 0
    excl = 0
    em_dash = 0
    cjk_brackets = 0
    semicolons = 0
    quote_chars = 0
    for ch in norm:
        cp = ord(ch)
        if ch in HYPE_EMOJIS:
            hype_emoji += 1
        elif is_cjk(cp):
            cjk_count += 1
        elif is_emoji_like(cp):
            other_emoji += 1
        if ch in "!！‼":
            excl += 1
        if ch == "—":
            em_dash += 1
        if ch in "「」『』【】":
            cjk_brackets += 1
        if ch in "；;":
            semicolons += 1
        if ch in "“”\"「」『』":
            quote_chars += 1

    # 0-5. Emojis, punct bursts, excess excl, em-dash, CJK brackets
    f_hype_emoji = min(hype_emoji / 3.0, 1.0)
    f_other_emoji = min(other_emoji / 5.0, 1.0)
    bursts = _has_punct_burst(norm)
    f_bursts = min(bursts / 3.0, 1.0)
    f_excl_excess = min(max(excl - 1, 0) / 4.0, 1.0)
    f_em_dash = min(em_dash / 3.0, 1.0)
    f_cjk_brackets = min(cjk_brackets / 6.0, 1.0)

    # 6. Consecutive ALL-CAPS English runs (ignores single tech acronyms like API/HTTP)
    caps_positions = [idx for idx, t in enumerate(tokens) if t == "<CAPS>"]
    consec_caps = 0
    for k in range(len(caps_positions) - 1):
        if caps_positions[k + 1] - caps_positions[k] <= 3:
            consec_caps += 1
    f_consec_caps = min(consec_caps / 3.0, 1.0)

    # 7. One-sentence-per-paragraph cadence (smooth continuous ramp from 2 -> 5 paras, NO cliff at 3!)
    paras = [p.strip() for p in norm.split("\n\n") if p.strip()]
    if len(paras) >= 3:
        short_single = sum(1 for p in paras if len(p) <= 52 and "\n" not in p)
        ramp = min((len(paras) - 2.0) / 3.0, 1.0)
        f_one_sent_para = ramp * (short_single / len(paras))
    else:
        f_one_sent_para = 0.0

    # 8. List structure paired with pure punctuation/emoji intensity (ZERO keywords!)
    non_empty_lines = [ln.strip() for ln in norm.split("\n") if ln.strip()]
    list_lines = 0
    for ln in non_empty_lines:
        if (
            (len(ln) >= 2 and is_ascii_digit(ln[0]) and ln[1] in ".、)）:：")
            or (len(ln) >= 3 and is_ascii_digit(ln[0]) and is_ascii_digit(ln[1]) and ln[2] in ".、)）")
            or ln.startswith(("👉", "🔥", "✅", "⚡", "📌"))
        ):
            list_lines += 1
    f_list_hook = 1.0 if (list_lines >= 2 and (hype_emoji >= 1 or bursts >= 1 or excl >= 2)) else 0.0

    # 9-10. Opening & closing non-lexical intensity hooks
    first_line = non_empty_lines[0] if non_empty_lines else ""
    last_line = non_empty_lines[-1] if non_empty_lines else ""
    open_hits = 0
    if any(c in HYPE_EMOJIS for c in first_line):
        open_hits += 1
    if _has_punct_burst(first_line) >= 1:
        open_hits += 1
    if sum(1 for t in tokenize(first_line) if t == "<CAPS>") >= 2:
        open_hits += 1
    f_open_hook = open_hits / 3.0

    close_hits = 0
    if any(c in HYPE_EMOJIS for c in last_line):
        close_hits += 1
    if _has_punct_burst(last_line) >= 1:
        close_hits += 1
    f_close_cta = close_hits / 2.0

    # 11. CJK ratio (language indicator)
    f_cjk_ratio = cjk_count / raw_len

    # 12-15. Purely structural, zero-keyword discourse & rhythm features
    s_lens = _split_sentence_lengths(norm)
    n_sents = max(len(s_lens), 1)
    f_semicolon = min(semicolons / max(n_sents, 2), 1.0)

    if len(s_lens) >= 3:
        mean_s = sum(s_lens) / len(s_lens)
        var_s = sum((v - mean_s) ** 2 for v in s_lens) / len(s_lens)
        cv_s = math.sqrt(var_s) / max(mean_s, 1.0)
        # Smooth ramp from 2 -> 5 sentences prevents cliff jumps when splitting 2 sents into 3
        s_ramp = min((len(s_lens) - 2.0) / 3.0, 1.0)
        f_sent_uniformity = s_ramp * max(0.0, 1.0 - min(cv_s, 1.0))
    else:
        f_sent_uniformity = 0.0

    # Paragraphs ending with a rhetorical lead-in colon (smooth ramp, excluding URLs/code lines)
    if len(paras) >= 2:
        lead_colons = sum(
            1
            for p in paras
            if (p.endswith("：") or p.endswith(":"))
            and ("<URL>" not in p)
            and ("{" not in p)
            and ("[" not in p)
        )
        c_ramp = min((len(paras) - 1.0) / 2.0, 1.0)
        f_colon_lead = c_ramp * min(lead_colons / len(paras), 1.0)
    else:
        f_colon_lead = 0.0

    quote_pairs = quote_chars / 2.0
    f_quote_density = min(quote_pairs / max(n_sents, 2), 1.0)

    return [
        f_hype_emoji,
        f_other_emoji,
        f_bursts,
        f_excl_excess,
        f_em_dash,
        f_cjk_brackets,
        f_consec_caps,
        f_one_sent_para,
        f_list_hook,
        f_open_hook,
        f_close_cta,
        f_cjk_ratio,
        f_semicolon,
        f_sent_uniformity,
        f_colon_lead,
        f_quote_density,
    ]


def combine_scores(dim_a: float, dim_b: float) -> float:
    """Blend dual dimensions into a single calibrated filtering score in [0, 1]."""
    a = min(max(dim_a, 0.0), 1.0)
    b = min(max(dim_b, 0.0), 1.0)
    noisy_or = 1.0 - (1.0 - a) * (1.0 - b)
    mx = max(a, b)
    return 0.5 * mx + 0.5 * noisy_or
