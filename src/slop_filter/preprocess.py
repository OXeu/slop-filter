"""Deterministic bilingual text normalization and 16 zero-keyword style features.

CRITICAL INVARIANT:
`normalize_text` and `extract_compact_style_features` MUST stay bit-identical to:
- `rust-wasm/src/tokenizer.rs`
- `userscript/slop-filter.user.js`
Do not use regexes or locale-dependent operations that could diverge across runtimes.
"""

from __future__ import annotations

import math
from typing import List

NUM_STYLE_FEATURES: int = 16
HYPE_EMOJIS = set("🚨‼⁉🔥🤯👇🧵⚠💥😱👉📢🚀")
BURST_PUNCT = set("!?！？。.…—-~")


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
    return cp in (0xFE0E, 0xFE0F, 0x200D) or (0x1F3FB <= cp <= 0x1F3FF)


def is_emoji_like(cp: int) -> bool:
    if is_cjk(cp) or cp < 0x2000 or is_emoji_modifier(cp):
        return False
    if (0x3000 <= cp <= 0x303F) or (0xFF00 <= cp <= 0xFFEF):
        return False
    return (
        (0x203C <= cp <= 0x2049)
        or (0x2190 <= cp <= 0x2BFF)
        or (0x1F000 <= cp <= 0x1FAFF)
    )


PUNCT_FOLD: dict[str, str] = {
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "：": ":",
    "；": ";",
    "（": "(",
    "）": ")",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "～": "~",
    "…": ".",
}


def normalize_text(text: str) -> str:
    """Normalize invisible chars, punctuation width/repeats, whitespace, URLs, @mentions, #tags, long numbers."""
    chars: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        cp = ord(ch)
        if cp in (0x200B, 0x200C, 0x200D, 0xFEFF, 0x2060, 0x00AD):
            i += 1
            continue
        if ch == "\r":
            if i + 1 < n and text[i + 1] == "\n":
                i += 1
            chars.append("\n")
        elif 0xFF10 <= cp <= 0xFF19:
            chars.append(chr(cp - 0xFF10 + 0x30))
        elif 0xFF21 <= cp <= 0xFF3A:
            chars.append(chr(cp - 0xFF21 + 0x41))
        elif 0xFF41 <= cp <= 0xFF5A:
            chars.append(chr(cp - 0xFF41 + 0x61))
        elif ch == "\u3000" or ch == "\t":
            chars.append(" ")
        elif ch in PUNCT_FOLD:
            chars.append(PUNCT_FOLD[ch])
        else:
            chars.append(ch)
        i += 1

    s = "".join(chars)

    out_nl: List[str] = []
    nl_run = 0
    sp_run = 0
    dot_run = 0
    for ch in s:
        if ch == "\n":
            sp_run = 0
            dot_run = 0
            nl_run += 1
            if nl_run <= 2:
                out_nl.append(ch)
        elif ch == " ":
            nl_run = 0
            dot_run = 0
            sp_run += 1
            if sp_run == 1:
                out_nl.append(ch)
        elif ch == ".":
            nl_run = 0
            sp_run = 0
            dot_run += 1
            if dot_run == 1:
                out_nl.append(ch)
        else:
            nl_run = 0
            sp_run = 0
            dot_run = 0
            out_nl.append(ch)
    s = "".join(out_nl)

    res: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("http://", i) or s.startswith("https://", i) or s.startswith("www.", i):
            j = i
            while j < n and is_url_char(s[j]):
                j += 1
            res.append("<URL>")
            i = j
            continue

        if s[i] == "@" and (i == 0 or not is_handle_char(s[i - 1])):
            j = i + 1
            while j < n and is_handle_char(s[j]):
                j += 1
            if j - (i + 1) >= 2:
                res.append("<USER>")
                i = j
                continue

        if s[i] == "#" and (i == 0 or s[i - 1] in " \n\t,.!?:;()[]"):
            j = i + 1
            while j < n and s[j] not in " \n\t#,.!?:;()[]\"'":
                j += 1
            if 1 <= j - (i + 1) <= 32:
                res.append("<HASH>")
                i = j
                continue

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

    out = "".join(res).strip(" \t\n")
    if len(out) >= 2 and out[-1] in ".,":
        out = out[:-1]
    return out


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


def _scan_caps_positions(norm: str) -> List[int]:
    """Return positions of ALL-CAPS ASCII words (len >= 3) in a lightweight word stream."""
    positions: List[int] = []
    pos = 0
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if ch == "<":
            matched = None
            for tag in ("<URL>", "<USER>", "<HASH>", "<NUM>"):
                if norm.startswith(tag, i):
                    matched = tag
                    break
            if matched is not None:
                pos += 1
                i += len(matched)
                continue
        if ch in " \n":
            i += 1
            continue
        if is_emoji_modifier(ord(ch)):
            i += 1
            continue
        if is_cjk(ord(ch)):
            pos += 1
            i += 1
            continue
        if is_ascii_alpha(ch):
            j = i + 1
            while j < n and (
                is_ascii_alpha(norm[j])
                or (norm[j] == "'" and j + 1 < n and is_ascii_alpha(norm[j + 1]))
            ):
                j += 1
            word = norm[i:j]
            alpha_only = [c for c in word if is_ascii_alpha(c)]
            if len(alpha_only) >= 3 and all(is_ascii_upper(c) for c in alpha_only):
                positions.append(pos)
                pos += 1
            pos += 1
            i = j
            continue
        if is_ascii_digit(ch):
            j = i + 1
            while j < n and is_ascii_digit(norm[j]):
                j += 1
            pos += 1
            i = j
            continue
        if ch in BURST_PUNCT:
            j = i + 1
            while j < n and norm[j] in BURST_PUNCT and (j - i) < 4:
                j += 1
            pos += 1
            i = j
            continue
        pos += 1
        i += 1
    return positions


def extract_compact_style_features(text: str) -> List[float]:
    """Extract 16 zero-keyword, length-invariant structural & rhythm features."""
    norm = normalize_text(text)
    raw_len = max(len(norm), 1)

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

    f_hype_emoji = min(hype_emoji / 3.0, 1.0)
    f_other_emoji = min(other_emoji / 5.0, 1.0)
    bursts = _has_punct_burst(norm)
    f_bursts = min(bursts / 3.0, 1.0)
    f_excl_excess = min(max(excl - 1, 0) / 4.0, 1.0)
    f_em_dash = min(em_dash / 3.0, 1.0)
    f_cjk_brackets = min(cjk_brackets / 6.0, 1.0)

    caps_positions = _scan_caps_positions(norm)
    consec_caps = 0
    for k in range(len(caps_positions) - 1):
        if caps_positions[k + 1] - caps_positions[k] <= 3:
            consec_caps += 1
    f_consec_caps = min(consec_caps / 3.0, 1.0)

    paras = [p.strip() for p in norm.split("\n\n") if p.strip()]
    if len(paras) >= 3:
        short_single = sum(1 for p in paras if len(p) <= 52 and "\n" not in p)
        ramp = min((len(paras) - 2.0) / 5.0, 1.0)
        f_one_sent_para = ramp * (short_single / len(paras))
    else:
        f_one_sent_para = 0.0

    non_empty_lines = [ln.strip() for ln in norm.split("\n") if ln.strip()]
    list_lines = 0
    for ln in non_empty_lines:
        if (
            (len(ln) >= 2 and is_ascii_digit(ln[0]) and ln[1] in ".、)）:：")
            or (len(ln) >= 3 and is_ascii_digit(ln[0]) and is_ascii_digit(ln[1]) and ln[2] in ".、)）")
            or ln.startswith(("👉", "🔥", "✅", "⚡", "📌"))
        ):
            list_lines += 1
    list_ramp = min(max(list_lines - 1, 0) / 4.0, 1.0)
    list_intensity = min((hype_emoji + bursts + max(excl - 1, 0) * 0.5) / 3.0, 1.0)
    f_list_hook = list_ramp * list_intensity

    first_line = non_empty_lines[0] if non_empty_lines else ""
    last_line = non_empty_lines[-1] if non_empty_lines else ""
    open_hits = 0
    if any(c in HYPE_EMOJIS for c in first_line):
        open_hits += 1
    if _has_punct_burst(first_line) >= 1:
        open_hits += 1
    if len(_scan_caps_positions(first_line)) >= 2:
        open_hits += 1
    f_open_hook = open_hits / 3.0

    close_hits = 0
    if any(c in HYPE_EMOJIS for c in last_line):
        close_hits += 1
    if _has_punct_burst(last_line) >= 1:
        close_hits += 1
    f_close_cta = close_hits / 2.0

    f_cjk_ratio = cjk_count / raw_len

    s_lens = _split_sentence_lengths(norm)
    n_sents = max(len(s_lens), 1)
    f_semicolon = min(semicolons / max(n_sents, 2), 1.0)

    if len(s_lens) >= 3:
        mean_s = sum(s_lens) / len(s_lens)
        var_s = sum((v - mean_s) ** 2 for v in s_lens) / len(s_lens)
        cv_s = math.sqrt(var_s) / max(mean_s, 1.0)
        s_ramp = min((len(s_lens) - 2.0) / 3.0, 1.0)
        f_sent_uniformity = s_ramp * max(0.0, 1.0 - min(cv_s, 1.0))
    else:
        f_sent_uniformity = 0.0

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
