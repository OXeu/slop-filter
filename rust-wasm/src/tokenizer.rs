//! Bit-for-bit mirror of `src/slop_filter/preprocess.py`.

pub const HASH_BUCKETS: usize = 8192;
pub const BIGRAM_WEIGHT: f32 = 0.55;
pub const MAX_TOKENS: usize = 192;
pub const HEAD_TOKENS: usize = 112;
pub const TAIL_TOKENS: usize = 79;
pub const NUM_STYLE_FEATURES: usize = 16;

const FNV1A_OFFSET_1: u64 = 0xCBF29CE484222325;
const FNV1A_OFFSET_2: u64 = 0x84222325CBF29CE4;
const FNV1A_PRIME: u64 = 0x100000001B3;

#[inline]
pub fn is_cjk(cp: u32) -> bool {
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
}

#[inline]
fn is_ascii_alpha(ch: char) -> bool {
    let cp = ch as u32;
    (0x41..=0x5A).contains(&cp) || (0x61..=0x7A).contains(&cp)
}

#[inline]
fn is_ascii_upper(ch: char) -> bool {
    let cp = ch as u32;
    (0x41..=0x5A).contains(&cp)
}

#[inline]
fn is_ascii_digit(ch: char) -> bool {
    let cp = ch as u32;
    (0x30..=0x39).contains(&cp)
}

#[inline]
fn is_handle_char(ch: char) -> bool {
    is_ascii_alpha(ch) || is_ascii_digit(ch) || ch == '_'
}

#[inline]
fn is_url_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x21..=0x7E).contains(&cp)
        && !matches!(
            ch,
            '<' | '>' | '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | '，'
        )
}

#[inline]
fn is_emoji_modifier(cp: u32) -> bool {
    cp == 0xFE0E || cp == 0xFE0F || cp == 0x200D || (0x1F3FB..=0x1F3FF).contains(&cp)
}

#[inline]
fn is_emoji_like(cp: u32) -> bool {
    if is_cjk(cp) || cp < 0x2000 || is_emoji_modifier(cp) {
        return false;
    }
    if (0x3000..=0x303F).contains(&cp) || (0xFF00..=0xFFEF).contains(&cp) {
        return false;
    }
    (0x203C..=0x2049).contains(&cp)
        || (0x2190..=0x2BFF).contains(&cp)
        || (0x1F000..=0x1FAFF).contains(&cp)
}

#[inline]
fn is_burst_punct(ch: char) -> bool {
    matches!(ch, '!' | '?' | '！' | '？' | '。' | '.' | '…' | '—' | '-' | '~')
}

#[inline]
fn fnv1a_64(data: &[u8], offset: u64) -> u64 {
    let mut h = offset;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

#[inline]
pub fn dual_hash_token(token: &str, buckets: usize) -> (usize, usize, f32) {
    let raw = token.as_bytes();
    let h1 = fnv1a_64(raw, FNV1A_OFFSET_1);
    let h2 = fnv1a_64(raw, FNV1A_OFFSET_2);
    let idx1 = (h1 % (buckets as u64)) as usize;
    let idx2 = ((h2 & 0x7FFF_FFFF_FFFF_FFFF) % (buckets as u64)) as usize;
    let sign2 = if ((h2 >> 63) & 1) == 0 { 1.0f32 } else { -1.0f32 };
    (idx1, idx2, sign2)
}

fn starts_with_chars(slice: &[char], pat: &[char]) -> bool {
    if slice.len() < pat.len() {
        return false;
    }
    for k in 0..pat.len() {
        if slice[k] != pat[k] {
            return false;
        }
    }
    true
}

pub fn normalize_text(text: &str) -> String {
    let raw: Vec<char> = text.chars().collect();
    let n = raw.len();

    // Step 1: line endings & full-width ASCII alphanumerics
    let mut step1: Vec<char> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let ch = raw[i];
        let cp = ch as u32;
        if ch == '\r' {
            if i + 1 < n && raw[i + 1] == '\n' {
                i += 1;
            }
            step1.push('\n');
        } else if (0xFF10..=0xFF19).contains(&cp) {
            step1.push(char::from_u32(cp - 0xFF10 + 0x30).unwrap());
        } else if (0xFF21..=0xFF3A).contains(&cp) {
            step1.push(char::from_u32(cp - 0xFF21 + 0x41).unwrap());
        } else if (0xFF41..=0xFF5A).contains(&cp) {
            step1.push(char::from_u32(cp - 0xFF41 + 0x61).unwrap());
        } else if ch == '\u{3000}' || ch == '\t' {
            step1.push(' ');
        } else {
            step1.push(ch);
        }
        i += 1;
    }

    // Step 2: collapse 3+ newlines to 2
    let mut s: Vec<char> = Vec::with_capacity(step1.len());
    let mut nl_run = 0usize;
    for ch in step1 {
        if ch == '\n' {
            nl_run += 1;
            if nl_run <= 2 {
                s.push(ch);
            }
        } else {
            nl_run = 0;
            s.push(ch);
        }
    }

    // Step 3: placeholders (<URL>, <USER>, <HASH>, <NUM>)
    let p_http = ['h', 't', 't', 'p', ':', '/', '/'];
    let p_https = ['h', 't', 't', 'p', 's', ':', '/', '/'];
    let p_www = ['w', 'w', 'w', '.'];

    let mut out = String::with_capacity(text.len());
    let m = s.len();
    let mut idx = 0;
    while idx < m {
        if starts_with_chars(&s[idx..], &p_http)
            || starts_with_chars(&s[idx..], &p_https)
            || starts_with_chars(&s[idx..], &p_www)
        {
            let mut j = idx;
            while j < m && is_url_char(s[j]) {
                j += 1;
            }
            out.push_str("<URL>");
            idx = j;
            continue;
        }

        if s[idx] == '@' && (idx == 0 || !is_handle_char(s[idx - 1])) {
            let mut j = idx + 1;
            while j < m && is_handle_char(s[j]) {
                j += 1;
            }
            if j - (idx + 1) >= 2 {
                out.push_str("<USER>");
                idx = j;
                continue;
            }
        }

        if s[idx] == '#'
            && (idx == 0
                || matches!(
                    s[idx - 1],
                    ' ' | '\n' | '\t' | '，' | '。' | '！' | '？' | '：' | ':' | ';' | '(' | ')' | '[' | ']'
                ))
        {
            let mut j = idx + 1;
            while j < m
                && !matches!(
                    s[j],
                    ' ' | '\n'
                        | '\t'
                        | '#'
                        | '，'
                        | '。'
                        | '！'
                        | '？'
                        | '：'
                        | ':'
                        | ';'
                        | '('
                        | ')'
                        | '['
                        | ']'
                        | '"'
                        | '\''
                )
            {
                j += 1;
            }
            let hlen = j - (idx + 1);
            if hlen >= 1 && hlen <= 32 {
                out.push_str("<HASH>");
                idx = j;
                continue;
            }
        }

        if is_ascii_digit(s[idx]) {
            let mut j = idx;
            while j < m && is_ascii_digit(s[j]) {
                j += 1;
            }
            if j - idx >= 3 {
                out.push_str("<NUM>");
            } else {
                for &c in &s[idx..j] {
                    out.push(c);
                }
            }
            idx = j;
            continue;
        }

        out.push(s[idx]);
        idx += 1;
    }

    // Step 4: strip a single lone trailing neutral period/comma (keeps ..., ……, !, ?, ？！ intact!)
    // Bit-identical to Python `preprocess.py::normalize_text`.
    let trimmed = out.trim_end_matches(|c| c == ' ' || c == '\t' || c == '\n');
    let tchars: Vec<char> = trimmed.chars().collect();
    if tchars.len() >= 2 {
        let last = tchars[tchars.len() - 1];
        let prev = tchars[tchars.len() - 2];
        if matches!(last, '。' | '.' | '，' | ',')
            && !matches!(prev, '。' | '.' | '，' | ',' | '…' | '!' | '?' | '！' | '？')
        {
            return tchars[..tchars.len() - 1].iter().collect();
        }
    }
    trimmed.to_string()
}

pub fn tokenize(text: &str) -> Vec<String> {
    let norm = normalize_text(text);
    let s: Vec<char> = norm.chars().collect();
    let n = s.len();
    let mut tokens: Vec<String> = Vec::with_capacity(n.min(256));

    let tag_url = ['<', 'U', 'R', 'L', '>'];
    let tag_user = ['<', 'U', 'S', 'E', 'R', '>'];
    let tag_hash = ['<', 'H', 'A', 'S', 'H', '>'];
    let tag_num = ['<', 'N', 'U', 'M', '>'];

    let mut i = 0;
    while i < n {
        let ch = s[i];
        let cp = ch as u32;

        if ch == '<' {
            if starts_with_chars(&s[i..], &tag_url) {
                tokens.push("<URL>".to_string());
                i += 5;
                continue;
            } else if starts_with_chars(&s[i..], &tag_user) {
                tokens.push("<USER>".to_string());
                i += 6;
                continue;
            } else if starts_with_chars(&s[i..], &tag_hash) {
                tokens.push("<HASH>".to_string());
                i += 6;
                continue;
            } else if starts_with_chars(&s[i..], &tag_num) {
                tokens.push("<NUM>".to_string());
                i += 5;
                continue;
            }
        }

        if ch == '\n' {
            if i + 1 < n && s[i + 1] == '\n' {
                tokens.push("<PARA>".to_string());
                i += 2;
            } else {
                tokens.push("<NL>".to_string());
                i += 1;
            }
            continue;
        }

        if ch == ' ' {
            i += 1;
            continue;
        }

        if is_emoji_modifier(cp) {
            i += 1;
            continue;
        }

        if is_cjk(cp) {
            let mut t = String::with_capacity(4);
            t.push(ch);
            tokens.push(t);
            i += 1;
            continue;
        }

        if is_ascii_alpha(ch) {
            let mut j = i + 1;
            while j < n
                && (is_ascii_alpha(s[j]) || (s[j] == '\'' && j + 1 < n && is_ascii_alpha(s[j + 1])))
            {
                j += 1;
            }
            let mut alpha_cnt = 0usize;
            let mut all_upper = true;
            let mut low = String::with_capacity(j - i);
            for &c in &s[i..j] {
                if is_ascii_alpha(c) {
                    alpha_cnt += 1;
                    if !is_ascii_upper(c) {
                        all_upper = false;
                    }
                    low.push(c.to_ascii_lowercase());
                } else {
                    low.push(c);
                }
            }
            if alpha_cnt >= 3 && all_upper {
                tokens.push("<CAPS>".to_string());
            }
            let lbytes = low.as_bytes();
            if lbytes.len() <= 6 {
                tokens.push(low);
            } else {
                tokens.push(low[..4].to_string());
                if lbytes.len() <= 10 {
                    let mut p = String::from("##");
                    p.push_str(&low[4..]);
                    tokens.push(p);
                } else {
                    let mut p1 = String::from("##");
                    p1.push_str(&low[4..8]);
                    tokens.push(p1);
                    let mut p2 = String::from("##");
                    p2.push_str(&low[lbytes.len() - 4..]);
                    tokens.push(p2);
                }
            }
            i = j;
            continue;
        }

        if is_ascii_digit(ch) {
            let mut j = i + 1;
            while j < n && is_ascii_digit(s[j]) {
                j += 1;
            }
            let mut t = String::with_capacity(j - i);
            for &c in &s[i..j] {
                t.push(c);
            }
            tokens.push(t);
            i = j;
            continue;
        }

        if is_burst_punct(ch) {
            let mut j = i + 1;
            while j < n && is_burst_punct(s[j]) && (j - i) < 4 {
                j += 1;
            }
            let mut t = String::with_capacity((j - i) * 3);
            for &c in &s[i..j] {
                t.push(c);
            }
            tokens.push(t);
            i = j;
            continue;
        }

        let mut t = String::with_capacity(4);
        t.push(ch);
        tokens.push(t);
        i += 1;
    }

    tokens
}

pub struct EncodedTokens {
    pub u_idx1: Vec<usize>,
    pub u_idx2: Vec<usize>,
    pub u_sign2: Vec<f32>,
    pub b_idx1: Vec<usize>,
    pub b_idx2: Vec<usize>,
    pub b_sign2: Vec<f32>,
    pub b_mask: Vec<f32>,
}

pub fn encode_tokens_head_tail(
    tokens: &[String],
    max_tokens: usize,
    buckets: usize,
) -> EncodedTokens {
    let filtered: Vec<&str> = tokens
        .iter()
        .map(|s| s.as_str())
        .filter(|&s| s != "<NL>" && s != "<PARA>")
        .collect();

    let mut window: Vec<&str> = Vec::with_capacity(filtered.len().min(max_tokens).max(1));
    if filtered.is_empty() {
        window.push("<EMPTY>");
    } else if filtered.len() > max_tokens {
        for &tok in &filtered[..HEAD_TOKENS] {
            window.push(tok);
        }
        window.push("<SEP>");
        let tail_start = filtered.len() - TAIL_TOKENS;
        for &tok in &filtered[tail_start..] {
            window.push(tok);
        }
    } else {
        for &tok in &filtered {
            window.push(tok);
        }
    }

    let n = window.len();
    let mut u_idx1 = Vec::with_capacity(n);
    let mut u_idx2 = Vec::with_capacity(n);
    let mut u_sign2 = Vec::with_capacity(n);
    let mut b_idx1 = Vec::with_capacity(n);
    let mut b_idx2 = Vec::with_capacity(n);
    let mut b_sign2 = Vec::with_capacity(n);
    let mut b_mask = Vec::with_capacity(n);

    let mut bg_buf = String::with_capacity(32);
    for t in 0..n {
        let tok = window[t];
        let (a, b, s) = dual_hash_token(tok, buckets);
        u_idx1.push(a);
        u_idx2.push(b);
        u_sign2.push(s);

        if t + 1 < n && tok != "<SEP>" && window[t + 1] != "<SEP>" {
            bg_buf.clear();
            bg_buf.push_str("bg:");
            bg_buf.push_str(tok);
            bg_buf.push('|');
            bg_buf.push_str(window[t + 1]);
            let (ba, bb, bs) = dual_hash_token(&bg_buf, buckets);
            b_idx1.push(ba);
            b_idx2.push(bb);
            b_sign2.push(bs);
            b_mask.push(1.0);
        } else {
            b_idx1.push(0);
            b_idx2.push(0);
            b_sign2.push(0.0);
            b_mask.push(0.0);
        }
    }

    EncodedTokens {
        u_idx1,
        u_idx2,
        u_sign2,
        b_idx1,
        b_idx2,
        b_sign2,
        b_mask,
    }
}

#[inline]
fn is_hype_emoji(ch: char) -> bool {
    matches!(
        ch,
        '🚨' | '‼' | '⁉' | '🔥' | '🤯' | '👇' | '🧵' | '⚠' | '💥' | '😱' | '👉' | '📢' | '🚀'
    )
}

fn count_punct_bursts(s: &str) -> usize {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut burst_count = 0usize;
    let mut i = 0usize;
    while i < n {
        if matches!(chars[i], '!' | '?' | '！' | '？' | '‼' | '⁉') {
            let mut j = i + 1;
            let mut p_in_run = 1usize;
            while j < n && matches!(chars[j], '!' | '?' | '！' | '？' | '‼' | '⁉' | ' ') {
                if chars[j] != ' ' {
                    p_in_run += 1;
                }
                j += 1;
            }
            if p_in_run >= 2 {
                burst_count += 1;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    burst_count
}

fn split_sentence_lengths(norm_chars: &[char]) -> Vec<usize> {
    let mut lens = Vec::new();
    let mut cur = 0usize;
    let n = norm_chars.len();
    let mut i = 0usize;
    while i < n {
        let ch = norm_chars[i];
        if ch == '\n' && i + 1 < n && norm_chars[i + 1] == '\n' {
            if cur >= 4 {
                lens.push(cur);
            }
            cur = 0;
            i += 2;
            continue;
        }
        if matches!(ch, '。' | '！' | '？' | '!' | '?' | '.' | '；' | ';') {
            if cur >= 4 {
                lens.push(cur);
            }
            cur = 0;
        } else if ch != ' ' && ch != '\n' {
            cur += 1;
        }
        i += 1;
    }
    if cur >= 4 {
        lens.push(cur);
    }
    lens
}

pub fn extract_compact_style_features(text: &str, tokens: &[String]) -> [f32; NUM_STYLE_FEATURES] {
    let norm = normalize_text(text);
    let norm_chars: Vec<char> = norm.chars().collect();
    let raw_len = norm_chars.len().max(1) as f64;

    let mut hype_emoji = 0usize;
    let mut other_emoji = 0usize;
    let mut cjk_count = 0usize;
    let mut excl = 0usize;
    let mut em_dash = 0usize;
    let mut cjk_brackets = 0usize;
    let mut semicolons = 0usize;
    let mut quote_chars = 0usize;

    for &ch in &norm_chars {
        let cp = ch as u32;
        if is_hype_emoji(ch) {
            hype_emoji += 1;
        } else if is_cjk(cp) {
            cjk_count += 1;
        } else if is_emoji_like(cp) {
            other_emoji += 1;
        }
        if matches!(ch, '!' | '！' | '‼') {
            excl += 1;
        }
        if ch == '—' {
            em_dash += 1;
        }
        if matches!(ch, '「' | '」' | '『' | '』' | '【' | '】') {
            cjk_brackets += 1;
        }
        if matches!(ch, '；' | ';') {
            semicolons += 1;
        }
        if matches!(ch, '“' | '”' | '"' | '「' | '」' | '『' | '』') {
            quote_chars += 1;
        }
    }

    let f_hype_emoji = ((hype_emoji as f64) / 3.0).min(1.0);
    let f_other_emoji = ((other_emoji as f64) / 5.0).min(1.0);
    let bursts = count_punct_bursts(&norm);
    let f_bursts = ((bursts as f64) / 3.0).min(1.0);
    let f_excl_excess = ((excl.saturating_sub(1) as f64) / 4.0).min(1.0);
    let f_em_dash = ((em_dash as f64) / 3.0).min(1.0);
    let f_cjk_brackets = ((cjk_brackets as f64) / 6.0).min(1.0);

    // 6. Consecutive ALL-CAPS English runs
    let caps_pos: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| t.as_str() == "<CAPS>")
        .map(|(idx, _)| idx)
        .collect();
    let mut consec_caps = 0usize;
    for w in caps_pos.windows(2) {
        if w[1] - w[0] <= 3 {
            consec_caps += 1;
        }
    }
    let f_consec_caps = ((consec_caps as f64) / 3.0).min(1.0);

    // 7. One-sentence-per-paragraph cadence (smooth ramp from 2 -> 5 paras, NO cliff at 3!)
    let paras: Vec<&str> = norm
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    let f_one_sent_para = if paras.len() >= 3 {
        let short_single = paras
            .iter()
            .filter(|&&p| p.chars().count() <= 52 && !p.contains('\n'))
            .count();
        let ramp = (((paras.len() as f64) - 2.0) / 3.0).min(1.0);
        ramp * ((short_single as f64) / (paras.len() as f64))
    } else {
        0.0
    };

    // 8. Purely non-lexical list hook
    let non_empty_lines: Vec<&str> = norm
        .split('\n')
        .map(|ln| ln.trim())
        .filter(|ln| !ln.is_empty())
        .collect();
    let mut list_lines = 0usize;
    for &ln in &non_empty_lines {
        let lc: Vec<char> = ln.chars().collect();
        let clen = lc.len();
        let is_list = (clen >= 2
            && is_ascii_digit(lc[0])
            && matches!(lc[1], '.' | '、' | ')' | '）' | ':' | '：'))
            || (clen >= 3
                && is_ascii_digit(lc[0])
                && is_ascii_digit(lc[1])
                && matches!(lc[2], '.' | '、' | ')' | '）'))
            || ln.starts_with("👉")
            || ln.starts_with("🔥")
            || ln.starts_with("✅")
            || ln.starts_with("⚡")
            || ln.starts_with("📌");
        if is_list {
            list_lines += 1;
        }
    }
    let f_list_hook = if list_lines >= 2 && (hype_emoji >= 1 || bursts >= 1 || excl >= 2) {
        1.0
    } else {
        0.0
    };

    // 9-10. Opening & closing non-lexical hooks
    let first_line = non_empty_lines.first().copied().unwrap_or("");
    let last_line = non_empty_lines.last().copied().unwrap_or("");
    let mut open_hits = 0usize;
    if first_line.chars().any(is_hype_emoji) {
        open_hits += 1;
    }
    if count_punct_bursts(first_line) >= 1 {
        open_hits += 1;
    }
    let first_caps = tokenize(first_line)
        .iter()
        .filter(|t| t.as_str() == "<CAPS>")
        .count();
    if first_caps >= 2 {
        open_hits += 1;
    }
    let f_open_hook = (open_hits as f64) / 3.0;

    let mut close_hits = 0usize;
    if last_line.chars().any(is_hype_emoji) {
        close_hits += 1;
    }
    if count_punct_bursts(last_line) >= 1 {
        close_hits += 1;
    }
    let f_close_cta = (close_hits as f64) / 2.0;

    // 11. CJK ratio
    let f_cjk_ratio = (cjk_count as f64) / raw_len;

    // 12-15. Purely structural, zero-keyword discourse & rhythm features
    let s_lens = split_sentence_lengths(&norm_chars);
    let n_sents = s_lens.len().max(1) as f64;
    let f_semicolon = ((semicolons as f64) / n_sents.max(2.0)).min(1.0);

    let f_sent_uniformity = if s_lens.len() >= 3 {
        let mean_s = (s_lens.iter().sum::<usize>() as f64) / (s_lens.len() as f64);
        let var_s = s_lens
            .iter()
            .map(|&v| {
                let d = (v as f64) - mean_s;
                d * d
            })
            .sum::<f64>()
            / (s_lens.len() as f64);
        let cv_s = var_s.sqrt() / mean_s.max(1.0);
        let s_ramp = (((s_lens.len() as f64) - 2.0) / 3.0).min(1.0);
        s_ramp * (1.0 - cv_s.min(1.0)).max(0.0)
    } else {
        0.0
    };

    let f_colon_lead = if paras.len() >= 2 {
        let lead_colons = paras
            .iter()
            .filter(|&&p| {
                (p.ends_with('：') || p.ends_with(':'))
                    && !p.contains("<URL>")
                    && !p.contains('{')
                    && !p.contains('[')
            })
            .count();
        let c_ramp = (((paras.len() as f64) - 1.0) / 2.0).min(1.0);
        c_ramp * ((lead_colons as f64) / (paras.len() as f64)).min(1.0)
    } else {
        0.0
    };

    let quote_pairs = (quote_chars as f64) / 2.0;
    let f_quote_density = (quote_pairs / n_sents.max(2.0)).min(1.0);

    [
        f_hype_emoji as f32,
        f_other_emoji as f32,
        f_bursts as f32,
        f_excl_excess as f32,
        f_em_dash as f32,
        f_cjk_brackets as f32,
        f_consec_caps as f32,
        f_one_sent_para as f32,
        f_list_hook as f32,
        f_open_hook as f32,
        f_close_cta as f32,
        f_cjk_ratio as f32,
        f_semicolon as f32,
        f_sent_uniformity as f32,
        f_colon_lead as f32,
        f_quote_density as f32,
    ]
}

#[inline]
pub fn combine_scores(dim_a: f32, dim_b: f32) -> f32 {
    let a = dim_a.clamp(0.0, 1.0);
    let b = dim_b.clamp(0.0, 1.0);
    let noisy_or = 1.0 - (1.0 - a) * (1.0 - b);
    let mx = if a > b { a } else { b };
    0.5 * mx + 0.5 * noisy_or
}
