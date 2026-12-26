//! Deterministic bilingual normalization and Pruned SentencePiece Unigram Viterbi DP
//! tokenizer (bit-identical to Python `preprocess.py` & `unigram.py`).

use std::collections::HashMap;

pub const BOS_ID: u32 = 0;
pub const PAD_ID: u32 = 1;
pub const EOS_ID: u32 = 2;
pub const UNK_ID: u32 = 3;
pub const FIRST_REAL_ID: usize = 4;

pub const METASPACE: char = '\u{2581}';
pub const UNK_PENALTY: f32 = -100.0;

#[inline]
fn is_ascii_digit(ch: char) -> bool {
    ch.is_ascii_digit()
}

#[inline]
fn is_handle_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

#[inline]
fn is_url_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x21..=0x7E).contains(&cp)
        && !matches!(ch, '<' | '>' | '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | '，')
}

#[inline]
fn fold_punct(ch: char) -> Option<char> {
    match ch {
        '，' => Some(','),
        '。' => Some('.'),
        '！' => Some('!'),
        '？' => Some('?'),
        '：' => Some(':'),
        '；' => Some(';'),
        '（' => Some('('),
        '）' => Some(')'),
        '“' | '”' => Some('"'),
        '‘' | '’' => Some('\''),
        '～' => Some('~'),
        '…' => Some('.'),
        _ => None,
    }
}

#[inline]
fn is_hash_boundary(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\n' | '\t' | ',' | '.' | '!' | '?' | ':' | ';' | '(' | ')' | '[' | ']'
    )
}

#[inline]
fn is_hash_stop(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\n'
            | '\t'
            | '#'
            | ','
            | '.'
            | '!'
            | '?'
            | ':'
            | ';'
            | '('
            | ')'
            | '['
            | ']'
            | '"'
            | '\''
    )
}

fn starts_with_ascii(chars: &[char], i: usize, pat: &[char]) -> bool {
    i + pat.len() <= chars.len() && &chars[i..i + pat.len()] == pat
}

pub fn normalize_text(text: &str) -> String {
    let raw: Vec<char> = text.chars().collect();
    let mut step1: Vec<char> = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let ch = raw[i];
        let cp = ch as u32;
        if matches!(cp, 0x200B | 0x200C | 0x200D | 0xFEFF | 0x2060 | 0x00AD) {
            i += 1;
            continue;
        }
        if ch == '\r' {
            if i + 1 < raw.len() && raw[i + 1] == '\n' {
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
        } else if let Some(fp) = fold_punct(ch) {
            step1.push(fp);
        } else {
            step1.push(ch);
        }
        i += 1;
    }

    let mut s: Vec<char> = Vec::with_capacity(step1.len());
    let mut nl_run = 0;
    let mut sp_run = 0;
    let mut dot_run = 0;
    for ch in step1 {
        if ch == '\n' {
            sp_run = 0;
            dot_run = 0;
            nl_run += 1;
            if nl_run <= 2 {
                s.push(ch);
            }
        } else if ch == ' ' {
            nl_run = 0;
            dot_run = 0;
            sp_run += 1;
            if sp_run == 1 {
                s.push(ch);
            }
        } else if ch == '.' {
            nl_run = 0;
            sp_run = 0;
            dot_run += 1;
            if dot_run == 1 {
                s.push(ch);
            }
        } else {
            nl_run = 0;
            sp_run = 0;
            dot_run = 0;
            s.push(ch);
        }
    }

    let mut res: Vec<char> = Vec::with_capacity(s.len());
    let n = s.len();
    i = 0;
    while i < n {
        if starts_with_ascii(&s, i, &['h', 't', 't', 'p', ':', '/', '/'])
            || starts_with_ascii(&s, i, &['h', 't', 't', 'p', 's', ':', '/', '/'])
            || starts_with_ascii(&s, i, &['w', 'w', 'w', '.'])
        {
            let mut j = i;
            while j < n && is_url_char(s[j]) {
                j += 1;
            }
            res.extend(['<', 'U', 'R', 'L', '>']);
            i = j;
            continue;
        }
        if s[i] == '@' && (i == 0 || !is_handle_char(s[i - 1])) {
            let mut j = i + 1;
            while j < n && is_handle_char(s[j]) {
                j += 1;
            }
            if j - (i + 1) >= 2 {
                res.extend(['<', 'U', 'S', 'E', 'R', '>']);
                i = j;
                continue;
            }
        }
        if s[i] == '#' && (i == 0 || is_hash_boundary(s[i - 1])) {
            let mut j = i + 1;
            while j < n && !is_hash_stop(s[j]) {
                j += 1;
            }
            let hlen = j - (i + 1);
            if (1..=32).contains(&hlen) {
                res.extend(['<', 'H', 'A', 'S', 'H', '>']);
                i = j;
                continue;
            }
        }
        if is_ascii_digit(s[i]) {
            let mut j = i;
            while j < n && is_ascii_digit(s[j]) {
                j += 1;
            }
            if j - i >= 3 {
                res.extend(['<', 'N', 'U', 'M', '>']);
            } else {
                res.extend_from_slice(&s[i..j]);
            }
            i = j;
            continue;
        }
        res.push(s[i]);
        i += 1;
    }

    let mut start = 0usize;
    while start < res.len() && matches!(res[start], ' ' | '\t' | '\n') {
        start += 1;
    }
    if start > 0 {
        res.drain(0..start);
    }
    while let Some(&last) = res.last() {
        if matches!(last, ' ' | '\t' | '\n') {
            res.pop();
        } else {
            break;
        }
    }
    if res.len() >= 2 && matches!(res[res.len() - 1], '.' | ',') {
        res.pop();
    }
    res.into_iter().collect()
}

pub struct PrunedUnigramVocab {
    /// Map UTF-8 piece bytes -> (token_id, f32_score) for zero-allocation slice lookup in DP.
    piece_map: HashMap<Box<[u8]>, (u32, f32)>,
    max_piece_chars: usize,
    pub vocab_size: usize,
}

#[inline]
fn is_cjk(cp: u32) -> bool {
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
}

#[inline]
fn is_cjk_boundary_punct(ch: char) -> bool {
    matches!(
        ch,
        '.' | ',' | '!' | '?' | ':' | ';' | '(' | ')' | '[' | ']' | '"' | '\'' | '—' | '~'
    )
}

impl PrunedUnigramVocab {
    pub fn from_sfm_blob(blob: &[u8], vocab_size: usize) -> Result<Self, &'static str> {
        if vocab_size < FIRST_REAL_ID {
            return Err("vocab_size smaller than special token count");
        }
        let mut pos = 0usize;
        let mut piece_map: HashMap<Box<[u8]>, (u32, f32)> = HashMap::with_capacity(vocab_size);
        let mut max_piece_chars = 1usize;

        for tid in 0..vocab_size {
            if pos + 2 > blob.len() {
                return Err("truncated vocab piece length");
            }
            let plen = u16::from_le_bytes([blob[pos], blob[pos + 1]]) as usize;
            pos += 2;
            if pos + plen + 4 > blob.len() {
                return Err("truncated vocab piece payload/score");
            }
            let pbytes = &blob[pos..pos + plen];
            pos += plen;
            let score = f32::from_le_bytes([blob[pos], blob[pos + 1], blob[pos + 2], blob[pos + 3]]);
            pos += 4;

            if tid >= FIRST_REAL_ID && plen > 0 {
                let pstr = core::str::from_utf8(pbytes).map_err(|_| "invalid utf8 in vocab")?;
                let char_len = pstr.chars().count();
                piece_map.entry(pbytes.to_vec().into_boxed_slice()).or_insert_with(|| {
                    if char_len > max_piece_chars {
                        max_piece_chars = char_len;
                    }
                    (tid as u32, score)
                });
            }
        }
        if pos != blob.len() {
            return Err("vocab blob length mismatch");
        }
        Ok(Self {
            piece_map,
            max_piece_chars,
            vocab_size,
        })
    }

    pub fn encode_raw(&self, text: &str) -> Vec<u32> {
        let norm = normalize_text(text);
        if norm.is_empty() {
            return Vec::new();
        }
        // Collapse whitespace into Metaspace `▁` except across CJK/CJK-punct boundaries
        let mut s = String::with_capacity(norm.len() + 4);
        let mut prev_last: Option<char> = None;
        for part in norm.split_whitespace() {
            if let Some(pl) = prev_last {
                let cf = part.chars().next().unwrap();
                let omit = (is_cjk(cf as u32) && (is_cjk(pl as u32) || is_cjk_boundary_punct(pl)))
                    || (is_cjk(pl as u32) && is_cjk_boundary_punct(cf));
                if !omit {
                    s.push(METASPACE);
                }
            } else {
                s.push(METASPACE);
            }
            s.push_str(part);
            prev_last = part.chars().last();
        }
        if prev_last.is_none() {
            return Vec::new();
        }
        let s_bytes = s.as_bytes();
        let mut char_offsets: Vec<usize> = Vec::with_capacity(s.len() + 1);
        for (idx, _) in s.char_indices() {
            char_offsets.push(idx);
        }
        char_offsets.push(s_bytes.len());
        let n = char_offsets.len() - 1;

        // Use f64 accumulator matching Python float64 addition semantics cleanly!
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut back_pos = vec![0usize; n + 1];
        let mut back_tid = vec![UNK_ID; n + 1];
        best_score[0] = 0.0;

        let max_l = self.max_piece_chars;
        for i in 0..n {
            let base = best_score[i];
            if base == f64::NEG_INFINITY {
                continue;
            }
            let hi = max_l.min(n - i);
            let b_start = char_offsets[i];
            for length in 1..=hi {
                let b_end = char_offsets[i + length];
                if let Some(&(tid, sc)) = self.piece_map.get(&s_bytes[b_start..b_end]) {
                    let cand = base + (sc as f64);
                    let j = i + length;
                    if cand > best_score[j] {
                        best_score[j] = cand;
                        back_pos[j] = i;
                        back_tid[j] = tid;
                    }
                }
            }
            let cand_unk = base + (UNK_PENALTY as f64);
            if cand_unk > best_score[i + 1] {
                best_score[i + 1] = cand_unk;
                back_pos[i + 1] = i;
                back_tid[i + 1] = UNK_ID;
            }
        }

        let mut ids = Vec::new();
        let mut pos = n;
        while pos > 0 {
            ids.push(back_tid[pos]);
            pos = back_pos[pos];
        }
        ids.reverse();
        ids
    }
}

pub fn get_short_windows(
    raw_ids: &[u32],
    window_size: usize,
    window_stride: usize,
    max_windows: usize,
) -> Vec<Vec<u32>> {
    let n = raw_ids.len();
    if n == 0 {
        return vec![vec![BOS_ID, EOS_ID]];
    }
    if n <= window_size {
        let mut v = Vec::with_capacity(n + 2);
        v.push(BOS_ID);
        v.extend_from_slice(raw_ids);
        v.push(EOS_ID);
        return vec![v];
    }

    let span = n - window_size;
    let stride = window_stride.max(1);
    let mut starts: Vec<usize> = Vec::new();
    if max_windows <= 1 {
        starts.push(0);
    } else if span <= (max_windows - 1) * stride {
        let mut pos = 0usize;
        while pos < span {
            starts.push(pos);
            pos += stride;
        }
        if starts.last().copied() != Some(span) {
            starts.push(span);
        }
    } else {
        for w in 0..max_windows {
            starts.push((w * span) / (max_windows - 1));
        }
    }

    starts
        .into_iter()
        .map(|s| {
            let mut v = Vec::with_capacity(window_size + 2);
            v.push(BOS_ID);
            v.extend_from_slice(&raw_ids[s..s + window_size]);
            v.push(EOS_ID);
            v
        })
        .collect()
}
