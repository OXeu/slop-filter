//! Zero-dependency Rust/WASM SIMD128 inference engine for SFM v2
//! (Pruned Unigram Viterbi + 6L Post-LN BERT + tanh-GELU + mean pool + 96-tok sliding windows).

use crate::tokenizer::{get_short_windows, PrunedUnigramVocab};

const MAGIC: &[u8; 4] = b"SFM0";
const FORMAT_VERSION: u32 = 2;
const HEADER_SIZE: usize = 64;
const FLAG_EV_GATE: u32 = 1 << 0;
const LN_EPS: f32 = 1e-12;

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        if self.pos + n > self.data.len() {
            return Err("unexpected EOF in SFM binary");
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u32(&mut self) -> Result<u32, &'static str> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, &'static str> {
        let b = self.read_bytes(count * 4)?;
        let mut out = Vec::with_capacity(count);
        for chunk in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_q_row_dequant(&mut self, rows: usize, cols: usize) -> Result<Vec<f32>, &'static str> {
        let scales = self.read_f32_vec(rows)?;
        let raw = self.read_bytes(rows * cols)?;
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let sc = scales[r];
            let base = r * cols;
            for c in 0..cols {
                out.push((raw[base + c] as i8 as f32) * sc);
            }
        }
        Ok(out)
    }

    fn read_q_row_raw(&mut self, rows: usize, cols: usize) -> Result<(Vec<f32>, Vec<i8>), &'static str> {
        let scales = self.read_f32_vec(rows)?;
        let raw = self.read_bytes(rows * cols)?;
        let q = raw.iter().map(|&b| b as i8).collect();
        Ok((scales, q))
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let n = a.len();
        let mut acc = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let va = unsafe { v128_load(a.as_ptr().add(i) as *const v128) };
            let vb = unsafe { v128_load(b.as_ptr().add(i) as *const v128) };
            acc = f32x4_add(acc, f32x4_mul(va, vb));
            i += 4;
        }
        let mut sum = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let n = a.len();
        let mut i = 0usize;
        while i + 4 <= n {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-40.0, 40.0);
    1.0 / (1.0 + (-xc).exp())
}

fn layer_norm_inplace(x: &mut [f32], w: &[f32], b: &[f32]) {
    let d = x.len();
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum / d as f32;
    let mut var = 0.0f32;
    for &v in x.iter() {
        let diff = v - mean;
        var += diff * diff;
    }
    let inv = 1.0 / (var / d as f32 + LN_EPS).sqrt();
    for i in 0..d {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

fn linear(inp: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    let k = inp.len();
    let m = out.len();
    let mut r = 0usize;
    while r + 4 <= m {
        let w0 = &w[r * k..(r + 1) * k];
        let w1 = &w[(r + 1) * k..(r + 2) * k];
        let w2 = &w[(r + 2) * k..(r + 3) * k];
        let w3 = &w[(r + 3) * k..(r + 4) * k];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let mut a0 = f32x4_splat(0.0);
            let mut a1 = f32x4_splat(0.0);
            let mut a2 = f32x4_splat(0.0);
            let mut a3 = f32x4_splat(0.0);
            let mut i = 0usize;
            while i + 4 <= k {
                let vx = unsafe { v128_load(inp.as_ptr().add(i) as *const v128) };
                a0 = f32x4_add(a0, f32x4_mul(vx, unsafe { v128_load(w0.as_ptr().add(i) as *const v128) }));
                a1 = f32x4_add(a1, f32x4_mul(vx, unsafe { v128_load(w1.as_ptr().add(i) as *const v128) }));
                a2 = f32x4_add(a2, f32x4_mul(vx, unsafe { v128_load(w2.as_ptr().add(i) as *const v128) }));
                a3 = f32x4_add(a3, f32x4_mul(vx, unsafe { v128_load(w3.as_ptr().add(i) as *const v128) }));
                i += 4;
            }
            let mut s0 = f32x4_extract_lane::<0>(a0) + f32x4_extract_lane::<1>(a0) + f32x4_extract_lane::<2>(a0) + f32x4_extract_lane::<3>(a0);
            let mut s1 = f32x4_extract_lane::<0>(a1) + f32x4_extract_lane::<1>(a1) + f32x4_extract_lane::<2>(a1) + f32x4_extract_lane::<3>(a1);
            let mut s2 = f32x4_extract_lane::<0>(a2) + f32x4_extract_lane::<1>(a2) + f32x4_extract_lane::<2>(a2) + f32x4_extract_lane::<3>(a2);
            let mut s3 = f32x4_extract_lane::<0>(a3) + f32x4_extract_lane::<1>(a3) + f32x4_extract_lane::<2>(a3) + f32x4_extract_lane::<3>(a3);
            while i < k {
                let x = inp[i];
                s0 += x * w0[i];
                s1 += x * w1[i];
                s2 += x * w2[i];
                s3 += x * w3[i];
                i += 1;
            }
            out[r] = s0 + b[r];
            out[r + 1] = s1 + b[r + 1];
            out[r + 2] = s2 + b[r + 2];
            out[r + 3] = s3 + b[r + 3];
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            out[r] = dot_f32(inp, w0) + b[r];
            out[r + 1] = dot_f32(inp, w1) + b[r + 1];
            out[r + 2] = dot_f32(inp, w2) + b[r + 2];
            out[r + 3] = dot_f32(inp, w3) + b[r + 3];
        }
        r += 4;
    }
    while r < m {
        let row = &w[r * k..(r + 1) * k];
        out[r] = dot_f32(inp, row) + b[r];
        r += 1;
    }
}

struct BertBlockWeights {
    qkv_w: Vec<f32>,
    qkv_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ff1_w: Vec<f32>,
    ff1_b: Vec<f32>,
    ff2_w: Vec<f32>,
    ff2_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
}

pub struct StudentModel {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub window_size: usize,
    pub window_stride: usize,
    pub max_windows: usize,
    pub num_dims: usize,
    pub use_ev_gate: bool,

    vocab: PrunedUnigramVocab,
    cal_scale: Vec<f32>,
    cal_bias: Vec<f32>,
    pos_emb: Vec<f32>,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    word_emb_scales: Vec<f32>,
    word_emb_q: Vec<i8>,
    blocks: Vec<BertBlockWeights>,
    head_ln_w: Vec<f32>,
    head_ln_b: Vec<f32>,
    head_fc_w: Vec<f32>,
    head_fc_b: Vec<f32>,
}

impl StudentModel {
    pub fn from_sfm_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < HEADER_SIZE {
            return Err("SFM buffer smaller than header");
        }
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_bytes(4)?;
        if magic != MAGIC {
            return Err("invalid SFM magic");
        }
        let version = cur.read_u32()?;
        if version != FORMAT_VERSION {
            return Err("unsupported SFM format version");
        }
        let vocab_size = cur.read_u32()? as usize;
        let d_model = cur.read_u32()? as usize;
        let n_layers = cur.read_u32()? as usize;
        let n_heads = cur.read_u32()? as usize;
        let d_ff = cur.read_u32()? as usize;
        let max_seq_len = cur.read_u32()? as usize;
        let window_size = cur.read_u32()? as usize;
        let window_stride = cur.read_u32()? as usize;
        let max_windows = cur.read_u32()? as usize;
        let num_dims = cur.read_u32()? as usize;
        let vocab_byte_len = cur.read_u32()? as usize;
        let flags = cur.read_u32()?;
        let _reserved0 = cur.read_u32()?;
        let _reserved1 = cur.read_u32()?;

        if n_heads == 0 || d_model % n_heads != 0 || window_size + 2 > max_seq_len {
            return Err("invalid SFM model dimensions");
        }

        let vocab_blob = cur.read_bytes(vocab_byte_len)?;
        let vocab = PrunedUnigramVocab::from_sfm_blob(vocab_blob, vocab_size)?;

        let cal_scale = cur.read_f32_vec(num_dims)?;
        let cal_bias = cur.read_f32_vec(num_dims)?;
        let pos_emb = cur.read_f32_vec(max_seq_len * d_model)?;
        let emb_ln_w = cur.read_f32_vec(d_model)?;
        let emb_ln_b = cur.read_f32_vec(d_model)?;
        let (word_emb_scales, word_emb_q) = cur.read_q_row_raw(vocab_size, d_model)?;

        let mut blocks = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            blocks.push(BertBlockWeights {
                qkv_w: cur.read_q_row_dequant(3 * d_model, d_model)?,
                qkv_b: cur.read_f32_vec(3 * d_model)?,
                out_w: cur.read_q_row_dequant(d_model, d_model)?,
                out_b: cur.read_f32_vec(d_model)?,
                ln1_w: cur.read_f32_vec(d_model)?,
                ln1_b: cur.read_f32_vec(d_model)?,
                ff1_w: cur.read_q_row_dequant(d_ff, d_model)?,
                ff1_b: cur.read_f32_vec(d_ff)?,
                ff2_w: cur.read_q_row_dequant(d_model, d_ff)?,
                ff2_b: cur.read_f32_vec(d_model)?,
                ln2_w: cur.read_f32_vec(d_model)?,
                ln2_b: cur.read_f32_vec(d_model)?,
            });
        }

        let head_ln_w = cur.read_f32_vec(d_model)?;
        let head_ln_b = cur.read_f32_vec(d_model)?;
        let head_fc_w = cur.read_f32_vec(num_dims * d_model)?;
        let head_fc_b = cur.read_f32_vec(num_dims)?;

        if cur.pos != bytes.len() {
            return Err("trailing bytes in SFM binary");
        }

        Ok(Self {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            d_ff,
            max_seq_len,
            window_size,
            window_stride,
            max_windows,
            num_dims,
            use_ev_gate: (flags & FLAG_EV_GATE) != 0,
            vocab,
            cal_scale,
            cal_bias,
            pos_emb,
            emb_ln_w,
            emb_ln_b,
            word_emb_scales,
            word_emb_q,
            blocks,
            head_ln_w,
            head_ln_b,
            head_fc_w,
            head_fc_b,
        })
    }

    fn score_window(&self, ids: &[u32]) -> Vec<f32> {
        let t_len = ids.len();
        let d = self.d_model;
        let h_cnt = self.n_heads;
        let hd = d / h_cnt;
        let scale = 1.0 / (hd as f32).sqrt();

        // Embeddings: on-demand dequantize word_emb[tid] + pos_emb[t] -> emb_ln (eps = 1e-12)
        let mut x = vec![0.0f32; t_len * d];
        for (t, &tid) in ids.iter().enumerate() {
            let ti = tid as usize;
            let sc = self.word_emb_scales[ti];
            let w_base = ti * d;
            let p_base = t * d;
            let row = &mut x[t * d..(t + 1) * d];
            for j in 0..d {
                row[j] = (self.word_emb_q[w_base + j] as f32) * sc + self.pos_emb[p_base + j];
            }
            layer_norm_inplace(row, &self.emb_ln_w, &self.emb_ln_b);
        }

        let mut qkv_all = vec![0.0f32; t_len * 3 * d];
        let mut attn_scores = vec![0.0f32; t_len];
        let mut ctx_all = vec![0.0f32; t_len * d];
        let mut proj_buf = vec![0.0f32; d];
        let mut ff_buf = vec![0.0f32; self.d_ff];

        for blk in &self.blocks {
            // Post-LN BERT: QKV computed directly from x
            for t in 0..t_len {
                linear(
                    &x[t * d..(t + 1) * d],
                    &blk.qkv_w,
                    &blk.qkv_b,
                    &mut qkv_all[t * 3 * d..(t + 1) * 3 * d],
                );
            }

            ctx_all.fill(0.0);
            for h in 0..h_cnt {
                for t in 0..t_len {
                    let q = &qkv_all[t * 3 * d + h * hd..t * 3 * d + (h + 1) * hd];
                    let mut max_sc = f32::NEG_INFINITY;
                    for s in 0..t_len {
                        let k = &qkv_all[s * 3 * d + d + h * hd..s * 3 * d + d + (h + 1) * hd];
                        let sc = dot_f32(q, k) * scale;
                        attn_scores[s] = sc;
                        if sc > max_sc {
                            max_sc = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in 0..t_len {
                        let e = (attn_scores[s] - max_sc).exp();
                        attn_scores[s] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    let dst = &mut ctx_all[t * d + h * hd..t * d + (h + 1) * hd];
                    for s in 0..t_len {
                        let w = attn_scores[s] * inv_sum;
                        let v = &qkv_all[s * 3 * d + 2 * d + h * hd..s * 3 * d + 2 * d + (h + 1) * hd];
                        for j in 0..hd {
                            dst[j] += w * v[j];
                        }
                    }
                }
            }

            for t in 0..t_len {
                // x = ln1(x + out_proj(ctx))
                linear(&ctx_all[t * d..(t + 1) * d], &blk.out_w, &blk.out_b, &mut proj_buf);
                let row = &mut x[t * d..(t + 1) * d];
                for j in 0..d {
                    row[j] += proj_buf[j];
                }
                layer_norm_inplace(row, &blk.ln1_w, &blk.ln1_b);

                // x = ln2(x + ff2(gelu_tanh(ff1(x))))
                linear(row, &blk.ff1_w, &blk.ff1_b, &mut ff_buf);
                for v in &mut ff_buf {
                    *v = gelu_tanh(*v);
                }
                linear(&ff_buf, &blk.ff2_w, &blk.ff2_b, &mut proj_buf);
                for j in 0..d {
                    row[j] += proj_buf[j];
                }
                layer_norm_inplace(row, &blk.ln2_w, &blk.ln2_b);
            }
        }

        // Mean pool over all valid tokens -> head_ln -> head_fc
        let mut pooled = vec![0.0f32; d];
        for t in 0..t_len {
            let row = &x[t * d..(t + 1) * d];
            for j in 0..d {
                pooled[j] += row[j];
            }
        }
        let inv_t = 1.0 / t_len.max(1) as f32;
        for v in &mut pooled {
            *v *= inv_t;
        }
        layer_norm_inplace(&mut pooled, &self.head_ln_w, &self.head_ln_b);

        let mut logits = vec![0.0f32; self.num_dims];
        linear(&pooled, &self.head_fc_w, &self.head_fc_b, &mut logits);
        logits
    }

    pub fn score_text(&self, text: &str) -> (Vec<f32>, usize) {
        let raw_ids = self.vocab.encode_raw(text);
        let raw_len = raw_ids.len();
        let windows = get_short_windows(&raw_ids, self.window_size, self.window_stride, self.max_windows);

        let mut agg = vec![0.0f32; self.num_dims];
        let mut first = true;
        for w in &windows {
            let lg = self.score_window(w);
            if first {
                agg.copy_from_slice(&lg);
                first = false;
            } else {
                for i in 0..self.num_dims {
                    if i < 4 {
                        if lg[i] > agg[i] {
                            agg[i] = lg[i];
                        }
                    } else {
                        agg[i] += lg[i];
                    }
                }
            }
        }
        if windows.len() > 1 {
            let inv = 1.0 / windows.len() as f32;
            for i in 4..self.num_dims {
                agg[i] *= inv;
            }
        }

        let gate = if self.use_ev_gate {
            let ratio = raw_len as f32 / 4.0;
            1.0 - (-(ratio * ratio)).exp()
        } else {
            1.0
        };

        let mut probs = vec![0.0f32; self.num_dims];
        for i in 0..self.num_dims {
            let p = sigmoid(agg[i] * self.cal_scale[i] + self.cal_bias[i]);
            probs[i] = if self.use_ev_gate && i < 4 { p * gate } else { p };
        }
        (probs, raw_len)
    }
}
