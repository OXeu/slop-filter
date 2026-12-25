//! Ultra-fast zero-dependency Rust/WASM inference engine for SFM v3 shift-invariant Tiny Transformer.

use crate::tokenizer::{
    combine_scores, encode_tokens_head_tail, extract_compact_style_features, tokenize,
    BIGRAM_WEIGHT, NUM_STYLE_FEATURES,
};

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

    fn read_q_col_dequant(&mut self, rows: usize, cols: usize) -> Result<Vec<f32>, &'static str> {
        let scales = self.read_f32_vec(cols)?;
        let raw = self.read_bytes(rows * cols)?;
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let base = r * cols;
            for c in 0..cols {
                out.push((raw[base + c] as i8 as f32) * scales[c]);
            }
        }
        Ok(out)
    }
}

pub struct TransformerBlockWeights {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: Vec<f32>, // [3*D, D]
    qkv_b: Vec<f32>, // [3*D]
    out_w: Vec<f32>, // [D, D]
    out_b: Vec<f32>, // [D]
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ff1_w: Vec<f32>, // [D_ff, D]
    ff1_b: Vec<f32>, // [D_ff]
    ff2_w: Vec<f32>, // [D, D_ff]
    ff2_b: Vec<f32>, // [D]
}

pub struct TinyTransformerModel {
    pub hash_buckets: usize,
    pub embed_dim: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub max_tokens: usize,
    pub max_seq_len: usize,
    pub style_dim: usize,
    pub head_hidden: usize,

    style_mean: Vec<f32>,
    style_std: Vec<f32>,
    cal_scale: [f32; 2],
    cal_bias: [f32; 2],

    emb1: Vec<f32>,       // [B, E]
    emb2: Vec<f32>,       // [B, E]
    emb_proj_w: Vec<f32>, // [D, E]
    emb_proj_b: Vec<f32>, // [D]
    dw_w: Vec<f32>,       // [D, 3]
    dw_b: Vec<f32>,       // [D]
    pw_w: Vec<f32>,       // [D, D]
    pw_b: Vec<f32>,       // [D]

    blocks: Vec<TransformerBlockWeights>,
    ln_final_w: Vec<f32>,
    ln_final_b: Vec<f32>,
    pool_w: Vec<f32>, // [2, D]
    pool_b: [f32; 2],
    head1_w: Vec<f32>, // [head_hidden, 3*D + style_dim]
    head1_b: Vec<f32>, // [head_hidden]
    head2_w: Vec<f32>, // [2, head_hidden]
    head2_b: [f32; 2],
}

#[inline(always)]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    let c = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + c.tanh())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-clamped).exp())
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 4;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut idx = 0;
    for _ in 0..chunks {
        s0 += a[idx] * b[idx];
        s1 += a[idx + 1] * b[idx + 1];
        s2 += a[idx + 2] * b[idx + 2];
        s3 += a[idx + 3] * b[idx + 3];
        idx += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while idx < n {
        sum += a[idx] * b[idx];
        idx += 1;
    }
    sum
}

fn layer_norm_rows(x: &[f32], w: &[f32], b: &[f32], rows: usize, dim: usize, out: &mut [f32]) {
    let inv_d = 1.0f32 / (dim as f32);
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut mean = 0.0f32;
        for &v in row {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in row {
            let diff = v - mean;
            var += diff * diff;
        }
        let inv_std = 1.0f32 / (var * inv_d + 1e-5f32).sqrt();
        for c in 0..dim {
            dst[c] = (row[c] - mean) * inv_std * w[c] + b[c];
        }
    }
}

fn linear_rows(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    out: &mut [f32],
) {
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let dst = &mut out[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            dst[o] = b[o] + dot(xr, wr);
        }
    }
}

impl TinyTransformerModel {
    pub fn from_sfm_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_bytes(4)?;
        if magic != b"SFM1" {
            return Err("invalid SFM magic header");
        }
        let version = cur.read_u32()?;
        if version != 3 {
            return Err("unsupported SFM version (expected v3 shift-invariant)");
        }
        let hash_buckets = cur.read_u32()? as usize;
        let embed_dim = cur.read_u32()? as usize;
        let d_model = cur.read_u32()? as usize;
        let n_layers = cur.read_u32()? as usize;
        let n_heads = cur.read_u32()? as usize;
        let d_ff = cur.read_u32()? as usize;
        let max_tokens = cur.read_u32()? as usize;
        let max_seq_len = cur.read_u32()? as usize;
        let style_dim = cur.read_u32()? as usize;
        let head_hidden = cur.read_u32()? as usize;

        if style_dim != NUM_STYLE_FEATURES || d_model % n_heads != 0 {
            return Err("incompatible model dimensions");
        }

        let style_mean = cur.read_f32_vec(style_dim)?;
        let style_std = cur.read_f32_vec(style_dim)?;
        let cs = cur.read_f32_vec(2)?;
        let cb = cur.read_f32_vec(2)?;

        let emb1 = cur.read_q_col_dequant(hash_buckets, embed_dim)?;
        let emb2 = cur.read_q_col_dequant(hash_buckets, embed_dim)?;
        let emb_proj_w = cur.read_q_row_dequant(d_model, embed_dim)?;
        let emb_proj_b = cur.read_f32_vec(d_model)?;

        let dw_w = cur.read_f32_vec(d_model * 3)?;
        let dw_b = cur.read_f32_vec(d_model)?;
        let pw_w = cur.read_q_row_dequant(d_model, d_model)?;
        let pw_b = cur.read_f32_vec(d_model)?;

        let mut blocks = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let ln1_w = cur.read_f32_vec(d_model)?;
            let ln1_b = cur.read_f32_vec(d_model)?;
            let qkv_w = cur.read_q_row_dequant(3 * d_model, d_model)?;
            let qkv_b = cur.read_f32_vec(3 * d_model)?;
            let out_w = cur.read_q_row_dequant(d_model, d_model)?;
            let out_b = cur.read_f32_vec(d_model)?;
            let ln2_w = cur.read_f32_vec(d_model)?;
            let ln2_b = cur.read_f32_vec(d_model)?;
            let ff1_w = cur.read_q_row_dequant(d_ff, d_model)?;
            let ff1_b = cur.read_f32_vec(d_ff)?;
            let ff2_w = cur.read_q_row_dequant(d_model, d_ff)?;
            let ff2_b = cur.read_f32_vec(d_model)?;
            blocks.push(TransformerBlockWeights {
                ln1_w,
                ln1_b,
                qkv_w,
                qkv_b,
                out_w,
                out_b,
                ln2_w,
                ln2_b,
                ff1_w,
                ff1_b,
                ff2_w,
                ff2_b,
            });
        }

        let ln_final_w = cur.read_f32_vec(d_model)?;
        let ln_final_b = cur.read_f32_vec(d_model)?;
        let pool_w = cur.read_f32_vec(2 * d_model)?;
        let pool_b_vec = cur.read_f32_vec(2)?;
        let fused_dim = 3 * d_model + style_dim;
        let head1_w = cur.read_q_row_dequant(head_hidden, fused_dim)?;
        let head1_b = cur.read_f32_vec(head_hidden)?;
        let head2_w = cur.read_f32_vec(2 * head_hidden)?;
        let head2_b_vec = cur.read_f32_vec(2)?;

        Ok(Self {
            hash_buckets,
            embed_dim,
            d_model,
            n_layers,
            n_heads,
            d_ff,
            max_tokens,
            max_seq_len,
            style_dim,
            head_hidden,
            style_mean,
            style_std,
            cal_scale: [cs[0], cs[1]],
            cal_bias: [cb[0], cb[1]],
            emb1,
            emb2,
            emb_proj_w,
            emb_proj_b,
            dw_w,
            dw_b,
            pw_w,
            pw_b,
            blocks,
            ln_final_w,
            ln_final_b,
            pool_w,
            pool_b: [pool_b_vec[0], pool_b_vec[1]],
            head1_w,
            head1_b,
            head2_w,
            head2_b: [head2_b_vec[0], head2_b_vec[1]],
        })
    }

    /// Score raw UTF-8 text and return (dim_a, dim_b, combined, token_count).
    pub fn score_text(&self, text: &str) -> (f32, f32, f32, usize) {
        let tokens = tokenize(text);
        let style_feats = extract_compact_style_features(text, &tokens);
        let enc = encode_tokens_head_tail(&tokens, self.max_tokens, self.hash_buckets);
        let tok_len = enc.u_idx1.len();

        let e_dim = self.embed_dim;
        let d = self.d_model;
        let h_dim = d / self.n_heads;
        let inv_sqrt_hd = 1.0f32 / (h_dim as f32).sqrt();

        // 1. Unigram + Bigram Dual-Hash Embedding + Projection -> tok_x [tok_len, D]
        let mut tok_x = vec![0.0f32; tok_len * d];
        let mut e_buf = vec![0.0f32; e_dim];
        for t in 0..tok_len {
            let r1 = &self.emb1[enc.u_idx1[t] * e_dim..(enc.u_idx1[t] + 1) * e_dim];
            let r2 = &self.emb2[enc.u_idx2[t] * e_dim..(enc.u_idx2[t] + 1) * e_dim];
            let us = enc.u_sign2[t];
            let bm = enc.b_mask[t];
            if bm > 0.0 {
                let br1 = &self.emb1[enc.b_idx1[t] * e_dim..(enc.b_idx1[t] + 1) * e_dim];
                let br2 = &self.emb2[enc.b_idx2[t] * e_dim..(enc.b_idx2[t] + 1) * e_dim];
                let bs = enc.b_sign2[t];
                let bw = BIGRAM_WEIGHT * bm;
                for k in 0..e_dim {
                    e_buf[k] = (r1[k] + us * r2[k]) + bw * (br1[k] + bs * br2[k]);
                }
            } else {
                for k in 0..e_dim {
                    e_buf[k] = r1[k] + us * r2[k];
                }
            }
            let dst = &mut tok_x[t * d..(t + 1) * d];
            for o in 0..d {
                let wr = &self.emb_proj_w[o * e_dim..(o + 1) * e_dim];
                dst[o] = self.emb_proj_b[o] + dot(&e_buf, wr);
            }
        }

        // 2a. Full-Resolution Depthwise Conv1d(k=3, stride=1, padding=1) -> dw_out [tok_len, D]
        let mut dw_out = vec![0.0f32; tok_len * d];
        for t in 0..tok_len {
            let dst = &mut dw_out[t * d..(t + 1) * d];
            let has_left = t > 0;
            let has_right = t + 1 < tok_len;
            let cur = &tok_x[t * d..(t + 1) * d];
            if has_left && has_right {
                let left = &tok_x[(t - 1) * d..t * d];
                let right = &tok_x[(t + 1) * d..(t + 2) * d];
                for c in 0..d {
                    let wb = c * 3;
                    dst[c] = self.dw_b[c]
                        + left[c] * self.dw_w[wb]
                        + cur[c] * self.dw_w[wb + 1]
                        + right[c] * self.dw_w[wb + 2];
                }
            } else {
                for c in 0..d {
                    let wb = c * 3;
                    let lv = if has_left { tok_x[(t - 1) * d + c] } else { 0.0 };
                    let rv = if has_right { tok_x[(t + 1) * d + c] } else { 0.0 };
                    dst[c] = self.dw_b[c]
                        + lv * self.dw_w[wb]
                        + cur[c] * self.dw_w[wb + 1]
                        + rv * self.dw_w[wb + 2];
                }
            }
        }

        // 2b. Pointwise Linear(D, D) + GELU_tanh -> pw_out [tok_len, D]
        let mut pw_out = vec![0.0f32; tok_len * d];
        linear_rows(&dw_out, &self.pw_w, &self.pw_b, tok_len, d, d, &mut pw_out);
        for v in pw_out.iter_mut() {
            *v = gelu_tanh(*v);
        }

        // 2c. Edge-Renormalized Anti-Aliased BlurPool [0.25, 0.50, 0.25] (stride=2) -> x [S, D]
        let s_len = ((tok_len + 1) / 2).min(self.max_seq_len);
        let mut x = vec![0.0f32; s_len * d];
        for s in 0..s_len {
            let center = (s as isize) * 2;
            let mut w_sum = 0.0f32;
            let dst = &mut x[s * d..(s + 1) * d];
            if center - 1 >= 0 && ((center - 1) as usize) < tok_len {
                let row = &pw_out[((center - 1) as usize) * d..((center - 1) as usize + 1) * d];
                w_sum += 0.25;
                for c in 0..d {
                    dst[c] += 0.25 * row[c];
                }
            }
            if (center as usize) < tok_len {
                let row = &pw_out[(center as usize) * d..((center as usize) + 1) * d];
                w_sum += 0.50;
                for c in 0..d {
                    dst[c] += 0.50 * row[c];
                }
            }
            if ((center + 1) as usize) < tok_len {
                let row = &pw_out[((center + 1) as usize) * d..((center + 1) as usize + 1) * d];
                w_sum += 0.25;
                for c in 0..d {
                    dst[c] += 0.25 * row[c];
                }
            }
            let inv_w = 1.0f32 / w_sum.max(1e-6);
            for c in 0..d {
                dst[c] *= inv_w;
            }
        }

        // 3. Position-Free Transformer Encoder Layers (Pre-LN)
        let mut norm_buf = vec![0.0f32; s_len * d];
        let mut qkv_buf = vec![0.0f32; s_len * 3 * d];
        let mut ctx_buf = vec![0.0f32; s_len * d];
        let mut proj_buf = vec![0.0f32; s_len * d];
        let mut ff_buf = vec![0.0f32; s_len * self.d_ff];
        let mut attn_scores = vec![0.0f32; s_len];

        for blk in &self.blocks {
            layer_norm_rows(&x, &blk.ln1_w, &blk.ln1_b, s_len, d, &mut norm_buf);
            linear_rows(&norm_buf, &blk.qkv_w, &blk.qkv_b, s_len, d, 3 * d, &mut qkv_buf);

            for v in ctx_buf.iter_mut() {
                *v = 0.0;
            }
            for h in 0..self.n_heads {
                let h_off = h * h_dim;
                for qi in 0..s_len {
                    let q_slice = &qkv_buf[qi * 3 * d + h_off..qi * 3 * d + h_off + h_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for ki in 0..s_len {
                        let k_slice =
                            &qkv_buf[ki * 3 * d + d + h_off..ki * 3 * d + d + h_off + h_dim];
                        let sc = dot(q_slice, k_slice) * inv_sqrt_hd;
                        attn_scores[ki] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for ki in 0..s_len {
                        let e = (attn_scores[ki] - max_s).exp();
                        attn_scores[ki] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0f32 / sum_exp.max(1e-9);
                    let dst = &mut ctx_buf[qi * d + h_off..qi * d + h_off + h_dim];
                    for ki in 0..s_len {
                        let w = attn_scores[ki] * inv_sum;
                        let v_slice = &qkv_buf
                            [ki * 3 * d + 2 * d + h_off..ki * 3 * d + 2 * d + h_off + h_dim];
                        for m in 0..h_dim {
                            dst[m] += w * v_slice[m];
                        }
                    }
                }
            }

            linear_rows(&ctx_buf, &blk.out_w, &blk.out_b, s_len, d, d, &mut proj_buf);
            for i in 0..x.len() {
                x[i] += proj_buf[i];
            }

            layer_norm_rows(&x, &blk.ln2_w, &blk.ln2_b, s_len, d, &mut norm_buf);
            linear_rows(&norm_buf, &blk.ff1_w, &blk.ff1_b, s_len, d, self.d_ff, &mut ff_buf);
            for v in ff_buf.iter_mut() {
                *v = gelu_tanh(*v);
            }
            linear_rows(&ff_buf, &blk.ff2_w, &blk.ff2_b, s_len, self.d_ff, d, &mut proj_buf);
            for i in 0..x.len() {
                x[i] += proj_buf[i];
            }
        }

        // 4. Final LayerNorm
        layer_norm_rows(&x, &self.ln_final_w, &self.ln_final_b, s_len, d, &mut norm_buf);

        // 5. Dual Per-Dimension Attention Pooling (Dim-A + Dim-B) + Mean Pooling
        let mut scores_a = vec![0.0f32; s_len];
        let mut scores_b = vec![0.0f32; s_len];
        let mut max_a = f32::NEG_INFINITY;
        let mut max_b = f32::NEG_INFINITY;
        let pw_a = &self.pool_w[0..d];
        let pw_b = &self.pool_w[d..2 * d];
        for s in 0..s_len {
            let row = &norm_buf[s * d..(s + 1) * d];
            let sa = self.pool_b[0] + dot(row, pw_a);
            let sb = self.pool_b[1] + dot(row, pw_b);
            scores_a[s] = sa;
            scores_b[s] = sb;
            if sa > max_a {
                max_a = sa;
            }
            if sb > max_b {
                max_b = sb;
            }
        }
        let mut sum_a = 0.0f32;
        let mut sum_b = 0.0f32;
        for s in 0..s_len {
            let ea = (scores_a[s] - max_a).exp();
            let eb = (scores_b[s] - max_b).exp();
            scores_a[s] = ea;
            scores_b[s] = eb;
            sum_a += ea;
            sum_b += eb;
        }
        let inv_a = 1.0f32 / sum_a.max(1e-9);
        let inv_b = 1.0f32 / sum_b.max(1e-9);
        let inv_s = 1.0f32 / (s_len as f32);

        let fused_dim = 3 * d + self.style_dim;
        let mut fused = vec![0.0f32; fused_dim];
        // Smooth Bayesian minimum-evidence shrinkage for ultra-short inputs (bit-identical to Python!)
        let tl_ratio = (tok_len as f32) / 10.0f32;
        let ev_gate = 1.0f32 - (-(tl_ratio * tl_ratio)).exp();
        for s in 0..s_len {
            let wa = scores_a[s] * inv_a * ev_gate;
            let wb = scores_b[s] * inv_b * ev_gate;
            let ws = inv_s * ev_gate;
            let row = &norm_buf[s * d..(s + 1) * d];
            for c in 0..d {
                fused[c] += wa * row[c];
                fused[d + c] += wb * row[c];
                fused[2 * d + c] += ws * row[c];
            }
        }
        for k in 0..self.style_dim {
            let std = self.style_std[k].max(1e-4);
            fused[3 * d + k] = ((style_feats[k] - self.style_mean[k]) / std) * ev_gate;
        }

        // 6. MLP Head + Post-hoc Platt Calibration
        let mut h1 = vec![0.0f32; self.head_hidden];
        for o in 0..self.head_hidden {
            let wr = &self.head1_w[o * fused_dim..(o + 1) * fused_dim];
            h1[o] = gelu_tanh(self.head1_b[o] + dot(&fused, wr));
        }

        let logit_a = self.head2_b[0] + dot(&h1, &self.head2_w[0..self.head_hidden]);
        let logit_b = self.head2_b[1] + dot(&h1, &self.head2_w[self.head_hidden..2 * self.head_hidden]);

        let prob_a = sigmoid(logit_a * self.cal_scale[0] + self.cal_bias[0]);
        let prob_b = sigmoid(logit_b * self.cal_scale[1] + self.cal_bias[1]);
        let combined = combine_scores(prob_a, prob_b);

        (prob_a, prob_b, combined, tok_len)
    }
}
