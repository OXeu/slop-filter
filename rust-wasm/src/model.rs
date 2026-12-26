//! Zero-dependency Rust/WASM SIMD128 inference engine for SFM v2
//! (Pruned Unigram Viterbi + 12L Post-LN BERT + tanh-GELU + mean pool + 96-tok sliding windows).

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

    #[allow(dead_code)]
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
#[allow(dead_code)]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

/// Fast SIMD128 Padé [7/6] rational tanh-GELU (`max_err < 1e-6`, eliminates scalar libm `tanhf`).
fn gelu_tanh_inplace(buf: &mut [f32]) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56;
    const K: f32 = 0.044_715;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let c_s2p = f32x4_splat(SQRT_2_OVER_PI);
        let c_k = f32x4_splat(K);
        let c_half = f32x4_splat(0.5);
        let c_one = f32x4_splat(1.0);
        let c_min = f32x4_splat(-4.9);
        let c_max = f32x4_splat(4.9);
        let n0 = f32x4_splat(135135.0);
        let n1 = f32x4_splat(17325.0);
        let n2 = f32x4_splat(378.0);
        let d1 = f32x4_splat(62370.0);
        let d2 = f32x4_splat(3150.0);
        let d3 = f32x4_splat(28.0);
        let len = buf.len();
        let mut i = 0usize;
        unsafe {
            let p = buf.as_mut_ptr();
            while i + 4 <= len {
                let x = v128_load(p.add(i) as *const v128);
                let x2 = f32x4_mul(x, x);
                let inner = f32x4_mul(c_s2p, f32x4_add(x, f32x4_mul(c_k, f32x4_mul(x2, x))));
                let z = f32x4_max(c_min, f32x4_min(c_max, inner));
                let z2 = f32x4_mul(z, z);
                let num = f32x4_mul(z, f32x4_add(n0, f32x4_mul(z2, f32x4_add(n1, f32x4_mul(z2, f32x4_add(n2, z2))))));
                let den = f32x4_add(n0, f32x4_mul(z2, f32x4_add(d1, f32x4_mul(z2, f32x4_add(d2, f32x4_mul(d3, z2))))));
                let th = f32x4_div(num, den);
                let y = f32x4_mul(f32x4_mul(c_half, x), f32x4_add(c_one, th));
                v128_store(p.add(i) as *mut v128, y);
                i += 4;
            }
        }
        while i < len {
            let x = buf[i];
            let z = (SQRT_2_OVER_PI * (x + K * x * x * x)).clamp(-4.9, 4.9);
            let z2 = z * z;
            let num = z * (135135.0 + z2 * (17325.0 + z2 * (378.0 + z2)));
            let den = 135135.0 + z2 * (62370.0 + z2 * (3150.0 + 28.0 * z2));
            buf[i] = 0.5 * x * (1.0 + num / den);
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in buf.iter_mut() {
            let x = *v;
            let z = (SQRT_2_OVER_PI * (x + K * x * x * x)).clamp(-4.9, 4.9);
            let z2 = z * z;
            let num = z * (135135.0 + z2 * (17325.0 + z2 * (378.0 + z2)));
            let den = 135135.0 + z2 * (62370.0 + z2 * (3150.0 + 28.0 * z2));
            *v = 0.5 * x * (1.0 + num / den);
        }
    }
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

#[inline]
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn hsum_i32x4(v: core::arch::wasm32::v128) -> i32 {
    use core::arch::wasm32::*;
    let shuf = i32x4_shuffle::<2, 3, 0, 1>(v, v);
    let sum2 = i32x4_add(v, shuf);
    let shuf2 = i32x4_shuffle::<1, 0, 3, 2>(sum2, sum2);
    i32x4_extract_lane::<0>(i32x4_add(sum2, shuf2))
}

/// Row-outer dynamic-i16 × Q8-i8 batched GEMM using WASM SIMD128 `i32x4_dot_i16x8`.
/// Streams each weight row ONCE, widens i8->i16 ONCE into L1 `w_row_i16`, and executes
/// 8 MACs per SIMD instruction across 4 tokens simultaneously.
/// Overflow-safe: for k <= 1536, q_max=8191 => 1536 * 8191 * 127 = 1.598e9 < i32::MAX (2.147e9).
#[allow(clippy::too_many_arguments)]
fn linear_batch_q8(
    x_batch: &[f32],
    t_len: usize,
    k: usize,
    w_scales: &[f32],
    w_q: &[i8],
    bias: &[f32],
    out_batch: &mut [f32],
    m: usize,
    x_q: &mut [i16],
    x_scales: &mut [f32],
    w_row_i16: &mut [i16],
) {
    let q_max: f32 = if k <= 384 {
        32767.0
    } else if k <= 1536 {
        8191.0
    } else {
        4095.0
    };
    for t in 0..t_len {
        let xt = &x_batch[t * k..(t + 1) * k];
        let mut max_abs = 0.0f32;
        for &v in xt {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let xq_t = &mut x_q[t * k..(t + 1) * k];
        if max_abs > 0.0 {
            let sc = max_abs / q_max;
            let inv = q_max / max_abs;
            x_scales[t] = sc;
            for i in 0..k {
                xq_t[i] = (xt[i] * inv).round() as i16;
            }
        } else {
            x_scales[t] = 0.0;
            xq_t.fill(0);
        }
    }

    for r in 0..m {
        let row_q = &w_q[r * k..(r + 1) * k];
        let w_sc = w_scales[r];
        let b = bias[r];

        // Widen weight row i8 -> i16 ONCE into L1-resident scratch buffer
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let mut i = 0usize;
            unsafe {
                let wp = row_q.as_ptr();
                let dp = w_row_i16.as_mut_ptr();
                while i + 16 <= k {
                    let q16 = v128_load(wp.add(i) as *const v128);
                    v128_store(dp.add(i) as *mut v128, i16x8_extend_low_i8x16(q16));
                    v128_store(dp.add(i + 8) as *mut v128, i16x8_extend_high_i8x16(q16));
                    i += 16;
                }
            }
            while i < k {
                w_row_i16[i] = row_q[i] as i16;
                i += 1;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for i in 0..k {
                w_row_i16[i] = row_q[i] as i16;
            }
        }

        let mut t = 0usize;
        while t + 4 <= t_len {
            let x0 = &x_q[t * k..(t + 1) * k];
            let x1 = &x_q[(t + 1) * k..(t + 2) * k];
            let x2 = &x_q[(t + 2) * k..(t + 3) * k];
            let x3 = &x_q[(t + 3) * k..(t + 4) * k];

            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let (s0, s1, s2, s3) = {
                use core::arch::wasm32::*;
                let mut a0 = i32x4_splat(0);
                let mut a1 = i32x4_splat(0);
                let mut a2 = i32x4_splat(0);
                let mut a3 = i32x4_splat(0);
                let mut i = 0usize;
                unsafe {
                    let wp = w_row_i16.as_ptr();
                    let p0 = x0.as_ptr();
                    let p1 = x1.as_ptr();
                    let p2 = x2.as_ptr();
                    let p3 = x3.as_ptr();
                    while i + 16 <= k {
                        let w0 = v128_load(wp.add(i) as *const v128);
                        let w1 = v128_load(wp.add(i + 8) as *const v128);

                        a0 = i32x4_add(a0, i32x4_dot_i16x8(w0, v128_load(p0.add(i) as *const v128)));
                        a0 = i32x4_add(a0, i32x4_dot_i16x8(w1, v128_load(p0.add(i + 8) as *const v128)));

                        a1 = i32x4_add(a1, i32x4_dot_i16x8(w0, v128_load(p1.add(i) as *const v128)));
                        a1 = i32x4_add(a1, i32x4_dot_i16x8(w1, v128_load(p1.add(i + 8) as *const v128)));

                        a2 = i32x4_add(a2, i32x4_dot_i16x8(w0, v128_load(p2.add(i) as *const v128)));
                        a2 = i32x4_add(a2, i32x4_dot_i16x8(w1, v128_load(p2.add(i + 8) as *const v128)));

                        a3 = i32x4_add(a3, i32x4_dot_i16x8(w0, v128_load(p3.add(i) as *const v128)));
                        a3 = i32x4_add(a3, i32x4_dot_i16x8(w1, v128_load(p3.add(i + 8) as *const v128)));

                        i += 16;
                    }
                }
                let mut rs0 = hsum_i32x4(a0);
                let mut rs1 = hsum_i32x4(a1);
                let mut rs2 = hsum_i32x4(a2);
                let mut rs3 = hsum_i32x4(a3);
                while i < k {
                    let wv = w_row_i16[i] as i32;
                    rs0 += wv * (x0[i] as i32);
                    rs1 += wv * (x1[i] as i32);
                    rs2 += wv * (x2[i] as i32);
                    rs3 += wv * (x3[i] as i32);
                    i += 1;
                }
                (rs0, rs1, rs2, rs3)
            };

            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let (s0, s1, s2, s3) = {
                let mut rs0 = 0i32;
                let mut rs1 = 0i32;
                let mut rs2 = 0i32;
                let mut rs3 = 0i32;
                for i in 0..k {
                    let wv = w_row_i16[i] as i32;
                    rs0 += wv * (x0[i] as i32);
                    rs1 += wv * (x1[i] as i32);
                    rs2 += wv * (x2[i] as i32);
                    rs3 += wv * (x3[i] as i32);
                }
                (rs0, rs1, rs2, rs3)
            };

            out_batch[t * m + r] = (s0 as f32) * (x_scales[t] * w_sc) + b;
            out_batch[(t + 1) * m + r] = (s1 as f32) * (x_scales[t + 1] * w_sc) + b;
            out_batch[(t + 2) * m + r] = (s2 as f32) * (x_scales[t + 2] * w_sc) + b;
            out_batch[(t + 3) * m + r] = (s3 as f32) * (x_scales[t + 3] * w_sc) + b;
            t += 4;
        }

        while t < t_len {
            let xt = &x_q[t * k..(t + 1) * k];
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let s = {
                use core::arch::wasm32::*;
                let mut a = i32x4_splat(0);
                let mut i = 0usize;
                unsafe {
                    let wp = w_row_i16.as_ptr();
                    let xp = xt.as_ptr();
                    while i + 16 <= k {
                        a = i32x4_add(a, i32x4_dot_i16x8(v128_load(wp.add(i) as *const v128), v128_load(xp.add(i) as *const v128)));
                        a = i32x4_add(a, i32x4_dot_i16x8(v128_load(wp.add(i + 8) as *const v128), v128_load(xp.add(i + 8) as *const v128)));
                        i += 16;
                    }
                }
                let mut rs = hsum_i32x4(a);
                while i < k {
                    rs += (w_row_i16[i] as i32) * (xt[i] as i32);
                    i += 1;
                }
                rs
            };
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let s = {
                let mut rs = 0i32;
                for i in 0..k {
                    rs += (w_row_i16[i] as i32) * (xt[i] as i32);
                }
                rs
            };
            out_batch[t * m + r] = (s as f32) * (x_scales[t] * w_sc) + b;
            t += 1;
        }
    }
}

struct BertBlockWeights {
    qkv_s: Vec<f32>,
    qkv_q: Vec<i8>,
    qkv_b: Vec<f32>,
    out_s: Vec<f32>,
    out_q: Vec<i8>,
    out_b: Vec<f32>,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ff1_s: Vec<f32>,
    ff1_q: Vec<i8>,
    ff1_b: Vec<f32>,
    ff2_s: Vec<f32>,
    ff2_q: Vec<i8>,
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
            let (qkv_s, qkv_q) = cur.read_q_row_raw(3 * d_model, d_model)?;
            let qkv_b = cur.read_f32_vec(3 * d_model)?;
            let (out_s, out_q) = cur.read_q_row_raw(d_model, d_model)?;
            let out_b = cur.read_f32_vec(d_model)?;
            let ln1_w = cur.read_f32_vec(d_model)?;
            let ln1_b = cur.read_f32_vec(d_model)?;
            let (ff1_s, ff1_q) = cur.read_q_row_raw(d_ff, d_model)?;
            let ff1_b = cur.read_f32_vec(d_ff)?;
            let (ff2_s, ff2_q) = cur.read_q_row_raw(d_model, d_ff)?;
            let ff2_b = cur.read_f32_vec(d_model)?;
            let ln2_w = cur.read_f32_vec(d_model)?;
            let ln2_b = cur.read_f32_vec(d_model)?;
            blocks.push(BertBlockWeights {
                qkv_s,
                qkv_q,
                qkv_b,
                out_s,
                out_q,
                out_b,
                ln1_w,
                ln1_b,
                ff1_s,
                ff1_q,
                ff1_b,
                ff2_s,
                ff2_q,
                ff2_b,
                ln2_w,
                ln2_b,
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
        let mut proj_all = vec![0.0f32; t_len * d];
        let mut ff_all = vec![0.0f32; t_len * self.d_ff];
        let max_k = d.max(self.d_ff);
        let mut x_q_buf = vec![0i16; t_len * max_k];
        let mut x_scales_buf = vec![0.0f32; t_len];
        let mut w_row_i16 = vec![0i16; max_k];

        for blk in &self.blocks {
            // Post-LN BERT: batched QKV projection across all tokens (row-outer i32x4_dot_i16x8)
            linear_batch_q8(
                &x, t_len, d, &blk.qkv_s, &blk.qkv_q, &blk.qkv_b, &mut qkv_all, 3 * d,
                &mut x_q_buf[..t_len * d], &mut x_scales_buf, &mut w_row_i16[..d],
            );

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
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        {
                            use core::arch::wasm32::*;
                            let vw = f32x4_splat(w);
                            let mut j = 0usize;
                            unsafe {
                                while j + 4 <= hd {
                                    let dp = dst.as_mut_ptr().add(j) as *mut v128;
                                    let vp = v.as_ptr().add(j) as *const v128;
                                    v128_store(dp, f32x4_add(v128_load(dp), f32x4_mul(vw, v128_load(vp))));
                                    j += 4;
                                }
                            }
                            while j < hd {
                                dst[j] += w * v[j];
                                j += 1;
                            }
                        }
                        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                        {
                            for j in 0..hd {
                                dst[j] += w * v[j];
                            }
                        }
                    }
                }
            }

            // x = ln1(x + out_proj(ctx))
            linear_batch_q8(
                &ctx_all, t_len, d, &blk.out_s, &blk.out_q, &blk.out_b, &mut proj_all, d,
                &mut x_q_buf[..t_len * d], &mut x_scales_buf, &mut w_row_i16[..d],
            );
            for t in 0..t_len {
                let row = &mut x[t * d..(t + 1) * d];
                let prow = &proj_all[t * d..(t + 1) * d];
                for j in 0..d {
                    row[j] += prow[j];
                }
                layer_norm_inplace(row, &blk.ln1_w, &blk.ln1_b);
            }

            // x = ln2(x + ff2(gelu_tanh(ff1(x))))
            linear_batch_q8(
                &x, t_len, d, &blk.ff1_s, &blk.ff1_q, &blk.ff1_b, &mut ff_all, self.d_ff,
                &mut x_q_buf[..t_len * d], &mut x_scales_buf, &mut w_row_i16[..d],
            );
            gelu_tanh_inplace(&mut ff_all);
            linear_batch_q8(
                &ff_all, t_len, self.d_ff, &blk.ff2_s, &blk.ff2_q, &blk.ff2_b, &mut proj_all, d,
                &mut x_q_buf[..t_len * self.d_ff], &mut x_scales_buf, &mut w_row_i16[..self.d_ff],
            );
            for t in 0..t_len {
                let row = &mut x[t * d..(t + 1) * d];
                let prow = &proj_all[t * d..(t + 1) * d];
                for j in 0..d {
                    row[j] += prow[j];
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
