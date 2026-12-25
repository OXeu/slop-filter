//! Zero-dependency C-ABI WebAssembly interface for the sub-500KB Dual-Hash Tiny Transformer.

pub mod model;
pub mod tokenizer;

use core::alloc::Layout;
use std::alloc::{alloc as std_alloc, dealloc as std_dealloc};
use std::slice;
use std::str;

use crate::model::TinyTransformerModel;

static mut GLOBAL_MODEL: Option<TinyTransformerModel> = None;

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return core::ptr::null_mut();
    }
    let layout = match Layout::from_size_align(len, 8) {
        Ok(l) => l,
        Err(_) => return core::ptr::null_mut(),
    };
    unsafe { std_alloc(layout) }
}

#[no_mangle]
pub extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 8) {
        unsafe { std_dealloc(ptr, layout) }
    }
}

/// Initialize global TinyTransformerModel from raw `.sfm` bytes copied into WASM linear memory.
/// Returns 0 on success, negative error code on failure.
#[no_mangle]
pub extern "C" fn init_model(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len < 48 {
        return -1;
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    match TinyTransformerModel::from_sfm_bytes(bytes) {
        Ok(m) => {
            unsafe {
                GLOBAL_MODEL = Some(m);
            }
            0
        }
        Err(_) => -2,
    }
}

/// Score a UTF-8 string and write 4 f32s to `out_ptr`: [dim_a, dim_b, combined, token_count].
/// Returns 0 on success, negative error code on failure.
#[no_mangle]
pub extern "C" fn score_utf8(ptr: *const u8, len: usize, out_ptr: *mut f32) -> i32 {
    if out_ptr.is_null() {
        return -1;
    }
    let model = unsafe {
        match (*core::ptr::addr_of!(GLOBAL_MODEL)).as_ref() {
            Some(m) => m,
            None => return -2,
        }
    };
    let text = if ptr.is_null() || len == 0 {
        ""
    } else {
        let bytes = unsafe { slice::from_raw_parts(ptr, len) };
        match str::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => return -3,
        }
    };
    let (a, b, c, tok_len) = model.score_text(text);
    unsafe {
        let out = slice::from_raw_parts_mut(out_ptr, 4);
        out[0] = a;
        out[1] = b;
        out[2] = c;
        out[3] = tok_len as f32;
    }
    0
}

/// Write 7 u32 metadata values to `out_ptr`:
/// [hash_buckets, embed_dim, d_model, n_layers, n_heads, d_ff, max_tokens].
#[no_mangle]
pub extern "C" fn get_model_info(out_ptr: *mut u32) -> i32 {
    if out_ptr.is_null() {
        return -1;
    }
    let model = unsafe {
        match (*core::ptr::addr_of!(GLOBAL_MODEL)).as_ref() {
            Some(m) => m,
            None => return -2,
        }
    };
    unsafe {
        let out = slice::from_raw_parts_mut(out_ptr, 7);
        out[0] = model.hash_buckets as u32;
        out[1] = model.embed_dim as u32;
        out[2] = model.d_model as u32;
        out[3] = model.n_layers as u32;
        out[4] = model.n_heads as u32;
        out[5] = model.d_ff as u32;
        out[6] = model.max_tokens as u32;
    }
    0
}
