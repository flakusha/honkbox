//! Disconnected CPU decode for the 176-byte K-quant block used by UD-Q4_K_XL GGUFs.
//!
//! Provenance: `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/ggml/src/ggml-common.h:340-356`
//! (`block_q5_K`, 256 values / 176 bytes) and `ggml-quants.c:1741-1766`
//! (`dequantize_row_q5_K`), pinned llama-cpp-sys-4 0.11.0 with crate SHA-256
//! `814738cddce0c910aa0f5192fd9d3e2ff7e447453e66326dd2f5df7f1375aea3`.
//! The 6-bit scale/min unpack is the landed `checkpoint/gguf_dequant.rs:176-185`
//! `scale_min` from Q4_K; differences from the reference are checked Rust slices,
//! exact-length validation, finite super scales and named `VkError` failures.
//!
//! UD-Q4_K_XL is a mixed-quant file (Q4_K, Q5_K, Q6_K, Q8_0 and IQ types), not a
//! distinct GGUF dtype: type 13 here names ggml `Q5_K`, the 176-byte block that
//! carries the extra FFN gate/up bits. This module is intentionally unwired;
//! admission and tensor dispatch belong to a later ticket.

use crate::{VkError, checkpoint::half_bits_to_f32};

/// ggml type id 13 (`Q5_K`), the 176-byte block found in UD-Q4_K_XL GGUFs.
pub const Q4_K_XL_DTYPE: u32 = 13;
/// Values per super-block.
pub const Q4_K_XL_VALUES: usize = 256;
/// Bytes per super-block: 2 + 2 halves, 12 packed 6-bit scale/min bytes,
/// 128 low 4-bit quants and 32 high quant bits.
pub const Q4_K_XL_BYTES: usize = 176;

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(format!("q4k_xl_decode: {}", message.into()))
}

/// Validate an element count and payload before decoding; return the block count.
pub fn validate(bytes: &[u8], elements: usize) -> Result<usize, VkError> {
    if elements == 0 || !elements.is_multiple_of(Q4_K_XL_VALUES) {
        return Err(invalid(format!(
            "element count {elements} must be a non-zero multiple of {Q4_K_XL_VALUES}"
        )));
    }
    let blocks = elements / Q4_K_XL_VALUES;
    let expected = blocks
        .checked_mul(Q4_K_XL_BYTES)
        .ok_or_else(|| invalid("payload length overflow"))?;
    if bytes.len() != expected {
        return Err(invalid(format!(
            "payload must hold exactly {Q4_K_XL_BYTES} bytes per {Q4_K_XL_VALUES} values: got {}, expected {expected}",
            bytes.len()
        )));
    }
    for (index, block) in bytes.as_chunks::<Q4_K_XL_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        if !d.is_finite() {
            return Err(invalid(format!(
                "non-finite super-block scale in block {index}"
            )));
        }
        if !dmin.is_finite() {
            return Err(invalid(format!(
                "non-finite super-block min in block {index}"
            )));
        }
    }
    Ok(blocks)
}

/// Decode validated blocks to flat f32 in GGUF storage order.
pub fn decode(bytes: &[u8], elements: usize) -> Result<Vec<f32>, VkError> {
    validate(bytes, elements)?;
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid("allocation failed"))?;
    for block in bytes.as_chunks::<Q4_K_XL_BYTES>().0 {
        let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        // `block_q5_K` stores the 32 `qh` high-bit bytes ahead of the 128 `qs` bytes.
        // `block_q5_K` stores the 32 `qh` high-bit bytes ahead of the 128 `qs` bytes.
        let qh = &block[16..48];
        let ql = &block[48..176];
        for half in 0..4 {
            let offset = half * 32;
            let u1 = 1_u8 << (2 * half);
            let u2 = u1 << 1;
            let (scale, min) = scale_min(scales, half * 2);
            let d1 = d * f32::from(scale);
            let m1 = dmin * f32::from(min);
            for l in 0..32 {
                let q = (ql[offset + l] & 0x0f) + if qh[l] & u1 != 0 { 16 } else { 0 };
                out.push(d1 * f32::from(q) - m1);
            }
            let (scale, min) = scale_min(scales, half * 2 + 1);
            let d2 = d * f32::from(scale);
            let m2 = dmin * f32::from(min);
            for l in 0..32 {
                let q = (ql[offset + l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                out.push(d2 * f32::from(q) - m2);
            }
        }
    }
    Ok(out)
}

/// Unpack one 6-bit scale/min pair from the 12-byte Q4_K scale array.
fn scale_min(scales: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (scales[group] & 63, scales[group + 4] & 63)
    } else {
        (
            (scales[group + 4] & 0x0f) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
        )
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // decode tests assert exact bit-level reference values
#[path = "q4k_xl_stub/tests.rs"]
mod tests;
