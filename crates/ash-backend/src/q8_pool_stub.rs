//! Disconnected Q8_0 and embedding-pooling parity stub.
//!
//! This intentionally reuses the landed contracts from
//! `checkpoint/gguf_dequant.rs` and `embedding_pool.rs` without module wiring.
//! Q8_0 is the ggml layout: 32 signed int8 values after one little-endian f16
//! scale, 34 bytes per block. Pooling and L2 behaviour remain host-side.

use crate::dequant_q8_0::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES};
use std::io;

/// Which rows of a `tokens × dim` matrix form the embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolMode {
    /// Average all valid token rows.
    Mean,
    /// Use the first valid token row.
    Cls,
    /// Use the last valid token row.
    Last,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// IEEE binary16 → f32 by the same bit expansion as `checkpoint::half_bits_to_f32`.
fn half_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15);
    let exponent = (bits >> 10) & 0x1f;
    let fraction = u32::from(bits & 0x03ff);
    let result = if exponent == 0 {
        if fraction == 0 {
            sign << 31
        } else {
            let mut mantissa = fraction;
            let mut biased = 127 - 14;
            while mantissa & 0x0400 == 0 {
                mantissa <<= 1;
                biased -= 1;
            }
            (sign << 31) | (biased << 23) | ((mantissa & 0x03ff) << 13)
        }
    } else if exponent == 0x1f {
        (sign << 31) | 0x7f80_0000 | (fraction << 13)
    } else {
        let biased = u32::try_from(i32::from(exponent) - 15 + 127).expect("half exponent range");
        (sign << 31) | (biased << 23) | (fraction << 13)
    };
    f32::from_bits(result)
}

/// Refuse malformed blocks and non-finite scales before any device work.
pub fn validate_q8_0(bytes: &[u8], elements: usize) -> Result<usize, io::Error> {
    if elements == 0 || !elements.is_multiple_of(Q8_0_BLOCK_VALUES) {
        return Err(invalid("element count must be a non-zero multiple of 32"));
    }
    let blocks = elements / Q8_0_BLOCK_VALUES;
    let expected = blocks
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or_else(|| invalid("payload length overflow"))?;
    if bytes.len() != expected {
        return Err(invalid("payload must hold exactly 34 bytes per 32 values"));
    }
    for (index, block) in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
        let bits = u16::from_le_bytes([block[0], block[1]]);
        if !half_bits_to_f32(bits).is_finite() {
            return Err(invalid(format!("non-finite scale in block {index}")));
        }
    }
    Ok(blocks)
}

/// Decode validated Q8_0 blocks to flat f32 in GGUF storage order.
pub fn decode_q8_0(bytes: &[u8], elements: usize) -> Result<Vec<f32>, io::Error> {
    validate_q8_0(bytes, elements)?;
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid("allocation failed"))?;
    for block in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
        let scale = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for &quant in &block[2..] {
            out.push(f32::from(i8::from_le_bytes([quant])) * scale);
        }
    }
    Ok(out)
}

/// Pool caller-supplied rows with an explicit valid-token mask.
pub fn pool_rows(
    rows: &[f32],
    tokens: usize,
    dim: usize,
    valid: &[bool],
    mode: PoolMode,
) -> Result<Vec<f32>, io::Error> {
    if tokens == 0 || dim == 0 {
        return Err(invalid("pool: tokens and dim must be non-zero"));
    }
    let expected = tokens
        .checked_mul(dim)
        .ok_or_else(|| invalid("pool: row length overflow"))?;
    if rows.len() != expected {
        return Err(invalid("pool: rows length must equal tokens*dim"));
    }
    if valid.len() != tokens {
        return Err(invalid("pool: valid mask length must equal tokens"));
    }
    let selected: Vec<usize> = match mode {
        PoolMode::Mean => (0..tokens).filter(|&index| valid[index]).collect(),
        PoolMode::Cls => valid.iter().position(|&flag| flag).into_iter().collect(),
        PoolMode::Last => valid.iter().rposition(|&flag| flag).into_iter().collect(),
    };
    if selected.is_empty() {
        return Err(invalid("pool: no valid tokens"));
    }

    let mut out = vec![0.0_f32; dim];
    for &token in &selected {
        let start = token * dim;
        for (index, value) in out.iter_mut().enumerate() {
            *value += rows[start + index];
        }
    }
    if mode == PoolMode::Mean {
        let count = u16::try_from(selected.len())
            .map_err(|_| invalid("pool: token count exceeds 65535"))?;
        let divisor = f32::from(count);
        for value in &mut out {
            *value /= divisor;
        }
    }
    Ok(out)
}

/// L2-normalise one embedding; zero vectors use the existing first-basis policy.
pub fn l2_normalize(vector: &mut [f32]) -> Result<(), io::Error> {
    if vector.is_empty() {
        return Err(invalid("pool: empty vector"));
    }
    let squared = vector.iter().try_fold(0.0_f32, |sum, &value| {
        let square = value * value;
        if square.is_finite() {
            Ok(sum + square)
        } else {
            Err(invalid("pool: non-finite input"))
        }
    })?;
    if !squared.is_finite() {
        return Err(invalid("pool: norm overflow"));
    }
    if squared == 0.0 {
        vector[0] = 1.0;
        for value in &mut vector[1..] {
            *value = 0.0;
        }
        return Ok(());
    }
    let norm = squared.sqrt();
    for value in vector.iter_mut() {
        *value /= norm;
    }
    Ok(())
}

#[cfg(test)]
#[path = "q8_pool_stub/tests.rs"]
mod tests;
