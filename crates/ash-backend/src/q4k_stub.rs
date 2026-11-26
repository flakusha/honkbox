//! Disconnected reference decode for GGUF `Q4_K`, F16 and BF16 payloads.
//!
//! This mirrors `checkpoint::decode_gguf_tensor` without module wiring. It
//! preserves file-order values and uses the same `io::ErrorKind::InvalidData`
//! convention so a later integration can replace this stub with the shared
//! decoder rather than introduce a second error contract.

use std::io;

const Q4_K_VALUES: usize = 256;
const Q4_K_BYTES: usize = 144;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Decode a complete GGUF F16 (1), `Q4_K` (12) or BF16 (30) payload to flat f32.
///
/// The element count is inferred from the exact payload length. Empty,
/// truncated, trailing and non-finite `Q4_K` scale payloads are rejected.
/// F16 and BF16 preserve IEEE values, including signed zero and NaN payloads.
pub fn decode(bytes: &[u8], dtype: u32) -> io::Result<Vec<f32>> {
    if bytes.is_empty() {
        return Err(invalid("q4k_stub: payload must not be empty"));
    }
    match dtype {
        1 | 30 => decode_scalar(bytes, dtype),
        12 => decode_q4_k(bytes),
        other => Err(invalid(format!("q4k_stub: unsupported dtype {other}"))),
    }
}

fn decode_scalar(bytes: &[u8], dtype: u32) -> io::Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        let name = if dtype == 1 { "F16" } else { "BF16" };
        return Err(invalid(format!(
            "q4k_stub: {name} payload must hold exactly 2 bytes per value"
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len() / 2)
        .map_err(|_| invalid("q4k_stub: allocation failed"))?;
    out.extend(bytes.as_chunks::<2>().0.iter().map(|chunk| {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        if dtype == 1 {
            half_bits_to_f32(bits)
        } else {
            bfloat16_bits_to_f32(bits)
        }
    }));
    Ok(out)
}

fn decode_q4_k(bytes: &[u8]) -> io::Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(Q4_K_BYTES) {
        return Err(invalid(
            "q4k_stub: Q4_K payload must hold exactly 144 bytes per 256 values",
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len() / Q4_K_BYTES * Q4_K_VALUES)
        .map_err(|_| invalid("q4k_stub: allocation failed"))?;
    for (block_index, block) in bytes.as_chunks::<Q4_K_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        if !d.is_finite() || !dmin.is_finite() {
            return Err(invalid(format!(
                "q4k_stub: non-finite Q4_K scale in block {block_index}"
            )));
        }
        let scales = &block[4..16];
        for half in 0..4 {
            let quant = &block[16 + half * 32..48 + half * 32];
            let (scale, min) = scale_min(scales, half * 2);
            let scale = d * f32::from(scale);
            let min = dmin * f32::from(min);
            out.extend(
                quant
                    .iter()
                    .map(|byte| scale * f32::from(byte & 0x0f) - min),
            );
            let (scale, min) = scale_min(scales, half * 2 + 1);
            let scale = d * f32::from(scale);
            let min = dmin * f32::from(min);
            out.extend(quant.iter().map(|byte| scale * f32::from(byte >> 4) - min));
        }
    }
    Ok(out)
}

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

fn bfloat16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Exact IEEE/bit-level reference assertions.
#[path = "q4k_stub/tests.rs"]
mod tests;
