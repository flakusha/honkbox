//! Reference CPU decode for GGUF scalar, `Q8_0` and `Q4_K` tensors.
//!
//! Provenance: `Q4_K` layout and scale/min unpacking translated from pinned
//! `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/ggml/src/ggml-quants.c`
//! (`get_scale_min_k4`, `dequantize_row_q4_K`), llama-cpp-sys-4 0.11.0 crate
//! SHA-256 `814738cddce0c910aa0f5192fd9d3e2ff7e447453e66326dd2f5df7f1375aea3`.
//! `Q8_0` block layout is from `ggml/src/ggml-common.h:251-256` and the decode
//! equation from `ggml/src/ggml-quants.c:556-570` at the same pin.
//! Modified to checked Rust slices, shared IEEE conversion and named errors.

use super::{GgufTensor, bfloat16_bits_to_f32, half_bits_to_f32, invalid};
use std::io;

const Q8_0_VALUES: usize = 32;
const Q8_0_BYTES: usize = 34;
const Q4_K_VALUES: usize = 256;
const Q4_K_BYTES: usize = 144;

/// Decode one validated GGUF tensor payload to flat f32 in file `ne` order.
///
/// Shape permutation belongs to the consumer; this function never infers a
/// model family or rewrites dimensions. Supported ggml types are F32 (0),
/// F16 (1), `Q8_0` (8), `Q4_K` (12) and BF16 (30).
pub fn decode_gguf_tensor(bytes: &[u8], tensor: &GgufTensor) -> io::Result<Vec<f32>> {
    let elements = checked_elements(tensor)?;
    if bytes.len() != tensor.byte_len {
        return Err(invalid(format!(
            "GGUF tensor '{}': read {} bytes, expected {}",
            tensor.name,
            bytes.len(),
            tensor.byte_len
        )));
    }
    let (values_per_block, bytes_per_block) = match tensor.dtype {
        0 => (1, 4),
        1 | 30 => (1, 2),
        8 => (Q8_0_VALUES, Q8_0_BYTES),
        12 => (Q4_K_VALUES, Q4_K_BYTES),
        other => {
            return Err(invalid(format!(
                "GGUF tensor '{}': unsupported dtype {other}",
                tensor.name
            )));
        }
    };
    if elements % values_per_block != 0 {
        return Err(invalid(format!(
            "GGUF tensor '{}': element count {elements} is not a multiple of {values_per_block}",
            tensor.name
        )));
    }
    let blocks = elements / values_per_block;
    let expected = blocks.checked_mul(bytes_per_block).ok_or_else(|| {
        invalid(format!(
            "GGUF tensor '{}': byte length overflow",
            tensor.name
        ))
    })?;
    if bytes.len() != expected {
        return Err(invalid(format!(
            "GGUF tensor '{}': payload has {} bytes, expected {expected}",
            tensor.name,
            bytes.len()
        )));
    }
    if tensor.dtype == 8 {
        return decode_q8_0(bytes, elements, &tensor.name);
    }
    if tensor.dtype == 12 {
        return decode_q4_k(bytes, elements, &tensor.name);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid(format!("GGUF tensor '{}': allocation failed", tensor.name)))?;
    match tensor.dtype {
        0 => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
        ),
        1 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| half_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))),
        ),
        30 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| bfloat16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))),
        ),
        _ => unreachable!("dtype validated above"),
    }
    Ok(out)
}

fn checked_elements(tensor: &GgufTensor) -> io::Result<usize> {
    if tensor.shape.is_empty() {
        return Err(invalid(format!(
            "GGUF tensor '{}': empty shape",
            tensor.name
        )));
    }
    tensor.shape.iter().try_fold(1usize, |elements, &dim| {
        if dim == 0 {
            return Err(invalid(format!(
                "GGUF tensor '{}': zero dimension",
                tensor.name
            )));
        }
        elements.checked_mul(dim).ok_or_else(|| {
            invalid(format!(
                "GGUF tensor '{}': element count overflow",
                tensor.name
            ))
        })
    })
}

/// Decode `Q8_0`: one F16 scale followed by 32 signed `int8` quants per block.
fn decode_q8_0(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid(format!("GGUF tensor '{name}': allocation failed")))?;
    for (index, block) in bytes.as_chunks::<Q8_0_BYTES>().0.iter().enumerate() {
        let scale = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        if !scale.is_finite() {
            return Err(invalid(format!(
                "GGUF tensor '{name}': non-finite Q8_0 scale in block {index}"
            )));
        }
        for &quant in &block[2..] {
            out.push(f32::from(quant.cast_signed()) * scale);
        }
    }
    Ok(out)
}

fn decode_q4_k(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid(format!("GGUF tensor '{name}': allocation failed")))?;
    for (block_index, block) in bytes.as_chunks::<Q4_K_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        if !d.is_finite() || !dmin.is_finite() {
            return Err(invalid(format!(
                "GGUF tensor '{name}': non-finite Q4_K scale in block {block_index}"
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

#[cfg(test)]
#[allow(clippy::float_cmp)] // decode tests assert exact IEEE/bit-level reference values
#[path = "gguf_dequant/tests.rs"]
mod tests;
