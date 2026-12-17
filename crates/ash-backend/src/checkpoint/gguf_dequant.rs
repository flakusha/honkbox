//! Reference CPU decode for GGUF scalar, `Q8_0`, `Q4_1`, `Q4_K`, `Q5_K`,
//! `Q6_K` and `IQ4_XS` tensors.
//!
//! Provenance: `Q4_K` layout and scale/min unpacking translated from pinned
//! `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/ggml/src/ggml-quants.c`
//! (`get_scale_min_k4`, `dequantize_row_q4_K`), llama-cpp-sys-4 0.11.0 crate
//! SHA-256 `814738cddce0c910aa0f5192fd9d3e2ff7e447453e66326dd2f5df7f1375aea3`.
//! `Q8_0` block layout is from `ggml/src/ggml-common.h:251-256` and the decode
//! equation from `ggml/src/ggml-quants.c:556-570` at the same pin.
//! `IQ4_XS` and `Q4_1` layouts are from `block_iq4_xs`/`block_q4_1` in
//! `ggml/src/ggml-common.h` and their decode from `dequantize_row_iq4_xs`/
//! `dequantize_row_q4_1` in `ggml/src/ggml-quants.c`, llama-cpp-sys-4 0.12.0.
//! Modified to checked Rust slices, shared IEEE conversion and named errors.

use super::{GgufTensor, bfloat16_bits_to_f32, half_bits_to_f32, invalid};
use std::io;

const Q8_0_VALUES: usize = 32;
const Q8_0_BYTES: usize = 34;
const Q4_K_VALUES: usize = 256;
const Q4_K_BYTES: usize = 144;
const Q5_K_VALUES: usize = 256;
const Q5_K_BYTES: usize = 176;
const Q6_K_VALUES: usize = 256;
const Q6_K_BYTES: usize = 210;
const IQ4_NL_VALUES: usize = 32;
const IQ4_NL_BYTES: usize = 18;
const Q4_1_VALUES: usize = 32;
const Q4_1_BYTES: usize = 20;
const IQ4_XS_VALUES: usize = 256;
const IQ4_XS_BYTES: usize = 136;

/// `kvalues_iq4nl` from `ggml-common.h` at the pinned vendor tree: a fixed
/// 16-entry non-linear table indexed by the stored nibble.
const IQ4_NL_TABLE: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Decode one validated GGUF tensor payload to flat f32 in file `ne` order.
///
/// Shape permutation belongs to the consumer; this function never infers a
/// model family or rewrites dimensions. Supported ggml types are F32 (0),
/// F16 (1), `Q4_1` (3), `Q8_0` (8), `Q4_K` (12), `Q5_K` (13), `Q6_K` (14),
/// `IQ4_NL` (20), `IQ4_XS` (23) and BF16 (30).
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
        3 => (Q4_1_VALUES, Q4_1_BYTES),
        8 => (Q8_0_VALUES, Q8_0_BYTES),
        12 => (Q4_K_VALUES, Q4_K_BYTES),
        13 => (Q5_K_VALUES, Q5_K_BYTES),
        14 => (Q6_K_VALUES, Q6_K_BYTES),
        20 => (IQ4_NL_VALUES, IQ4_NL_BYTES),
        23 => (IQ4_XS_VALUES, IQ4_XS_BYTES),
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
    if tensor.dtype == 3 {
        return decode_q4_1(bytes, elements, &tensor.name);
    }
    if tensor.dtype == 8 {
        return decode_q8_0(bytes, elements, &tensor.name);
    }
    if tensor.dtype == 12 {
        return decode_q4_k(bytes, elements, &tensor.name);
    }
    if tensor.dtype == 13 {
        return decode_q5_k(bytes, elements, &tensor.name);
    }
    if tensor.dtype == 14 {
        return decode_q6_k(bytes, elements, &tensor.name);
    }
    if tensor.dtype == 20 {
        return decode_iq4_nl(bytes, elements, &tensor.name);
    }
    if tensor.dtype == 23 {
        return decode_iq4_xs(bytes, elements, &tensor.name);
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

/// Decode one `IQ4_NL` block: `d` (F16) then 16 nibble bytes; byte `j`
/// carries value `j` in its low nibble and value `j + 16` in its high nibble.
fn iq4_nl_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let scale = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !scale.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite IQ4_NL scale in block {index}"
        )));
    }
    for (j, &quant) in block[2..].iter().enumerate() {
        out[j] = f32::from(IQ4_NL_TABLE[usize::from(quant & 0xF)]) * scale;
        out[j + 16] = f32::from(IQ4_NL_TABLE[usize::from(quant >> 4)]) * scale;
    }
    Ok(())
}

fn decode_iq4_nl(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    out.resize(elements, 0.0);
    for (index, (block, values)) in bytes
        .as_chunks::<IQ4_NL_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<IQ4_NL_VALUES>().0)
        .enumerate()
    {
        iq4_nl_block(block, values, name, index)?;
    }
    Ok(out)
}

/// Decode one `Q4_1` block: `d` and `m` (F16 each) then 16 nibble bytes;
/// byte `j` carries value `j` in its low nibble and value `j + 16` in its
/// high nibble, and every value is `d * quant + m`.
fn q4_1_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    if !d.is_finite() || !m.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite Q4_1 scale/min in block {index}"
        )));
    }
    for (j, &quant) in block[4..].iter().enumerate() {
        out[j] = f32::from(quant & 0xF) * d + m;
        out[j + 16] = f32::from(quant >> 4) * d + m;
    }
    Ok(())
}

/// Decode one `IQ4_XS` block: `d` (F16), the little-endian `scales_h`, four
/// `scales_l` bytes and 128 nibble bytes. Sub-block `ib` in `0..8` covers 32
/// values with scale `d * (ls - 32)`, where `ls` joins the four low bits of
/// `scales_l[ib / 2]` (high half for odd `ib`) with two bits of `scales_h`,
/// and every quant indexes the shared `IQ4_NL_TABLE`.
fn iq4_xs_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !d.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite IQ4_XS scale in block {index}"
        )));
    }
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    for ib in 0..IQ4_XS_VALUES / 32 {
        let low = u16::from(block[4 + ib / 2] >> (4 * (ib % 2)) & 0xF);
        let ls = low | ((scales_h >> (2 * ib)) & 3) << 4;
        let scale = d * (f32::from(ls) - 32.0);
        let quants = &block[8 + ib * 16..8 + ib * 16 + 16];
        for (j, &quant) in quants.iter().enumerate() {
            out[ib * 32 + j] = scale * f32::from(IQ4_NL_TABLE[usize::from(quant & 0xF)]);
            out[ib * 32 + j + 16] = scale * f32::from(IQ4_NL_TABLE[usize::from(quant >> 4)]);
        }
    }
    Ok(())
}

fn decode_q4_1(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    out.resize(elements, 0.0);
    for (index, (block, values)) in bytes
        .as_chunks::<Q4_1_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<Q4_1_VALUES>().0)
        .enumerate()
    {
        q4_1_block(block, values, name, index)?;
    }
    Ok(out)
}

fn decode_iq4_xs(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    out.resize(elements, 0.0);
    for (index, (block, values)) in bytes
        .as_chunks::<IQ4_XS_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<IQ4_XS_VALUES>().0)
        .enumerate()
    {
        iq4_xs_block(block, values, name, index)?;
    }
    Ok(out)
}

/// Values and payload bytes in one quant block of `dtype`, when a row of it
/// can be decoded by [`decode_gguf_row`]. `None` names an unsupported type.
#[must_use]
pub fn row_block(dtype: u32) -> Option<(usize, usize)> {
    match dtype {
        0 => Some((1, 4)),
        1 | 30 => Some((1, 2)),
        3 => Some((Q4_1_VALUES, Q4_1_BYTES)),
        8 => Some((Q8_0_VALUES, Q8_0_BYTES)),
        12 => Some((Q4_K_VALUES, Q4_K_BYTES)),
        13 => Some((Q5_K_VALUES, Q5_K_BYTES)),
        14 => Some((Q6_K_VALUES, Q6_K_BYTES)),
        20 => Some((IQ4_NL_VALUES, IQ4_NL_BYTES)),
        23 => Some((IQ4_XS_VALUES, IQ4_XS_BYTES)),
        _ => None,
    }
}

/// Decode one row of `out.len()` values from a tensor payload slice.
///
/// Row-level counterpart of [`decode_gguf_tensor`] for sparse readers that
/// never hold a whole tensor: F32, F16, BF16, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`,
/// `Q6_K`, `IQ4_NL` and `IQ4_XS` are supported; any other dtype is a named
/// error, never a silent fallback.
pub fn decode_gguf_row(dtype: u32, bytes: &[u8], out: &mut [f32]) -> io::Result<()> {
    let (values_per_block, bytes_per_block) = match dtype {
        0 => (1, 4),
        1 | 30 => (1, 2),
        3 => (Q4_1_VALUES, Q4_1_BYTES),
        8 => (Q8_0_VALUES, Q8_0_BYTES),
        12 => (Q4_K_VALUES, Q4_K_BYTES),
        13 => (Q5_K_VALUES, Q5_K_BYTES),
        14 => (Q6_K_VALUES, Q6_K_BYTES),
        20 => (IQ4_NL_VALUES, IQ4_NL_BYTES),
        23 => (IQ4_XS_VALUES, IQ4_XS_BYTES),
        other => {
            return Err(invalid(format!(
                "GGUF row: unsupported dtype {other}; supported are F32, F16, BF16, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS"
            )));
        }
    };
    if out.is_empty() || !out.len().is_multiple_of(values_per_block) {
        return Err(invalid(format!(
            "GGUF row: {} values is not a non-zero multiple of {values_per_block}",
            out.len()
        )));
    }
    let expected = out.len() / values_per_block * bytes_per_block;
    if bytes.len() != expected {
        return Err(invalid(format!(
            "GGUF row: payload has {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    if matches!(dtype, 8 | 12 | 13 | 14) {
        let decoded = match dtype {
            8 => decode_q8_0(bytes, out.len(), "row")?,
            12 => decode_q4_k(bytes, out.len(), "row")?,
            13 => decode_q5_k(bytes, out.len(), "row")?,
            _ => decode_q6_k(bytes, out.len(), "row")?,
        };
        out.copy_from_slice(&decoded);
        return Ok(());
    }
    if dtype == 20 {
        for (index, (block, values)) in bytes
            .as_chunks::<IQ4_NL_BYTES>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<IQ4_NL_VALUES>().0)
            .enumerate()
        {
            iq4_nl_block(block, values, "row", index)?;
        }
        return Ok(());
    }
    if dtype == 3 {
        for (index, (block, values)) in bytes
            .as_chunks::<Q4_1_BYTES>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<Q4_1_VALUES>().0)
            .enumerate()
        {
            q4_1_block(block, values, "row", index)?;
        }
        return Ok(());
    }
    if dtype == 23 {
        for (index, (block, values)) in bytes
            .as_chunks::<IQ4_XS_BYTES>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<IQ4_XS_VALUES>().0)
            .enumerate()
        {
            iq4_xs_block(block, values, "row", index)?;
        }
        return Ok(());
    }
    match dtype {
        0 => out
            .iter_mut()
            .zip(bytes.as_chunks::<4>().0)
            .for_each(|(value, chunk)| *value = f32::from_le_bytes(*chunk)),
        1 => out
            .iter_mut()
            .zip(bytes.as_chunks::<2>().0)
            .for_each(|(value, chunk)| *value = half_bits_to_f32(u16::from_le_bytes(*chunk))),
        30 => out
            .iter_mut()
            .zip(bytes.as_chunks::<2>().0)
            .for_each(|(value, chunk)| *value = bfloat16_bits_to_f32(u16::from_le_bytes(*chunk))),
        _ => unreachable!("dtype validated above"),
    }
    Ok(())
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

fn reserve_out(elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid(format!("GGUF tensor '{name}': allocation failed")))?;
    Ok(out)
}

/// Decode `Q5_K` (`dequantize_row_q5_K`, ggml-quants.c of llama-cpp-sys-4
/// 0.12.0; block layout `block_q5_K`, ggml-common.h).
///
/// A 256-value block is `d` (F16), `dmin` (F16), twelve scale/min bytes
/// (`get_scale_min_k4`, as for `Q4_K`), 32 high-bit bytes `qh` and 128 low
/// nibbles `qs`. Half `h` in `0..4` covers `qs[32h..32h+32]`; the masks start
/// at `u1 = 1`, `u2 = 2` and shift left by two per half:
///
/// * low nibble: `d * sc * ((qs[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - dmin * m`
/// * high nibble: `d * sc' * ((qs[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - dmin * m'`
fn decode_q5_k(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    for (block_index, block) in bytes.as_chunks::<Q5_K_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        if !d.is_finite() || !dmin.is_finite() {
            return Err(invalid(format!(
                "GGUF tensor '{name}': non-finite Q5_K scale in block {block_index}"
            )));
        }
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];
        for half in 0..4 {
            let quant = &qs[half * 32..half * 32 + 32];
            let high = qh;
            let (u1, u2) = (1_u8 << (half * 2), 2_u8 << (half * 2));
            let (scale, min) = scale_min(scales, half * 2);
            let (scale, min) = (d * f32::from(scale), dmin * f32::from(min));
            out.extend(quant.iter().zip(high).map(|(&low, &high)| {
                scale * f32::from((low & 0x0f) + if high & u1 != 0 { 16 } else { 0 }) - min
            }));
            let (scale, min) = scale_min(scales, half * 2 + 1);
            let (scale, min) = (d * f32::from(scale), dmin * f32::from(min));
            out.extend(quant.iter().zip(high).map(|(&low, &high)| {
                scale * f32::from((low >> 4) + if high & u2 != 0 { 16 } else { 0 }) - min
            }));
        }
    }
    Ok(out)
}

/// Decode `Q6_K` (`dequantize_row_q6_K`, same sources).
///
/// A 256-value block is `ql[128]` (low nibbles), `qh[64]` (two-bit highs),
/// sixteen signed 8-bit scales and `d` (F16) at the end. For chunk `n` in
/// `0..2` (`ql + 64n`, `qh + 32n`, `sc + 8n`) and `l` in `0..32`, `is = l/16`:
///
/// * `q1 = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4) - 32` -> `y[l]`
/// * `q2 = (ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4) - 32` -> `y[l+32]`
/// * `q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4) - 32` -> `y[l+64]`
/// * `q4 = (ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4) - 32` -> `y[l+96]`
///
/// each scaled by `d * sc[is + {0,2,4,6}]`.
fn decode_q6_k(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    for (block_index, block) in bytes.as_chunks::<Q6_K_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[208], block[209]]));
        if !d.is_finite() {
            return Err(invalid(format!(
                "GGUF tensor '{name}': non-finite Q6_K scale in block {block_index}"
            )));
        }
        let ql = &block[..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let quant = |low: u8, bits: u8, shift: u32| -> f32 {
            f32::from((low & 0x0f) | (((bits >> shift) & 3) << 4)) - 32.0
        };
        let quant_high = |low: u8, bits: u8, shift: u32| -> f32 {
            f32::from((low >> 4) | (((bits >> shift) & 3) << 4)) - 32.0
        };
        let apply_scale =
            |value: f32, group_scale: u8| d * f32::from(group_scale.cast_signed()) * value;
        for chunk in 0..2 {
            let ql = &ql[chunk * 64..chunk * 64 + 64];
            let qh = &qh[chunk * 32..chunk * 32 + 32];
            let sc = &scales[chunk * 8..chunk * 8 + 8];
            for l in 0..32 {
                out.push(apply_scale(quant(ql[l], qh[l], 0), sc[l / 16]));
            }
            for l in 0..32 {
                out.push(apply_scale(quant(ql[l + 32], qh[l], 2), sc[l / 16 + 2]));
            }
            for l in 0..32 {
                out.push(apply_scale(quant_high(ql[l], qh[l], 4), sc[l / 16 + 4]));
            }
            for l in 0..32 {
                out.push(apply_scale(
                    quant_high(ql[l + 32], qh[l], 6),
                    sc[l / 16 + 6],
                ));
            }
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
