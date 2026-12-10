//! Two caller-owned f32 loops the landed `decoder_ops` does not provide.
//!
//! RMSNorm, per-head Q/K norm, RoPE, SwiGLU and depthwise short convolution all
//! come from `crate::decoder_ops`; this file only supplies dense row-major
//! multiplication and a row softmax for the reduced GQA proof.

use crate::VkError;

fn invalid(field: &str) -> VkError {
    VkError::Device(format!("lfm2 math: {field}"))
}

/// One splitmix64 mixer step; every synthetic fixture stream is built on it.
pub fn next_u64(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed
}

/// Deterministic signed value in `[-1, 1)` for synthetic fixtures.
#[allow(clippy::cast_precision_loss)] // the shift leaves 24 bits, exact in f32
pub fn next_f32(seed: &mut u64) -> f32 {
    (next_u64(seed) >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
}

/// `lhs[rows, inner] * rhs[out, inner]^T -> [rows, out]`.
pub fn matmul(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    out: usize,
) -> Result<Vec<f32>, VkError> {
    if rows == 0 || inner == 0 || out == 0 {
        return Err(invalid("dimensions must be non-zero"));
    }
    let lhs_len = rows
        .checked_mul(inner)
        .ok_or_else(|| invalid("lhs element count overflow"))?;
    let rhs_len = out
        .checked_mul(inner)
        .ok_or_else(|| invalid("rhs element count overflow"))?;
    let out_len = rows
        .checked_mul(out)
        .ok_or_else(|| invalid("output element count overflow"))?;
    if lhs.len() != lhs_len {
        return Err(invalid("lhs length"));
    }
    if rhs.len() != rhs_len {
        return Err(invalid("rhs length"));
    }
    if !lhs.iter().chain(rhs).all(|value| value.is_finite()) {
        return Err(invalid("inputs must be finite"));
    }

    let mut result = vec![0.0_f32; out_len];
    for row in 0..rows {
        let source = &lhs[row * inner..(row + 1) * inner];
        let target = &mut result[row * out..(row + 1) * out];
        for (column, dst) in target.iter_mut().enumerate() {
            let weights = &rhs[column * inner..(column + 1) * inner];
            *dst = source
                .iter()
                .zip(weights)
                .map(|(value, weight)| value * weight)
                .sum();
        }
    }
    Ok(result)
}

/// Softmax over one score row.
pub fn softmax(scores: &[f32]) -> Result<Vec<f32>, VkError> {
    if scores.is_empty() || !scores.iter().all(|value| value.is_finite()) {
        return Err(invalid("softmax scores must be non-empty and finite"));
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|score| (score - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    if total == 0.0 || !total.is_finite() {
        return Err(invalid("softmax denominator"));
    }
    Ok(exps.iter().map(|value| value / total).collect())
}
