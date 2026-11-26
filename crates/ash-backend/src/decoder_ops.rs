//! Portable f32 primitives for decoder-only transformer families.
//!
//! Every function is stateless: values, gains/weights and the output slice stay
//! caller-owned. No device, shader, checkpoint or cross-call state is touched,
//! so the Vulkan path in [`crate::decoder_ops_gpu`] stays optional. Shapes are
//! row-major, and all validation completes before any element is written.

// Shapes are bounded by caller slice lengths and test data is synthetic.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::VkError;

fn require_nonzero(value: usize, op: &str, field: &str) -> Result<(), VkError> {
    if value == 0 {
        Err(VkError::Device(format!("{op}: {field} must be non-zero")))
    } else {
        Ok(())
    }
}

fn require_len(actual: usize, expected: usize, op: &str, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(VkError::Device(format!(
            "{op}: {field} length {actual} must be {expected}"
        )))
    }
}

fn require_finite(values: &[f32], op: &str, field: &str) -> Result<(), VkError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(VkError::Device(format!("{op}: {field} must be finite")))
    }
}

fn require_positive_eps(eps: f32, op: &str) -> Result<(), VkError> {
    if eps.is_finite() && eps > 0.0 {
        Ok(())
    } else {
        Err(VkError::Device(format!(
            "{op}: eps must be finite and positive"
        )))
    }
}

fn checked_area(a: usize, b: usize, op: &str, field: &str) -> Result<usize, VkError> {
    a.checked_mul(b)
        .ok_or_else(|| VkError::Device(format!("{op}: {field} element count overflow")))
}

fn rms_rows(values: &[f32], out: &mut [f32], width: usize, gain: &[f32], eps: f32) {
    for (row, dst) in values.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let sum_sq: f32 = row.iter().map(|value| value * value).sum();
        let inv = (sum_sq / width as f32 + eps).sqrt().recip();
        for (target, (&source, &scale)) in dst.iter_mut().zip(row.iter().zip(gain)) {
            *target = source * inv * scale;
        }
    }
}

/// `out[r, c] = values[r, c] * rsqrt(mean_c(values[r, c]^2) + eps) * gain[c]`
/// for a `[rows, cols]` row-major input.
pub fn rms_norm(
    values: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    gain: &[f32],
    eps: f32,
) -> Result<(), VkError> {
    require_nonzero(rows, "rms_norm", "rows")?;
    require_nonzero(cols, "rms_norm", "cols")?;
    let len = checked_area(rows, cols, "rms_norm", "rows * cols")?;
    require_len(values.len(), len, "rms_norm", "values")?;
    require_len(out.len(), len, "rms_norm", "output")?;
    require_len(gain.len(), cols, "rms_norm", "gain")?;
    require_positive_eps(eps, "rms_norm")?;
    require_finite(values, "rms_norm", "values")?;
    require_finite(gain, "rms_norm", "gain")?;
    rms_rows(values, out, cols, gain, eps);
    Ok(())
}

/// Apply [`rms_norm`] independently to each head of `[rows, heads, head_dim]`;
/// `gain` has `head_dim` entries and no value crosses a head boundary.
#[allow(clippy::too_many_arguments)] // full shape plus caller-owned gain/output
pub fn qk_norm(
    values: &[f32],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    gain: &[f32],
    eps: f32,
) -> Result<(), VkError> {
    require_nonzero(rows, "qk_norm", "rows")?;
    require_nonzero(heads, "qk_norm", "heads")?;
    require_nonzero(head_dim, "qk_norm", "head_dim")?;
    let per_row = checked_area(heads, head_dim, "qk_norm", "heads * head_dim")?;
    let len = checked_area(rows, per_row, "qk_norm", "rows * heads * head_dim")?;
    require_len(values.len(), len, "qk_norm", "values")?;
    require_len(out.len(), len, "qk_norm", "output")?;
    require_len(gain.len(), head_dim, "qk_norm", "gain")?;
    require_positive_eps(eps, "qk_norm")?;
    require_finite(values, "qk_norm", "values")?;
    require_finite(gain, "qk_norm", "gain")?;
    rms_rows(values, out, head_dim, gain, eps);
    Ok(())
}

/// Half-split `RoPE` over `[rows, heads, head_dim]`. Pairs `(i, i + half)` are
/// rotated by `position / theta^(2i / rotary_dim)`; `[rotary_dim, head_dim)`
/// is copied unchanged. `position` is a scalar offset for the whole tensor.
#[allow(clippy::too_many_arguments)] // full shape plus rotary parameters
pub fn rope(
    values: &[f32],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    position: u64,
    rotary_dim: usize,
    theta: f32,
) -> Result<(), VkError> {
    require_nonzero(rows, "rope", "rows")?;
    require_nonzero(heads, "rope", "heads")?;
    require_nonzero(head_dim, "rope", "head_dim")?;
    let per_row = checked_area(heads, head_dim, "rope", "heads * head_dim")?;
    let len = checked_area(rows, per_row, "rope", "rows * heads * head_dim")?;
    require_len(values.len(), len, "rope", "values")?;
    require_len(out.len(), len, "rope", "output")?;
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return Err(VkError::Device(
            "rope: rotary_dim must be even and non-zero".into(),
        ));
    }
    if rotary_dim > head_dim {
        return Err(VkError::Device(
            "rope: rotary_dim must not exceed head_dim".into(),
        ));
    }
    let position = u32::try_from(position)
        .map_err(|_| VkError::Device("rope: position exceeds u32 range".into()))?;
    if !theta.is_finite() || theta <= 0.0 {
        return Err(VkError::Device(
            "rope: theta must be finite and positive".into(),
        ));
    }
    require_finite(values, "rope", "values")?;

    let half = rotary_dim / 2;
    let frequencies: Vec<f32> = (0..half)
        .map(|i| theta.powf(-2.0 * i as f32 / rotary_dim as f32))
        .collect();
    require_finite(&frequencies, "rope", "rotary frequencies")?;
    // u32 -> f32 never overflows (max ~4.3e9 is finite in f32); it only loses
    // integer precision above 2^24, which the angle math tolerates.
    let position = position as f32;

    for (source, target) in values
        .chunks_exact(head_dim)
        .zip(out.chunks_exact_mut(head_dim))
    {
        target[rotary_dim..].copy_from_slice(&source[rotary_dim..]);
        for (i, &frequency) in frequencies.iter().enumerate() {
            let (sin, cos) = (position * frequency).sin_cos();
            let x = source[i];
            let y = source[half + i];
            target[i] = x * cos - y * sin;
            target[half + i] = y * cos + x * sin;
        }
    }
    Ok(())
}

/// Elementwise `out[i] = silu(gate[i]) * up[i]` for equal-length vectors.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), VkError> {
    require_nonzero(gate.len(), "swiglu", "gate")?;
    require_len(up.len(), gate.len(), "swiglu", "up")?;
    require_len(out.len(), gate.len(), "swiglu", "output")?;
    require_finite(gate, "swiglu", "gate")?;
    require_finite(up, "swiglu", "up")?;
    for (target, (&input, &activation)) in out.iter_mut().zip(gate.iter().zip(up)) {
        *target = (input / (1.0 + (-input).exp())) * activation;
    }
    Ok(())
}

/// One-shot depthwise causal convolution for `[rows, channels, time]`.
/// Weights are row-major `[channels, kernel]`, stride/dilation are 1 and the
/// left padding is `kernel - 1`, so output shape equals input shape. No
/// rolling state is retained between calls.
#[allow(clippy::too_many_arguments)] // full shape plus caller-owned weights/output
pub fn short_conv(
    values: &[f32],
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    channels: usize,
    time: usize,
    kernel: usize,
) -> Result<(), VkError> {
    require_nonzero(rows, "short_conv", "rows")?;
    require_nonzero(channels, "short_conv", "channels")?;
    require_nonzero(time, "short_conv", "time")?;
    require_nonzero(kernel, "short_conv", "kernel")?;
    let per_row = checked_area(channels, time, "short_conv", "channels * time")?;
    let len = checked_area(rows, per_row, "short_conv", "rows * channels * time")?;
    let weight_len = checked_area(channels, kernel, "short_conv", "channels * kernel")?;
    time.checked_add(kernel)
        .ok_or_else(|| VkError::Device("short_conv: time + kernel index overflow".into()))?;
    require_len(values.len(), len, "short_conv", "values")?;
    require_len(out.len(), len, "short_conv", "output")?;
    require_len(weights.len(), weight_len, "short_conv", "weights")?;
    require_finite(values, "short_conv", "values")?;
    require_finite(weights, "short_conv", "weights")?;

    let shift = kernel - 1;
    for row in 0..rows {
        for channel in 0..channels {
            let base = row * per_row + channel * time;
            let taps = &weights[channel * kernel..(channel + 1) * kernel];
            for (t, target) in out[base..base + time].iter_mut().enumerate() {
                let mut sum = 0.0_f32;
                for (k, &weight) in taps.iter().enumerate() {
                    let index = t + k;
                    if index >= shift {
                        sum += weight * values[base + index - shift];
                    }
                }
                *target = sum;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "decoder_ops/tests.rs"]
mod tests;
