//! Synthetic width-64 Krea 2 Turbo `MMDiT` block: portable CPU proof only.
//!
//! The block reuses the shared flow-DiT substrate (patch gathering, matrix
//! multiply, modulation, axial `RoPE`, QK-norm and `SwiGLU`) and adds only the
//! Krea-shaped deltas: 16-channel f8 patch-2 layout, zero-centre `RMSNorm`,
//! grouped-query attention with a sigmoid gate, and a per-block time bias.
//! No weights, device, checkpoint, tokenizer, VAE or route is touched.
//!
//! ponytail: host f32 math; promote to kernels only if a real slice needs it.

// ponytail: synthetic fixture uses literal chunk sizes and divisibility checks.
#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]

use crate::VkError;
use crate::dit::block::{
    gate_residual, matmul_rows, modulation, patch_flatten, rms_norm_rows, rope_axes,
};
use crate::dit::flow::sigma_embedding;
use crate::dit::positions::position_grid;
use crate::dit::spec::PositionAxes;
use crate::model::decoder_ops::{qk_norm, swiglu};

const WIDTH: usize = 64;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 16;
const FFN_WIDTH: usize = 128;
const LATENT_CHANNELS: usize = 16;
const PATCH: usize = 2;
const PATCH_INNER: usize = LATENT_CHANNELS * PATCH * PATCH;
const ADA_COLS: usize = 7 * WIDTH;
const QKV_COLS: usize = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM;
const RMS_EPS: f32 = 1e-5;
const ROPE_THETA: f32 = 10_000.0;
const SIGMA_THETA: f32 = 1_000.0;

fn invalid(field: &str, detail: &str) -> VkError {
    VkError::Device(format!("krea2 block: {field} {detail}"))
}

fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(
            field,
            &format!("length {actual} must be {expected}"),
        ))
    }
}

/// Latent grid geometry of the proof: `PATCH` applies to height and width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Krea2BlockSpec {
    /// Latent height (a multiple of two).
    pub height: usize,
    /// Latent width (a multiple of two).
    pub width: usize,
}

impl Krea2BlockSpec {
    /// Refuse zero, odd or overflowing grids before any allocation.
    pub fn validate(&self) -> Result<(), VkError> {
        if self.height == 0 || self.width == 0 {
            return Err(invalid("grid", "height and width must be non-zero"));
        }
        if self.height % PATCH != 0 || self.width % PATCH != 0 {
            return Err(invalid("grid", "must be divisible by patch 2"));
        }
        self.latent_len()?;
        Ok(())
    }

    /// Number of patch tokens in this grid.
    pub fn tokens(&self) -> Result<usize, VkError> {
        let rows = self.height / PATCH;
        let cols = self.width / PATCH;
        rows.checked_mul(cols)
            .ok_or_else(|| invalid("grid", "token count overflow"))
    }

    /// Length of the row-major `[channels, height, width]` latent.
    pub fn latent_len(&self) -> Result<usize, VkError> {
        let grid = self
            .height
            .checked_mul(self.width)
            .ok_or_else(|| invalid("grid", "spatial count overflow"))?;
        grid.checked_mul(LATENT_CHANNELS)
            .ok_or_else(|| invalid("latent", "element count overflow"))
    }
}

/// Dimensional fields of one synthetic block. All vectors are f32 row-major.
#[derive(Debug)]
pub struct Krea2BlockWeights {
    /// `[W, 64]` patch embedding from 16 channels x 2x2 pixels.
    pub patch_embed: Vec<f32>,
    /// `[W]` patch bias.
    pub patch_bias: Vec<f32>,
    /// `[W, 7W]` time-conditioning projection: shift/scale/sigmoid-gate/gate,
    /// then the same three fields for the feed-forward block.
    pub ada: Vec<f32>,
    /// `[W]` gain applied after zero-centring the RMS-normed rows.
    pub center_gain: Vec<f32>,
    /// `[W, 128]` fused Q/K/V projection, laid out `[Q, K, V]` by columns.
    pub qkv: Vec<f32>,
    /// `[HEAD_DIM]` shared QK RMS gain.
    pub qk_gain: Vec<f32>,
    /// `[W, W]` output projection.
    pub out: Vec<f32>,
    /// `[W, 2 * FFN_WIDTH]` `SwiGLU` gate/up projection.
    pub ffn: Vec<f32>,
    /// `[FFN_WIDTH, W]` `SwiGLU` down projection.
    pub ffn_down: Vec<f32>,
    /// `[W, LATENT_CHANNELS]` final velocity head.
    pub head: Vec<f32>,
}

impl Krea2BlockWeights {
    /// Reject every wrong-shape or non-finite field by name before math.
    pub fn validate(&self) -> Result<(), VkError> {
        for (field, values, expected) in [
            ("patch_embed", &self.patch_embed, WIDTH * PATCH_INNER),
            ("patch_bias", &self.patch_bias, WIDTH),
            ("ada", &self.ada, WIDTH * ADA_COLS),
            ("center_gain", &self.center_gain, WIDTH),
            ("qkv", &self.qkv, WIDTH * QKV_COLS),
            ("qk_gain", &self.qk_gain, HEAD_DIM),
            ("out", &self.out, WIDTH * WIDTH),
            ("ffn", &self.ffn, WIDTH * 2 * FFN_WIDTH),
            ("ffn_down", &self.ffn_down, FFN_WIDTH * WIDTH),
            ("head", &self.head, WIDTH * LATENT_CHANNELS),
        ] {
            require_len(values.len(), expected, field)?;
            if !values.iter().all(|value| value.is_finite()) {
                return Err(invalid(field, "must be finite"));
            }
        }
        Ok(())
    }
}

/// `RMSNorm` followed by a row-mean subtraction, then a per-channel gain.
fn zero_center_rms(
    values: &[f32],
    out: &mut [f32],
    cols: usize,
    gain: &[f32],
) -> Result<(), VkError> {
    rms_norm_rows(values, out, values.len() / cols, cols, RMS_EPS)?;
    for dst in out.chunks_exact_mut(cols) {
        let mean: f32 = dst.iter().sum::<f32>() / cols as f32;
        for (column, value) in dst.iter_mut().enumerate() {
            *value = (*value - mean) * gain[column];
        }
    }
    if cols == 0 || !out.iter().all(|value| value.is_finite()) {
        return Err(invalid("center_gain", "produced non-finite output"));
    }
    Ok(())
}

/// Grouped-query attention: query head `h` reads KV head `h * KV_HEADS /
/// Q_HEADS`. Zero Q/K gives uniform attention without a special case.
fn gqa_attention(q: &[f32], k: &[f32], v: &[f32], rows: usize) -> Result<Vec<f32>, VkError> {
    let q_per = Q_HEADS * HEAD_DIM;
    let kv_per = KV_HEADS * HEAD_DIM;
    require_len(q.len(), rows * q_per, "q")?;
    require_len(k.len(), rows * kv_per, "k")?;
    require_len(v.len(), rows * kv_per, "v")?;
    for (field, values) in [("q", q), ("k", k), ("v", v)] {
        if !values.iter().all(|value| value.is_finite()) {
            return Err(invalid(field, "must be finite"));
        }
    }
    if rows == 0 {
        return Err(invalid("rows", "must be non-zero"));
    }
    let scale = (HEAD_DIM as f32).sqrt();
    let mut out = vec![0.0; rows * q_per];
    let mut scores = vec![0.0; rows];
    for row in 0..rows {
        for head in 0..Q_HEADS {
            let kv = head * KV_HEADS / Q_HEADS;
            for (column, score) in scores.iter_mut().enumerate() {
                let mut dot = 0.0_f32;
                for dim in 0..HEAD_DIM {
                    dot += q[row * q_per + head * HEAD_DIM + dim]
                        * k[column * kv_per + kv * HEAD_DIM + dim];
                }
                *score = dot / scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !max.is_finite() {
                return Err(invalid("attention", "scores must be finite"));
            }
            let mut total = 0.0_f32;
            for score in &mut scores {
                *score = (*score - max).exp();
                total += *score;
            }
            if !total.is_finite() || total <= 0.0 {
                return Err(invalid("attention", "softmax denominator invalid"));
            }
            for score in &mut scores {
                *score /= total;
            }
            for dim in 0..HEAD_DIM {
                let mut value = 0.0_f32;
                for (column, weight) in scores.iter().enumerate() {
                    value += weight * v[column * kv_per + kv * HEAD_DIM + dim];
                }
                out[row * q_per + head * HEAD_DIM + dim] = value;
            }
        }
    }
    Ok(out)
}

/// Scatter one 16-channel value per patch token back to `[16, height, width]`.
fn patch_unembed(tokens: &[f32], spec: Krea2BlockSpec) -> Result<Vec<f32>, VkError> {
    let count = spec.tokens()?;
    require_len(tokens.len(), count * LATENT_CHANNELS, "tokens")?;
    if !tokens.iter().all(|value| value.is_finite()) {
        return Err(invalid("tokens", "must be finite"));
    }
    let mut out = vec![0.0; spec.latent_len()?];
    let cols = spec.width / PATCH;
    for (token, channels) in tokens.chunks_exact(LATENT_CHANNELS).enumerate() {
        let (row, col) = (token / cols, token % cols);
        for dy in 0..PATCH {
            for dx in 0..PATCH {
                let spatial = (row * PATCH + dy) * spec.width + col * PATCH + dx;
                for (channel, &value) in channels.iter().enumerate() {
                    out[channel * spec.height * spec.width + spatial] = value;
                }
            }
        }
    }
    Ok(out)
}

/// One synthetic Krea 2 block: patch-2 embed, time modulation, zero-centre
/// `RMSNorm`, QK-norm, axial `RoPE`, gated GQA, `SwiGLU` and a velocity head.
#[allow(clippy::too_many_lines)] // explicit shape validation before dispatch
pub fn krea2_velocity(
    latent: &[f32],
    sigma: f32,
    spec: Krea2BlockSpec,
    weights: &Krea2BlockWeights,
) -> Result<Vec<f32>, VkError> {
    spec.validate()?;
    weights.validate()?;
    if !sigma.is_finite() || !(0.0..=1.0).contains(&sigma) {
        return Err(invalid("sigma", "must be finite in [0, 1]"));
    }
    require_len(latent.len(), spec.latent_len()?, "latent")?;
    if !latent.iter().all(|value| value.is_finite()) {
        return Err(invalid("latent", "must be finite"));
    }
    let tokens = spec.tokens()?;
    let axes = PositionAxes::Video {
        frames: 1,
        height: spec.height / PATCH,
        width: spec.width / PATCH,
    };
    let positions = position_grid(axes)?;
    require_len(positions.len(), tokens, "positions")?;

    let flat = patch_flatten(
        latent,
        LATENT_CHANNELS,
        &[spec.height, spec.width],
        &[PATCH, PATCH],
    )?;
    let mut x = vec![0.0; tokens * WIDTH];
    matmul_rows(
        &flat,
        &weights.patch_embed,
        &mut x,
        tokens,
        PATCH_INNER,
        WIDTH,
    )?;
    for row in 0..tokens {
        for column in 0..WIDTH {
            x[row * WIDTH + column] += weights.patch_bias[column];
        }
    }

    let cond = sigma_embedding(sigma, WIDTH, SIGMA_THETA)?;
    let mut ada = vec![0.0; ADA_COLS];
    matmul_rows(&cond, &weights.ada, &mut ada, 1, WIDTH, ADA_COLS)?;
    let (attn_shift, attn_scale) = (&ada[..WIDTH], &ada[WIDTH..2 * WIDTH]);
    let (sigmoid_gate, attn_gate) = (&ada[2 * WIDTH..3 * WIDTH], &ada[3 * WIDTH..4 * WIDTH]);
    let (ffn_shift, ffn_scale) = (&ada[4 * WIDTH..5 * WIDTH], &ada[5 * WIDTH..6 * WIDTH]);
    let ffn_gate = &ada[6 * WIDTH..];

    let mut norm = vec![0.0; tokens * WIDTH];
    zero_center_rms(&x, &mut norm, WIDTH, &weights.center_gain)?;
    let mut modulated = vec![0.0; tokens * WIDTH];
    modulation(&norm, attn_shift, attn_scale, &mut modulated, tokens, WIDTH)?;

    let mut qkv = vec![0.0; tokens * QKV_COLS];
    matmul_rows(&modulated, &weights.qkv, &mut qkv, tokens, WIDTH, QKV_COLS)?;
    let per = tokens * WIDTH;
    let kv_len = tokens * KV_HEADS * HEAD_DIM;
    // `matmul_rows` emits one `[Q | K | V]` row per token; gather the three
    // planar blocks attention expects instead of splitting the flat buffer.
    let kv_per = KV_HEADS * HEAD_DIM;
    let mut q = vec![0.0; per];
    let mut k = vec![0.0; kv_len];
    let mut v = vec![0.0; kv_len];
    for token in 0..tokens {
        let row = token * QKV_COLS;
        q[token * WIDTH..(token + 1) * WIDTH].copy_from_slice(&qkv[row..row + WIDTH]);
        k[token * kv_per..(token + 1) * kv_per]
            .copy_from_slice(&qkv[row + WIDTH..row + WIDTH + kv_per]);
        v[token * kv_per..(token + 1) * kv_per]
            .copy_from_slice(&qkv[row + WIDTH + kv_per..row + QKV_COLS]);
    }

    let mut q_norm = vec![0.0; per];
    let mut k_norm = vec![0.0; kv_len];
    qk_norm(
        &q,
        &mut q_norm,
        tokens,
        Q_HEADS,
        HEAD_DIM,
        &weights.qk_gain,
        RMS_EPS,
    )
    .map_err(|error| invalid("qk_gain", &error.to_string()))?;
    qk_norm(
        &k,
        &mut k_norm,
        tokens,
        KV_HEADS,
        HEAD_DIM,
        &weights.qk_gain,
        RMS_EPS,
    )
    .map_err(|error| invalid("qk_gain", &error.to_string()))?;
    let mut q_rot = vec![0.0; per];
    let mut k_rot = vec![0.0; kv_len];
    rope_axes(
        &q_norm, &positions, &mut q_rot, tokens, Q_HEADS, HEAD_DIM, axes, ROPE_THETA,
    )?;
    rope_axes(
        &k_norm, &positions, &mut k_rot, tokens, KV_HEADS, HEAD_DIM, axes, ROPE_THETA,
    )?;

    let attended = gqa_attention(&q_rot, &k_rot, &v, tokens)?;
    let mut gated = vec![0.0; per];
    for (row, values) in attended.chunks_exact(WIDTH).enumerate() {
        for (column, value) in values.iter().enumerate() {
            gated[row * WIDTH + column] = value / (1.0 + (-sigmoid_gate[column]).exp());
        }
    }
    let mut projected = vec![0.0; per];
    matmul_rows(&gated, &weights.out, &mut projected, tokens, WIDTH, WIDTH)?;
    let mut after_attn = vec![0.0; per];
    gate_residual(&projected, &x, attn_gate, &mut after_attn, tokens, WIDTH)?;

    let mut ffn_norm = vec![0.0; per];
    zero_center_rms(&after_attn, &mut ffn_norm, WIDTH, &weights.center_gain)?;
    let mut ffn_in = vec![0.0; per];
    modulation(&ffn_norm, ffn_shift, ffn_scale, &mut ffn_in, tokens, WIDTH)?;
    let mut ffn_proj = vec![0.0; tokens * 2 * FFN_WIDTH];
    matmul_rows(
        &ffn_in,
        &weights.ffn,
        &mut ffn_proj,
        tokens,
        WIDTH,
        2 * FFN_WIDTH,
    )?;
    let mut activated = vec![0.0; tokens * FFN_WIDTH];
    for (token, row) in ffn_proj.chunks_exact(2 * FFN_WIDTH).enumerate() {
        let (gate, up) = row.split_at(FFN_WIDTH);
        swiglu(
            gate,
            up,
            &mut activated[token * FFN_WIDTH..(token + 1) * FFN_WIDTH],
        )
        .map_err(|error| invalid("ffn", &error.to_string()))?;
    }
    let mut down = vec![0.0; per];
    matmul_rows(
        &activated,
        &weights.ffn_down,
        &mut down,
        tokens,
        FFN_WIDTH,
        WIDTH,
    )?;
    let mut out = vec![0.0; per];
    gate_residual(&down, &after_attn, ffn_gate, &mut out, tokens, WIDTH)?;

    let mut velocity = vec![0.0; tokens * LATENT_CHANNELS];
    matmul_rows(
        &out,
        &weights.head,
        &mut velocity,
        tokens,
        WIDTH,
        LATENT_CHANNELS,
    )?;
    patch_unembed(&velocity, spec)
}

#[cfg(test)]
#[path = "block/tests.rs"]
mod tests;
