// size-allow: 920
//! Disconnected CPU block contracts for T5 and Qwen3-VL text towers.
//!
//! The caller supplies hidden rows, weights, masks and positions. This module
//! owns one pre-norm encoder block per family, not tokenization, checkpoint
//! loading, relative-position bucketing, a tower stack, visual tokens or hidden
//! tap fusion. All matrices are row-major `[input, output]`, matching the local
//! Ash matmul convention. No device or cross-call state is touched.
//
// Both family references and their deterministic fixtures stay disconnected
// until the shared text-tower wiring cut.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

use crate::VkError;
use crate::attention::AttentionShape;
use crate::model::decoder_ops::{qk_norm, rms_norm, swiglu};
use crate::transformer::{TransformerBias, TransformerWeights};

fn invalid(message: impl std::fmt::Display) -> VkError {
    VkError::Device(format!("text tower: {message}"))
}

fn nonzero(value: usize, field: &str) -> Result<(), VkError> {
    if value == 0 {
        Err(invalid(format!("{field} must be non-zero")))
    } else {
        Ok(())
    }
}

fn area(rows: usize, cols: usize, field: &str) -> Result<usize, VkError> {
    rows.checked_mul(cols)
        .ok_or_else(|| invalid(format!("{field} element count overflow")))
}

fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(format!(
            "{field} length {actual} must be {expected}"
        )))
    }
}

fn require_finite(values: &[f32], field: &str) -> Result<(), VkError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid(format!("{field} must be finite")))
    }
}

fn require_additive(values: &[f32], field: &str) -> Result<(), VkError> {
    if values
        .iter()
        .all(|value| value.is_finite() || *value == f32::NEG_INFINITY)
    {
        Ok(())
    } else {
        Err(invalid(format!(
            "{field} must be finite or negative infinity"
        )))
    }
}

fn require_eps(eps: f32) -> Result<(), VkError> {
    if eps.is_finite() && eps > 0.0 {
        Ok(())
    } else {
        Err(invalid("eps must be finite and positive"))
    }
}

fn optional_bias(bias: Option<&[f32]>, len: usize, field: &str) -> Result<(), VkError> {
    if let Some(values) = bias
        && !values.is_empty()
    {
        require_len(values.len(), len, field)?;
        require_finite(values, field)?;
    }
    Ok(())
}

fn linear(input: &[f32], weights: &[f32], rows: usize, inner: usize, cols: usize) -> Vec<f32> {
    let mut output = vec![0.0; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0;
            for index in 0..inner {
                sum += input[row * inner + index] * weights[index * cols + col];
            }
            output[row * cols + col] = sum;
        }
    }
    output
}

fn add_bias(mut values: Vec<f32>, bias: Option<&[f32]>) -> Vec<f32> {
    if let Some(bias) = bias.filter(|values| !values.is_empty()) {
        for row in values.chunks_exact_mut(bias.len()) {
            for (value, &extra) in row.iter_mut().zip(bias) {
                *value += extra;
            }
        }
    }
    values
}

fn residual(input: &[f32], update: &[f32]) -> Vec<f32> {
    input.iter().zip(update).map(|(&x, &y)| x + y).collect()
}

fn layer_norm(
    input: &[f32],
    cols: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) -> Result<Vec<f32>, VkError> {
    let count = cols as f32;
    let mut output = Vec::with_capacity(input.len());
    for row in input.chunks_exact(cols) {
        let mean = row.iter().sum::<f32>() / count;
        let variance = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / count;
        let denominator = (variance + eps).sqrt();
        if !denominator.is_finite() || denominator == 0.0 {
            return Err(invalid("T5 layer norm denominator is invalid"));
        }
        for (index, &value) in row.iter().enumerate() {
            output.push((value - mean) / denominator * gamma[index] + beta[index]);
        }
    }
    require_finite(&output, "T5 layer norm output")?;
    Ok(output)
}

fn t5_gelu(value: f32) -> f32 {
    0.5 * value * (1.0 + (0.797_884_6 * (value + 0.044_715 * value * value * value)).tanh())
}

/// Token rows and channel widths for one T5 encoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct T5BlockShape {
    /// Non-empty token rows in the input and output.
    pub tokens: usize,
    /// Hidden width; must be divisible by `heads`.
    pub dim: usize,
    /// Dense MLP expansion width.
    pub ffn_dim: usize,
    /// Parallel attention heads.
    pub heads: usize,
}

impl T5BlockShape {
    /// Validate the geometry and return the shared attention shape.
    pub fn validate(self) -> Result<AttentionShape, VkError> {
        nonzero(self.tokens, "T5 tokens")?;
        nonzero(self.dim, "T5 dim")?;
        nonzero(self.ffn_dim, "T5 ffn_dim")?;
        nonzero(self.heads, "T5 heads")?;
        if !self.dim.is_multiple_of(self.heads) {
            return Err(invalid("T5 heads must divide dim"));
        }
        let head_dim = self.dim / self.heads;
        Ok(AttentionShape {
            seq_q: self.tokens,
            seq_k: self.tokens,
            head_dim,
            value_dim: head_dim,
            heads: self.heads,
        })
    }
}

/// Run one T5 pre-LN block with NewGELU and caller-supplied relative bias.
///
/// `weights` and `bias` reuse the existing CLIP/transformer block types. The
/// shared additive `mask` is `[tokens, tokens]`; `relative_bias` is
/// `[heads, tokens, tokens]`. Both are added to scaled scores, so callers own
/// padding and relative-position bucket policy. An absent shared mask means
/// bidirectional attention. Output is `[tokens, dim]`.
#[allow(clippy::too_many_arguments)] // two existing block contracts plus two masks
pub fn run_t5_block(
    input: &[f32],
    weights: &TransformerWeights<'_>,
    bias: &TransformerBias<'_>,
    shape: T5BlockShape,
    mask: Option<&[f32]>,
    relative_bias: &[f32],
) -> Result<Vec<f32>, VkError> {
    let attention_shape = shape.validate()?;
    let matrix = area(shape.dim, shape.dim, "T5 matrix")?;
    let expand = area(shape.dim, shape.ffn_dim, "T5 expand")?;
    let contract = area(shape.ffn_dim, shape.dim, "T5 contract")?;
    require_len(
        input.len(),
        area(shape.tokens, shape.dim, "T5 input")?,
        "T5 input",
    )?;
    for (field, values, expected) in [
        ("T5 wq", weights.wq, matrix),
        ("T5 wk", weights.wk, matrix),
        ("T5 wv", weights.wv, matrix),
        ("T5 wo", weights.wo, matrix),
        ("T5 w1", weights.w1, expand),
        ("T5 w2", weights.w2, contract),
        ("T5 norm1_gamma", weights.norm1_gamma, shape.dim),
        ("T5 norm1_beta", weights.norm1_beta, shape.dim),
        ("T5 norm2_gamma", weights.norm2_gamma, shape.dim),
        ("T5 norm2_beta", weights.norm2_beta, shape.dim),
    ] {
        require_len(values.len(), expected, field)?;
        require_finite(values, field)?;
    }
    optional_bias(bias.bq, shape.dim, "T5 bq")?;
    optional_bias(bias.bk, shape.dim, "T5 bk")?;
    optional_bias(bias.bv, shape.dim, "T5 bv")?;
    optional_bias(bias.bo, shape.dim, "T5 bo")?;
    optional_bias(bias.b1, shape.ffn_dim, "T5 b1")?;
    optional_bias(bias.b2, shape.dim, "T5 b2")?;
    require_eps(weights.eps)?;
    require_finite(input, "T5 input")?;
    let mask_len = area(shape.tokens, shape.tokens, "T5 mask")?;
    if let Some(mask) = mask {
        require_len(mask.len(), mask_len, "T5 mask")?;
        require_additive(mask, "T5 mask")?;
    }
    require_len(
        relative_bias.len(),
        area(shape.heads, mask_len, "T5 relative_bias")?,
        "T5 relative_bias",
    )?;
    require_finite(relative_bias, "T5 relative_bias")?;

    let norm1 = layer_norm(
        input,
        shape.dim,
        weights.norm1_gamma,
        weights.norm1_beta,
        weights.eps,
    )?;
    let q = add_bias(
        linear(&norm1, weights.wq, shape.tokens, shape.dim, shape.dim),
        bias.bq,
    );
    let k = add_bias(
        linear(&norm1, weights.wk, shape.tokens, shape.dim, shape.dim),
        bias.bk,
    );
    let v = add_bias(
        linear(&norm1, weights.wv, shape.tokens, shape.dim, shape.dim),
        bias.bv,
    );
    let attended = attention(&q, &k, &v, attention_shape, mask, Some(relative_bias))?;
    let projected = add_bias(
        linear(&attended, weights.wo, shape.tokens, shape.dim, shape.dim),
        bias.bo,
    );
    let hidden = residual(input, &projected);
    let norm2 = layer_norm(
        &hidden,
        shape.dim,
        weights.norm2_gamma,
        weights.norm2_beta,
        weights.eps,
    )?;
    let expanded = add_bias(
        linear(&norm2, weights.w1, shape.tokens, shape.dim, shape.ffn_dim),
        bias.b1,
    );
    let activated: Vec<f32> = expanded.iter().map(|&value| t5_gelu(value)).collect();
    let fed = add_bias(
        linear(
            &activated,
            weights.w2,
            shape.tokens,
            shape.ffn_dim,
            shape.dim,
        ),
        bias.b2,
    );
    let output = residual(&hidden, &fed);
    require_finite(&output, "T5 output")?;
    Ok(output)
}

/// Token rows, widths and rotary geometry for one Qwen3-VL text block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen3VlBlockShape {
    /// Non-empty token rows in the input and output.
    pub tokens: usize,
    /// Hidden width; must equal `heads * head_dim`.
    pub dim: usize,
    /// SwiGLU intermediate width (before gate/up concatenation).
    pub ffn_dim: usize,
    /// Query head count.
    pub heads: usize,
    /// Key/value head count; must divide `heads`.
    pub kv_heads: usize,
    /// Query and key/value head width.
    pub head_dim: usize,
    /// Even rotary prefix width within each head.
    pub rotary_dim: usize,
    /// Temporal, height and width section widths; sum to `rotary_dim / 2`.
    pub mrope_section: [usize; 3],
    /// Rotary frequency base.
    pub rope_theta: f32,
    /// RMSNorm and QKNorm epsilon.
    pub eps: f32,
}

impl Qwen3VlBlockShape {
    /// Validate the geometry and return the shared attention shape.
    pub fn validate(self) -> Result<AttentionShape, VkError> {
        nonzero(self.tokens, "Qwen3-VL tokens")?;
        nonzero(self.dim, "Qwen3-VL dim")?;
        nonzero(self.ffn_dim, "Qwen3-VL ffn_dim")?;
        nonzero(self.heads, "Qwen3-VL heads")?;
        nonzero(self.kv_heads, "Qwen3-VL kv_heads")?;
        nonzero(self.head_dim, "Qwen3-VL head_dim")?;
        if self.dim != area(self.heads, self.head_dim, "Qwen3-VL dim")? {
            return Err(invalid("Qwen3-VL dim must equal heads * head_dim"));
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(invalid("Qwen3-VL kv_heads must divide heads"));
        }
        if self.rotary_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || self.rotary_dim > self.head_dim
        {
            return Err(invalid(
                "Qwen3-VL rotary_dim must be even, non-zero and <= head_dim",
            ));
        }
        if self.mrope_section.iter().sum::<usize>() != self.rotary_dim / 2 {
            return Err(invalid(
                "Qwen3-VL mrope_section widths must sum to rotary_dim / 2",
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(invalid("Qwen3-VL rope_theta must be finite and positive"));
        }
        require_eps(self.eps)?;
        Ok(AttentionShape {
            seq_q: self.tokens,
            seq_k: self.tokens,
            head_dim: self.head_dim,
            value_dim: self.head_dim,
            heads: self.heads,
        })
    }
}

/// Caller-owned weights for one Qwen3-VL text block, in local `[in, out]` layout.
#[derive(Debug, Clone, Copy)]
pub struct Qwen3VlBlockWeights<'a> {
    /// `[dim, dim]` query projection.
    pub wq: &'a [f32],
    /// `[dim, kv_heads * head_dim]` key projection.
    pub wk: &'a [f32],
    /// `[dim, kv_heads * head_dim]` value projection.
    pub wv: &'a [f32],
    /// `[dim, dim]` attention output projection.
    pub wo: &'a [f32],
    /// `[head_dim]` per-head query RMSNorm gain.
    pub q_norm: &'a [f32],
    /// `[head_dim]` per-head key RMSNorm gain.
    pub k_norm: &'a [f32],
    /// `[dim]` pre-attention RMSNorm gain.
    pub input_norm: &'a [f32],
    /// `[dim]` pre-MLP RMSNorm gain.
    pub post_norm: &'a [f32],
    /// `[dim, 2 * ffn_dim]` gate/up projection, gate rows first.
    pub gate_up: &'a [f32],
    /// `[ffn_dim, dim]` SwiGLU down projection.
    pub down: &'a [f32],
}

/// Run one Qwen3-VL pre-RMSNorm block with GQA, QKNorm, mRoPE and SwiGLU.
///
/// `positions` supplies one `[temporal, height, width]` integer position per
/// token. `mask` is a caller-supplied additive `[tokens, tokens]` matrix;
/// `f32::NEG_INFINITY` blocks a key. Output is `[tokens, dim]`. No KV cache,
/// sampling head, vision tower or hidden-tap selection is performed.
#[allow(clippy::too_many_lines)] // one-to-one mapping of the Qwen3-VL block contract
pub fn run_qwen3_vl_block(
    input: &[f32],
    weights: &Qwen3VlBlockWeights<'_>,
    shape: Qwen3VlBlockShape,
    positions: &[[u64; 3]],
    mask: &[f32],
) -> Result<Vec<f32>, VkError> {
    let attention_shape = shape.validate()?;
    let matrix = area(shape.dim, shape.dim, "Qwen3-VL matrix")?;
    let kv_dim = area(shape.kv_heads, shape.head_dim, "Qwen3-VL kv_dim")?;
    let kv_matrix = area(shape.dim, kv_dim, "Qwen3-VL kv matrix")?;
    let doubled_ffn = area(shape.ffn_dim, 2, "Qwen3-VL doubled ffn_dim")?;
    let gate_up = area(shape.dim, doubled_ffn, "Qwen3-VL gate_up")?;
    let down = area(shape.ffn_dim, shape.dim, "Qwen3-VL down")?;
    require_len(
        input.len(),
        area(shape.tokens, shape.dim, "Qwen3-VL input")?,
        "Qwen3-VL input",
    )?;
    for (field, values, expected) in [
        ("Qwen3-VL wq", weights.wq, matrix),
        ("Qwen3-VL wk", weights.wk, kv_matrix),
        ("Qwen3-VL wv", weights.wv, kv_matrix),
        ("Qwen3-VL wo", weights.wo, matrix),
        ("Qwen3-VL q_norm", weights.q_norm, shape.head_dim),
        ("Qwen3-VL k_norm", weights.k_norm, shape.head_dim),
        ("Qwen3-VL input_norm", weights.input_norm, shape.dim),
        ("Qwen3-VL post_norm", weights.post_norm, shape.dim),
        ("Qwen3-VL gate_up", weights.gate_up, gate_up),
        ("Qwen3-VL down", weights.down, down),
    ] {
        require_len(values.len(), expected, field)?;
        require_finite(values, field)?;
    }
    require_finite(input, "Qwen3-VL input")?;
    require_len(positions.len(), shape.tokens, "Qwen3-VL positions")?;
    let mask_len = area(shape.tokens, shape.tokens, "Qwen3-VL mask")?;
    require_len(mask.len(), mask_len, "Qwen3-VL mask")?;
    require_additive(mask, "Qwen3-VL mask")?;

    let mut normed = vec![0.0; input.len()];
    rms_norm(
        input,
        &mut normed,
        shape.tokens,
        shape.dim,
        weights.input_norm,
        shape.eps,
    )?;
    let q = linear(&normed, weights.wq, shape.tokens, shape.dim, shape.dim);
    let k = linear(&normed, weights.wk, shape.tokens, shape.dim, kv_dim);
    let v = linear(&normed, weights.wv, shape.tokens, shape.dim, kv_dim);
    let mut qn = vec![0.0; q.len()];
    let mut kn = vec![0.0; k.len()];
    qk_norm(
        &q,
        &mut qn,
        shape.tokens,
        shape.heads,
        shape.head_dim,
        weights.q_norm,
        shape.eps,
    )?;
    qk_norm(
        &k,
        &mut kn,
        shape.tokens,
        shape.kv_heads,
        shape.head_dim,
        weights.k_norm,
        shape.eps,
    )?;
    let qr = mrope(&qn, shape, positions)?;
    let kr = mrope(&kn, shape, positions)?;
    let (kr, vr) = repeat_kv(
        &kr,
        &v,
        shape.tokens,
        shape.heads,
        shape.kv_heads,
        shape.head_dim,
    )?;
    let attended = attention(&qr, &kr, &vr, attention_shape, Some(mask), None)?;
    let projected = linear(&attended, weights.wo, shape.tokens, shape.dim, shape.dim);
    let hidden = residual(input, &projected);
    let mut norm2 = vec![0.0; hidden.len()];
    rms_norm(
        &hidden,
        &mut norm2,
        shape.tokens,
        shape.dim,
        weights.post_norm,
        shape.eps,
    )?;
    let gate_up = linear(
        &norm2,
        weights.gate_up,
        shape.tokens,
        shape.dim,
        doubled_ffn,
    );
    let mut activated = vec![0.0; shape.tokens * shape.ffn_dim];
    for token in 0..shape.tokens {
        let base = token * doubled_ffn;
        swiglu(
            &gate_up[base..base + shape.ffn_dim],
            &gate_up[base + shape.ffn_dim..base + doubled_ffn],
            &mut activated[token * shape.ffn_dim..(token + 1) * shape.ffn_dim],
        )?;
    }
    let fed = linear(
        &activated,
        weights.down,
        shape.tokens,
        shape.ffn_dim,
        shape.dim,
    );
    let output = residual(&hidden, &fed);
    require_finite(&output, "Qwen3-VL output")?;
    Ok(output)
}

fn repeat_kv(
    keys: &[f32],
    values: &[f32],
    tokens: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), VkError> {
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(invalid("GQA kv_heads must be positive and divide heads"));
    }
    let kv_dim = area(kv_heads, head_dim, "GQA kv_dim")?;
    let dim = area(heads, head_dim, "GQA dim")?;
    require_len(keys.len(), area(tokens, kv_dim, "GQA keys")?, "GQA keys")?;
    require_len(
        values.len(),
        area(tokens, kv_dim, "GQA values")?,
        "GQA values",
    )?;
    let group = heads / kv_heads;
    let mut repeated_keys = vec![0.0; tokens * dim];
    let mut repeated_values = vec![0.0; tokens * dim];
    for token in 0..tokens {
        for head in 0..heads {
            let source = token * kv_dim + (head / group) * head_dim;
            let target = token * dim + head * head_dim;
            repeated_keys[target..target + head_dim]
                .copy_from_slice(&keys[source..source + head_dim]);
            repeated_values[target..target + head_dim]
                .copy_from_slice(&values[source..source + head_dim]);
        }
    }
    Ok((repeated_keys, repeated_values))
}

fn mrope(
    values: &[f32],
    shape: Qwen3VlBlockShape,
    positions: &[[u64; 3]],
) -> Result<Vec<f32>, VkError> {
    let heads = if values.len() == area(shape.tokens, shape.dim, "mRoPE query")? {
        shape.heads
    } else if values.len()
        == area(
            shape.tokens,
            area(shape.kv_heads, shape.head_dim, "mRoPE kv")?,
            "mRoPE keys",
        )?
    {
        shape.kv_heads
    } else {
        return Err(invalid("mRoPE values do not match query or key geometry"));
    };
    let width = shape.head_dim * heads;
    let mut output = vec![0.0; values.len()];
    let half = shape.rotary_dim / 2;
    for (token, position) in positions.iter().enumerate() {
        for (axis, &section) in shape.mrope_section.iter().enumerate() {
            let position = u32::try_from(position[axis])
                .map_err(|_| invalid("mRoPE position exceeds u32 range"))?;
            let mut start = 0;
            for &prior in &shape.mrope_section[..axis] {
                start += prior;
            }
            for head in 0..heads {
                let base = token * width + head * shape.head_dim;
                output[base + shape.rotary_dim..base + shape.head_dim]
                    .copy_from_slice(&values[base + shape.rotary_dim..base + shape.head_dim]);
                for offset in 0..section {
                    let frequency = shape
                        .rope_theta
                        .powf(-2.0 * (start + offset) as f32 / shape.rotary_dim as f32);
                    let angle = position as f32 * frequency;
                    let (sin, cos) = angle.sin_cos();
                    let first = base + start + offset;
                    let second = base + half + start + offset;
                    let x = values[first];
                    let y = values[second];
                    output[first] = x * cos - y * sin;
                    output[second] = y * cos + x * sin;
                }
            }
        }
    }
    require_finite(&output, "mRoPE output")?;
    Ok(output)
}

fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    shape: AttentionShape,
    mask: Option<&[f32]>,
    head_bias: Option<&[f32]>,
) -> Result<Vec<f32>, VkError> {
    nonzero(shape.seq_q, "attention seq_q")?;
    nonzero(shape.seq_k, "attention seq_k")?;
    nonzero(shape.heads, "attention heads")?;
    nonzero(shape.head_dim, "attention head_dim")?;
    nonzero(shape.value_dim, "attention value_dim")?;
    let query_width = area(shape.heads, shape.head_dim, "attention query width")?;
    let value_width = area(shape.heads, shape.value_dim, "attention value width")?;
    let query_len = area(shape.seq_q, query_width, "attention query")?;
    let key_len = area(shape.seq_k, query_width, "attention key")?;
    let value_len = area(shape.seq_k, value_width, "attention value")?;
    require_len(q.len(), query_len, "attention q")?;
    require_len(k.len(), key_len, "attention k")?;
    require_len(v.len(), value_len, "attention v")?;
    require_finite(q, "attention q")?;
    require_finite(k, "attention k")?;
    require_finite(v, "attention v")?;
    let mask_len = area(shape.seq_q, shape.seq_k, "attention mask")?;
    if let Some(mask) = mask {
        require_len(mask.len(), mask_len, "attention mask")?;
        require_additive(mask, "attention mask")?;
    }
    if let Some(head_bias) = head_bias {
        require_len(
            head_bias.len(),
            area(shape.heads, mask_len, "attention head_bias")?,
            "attention head_bias",
        )?;
        require_finite(head_bias, "attention head_bias")?;
    }
    let scale = (shape.head_dim as f32).sqrt();
    if !scale.is_finite() || scale == 0.0 {
        return Err(invalid("attention scale must be finite and positive"));
    }
    let mut output = vec![0.0; area(shape.seq_q, value_width, "attention output")?];
    let mut scores = vec![0.0; shape.seq_k];
    for query in 0..shape.seq_q {
        for head in 0..shape.heads {
            let query_base = query * query_width + head * shape.head_dim;
            for key in 0..shape.seq_k {
                let key_base = key * query_width + head * shape.head_dim;
                let mut dot = 0.0;
                for dim in 0..shape.head_dim {
                    dot += q[query_base + dim] * k[key_base + dim];
                }
                let bias = head_bias.map_or(0.0, |values| {
                    values[(head * shape.seq_q + query) * shape.seq_k + key]
                });
                scores[key] = dot / scale
                    + mask.map_or(0.0, |values| values[query * shape.seq_k + key])
                    + bias;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !max.is_finite() {
                return Err(invalid("attention row has no visible finite key"));
            }
            let mut total = 0.0;
            for score in &mut scores {
                *score = (*score - max).exp();
                total += *score;
            }
            if !total.is_finite() || total <= 0.0 {
                return Err(invalid("attention softmax denominator is invalid"));
            }
            for dim in 0..shape.value_dim {
                let mut value = 0.0;
                for key in 0..shape.seq_k {
                    value +=
                        scores[key] / total * v[key * value_width + head * shape.value_dim + dim];
                }
                output[query * value_width + head * shape.value_dim + dim] = value;
            }
        }
    }
    require_finite(&output, "attention output")?;
    Ok(output)
}

#[cfg(test)]
#[path = "text_tower_stub/tests.rs"]
mod tests;
