//! Disconnected CPU T5-style text tower composed from landed primitives.
//!
//! The caller supplies token ids and weights: there is no tokenizer, checkpoint
//! reader, device, route or cross-call state here. Relative-position bias comes
//! from [`crate::relative_bias_stub`], row normalization from
//! [`crate::model::decoder_ops`] and the final pooling from
//! [`crate::embedding_pool`]. Grouped-query K/V mapping is a plain index
//! calculation, so no second attention kernel or state plan is needed.
//!
//! ponytail: host-f32 tower reference; a shader is only worth adding if a
//! profiled real checkpoint shows these copies dominate.

#![allow(clippy::cast_precision_loss)]

use crate::VkError;
use crate::embedding_pool::{PoolMode, l2_normalize, pool_rows};
use crate::matmul::MatMul;
use crate::model::decoder_ops::rms_norm;
use crate::relative_bias_stub::{bucketed_bias, compose_additive_mask};

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(format!("text_tower: {}", message.into()))
}

fn area(a: usize, b: usize, field: &str) -> Result<usize, VkError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(format!("'{field}' element count overflow")))
}

fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(format!(
            "'{field}' length {actual} must be {expected}"
        )))
    }
}

fn require_finite(values: &[f32], field: &str) -> Result<(), VkError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid(format!("'{field}' must be finite")))
    }
}

/// Weight dtype tag supplied with the caller's decoded f32 values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextDtype {
    F32,
    F16,
    Bf16,
}

/// Published-weight family: BF16-only families never admit F16 payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextFamily {
    T5Flexible,
    T5Bf16Only,
}

/// Named dtype admission before any tensor is read.
pub fn admit_dtype(family: TextFamily, dtype: TextDtype) -> Result<(), VkError> {
    match (family, dtype) {
        (_, TextDtype::F32) | (_, TextDtype::Bf16) => Ok(()),
        (TextFamily::T5Flexible, TextDtype::F16) => Ok(()),
        (TextFamily::T5Bf16Only, TextDtype::F16) => {
            Err(invalid("dtype F16 is not admitted for a BF16-only family"))
        }
    }
}

/// Structural geometry of one text tower.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextTowerGeometry {
    pub vocab: usize,
    pub tokens: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub buckets: usize,
    pub eps: f32,
}

impl TextTowerGeometry {
    /// Reject impossible geometry before any buffer is allocated.
    pub fn validate(&self) -> Result<(), VkError> {
        for (field, value) in [
            ("vocab", self.vocab),
            ("tokens", self.tokens),
            ("dim", self.dim),
            ("ffn_dim", self.ffn_dim),
            ("query_heads", self.query_heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("layers", self.layers),
            ("buckets", self.buckets),
        ] {
            if value == 0 {
                return Err(invalid(format!("geometry: '{field}' must be non-zero")));
            }
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(invalid("geometry: 'eps' must be finite and positive"));
        }
        if !self.query_heads.is_multiple_of(self.kv_heads) {
            return Err(invalid("geometry: 'kv_heads' must divide 'query_heads'"));
        }
        require_len(
            area(self.query_heads, self.head_dim, "query width")?,
            self.dim,
            "geometry: dim",
        )?;
        Ok(())
    }
}

/// Caller-owned embedding and relative-distance bucket values.
#[derive(Debug, Clone, Copy)]
pub struct TextTowerWeights<'a> {
    /// `[vocab, dim]` token embedding rows.
    pub embedding: &'a [f32],
    /// `[buckets]` additive values indexed by clipped distance.
    pub relative_values: &'a [f32],
}

/// Caller-owned row-major projections for one pre-norm block.
#[derive(Debug, Clone, Copy)]
pub struct TextLayerWeights<'a> {
    /// `[dim, dim]` query projection.
    pub q: &'a [f32],
    /// `[dim, kv_heads * head_dim]` key projection.
    pub k: &'a [f32],
    /// `[dim, kv_heads * head_dim]` value projection.
    pub v: &'a [f32],
    /// `[dim, dim]` attention output projection.
    pub out: &'a [f32],
    /// `[dim, ffn_dim]` feed-forward expansion.
    pub up: &'a [f32],
    /// `[ffn_dim, dim]` feed-forward contraction.
    pub down: &'a [f32],
    /// `[dim]` RMSNorm gain.
    pub norm_gain: &'a [f32],
}

fn matmul(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
    field: &str,
    device: Option<&MatMul>,
) -> Result<Vec<f32>, VkError> {
    require_len(lhs.len(), area(rows, inner, field)?, field)?;
    require_len(rhs.len(), area(inner, cols, field)?, field)?;
    require_finite(lhs, field)?;
    require_finite(rhs, field)?;
    if let Some(matmul) = device {
        return matmul.run(lhs, rhs, rows, inner, cols);
    }
    let mut result = vec![0.0; area(rows, cols, field)?];
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0_f32;
            for k in 0..inner {
                sum += lhs[row * inner + k] * rhs[k * cols + col];
            }
            result[row * cols + col] = sum;
        }
    }
    Ok(result)
}

fn gelu(value: f32) -> f32 {
    0.5 * value * (1.0 + (0.797_884_56 * (value + 0.044_715 * value * value * value)).tanh())
}

/// Non-causal padding mask: an invalid key is hidden from every query row.
fn padding_mask(valid: &[bool]) -> Vec<f32> {
    let tokens = valid.len();
    let mut mask = vec![0.0_f32; tokens * tokens];
    for (key, &is_valid) in valid.iter().enumerate() {
        if !is_valid {
            for row in 0..tokens {
                mask[row * tokens + key] = f32::NEG_INFINITY;
            }
        }
    }
    mask
}

/// Grouped-query attention with the composed relative/padding bias.
fn attend(
    rows: &[f32],
    layer: &TextLayerWeights<'_>,
    geometry: &TextTowerGeometry,
    bias: &[f32],
    device: Option<&MatMul>,
) -> Result<Vec<f32>, VkError> {
    let tokens = geometry.tokens;
    let dim = geometry.dim;
    let head_dim = geometry.head_dim;
    let query_dim = area(geometry.query_heads, head_dim, "query width")?;
    let kv_dim = area(geometry.kv_heads, head_dim, "kv width")?;
    let q = matmul(rows, layer.q, tokens, dim, query_dim, "q", device)?;
    let k = matmul(rows, layer.k, tokens, dim, kv_dim, "k", device)?;
    let v = matmul(rows, layer.v, tokens, dim, kv_dim, "v", device)?;
    let group = geometry.query_heads / geometry.kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scored = vec![0.0_f32; tokens];
    let mut output = vec![0.0_f32; area(tokens, query_dim, "attention output")?];
    for head in 0..geometry.query_heads {
        let kv_head = head / group;
        for row in 0..tokens {
            for (key, score) in scored.iter_mut().enumerate() {
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q[row * query_dim + head * head_dim + d]
                        * k[key * kv_dim + kv_head * head_dim + d];
                }
                *score = dot * scale + bias[head * tokens * tokens + row * tokens + key];
            }
            let maximum = scored.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !maximum.is_finite() {
                return Err(invalid("every attention key is masked"));
            }
            for score in &mut scored {
                *score = (*score - maximum).exp();
            }
            let total: f32 = scored.iter().sum();
            if !total.is_finite() || total <= 0.0 {
                return Err(invalid("attention softmax denominator"));
            }
            for (key, weight) in scored.iter().enumerate() {
                let weight = *weight / total;
                for d in 0..head_dim {
                    output[row * query_dim + head * head_dim + d] +=
                        weight * v[key * kv_dim + kv_head * head_dim + d];
                }
            }
        }
    }
    require_finite(&output, "attention output")?;
    Ok(output)
}

/// Run the tower over caller-supplied token ids; returns one pooled vector.
///
/// `valid` is a caller-owned `[tokens]` padding mask. Every refusal is named
/// and happens before the corresponding buffer is written.
#[allow(clippy::too_many_arguments)] // geometry + caller-owned weights + mask + policy
pub fn run_text_tower(
    token_ids: &[u32],
    geometry: TextTowerGeometry,
    family: TextFamily,
    dtype: TextDtype,
    weights: &TextTowerWeights<'_>,
    layers: &[TextLayerWeights<'_>],
    valid: &[bool],
    mode: PoolMode,
) -> Result<Vec<f32>, VkError> {
    run_text_tower_on(
        token_ids, geometry, family, dtype, weights, layers, valid, mode, None,
    )
}

/// GPU twin of [`run_text_tower`]: the six per-layer projections dispatch on
/// the caller's device-bound [`MatMul`]; attention scoring/softmax, GELU, norms
/// and pooling stay on the host. GPU errors propagate — no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`run_text_tower`], plus any dispatch or
/// device-admission failure from [`MatMul::run`].
#[allow(clippy::too_many_arguments)] // geometry + caller-owned weights + mask + policy + device
pub fn run_text_tower_gpu(
    token_ids: &[u32],
    geometry: TextTowerGeometry,
    family: TextFamily,
    dtype: TextDtype,
    weights: &TextTowerWeights<'_>,
    layers: &[TextLayerWeights<'_>],
    valid: &[bool],
    mode: PoolMode,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    run_text_tower_on(
        token_ids,
        geometry,
        family,
        dtype,
        weights,
        layers,
        valid,
        mode,
        Some(matmul),
    )
}

#[allow(clippy::too_many_arguments)] // geometry + caller-owned weights + mask + policy + device
fn run_text_tower_on(
    token_ids: &[u32],
    geometry: TextTowerGeometry,
    family: TextFamily,
    dtype: TextDtype,
    weights: &TextTowerWeights<'_>,
    layers: &[TextLayerWeights<'_>],
    valid: &[bool],
    mode: PoolMode,
    device: Option<&MatMul>,
) -> Result<Vec<f32>, VkError> {
    admit_dtype(family, dtype)?;
    geometry.validate()?;
    require_len(token_ids.len(), geometry.tokens, "token_ids")?;
    require_len(valid.len(), geometry.tokens, "valid")?;
    if valid.iter().all(|&flag| !flag) {
        return Err(invalid("valid mask has no tokens"));
    }
    require_len(
        weights.embedding.len(),
        area(geometry.vocab, geometry.dim, "embedding")?,
        "embedding",
    )?;
    require_finite(weights.embedding, "embedding")?;
    require_len(
        weights.relative_values.len(),
        geometry.buckets,
        "relative_values",
    )?;
    require_finite(weights.relative_values, "relative_values")?;
    require_len(layers.len(), geometry.layers, "layers")?;

    for &id in token_ids {
        if id as usize >= geometry.vocab {
            return Err(invalid(format!("token id {id} is outside vocab")));
        }
    }
    let mut rows = Vec::with_capacity(area(geometry.tokens, geometry.dim, "rows")?);
    for &id in token_ids {
        let start = id as usize * geometry.dim;
        rows.extend_from_slice(&weights.embedding[start..start + geometry.dim]);
    }

    let relative = bucketed_bias(geometry.tokens, geometry.tokens, weights.relative_values)
        .map_err(|error| invalid(format!("relative bias: {error}")))?;
    let padding = padding_mask(valid);
    let bias_area = area(geometry.tokens, geometry.tokens, "bias")?;
    let mut bias = Vec::with_capacity(area(geometry.query_heads, bias_area, "bias")?);
    for _ in 0..geometry.query_heads {
        let composed = compose_additive_mask(&relative, &padding)
            .map_err(|error| invalid(format!("bias composition: {error}")))?;
        bias.extend_from_slice(&composed);
    }

    let kv_dim = area(geometry.kv_heads, geometry.head_dim, "kv width")?;
    let query_dim = area(geometry.query_heads, geometry.head_dim, "query width")?;
    let ffn = area(geometry.dim, geometry.ffn_dim, "ffn up")?;
    let down = area(geometry.ffn_dim, geometry.dim, "ffn down")?;
    let matrix = area(geometry.dim, geometry.dim, "projection")?;
    for layer in layers {
        require_len(layer.q.len(), matrix, "q")?;
        require_len(layer.k.len(), area(geometry.dim, kv_dim, "k")?, "k")?;
        require_len(layer.v.len(), area(geometry.dim, kv_dim, "v")?, "v")?;
        require_len(layer.out.len(), matrix, "out")?;
        require_len(layer.up.len(), ffn, "up")?;
        require_len(layer.down.len(), down, "down")?;
        require_len(layer.norm_gain.len(), geometry.dim, "norm_gain")?;
        for (field, values) in [
            ("q", layer.q),
            ("k", layer.k),
            ("v", layer.v),
            ("out", layer.out),
            ("up", layer.up),
            ("down", layer.down),
            ("norm_gain", layer.norm_gain),
        ] {
            require_finite(values, field)?;
        }

        let mut normalized = vec![0.0_f32; rows.len()];
        rms_norm(
            &rows,
            &mut normalized,
            geometry.tokens,
            geometry.dim,
            layer.norm_gain,
            geometry.eps,
        )
        .map_err(|error| invalid(format!("rms_norm: {error}")))?;
        let attended = attend(&normalized, layer, &geometry, &bias, device)?;
        let projected = matmul(
            &attended,
            layer.out,
            geometry.tokens,
            query_dim,
            geometry.dim,
            "out",
            device,
        )?;
        for (row, value) in projected.iter().enumerate() {
            rows[row] += value;
        }

        let mut normalized = vec![0.0_f32; rows.len()];
        rms_norm(
            &rows,
            &mut normalized,
            geometry.tokens,
            geometry.dim,
            layer.norm_gain,
            geometry.eps,
        )
        .map_err(|error| invalid(format!("rms_norm: {error}")))?;
        let expanded = matmul(
            &normalized,
            layer.up,
            geometry.tokens,
            geometry.dim,
            geometry.ffn_dim,
            "up",
            device,
        )?;
        let activated: Vec<f32> = expanded.iter().map(|&value| gelu(value)).collect();
        let contracted = matmul(
            &activated,
            layer.down,
            geometry.tokens,
            geometry.ffn_dim,
            geometry.dim,
            "down",
            device,
        )?;
        for (row, value) in contracted.iter().enumerate() {
            rows[row] += value;
        }
        require_finite(&rows, "layer output")?;
    }

    let mut pooled = pool_rows(&rows, geometry.tokens, geometry.dim, valid, mode)
        .map_err(|error| invalid(format!("pool: {error}")))?;
    l2_normalize(&mut pooled).map_err(|error| invalid(format!("normalize: {error}")))?;
    Ok(pooled)
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::device::VulkanDevice;
    use std::sync::Arc;

    fn pipeline() -> Option<MatMul> {
        match VulkanDevice::headless() {
            Ok(device) => Some(MatMul::new(Arc::new(device)).expect("matmul pipeline")),
            Err(
                crate::VkError::Loader(_)
                | crate::VkError::NoDevices
                | crate::VkError::NoComputeQueue,
            ) => {
                eprintln!("skipping: no usable Vulkan environment");
                None
            }
            Err(error) => panic!("vulkan api failed: {error:?}"),
        }
    }

    fn pattern(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|index| (((index + seed) % 7) as f32 - 3.0) * 0.125)
            .collect()
    }

    #[test]
    fn text_tower_gpu_twin_matches_cpu() {
        let Some(matmul) = pipeline() else { return };
        let geometry = TextTowerGeometry {
            vocab: 5,
            tokens: 2,
            dim: 4,
            ffn_dim: 6,
            query_heads: 2,
            kv_heads: 1,
            head_dim: 2,
            layers: 1,
            buckets: 3,
            eps: 1.0e-6,
        };
        let embedding = pattern(geometry.vocab * geometry.dim, 1);
        let relative_values = pattern(geometry.buckets, 2);
        let weights = TextTowerWeights {
            embedding: &embedding,
            relative_values: &relative_values,
        };
        let (q, k, v, out, up, down, norm_gain) = (
            pattern(geometry.dim * geometry.dim, 3),
            pattern(geometry.dim * geometry.kv_heads * geometry.head_dim, 4),
            pattern(geometry.dim * geometry.kv_heads * geometry.head_dim, 5),
            pattern(geometry.dim * geometry.dim, 6),
            pattern(geometry.dim * geometry.ffn_dim, 7),
            pattern(geometry.ffn_dim * geometry.dim, 8),
            pattern(geometry.dim, 9),
        );
        let layers = [TextLayerWeights {
            q: &q,
            k: &k,
            v: &v,
            out: &out,
            up: &up,
            down: &down,
            norm_gain: &norm_gain,
        }];
        let token_ids = [1, 3];
        let valid = [true, true];
        let expected = run_text_tower(
            &token_ids,
            geometry,
            TextFamily::T5Flexible,
            TextDtype::F32,
            &weights,
            &layers,
            &valid,
            PoolMode::Mean,
        )
        .expect("cpu");
        let actual = run_text_tower_gpu(
            &token_ids,
            geometry,
            TextFamily::T5Flexible,
            TextDtype::F32,
            &weights,
            &layers,
            &valid,
            PoolMode::Mean,
            &matmul,
        )
        .expect("gpu");
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1.0e-4,
                "index {index}: {actual} vs {expected}"
            );
        }
    }
}
