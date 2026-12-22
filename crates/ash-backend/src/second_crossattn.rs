//! Second cross-attention growth level (`G2`) of the reduced SD 1.5 `UNet`.
//!
//! Exactly one level lands on top of the reduced topology: the mid block's
//! second cross-attention layer (`middle_block.1.transformer_blocks.1.attn2`,
//! the same resolution and the same tensor layout as the landed first
//! cross-attention) and its mirror up-projection
//! (`output_blocks.5.1.transformer_blocks.2.attn2.to_out.0`, a per-token
//! linear at the same resolution on the way up). No resnet, skip
//! concatenation or further attention layer is added; that is the next level.
//!
//! This is the CPU reference of the level. `unet_real` executes the reduced
//! topology on Vulkan; the level's plan, stored tensors and CPU executor live
//! here so the per-tensor golden harness (`tests/second_crossattn.rs`) can
//! gate it before the graph executor takes it over. Weights are
//! caller-supplied: nothing is bundled, synthesised outside tests or
//! downloaded.

// ponytail: synthetic fixtures take an exact 24-bit splitmix64 draw.
#![allow(clippy::cast_precision_loss)]

use crate::VkError;
use crate::unet_real::blocks::{BlockCursor, BlockShape, BlockTap, PlanBlock};

/// Channel width of the SD 1.5 mid block.
pub const TIME_CHANNELS: usize = 1280;
/// Context channel width of the SD 1.5 text embedding.
pub const CONTEXT_DIM: usize = 768;
/// Context tokens of the SD 1.5 tokenizer.
pub const CONTEXT_ROWS: usize = 77;
/// Cross-attention heads of the SD 1.5 `UNet`.
pub const CROSS_HEADS: usize = 8;
/// Number of stored tensors of the level.
pub const TENSOR_COUNT: usize = 8;

/// Blocks of this level in execution order, in the block-golden vocabulary:
/// the mid resolution is `channels * (side / 8)^2` elements.
pub const SECOND_CROSSATTN_BLOCKS: &[PlanBlock] = &[
    PlanBlock {
        name: "middle_block.1.transformer_blocks.1.attn2",
        shape: BlockShape::Spatial {
            channels: TIME_CHANNELS,
            down: 8,
        },
    },
    PlanBlock {
        name: "output_blocks.5.1.transformer_blocks.2.attn2.to_out.0",
        shape: BlockShape::Spatial {
            channels: TIME_CHANNELS,
            down: 8,
        },
    },
];

/// Golden key and checkpoint key (under `model.diffusion_model.`) of every
/// stored tensor, in golden order. The `down.bq`/`down.bkv` checkpoint keys
/// are empty: real SD1.5 `attn2.to_q`/`to_k`/`to_v` are bias-less, so those
/// stored biases are zeros (`sd15_keys::load_optional_bias`), not required
/// checkpoint tensors. Only `to_out.0` biases are required.
pub const TENSORS: [(&str, &str); TENSOR_COUNT] = [
    (
        "down.wq",
        "middle_block.1.transformer_blocks.1.attn2.to_q.weight",
    ),
    // No checkpoint tensor: absent in real SD1.5 (zeros).
    ("down.bq", ""),
    (
        "down.wkv",
        "middle_block.1.transformer_blocks.1.attn2.{to_k,to_v}.weight",
    ),
    // No checkpoint tensor: absent in real SD1.5 (zeros).
    ("down.bkv", ""),
    (
        "down.wo",
        "middle_block.1.transformer_blocks.1.attn2.to_out.0.weight",
    ),
    (
        "down.bo",
        "middle_block.1.transformer_blocks.1.attn2.to_out.0.bias",
    ),
    (
        "up.weight",
        "output_blocks.5.1.transformer_blocks.2.attn2.to_out.0.weight",
    ),
    (
        "up.bias",
        "output_blocks.5.1.transformer_blocks.2.attn2.to_out.0.bias",
    ),
];

/// Widths of one cross-attention site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct G2Geometry {
    /// Query and output channel width `dim`.
    pub dim: usize,
    /// Context channel width of the `K`/`V` projection.
    pub context_dim: usize,
    /// Context tokens (`K`/`V` rows).
    pub context_rows: usize,
    /// Parallel heads; `dim` must be divisible by it.
    pub heads: usize,
}

/// The SD 1.5 mid-block cross-attention geometry.
pub const SD15_MID: G2Geometry = G2Geometry {
    dim: TIME_CHANNELS,
    context_dim: CONTEXT_DIM,
    context_rows: CONTEXT_ROWS,
    heads: CROSS_HEADS,
};

/// The landed `CrossWeights` layout. `wq` and `wo` are in `MatMul` order
/// `[in, out]`; `wkv` is the fused `[2·dim, context_dim]` with the `K` rows
/// then the `V` rows, and `bkv` follows the same `K`-then-`V` order.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossWeights {
    /// `[dim, dim]` `to_q` in `MatMul` order.
    pub wq: Vec<f32>,
    /// `[dim]` `to_q.bias`; absent in real SD1.5 checkpoints (zeros).
    pub bq: Vec<f32>,
    /// `[2·dim, context_dim]` `to_k` rows then `to_v` rows.
    pub wkv: Vec<f32>,
    /// `[2·dim]` `to_k.bias` then `to_v.bias`; absent in real SD1.5 (zeros).
    pub bkv: Vec<f32>,
    /// `[dim, dim]` `to_out.0` in `MatMul` order.
    pub wo: Vec<f32>,
    /// `[dim]` `to_out.0.bias`.
    pub bo: Vec<f32>,
}

/// The mirror up-projection: a per-token linear in `MatMul` order `[in, out]`.
#[derive(Debug, Clone, PartialEq)]
pub struct UpProjection {
    /// `[dim, dim]` weight.
    pub weight: Vec<f32>,
    /// `[dim]` bias.
    pub bias: Vec<f32>,
}

/// Both members of the level.
#[derive(Debug, Clone, PartialEq)]
pub struct SecondCrossWeights {
    /// Down-site second cross-attention.
    pub down: CrossWeights,
    /// Up-site mirror projection.
    pub up: UpProjection,
}

fn invalid(field: &str, detail: impl std::fmt::Display) -> VkError {
    VkError::Device(format!("second_crossattn: {field} {detail}"))
}

fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(
            field,
            format!("length {actual} must be {expected}"),
        ))
    }
}

fn require_finite(values: &[f32], field: &str) -> Result<(), VkError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid(field, "must be finite"))
    }
}

/// Element count of stored tensor `index` at `geometry`.
fn tensor_len(index: usize, geometry: G2Geometry) -> usize {
    let dim = geometry.dim;
    match index {
        2 => 2 * dim * geometry.context_dim,
        3 => 2 * dim,
        1 | 5 | 7 => dim,
        _ => dim * dim,
    }
}

/// One splitmix64 step as an exact `f32` in `[-1, 1)`: the top 24 bits over
/// `2^23`, minus one.
fn next_f32(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 40) as f32 / 8_388_608.0 - 1.0
}

impl CrossWeights {
    fn validate(&self, geometry: G2Geometry) -> Result<(), VkError> {
        let dim = geometry.dim;
        for (index, values) in [&self.wq, &self.bq, &self.wkv, &self.bkv, &self.wo, &self.bo]
            .into_iter()
            .enumerate()
        {
            let (key, _) = TENSORS[index];
            require_len(values.len(), tensor_len(index, geometry), key)?;
            require_finite(values, key)?;
        }
        if dim == 0 || geometry.context_dim == 0 {
            return Err(invalid("geometry", "widths must be non-zero"));
        }
        if geometry.heads == 0 || !dim.is_multiple_of(geometry.heads) {
            return Err(invalid("heads", "must be non-zero and divide dim"));
        }
        Ok(())
    }
}

impl UpProjection {
    fn validate(&self, dim: usize) -> Result<(), VkError> {
        if dim == 0 {
            return Err(invalid("geometry", "widths must be non-zero"));
        }
        require_len(self.weight.len(), dim * dim, "up.weight")?;
        require_len(self.bias.len(), dim, "up.bias")?;
        require_finite(&self.weight, "up.weight")?;
        require_finite(&self.bias, "up.bias")
    }
}

impl SecondCrossWeights {
    /// Stored tensors with their golden keys, in golden order.
    pub fn tensors(&self) -> [(&'static str, &[f32]); TENSOR_COUNT] {
        [
            (TENSORS[0].0, &self.down.wq),
            (TENSORS[1].0, &self.down.bq),
            (TENSORS[2].0, &self.down.wkv),
            (TENSORS[3].0, &self.down.bkv),
            (TENSORS[4].0, &self.down.wo),
            (TENSORS[5].0, &self.down.bo),
            (TENSORS[6].0, &self.up.weight),
            (TENSORS[7].0, &self.up.bias),
        ]
    }

    /// Shape and finiteness of every stored tensor by golden key, plus the
    /// geometry widths and the head split.
    pub fn validate(&self, geometry: G2Geometry) -> Result<(), VkError> {
        if geometry.dim == 0 {
            return Err(invalid("geometry", "widths must be non-zero"));
        }
        self.down.validate(geometry)?;
        self.up.validate(geometry.dim)
    }

    /// Deterministic synthetic tensors for the golden harness: one splitmix64
    /// stream over the stored tensors in golden order, values in `[-1, 1)`.
    pub fn synthetic(seed: u64, geometry: G2Geometry) -> Self {
        let mut seed = seed;
        let mut tensor = |index: usize| -> Vec<f32> {
            (0..tensor_len(index, geometry))
                .map(|_| next_f32(&mut seed))
                .collect()
        };
        Self {
            down: CrossWeights {
                wq: tensor(0),
                bq: tensor(1),
                wkv: tensor(2),
                bkv: tensor(3),
                wo: tensor(4),
                bo: tensor(5),
            },
            up: UpProjection {
                weight: tensor(6),
                bias: tensor(7),
            },
        }
    }
}

/// `rows · weight + bias` with `rows` `[n, inner]` and `weight` in `MatMul`
/// order `[inner, cols]`.
fn project(rows: &[f32], weight: &[f32], bias: &[f32], inner: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows.len() / inner * cols];
    for (row, source) in rows.chunks_exact(inner).enumerate() {
        for (column, slot) in out[row * cols..(row + 1) * cols].iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            for (index, value) in source.iter().enumerate() {
                sum += value * weight[index * cols + column];
            }
            *slot = sum + bias[column];
        }
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn softmax(scores: &mut [f32]) -> Result<(), VkError> {
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !peak.is_finite() {
        return Err(invalid("scores", "must be finite"));
    }
    let mut total = 0.0_f32;
    for score in scores.iter_mut() {
        *score = (*score - peak).exp();
        total += *score;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(invalid("scores", "softmax denominator invalid"));
    }
    for score in scores.iter_mut() {
        *score /= total;
    }
    Ok(())
}

/// CPU reference of the landed `CrossAttention::run_with_bias`:
/// `hidden + to_out(softmax(Q·Kᵀ / √head_dim) · V)` over `hidden`
/// `[tokens, dim]` and `context` `[context_rows, context_dim]`.
// One attention site in dataflow order; the shapes are explicit.
#[allow(clippy::too_many_lines)]
pub fn second_cross_attention(
    hidden: &[f32],
    context: &[f32],
    weights: &CrossWeights,
    geometry: G2Geometry,
) -> Result<Vec<f32>, VkError> {
    weights.validate(geometry)?;
    let dim = geometry.dim;
    let (rows, context_dim) = (geometry.context_rows, geometry.context_dim);
    if hidden.is_empty() || !hidden.len().is_multiple_of(dim) {
        return Err(invalid(
            "hidden",
            format!("length must be a non-zero multiple of {dim}"),
        ));
    }
    require_len(context.len(), rows * context_dim, "context")?;
    require_finite(hidden, "hidden")?;
    require_finite(context, "context")?;

    let head_dim = dim / geometry.heads;
    let tokens = hidden.len() / dim;
    let query = project(hidden, &weights.wq, &weights.bq, dim, dim);
    let split = dim * context_dim;
    let key = project(
        context,
        &weights.wkv[..split],
        &weights.bkv[..dim],
        context_dim,
        dim,
    );
    let value = project(
        context,
        &weights.wkv[split..],
        &weights.bkv[dim..],
        context_dim,
        dim,
    );
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attended = vec![0.0_f32; tokens * dim];
    let mut scores = vec![0.0_f32; rows];
    for token in 0..tokens {
        for head in 0..geometry.heads {
            let base = head * head_dim;
            for (row, score) in scores.iter_mut().enumerate() {
                *score = dot(
                    &query[token * dim + base..][..head_dim],
                    &key[row * dim + base..][..head_dim],
                ) * scale;
            }
            softmax(&mut scores)?;
            for (offset, slot) in attended[token * dim + base..][..head_dim]
                .iter_mut()
                .enumerate()
            {
                *slot = scores
                    .iter()
                    .enumerate()
                    .map(|(row, &probability)| probability * value[row * dim + base + offset])
                    .sum();
            }
        }
    }
    let projected = project(&attended, &weights.wo, &weights.bo, dim, dim);
    Ok(hidden
        .iter()
        .zip(projected)
        .map(|(&residual, value)| residual + value)
        .collect())
}

/// The mirror up-projection: `hidden · weight + bias` per token over `hidden`
/// `[tokens, dim]`.
pub fn mirror_up_projection(
    hidden: &[f32],
    weights: &UpProjection,
    dim: usize,
) -> Result<Vec<f32>, VkError> {
    weights.validate(dim)?;
    if hidden.is_empty() || !hidden.len().is_multiple_of(dim) {
        return Err(invalid(
            "hidden",
            format!("length must be a non-zero multiple of {dim}"),
        ));
    }
    require_finite(hidden, "hidden")?;
    Ok(project(hidden, &weights.weight, &weights.bias, dim, dim))
}

/// Execute the level on the CPU reference and report its two block outputs in
/// [`SECOND_CROSSATTN_BLOCKS`] order: the second cross-attention over
/// `hidden`, then the mirror up-projection over its output.
pub fn run_level(
    hidden: &[f32],
    context: &[f32],
    weights: &SecondCrossWeights,
    geometry: G2Geometry,
    tap: BlockTap<'_>,
) -> Result<Vec<f32>, VkError> {
    weights.validate(geometry)?;
    let mut cursor = BlockCursor::new(SECOND_CROSSATTN_BLOCKS, tap);
    let attended = second_cross_attention(hidden, context, &weights.down, geometry)?;
    cursor.record(&attended)?;
    let projected = mirror_up_projection(&attended, &weights.up, geometry.dim)?;
    cursor.record(&projected)?;
    cursor.finish()?;
    Ok(projected)
}
