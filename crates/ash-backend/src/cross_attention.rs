//! Fused `to_qkv`/`to_kv` projections plus cross-attention for SD `UNet` blocks.
//!
//! Diffusers stores these weights `[out_features, in_features]`; the shared
//! `MatMul` wants `[in, out]`, so a transpose pass converts them before dispatch.
//! ponytail: host-side head split/concat, no attention mask, no scaling override.

use crate::{
    VkError,
    attention::{Attention, AttentionShape},
    compute::ElementwiseAdd,
    device::VulkanDevice,
    matmul::MatMul,
    transpose::Transpose,
};
use std::sync::Arc;

/// One fused `[3·dim, dim]` projection split into row-major Q/K/V matrices.
pub struct FusedQkv {
    reorder: Transpose,
    project: MatMul,
    add: ElementwiseAdd,
}

impl FusedQkv {
    /// Compile the transpose and projection pipelines.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            reorder: Transpose::new(Arc::clone(&device))?,
            project: MatMul::new(Arc::clone(&device))?,
            add: ElementwiseAdd::new(device)?,
        })
    }

    /// Apply a `[parts·out_dim, in_dim]` weight and split into `parts` outputs.
    #[allow(clippy::too_many_arguments)] // kernel signature: input/weight/bias + shape
    pub fn run_with_bias(
        &self,
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
        parts: usize,
    ) -> Result<Vec<Vec<f32>>, VkError> {
        if parts == 0 {
            return Err(VkError::Device("fused qkv: parts must be positive".into()));
        }
        let weight_len = in_dim
            .checked_mul(out_dim)
            .and_then(|per| per.checked_mul(parts))
            .ok_or_else(|| VkError::Device("fused qkv: weight length overflow".into()))?;
        if weight.len() != weight_len {
            return Err(VkError::Device(
                "fused qkv: weight must be [parts*out_dim, in_dim]".into(),
            ));
        }
        let reordered = self.reorder.run(weight, parts * out_dim, in_dim)?;
        let projected = self
            .project
            .run(input, &reordered, rows, in_dim, out_dim * parts)?;
        let projected = match bias {
            Some(bias) if !bias.is_empty() => self.add.run_broadcast(&projected, bias)?,
            _ => projected,
        };
        let plane = out_dim
            .checked_mul(parts)
            .ok_or_else(|| VkError::Device("fused qkv: output overflow".into()))?;
        let mut split = vec![Vec::with_capacity(rows * out_dim); parts];
        for row in projected.chunks(plane) {
            for (index, part) in split.iter_mut().enumerate() {
                let start = index * out_dim;
                part.extend_from_slice(&row[start..start + out_dim]);
            }
        }
        Ok(split)
    }

    /// Apply a `[parts·out_dim, in_dim]` weight and split into `parts` outputs.
    pub fn run(
        &self,
        input: &[f32],
        weight: &[f32],
        rows: usize,
        in_dim: usize,
        out_dim: usize,
        parts: usize,
    ) -> Result<Vec<Vec<f32>>, VkError> {
        self.run_with_bias(input, weight, None, rows, in_dim, out_dim, parts)
    }
}

/// Weights for one cross-attention block.
pub struct CrossAttentionWeights<'a> {
    /// `[dim, dim]` hidden-state query projection (diffusers `to_q`).
    pub wq: &'a [f32],
    /// `[2·dim, dim]` fused context key/value projection (`to_kv`).
    pub wkv: &'a [f32],
    /// `[dim, dim]` attention output projection (`to_out.0`).
    pub wo: &'a [f32],
}

/// Optional linear biases for one cross-attention block.
#[derive(Clone, Copy, Default)]
pub struct CrossAttentionBias<'a> {
    /// Query projection bias `[dim]`.
    pub bq: Option<&'a [f32]>,
    /// Fused key/value bias `[2·dim]`, key rows then value rows.
    pub bkv: Option<&'a [f32]>,
    /// Output projection bias `[dim]`.
    pub bo: Option<&'a [f32]>,
}

/// Row counts and channel widths for one cross-attention block.
#[derive(Debug, Clone, Copy)]
pub struct CrossAttentionShape {
    /// Hidden-state tokens (query rows).
    pub query_rows: usize,
    /// Context tokens (key/value rows).
    pub context_rows: usize,
    /// Query/output channel width.
    pub dim: usize,
    /// Context (key/value) channel width; differs from `dim` in SD 1.5.
    pub context_dim: usize,
    /// Parallel attention heads; `dim` must be divisible by this.
    pub heads: usize,
}

/// `Attention(W_q·hidden, W_kv·context)` plus output projection and residual.
pub struct CrossAttention {
    query: MatMul,
    kv: FusedQkv,
    transpose: Transpose,
    attention: Attention,
    output: MatMul,
    add: ElementwiseAdd,
}

impl CrossAttention {
    /// Compile the six pipelines used by one block.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            query: MatMul::new(Arc::clone(&device))?,
            kv: FusedQkv::new(Arc::clone(&device))?,
            transpose: Transpose::new(Arc::clone(&device))?,
            attention: Attention::new(Arc::clone(&device))?,
            output: MatMul::new(Arc::clone(&device))?,
            add: ElementwiseAdd::new(device)?,
        })
    }

    /// Run cross-attention with optional projection biases.
    pub fn run_with_bias(
        &self,
        hidden: &[f32],
        context: &[f32],
        weights: &CrossAttentionWeights<'_>,
        bias: &CrossAttentionBias<'_>,
        shape: CrossAttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        if shape.heads == 0 || !shape.dim.is_multiple_of(shape.heads) {
            return Err(VkError::Device(
                "cross attention: heads must be positive and divide dim".into(),
            ));
        }
        let head_dim = shape.dim / shape.heads;
        let mut q = self
            .query
            .run(hidden, weights.wq, shape.query_rows, shape.dim, shape.dim)?;
        if let Some(extra) = bias.bq {
            q = self.add.run_broadcast(&q, extra)?;
        }
        let mut kv = self.kv.run_with_bias(
            context,
            weights.wkv,
            bias.bkv,
            shape.context_rows,
            shape.context_dim,
            shape.dim,
            2,
        )?;
        if kv.len() != 2 {
            return Err(VkError::Device("cross attention: expected K and V".into()));
        }
        let value = kv.pop().expect("two parts");
        let key = kv.pop().expect("two parts");
        let k_t = self.transpose.run(&key, shape.context_rows, shape.dim)?;
        let attended = self.attention.run(
            &q,
            &k_t,
            &value,
            AttentionShape {
                seq_q: shape.query_rows,
                seq_k: shape.context_rows,
                head_dim,
                value_dim: head_dim,
                heads: shape.heads,
            },
        )?;
        let mut projected = self.output.run(
            &attended,
            weights.wo,
            shape.query_rows,
            shape.dim,
            shape.dim,
        )?;
        if let Some(extra) = bias.bo {
            projected = self.add.run_broadcast(&projected, extra)?;
        }
        self.add.run(hidden, &projected)
    }

    /// Run cross-attention with caller-owned weights and context tokens.
    pub fn run(
        &self,
        hidden: &[f32],
        context: &[f32],
        weights: &CrossAttentionWeights<'_>,
        shape: CrossAttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        self.run_with_bias(
            hidden,
            context,
            weights,
            &CrossAttentionBias::default(),
            shape,
        )
    }
}

#[cfg(test)]
#[path = "cross_attention/tests.rs"]
mod tests;
