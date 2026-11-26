//! Multi-head transformer encoder block composed from shared Vulkan kernels.
//!
//! ponytail: split/concat runs on the host; no dedicated shader until a
//! profiled real checkpoint shows the copies dominate.

use crate::{
    VkError,
    attention::{Attention, AttentionShape},
    compute::ElementwiseAdd,
    device::VulkanDevice,
    matmul::MatMul,
    mlp::{Activation, FeedForward},
    norm::LayerNorm,
    transpose::Transpose,
};
use std::sync::Arc;

/// All caller-supplied weights and norm parameters for one encoder block.
#[derive(Clone, Copy)]
pub struct TransformerWeights<'a> {
    /// `[dim, dim]` query projection.
    pub wq: &'a [f32],
    /// `[dim, dim]` key projection.
    pub wk: &'a [f32],
    /// `[dim, dim]` value projection.
    pub wv: &'a [f32],
    /// `[dim, dim]` attention output projection.
    pub wo: &'a [f32],
    /// `[dim, hidden]` MLP expansion.
    pub w1: &'a [f32],
    /// `[hidden, dim]` MLP contraction.
    pub w2: &'a [f32],
    /// Pre-attention layer-norm gain.
    pub norm1_gamma: &'a [f32],
    /// Pre-attention layer-norm bias.
    pub norm1_beta: &'a [f32],
    /// Pre-MLP layer-norm gain.
    pub norm2_gamma: &'a [f32],
    /// Pre-MLP layer-norm bias.
    pub norm2_beta: &'a [f32],
    /// Layer-norm epsilon.
    pub eps: f32,
}

/// Optional linear biases for one encoder block. Empty means "no bias".
#[derive(Clone, Copy, Default)]
pub struct TransformerBias<'a> {
    /// Query projection bias `[dim]`.
    pub bq: Option<&'a [f32]>,
    /// Key projection bias `[dim]`.
    pub bk: Option<&'a [f32]>,
    /// Value projection bias `[dim]`.
    pub bv: Option<&'a [f32]>,
    /// Attention output projection bias `[dim]`.
    pub bo: Option<&'a [f32]>,
    /// MLP expansion bias `[hidden]`.
    pub b1: Option<&'a [f32]>,
    /// MLP contraction bias `[dim]`.
    pub b2: Option<&'a [f32]>,
}

/// Pre-LN encoder block: norm → Q/K/V → attention → residual → norm → MLP → residual.
pub struct TransformerBlock {
    heads: usize,
    query: MatMul,
    key: MatMul,
    value: MatMul,
    transpose: Transpose,
    attention: Attention,
    output: MatMul,
    add: ElementwiseAdd,
    norm1: LayerNorm,
    feed_forward: FeedForward,
    norm2: LayerNorm,
}

impl TransformerBlock {
    /// Ten pipelines; weights stay with the caller and no assets are bundled.
    pub fn new(device: Arc<VulkanDevice>, heads: usize) -> Result<Self, VkError> {
        if heads == 0 {
            return Err(VkError::Device(
                "transformer: heads must be positive".into(),
            ));
        }
        Ok(Self {
            heads,
            query: MatMul::new(Arc::clone(&device))?,
            key: MatMul::new(Arc::clone(&device))?,
            value: MatMul::new(Arc::clone(&device))?,
            transpose: Transpose::new(Arc::clone(&device))?,
            attention: Attention::new(Arc::clone(&device))?,
            output: MatMul::new(Arc::clone(&device))?,
            add: ElementwiseAdd::new(Arc::clone(&device))?,
            norm1: LayerNorm::new(Arc::clone(&device))?,
            feed_forward: FeedForward::new(Arc::clone(&device))?,
            norm2: LayerNorm::new(device)?,
        })
    }

    /// Run one encoder block over `seq × dim` row-major tokens with biases.
    pub fn run_with_bias(
        &self,
        input: &[f32],
        weights: &TransformerWeights<'_>,
        bias: &TransformerBias<'_>,
        seq: usize,
        dim: usize,
        hidden: usize,
    ) -> Result<Vec<f32>, VkError> {
        self.run_with_bias_masked(input, weights, bias, None, seq, dim, hidden)
    }

    /// Run one block with an optional row-major `seq × seq` additive mask.
    // The additive mask is one optional seam; a wrapper struct would be more code.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_bias_masked(
        &self,
        input: &[f32],
        weights: &TransformerWeights<'_>,
        bias: &TransformerBias<'_>,
        mask: Option<&[f32]>,
        seq: usize,
        dim: usize,
        hidden: usize,
    ) -> Result<Vec<f32>, VkError> {
        if dim == 0 || !dim.is_multiple_of(self.heads) {
            return Err(VkError::Device(
                "transformer: dim must be positive and divisible by heads".into(),
            ));
        }
        let head_dim = dim / self.heads;
        let add_bias = |values: Vec<f32>, extra: Option<&[f32]>| -> Result<Vec<f32>, VkError> {
            match extra {
                Some(extra) if !extra.is_empty() => self.add.run_broadcast(&values, extra),
                _ => Ok(values),
            }
        };
        let h1 = self.norm1.run(
            input,
            seq,
            dim,
            weights.norm1_gamma,
            weights.norm1_beta,
            weights.eps,
        )?;
        let q = add_bias(self.query.run(&h1, weights.wq, seq, dim, dim)?, bias.bq)?;
        let k = add_bias(self.key.run(&h1, weights.wk, seq, dim, dim)?, bias.bk)?;
        let k_t = self.transpose.run(&k, seq, dim)?;
        let v = add_bias(self.value.run(&h1, weights.wv, seq, dim, dim)?, bias.bv)?;
        let attended = self.attention.run_masked(
            &q,
            &k_t,
            &v,
            AttentionShape {
                seq_q: seq,
                seq_k: seq,
                head_dim,
                value_dim: head_dim,
                heads: self.heads,
            },
            mask,
        )?;
        let projected = add_bias(
            self.output.run(&attended, weights.wo, seq, dim, dim)?,
            bias.bo,
        )?;
        let residual = self.add.run(input, &projected)?;
        let h2 = self.norm2.run(
            &residual,
            seq,
            dim,
            weights.norm2_gamma,
            weights.norm2_beta,
            weights.eps,
        )?;
        let fed = self.feed_forward.run_with_bias_activation(
            &h2,
            weights.w1,
            bias.b1.unwrap_or(&[]),
            weights.w2,
            bias.b2.unwrap_or(&[]),
            seq,
            dim,
            hidden,
            Activation::QuickGelu,
        )?;
        self.add.run(&residual, &fed)
    }

    /// Run one encoder block over `seq × dim` row-major tokens.
    pub fn run(
        &self,
        input: &[f32],
        weights: &TransformerWeights<'_>,
        seq: usize,
        dim: usize,
        hidden: usize,
    ) -> Result<Vec<f32>, VkError> {
        self.run_with_bias(
            input,
            weights,
            &TransformerBias::default(),
            seq,
            dim,
            hidden,
        )
    }
}

#[cfg(test)]
#[path = "transformer/tests.rs"]
mod tests;
