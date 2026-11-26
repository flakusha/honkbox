//! Prompt IDs → token/position embeddings → stacked encoder blocks.
//!
//! ponytail: no padding mask — every token is causal, so each query attends
//! only to itself and earlier tokens. The final layer norm is shared by all
//! token states, including the pooled EOS view.

use crate::{
    VkError,
    device::VulkanDevice,
    embedding::TextEncoder,
    norm::LayerNorm,
    transformer::{TransformerBias, TransformerBlock, TransformerWeights},
};
use std::sync::Arc;

/// Caller-supplied weights for the embedding tables and every encoder layer.
pub struct ClipTextEncoderWeights<'a> {
    /// `[vocab, dim]` token embedding table.
    pub token_table: &'a [f32],
    /// `[tokens, dim]` positional embedding table.
    pub position_table: &'a [f32],
    /// One entry per instantiated block, in execution order.
    pub layers: Vec<TransformerWeights<'a>>,
    /// Optional linear biases, one entry per block.
    pub biases: Vec<TransformerBias<'a>>,
    /// MLP expansion width shared by every block.
    pub ffn_hidden: usize,
    /// Final layer-norm gain `[dim]` applied to every token state.
    pub final_norm_gamma: &'a [f32],
    /// Final layer-norm bias `[dim]` applied to every token state.
    pub final_norm_beta: &'a [f32],
    /// Final layer-norm epsilon.
    pub final_norm_eps: f32,
}

/// Pooling selector for the EOS conditioning view.
///
/// The final layer norm now lives on [`ClipTextEncoderWeights`] and is applied
/// to every token; the affine fields stay for caller compatibility.
///
/// ponytail: no `text_projection` field — pruned SD 1.5 checkpoints omit it,
/// and the hidden width already matches the `UNet` cross-attention width. Add a
/// projection when a checkpoint family actually ships one.
pub struct ClipPooling<'a> {
    /// Final layer-norm gain `[dim]`.
    pub gamma: &'a [f32],
    /// Final layer-norm bias `[dim]`.
    pub beta: &'a [f32],
    /// Layer-norm epsilon.
    pub eps: f32,
    /// End-of-text token id (`49407` in the SD 1.5 CLIP tokenizer).
    pub eos: u32,
}

/// A fixed-depth stack over the shared embedding and transformer kernels.
pub struct ClipTextEncoder {
    embedding: TextEncoder,
    blocks: Vec<TransformerBlock>,
    final_norm: LayerNorm,
}

impl ClipTextEncoder {
    /// Instantiate `layers` blocks plus the embedding gather/add pipelines.
    pub fn new(device: Arc<VulkanDevice>, layers: usize, heads: usize) -> Result<Self, VkError> {
        if heads == 0 {
            return Err(VkError::Device(
                "clip encoder: heads must be positive".into(),
            ));
        }
        let mut blocks = Vec::with_capacity(layers);
        for _ in 0..layers {
            blocks.push(TransformerBlock::new(Arc::clone(&device), heads)?);
        }
        Ok(Self {
            embedding: TextEncoder::new(Arc::clone(&device))?,
            blocks,
            final_norm: LayerNorm::new(device)?,
        })
    }

    /// Run the stack with optional per-layer linear biases.
    pub fn run_with_bias(
        &self,
        ids: &[u32],
        weights: &ClipTextEncoderWeights<'_>,
        vocab: usize,
        dim: usize,
    ) -> Result<Vec<f32>, VkError> {
        if weights.layers.len() != self.blocks.len() {
            return Err(VkError::Device(format!(
                "clip text encoder: expected {} layer weight sets, got {}",
                self.blocks.len(),
                weights.layers.len()
            )));
        }
        if weights.biases.len() != self.blocks.len() {
            return Err(VkError::Device(format!(
                "clip text encoder: expected {} bias sets, got {}",
                self.blocks.len(),
                weights.biases.len()
            )));
        }
        let seq = ids.len();
        let mask_len = seq
            .checked_mul(seq)
            .ok_or_else(|| VkError::Device("clip encoder: sequence too long".into()))?;
        let mut mask = vec![0.0_f32; mask_len];
        for query in 0..seq {
            for key in query + 1..seq {
                mask[query * seq + key] = f32::NEG_INFINITY;
            }
        }
        let mut hidden =
            self.embedding
                .encode(ids, weights.token_table, weights.position_table, vocab, dim)?;
        for (block, (layer, bias)) in self
            .blocks
            .iter()
            .zip(weights.layers.iter().zip(weights.biases.iter()))
        {
            hidden = block.run_with_bias_masked(
                &hidden,
                layer,
                bias,
                Some(&mask),
                seq,
                dim,
                weights.ffn_hidden,
            )?;
        }
        self.final_norm.run(
            &hidden,
            seq,
            dim,
            weights.final_norm_gamma,
            weights.final_norm_beta,
            weights.final_norm_eps,
        )
    }

    /// Run the stack over `ids`, returning `tokens × dim` hidden states.
    pub fn run(
        &self,
        ids: &[u32],
        weights: &ClipTextEncoderWeights<'_>,
        vocab: usize,
        dim: usize,
    ) -> Result<Vec<f32>, VkError> {
        let biases = vec![TransformerBias::default(); self.blocks.len()];
        let weights = ClipTextEncoderWeights {
            token_table: weights.token_table,
            position_table: weights.position_table,
            layers: weights.layers.clone(),
            biases,
            ffn_hidden: weights.ffn_hidden,
            final_norm_gamma: weights.final_norm_gamma,
            final_norm_beta: weights.final_norm_beta,
            final_norm_eps: weights.final_norm_eps,
        };
        self.run_with_bias(ids, &weights, vocab, dim)
    }

    /// Return the first EOS token from the already-normalized context.
    pub fn run_pooled(
        &self,
        ids: &[u32],
        weights: &ClipTextEncoderWeights<'_>,
        vocab: usize,
        dim: usize,
        pooling: &ClipPooling<'_>,
    ) -> Result<Vec<f32>, VkError> {
        if ids.is_empty() {
            return Err(VkError::Device("clip pooling: empty token sequence".into()));
        }
        let hidden = self.run_with_bias(ids, weights, vocab, dim)?;
        let eos = ids
            .iter()
            .position(|&id| id == pooling.eos)
            .unwrap_or(ids.len() - 1);
        let row = &hidden[eos * dim..(eos + 1) * dim];
        Ok(row.to_vec())
    }
}

#[cfg(test)]
#[path = "text_encoder/tests.rs"]
mod tests;
