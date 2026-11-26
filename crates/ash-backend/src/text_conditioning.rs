//! Encoder hidden states → separate conditional/unconditional token states.
//!
//! Cross-attention consumes `tokens × dim` states; the two prompt towers stay
//! distinct so the sampler can guide each `UNet` epsilon prediction instead of
//! blending embeddings. No EOS projection head: add one when a checkpoint's
//! text tower requires it.

use crate::{
    VkError,
    conditioning::TextConditioning,
    device::VulkanDevice,
    text_encoder::{ClipPooling, ClipTextEncoder, ClipTextEncoderWeights},
};
use std::sync::Arc;

/// Positive/negative text towers; both token-state sets stay separate.
pub struct TextConditioner {
    encoder: ClipTextEncoder,
}

impl TextConditioner {
    /// `layers` encoder blocks with `heads` attention heads.
    pub fn new(device: Arc<VulkanDevice>, layers: usize, heads: usize) -> Result<Self, VkError> {
        Ok(Self {
            encoder: ClipTextEncoder::new(device, layers, heads)?,
        })
    }

    /// Encode positive and negative token ID sequences without blending them.
    ///
    /// Tokenization stays with the caller so this module never touches asset
    /// files or mixes `io::Error` into the Vulkan error path.
    pub fn condition(
        &self,
        positive_ids: &[u32],
        negative_ids: &[u32],
        weights: &ClipTextEncoderWeights<'_>,
        vocab: usize,
        dim: usize,
    ) -> Result<TextConditioning, VkError> {
        let positive = self
            .encoder
            .run_with_bias(positive_ids, weights, vocab, dim)?;
        let negative = self
            .encoder
            .run_with_bias(negative_ids, weights, vocab, dim)?;
        let tokens = positive_ids.len();
        TextConditioning::new(positive, negative, tokens, dim)
    }

    /// Encode and pool the EOS hidden state for both prompts, unblended.
    pub fn condition_pooled(
        &self,
        positive_ids: &[u32],
        negative_ids: &[u32],
        weights: &ClipTextEncoderWeights<'_>,
        vocab: usize,
        dim: usize,
        pooling: &ClipPooling<'_>,
    ) -> Result<TextConditioning, VkError> {
        let positive = self
            .encoder
            .run_pooled(positive_ids, weights, vocab, dim, pooling)?;
        let negative = self
            .encoder
            .run_pooled(negative_ids, weights, vocab, dim, pooling)?;
        TextConditioning::new(positive, negative, 1, dim)
    }
}

#[cfg(test)]
#[path = "text_conditioning/tests.rs"]
mod tests;
