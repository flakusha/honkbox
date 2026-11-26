//! Diffusion `predict` stage: timestep embedding + text cross-attention.
//!
//! ponytail: one attention head per stage, no cross-attention mask. Context
//! tokens are caller-supplied and must already be in latent channels.

use crate::{
    checkpoint::CheckpointMap,
    cross_attention::{CrossAttention, CrossAttentionShape, CrossAttentionWeights},
    device::VulkanDevice,
    timestep::{TimestepEmbed, TimestepWeights},
    unet_attention::{UnetAttentionBlock, UnetAttentionShape, UnetAttentionWeights},
    unet_stack::{UnetStack, UnetStackBlockSpec, UnetStackError},
};
use std::path::Path;
use std::sync::Arc;

/// Caller-owned cross-attention weights and context-token count.
pub struct UnetCrossConfig<'a> {
    /// Projections from latent channels to queries and context K/V.
    pub weights: CrossAttentionWeights<'a>,
    /// Number of context tokens in the flattened `conditioning` slice.
    pub context_rows: usize,
    /// Parallel attention heads; `channels` must be divisible by this.
    pub heads: usize,
}

/// Caller-supplied weights and geometry for one prediction.
pub struct UnetPredictConfig<'a> {
    /// Sinusoidal MLP timestep weights.
    pub timestep: TimestepWeights<'a>,
    /// Sinusoidal embedding width.
    pub timestep_dim: usize,
    /// Timestep MLP hidden width.
    pub timestep_hidden: usize,
    /// Per-block checkpoint keys and shapes for the input stack.
    pub blocks: &'a [UnetStackBlockSpec<'a>],
    /// Spatial attention weights.
    pub attention: UnetAttentionWeights<'a>,
    /// Spatial attention geometry; channels must equal the final block output.
    pub attention_shape: UnetAttentionShape,
    /// Text cross-attention projections and context-token count.
    pub cross: UnetCrossConfig<'a>,
    /// Group-norm epsilon for every stage.
    pub eps: f32,
}

/// Noise predictor over one checkpoint and caller-supplied conditioning.
pub struct UnetPredictor {
    timestep: TimestepEmbed,
    stack: UnetStack,
    attention: UnetAttentionBlock,
    cross: CrossAttention,
}

impl UnetPredictor {
    /// Instantiate the timestep, block-stack and attention pipelines.
    pub fn new(device: &Arc<VulkanDevice>, blocks: usize) -> Result<Self, crate::VkError> {
        Ok(Self {
            timestep: TimestepEmbed::new(Arc::clone(device))?,
            stack: UnetStack::new(device, blocks)?,
            attention: UnetAttentionBlock::new(Arc::clone(device))?,
            cross: CrossAttention::new(Arc::clone(device))?,
        })
    }

    /// Predict noise for one latent, timestep and channel-aligned conditioning.
    pub fn predict(
        &self,
        latent: &[f32],
        timestep: usize,
        conditioning: &[f32],
        map: &CheckpointMap,
        path: &Path,
        config: &UnetPredictConfig<'_>,
    ) -> Result<Vec<f32>, UnetStackError> {
        let first = config
            .blocks
            .first()
            .ok_or_else(|| UnetStackError::Shape("predict: no blocks".into()))?;
        let channels = first.shape.in_c;
        let spatial = config
            .attention_shape
            .height
            .checked_mul(config.attention_shape.width)
            .ok_or_else(|| UnetStackError::Shape("predict: spatial overflow".into()))?;
        let expected = spatial
            .checked_mul(channels)
            .and_then(|per_batch| per_batch.checked_mul(config.attention_shape.batch))
            .ok_or_else(|| UnetStackError::Shape("predict: tensor overflow".into()))?;
        let context_len = config
            .cross
            .context_rows
            .checked_mul(channels)
            .ok_or_else(|| UnetStackError::Shape("predict: context overflow".into()))?;
        if config.cross.context_rows == 0
            || latent.len() != expected
            || conditioning.len() != context_len
        {
            return Err(UnetStackError::Shape(format!(
                "predict: latent must be {}x{}x{}x{} and conditioning {}x{channels}",
                config.attention_shape.batch,
                channels,
                config.attention_shape.height,
                config.attention_shape.width,
                config.cross.context_rows
            )));
        }
        let last = config
            .blocks
            .last()
            .ok_or_else(|| UnetStackError::Shape("predict: no blocks".into()))?;
        if last.shape.out_c != config.attention_shape.channels {
            return Err(UnetStackError::Shape(
                "predict: attention channels must match final block output".into(),
            ));
        }

        let time = self.timestep.run(
            timestep,
            &config.timestep,
            config.timestep_dim,
            config.timestep_hidden,
            channels,
        )?;
        let mut conditioned_latent = latent.to_vec();
        inject_time(
            &mut conditioned_latent,
            &time,
            config.attention_shape.batch,
            channels,
            spatial,
        );
        let hidden = self
            .stack
            .run(&conditioned_latent, map, path, config.blocks, config.eps)?;
        let attended = self.attention.run(
            &hidden,
            &config.attention,
            config.attention_shape,
            config.eps,
        )?;
        let tokens = nchw_to_tokens(&attended, config.attention_shape);
        let crossed = self.cross.run(
            &tokens,
            conditioning,
            &config.cross.weights,
            CrossAttentionShape {
                query_rows: tokens.len() / channels,
                context_rows: config.cross.context_rows,
                dim: channels,
                context_dim: channels,
                heads: config.cross.heads,
            },
        )?;
        Ok(tokens_to_nchw(
            &crossed,
            config.attention_shape.batch,
            channels,
            spatial,
        ))
    }
}

/// Broadcast one timestep vector over every spatial position of an NCHW tensor.
fn inject_time(latent: &mut [f32], time: &[f32], batch: usize, channels: usize, spatial: usize) {
    for n in 0..batch {
        for position in 0..spatial {
            for (channel, value) in time.iter().enumerate() {
                latent[(n * channels + channel) * spatial + position] += value;
            }
        }
    }
}

/// NCHW `batch × channels × spatial` → row-major `batch·spatial × channels` tokens.
fn nchw_to_tokens(input: &[f32], shape: UnetAttentionShape) -> Vec<f32> {
    let spatial = shape.height * shape.width;
    let mut tokens = vec![0.0_f32; input.len()];
    for batch in 0..shape.batch {
        for position in 0..spatial {
            for channel in 0..shape.channels {
                let source = (batch * shape.channels + channel) * spatial + position;
                let target = (batch * spatial + position) * shape.channels + channel;
                tokens[target] = input[source];
            }
        }
    }
    tokens
}

/// Inverse of [`nchw_to_tokens`].
fn tokens_to_nchw(tokens: &[f32], batch: usize, channels: usize, spatial: usize) -> Vec<f32> {
    let mut output = vec![0.0_f32; tokens.len()];
    for n in 0..batch {
        for position in 0..spatial {
            for channel in 0..channels {
                let source = (n * spatial + position) * channels + channel;
                let target = (n * channels + channel) * spatial + position;
                output[target] = tokens[source];
            }
        }
    }
    output
}

#[cfg(test)]
#[path = "unet_predict/tests.rs"]
mod tests;
