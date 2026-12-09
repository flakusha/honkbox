//! Spatial self-attention + residual stage for the `UNet` path.
//!
//! NCHW → group norm → H·W-token sequence → single-head attention → residual.
//! ponytail: one head and no cross-attention or timestep embedding; add them
//! when a real transformer block checkpoint needs them.

use crate::{
    VkError,
    attention::{Attention, AttentionShape},
    block::{Block, CommandBuffer, TensorOutput, TensorView},
    compute::ElementwiseAdd,
    device::VulkanDevice,
    group_norm::{GroupNorm, GroupNormShape},
    matmul::MatMul,
    transpose::Transpose,
};
use std::sync::Arc;

/// NCHW geometry for the attention stage.
#[derive(Debug, Clone, Copy)]
pub struct UnetAttentionShape {
    /// Batch size.
    pub batch: usize,
    /// Channel count; also the token width.
    pub channels: usize,
    /// Spatial height.
    pub height: usize,
    /// Spatial width.
    pub width: usize,
    /// Group-norm group count; must divide `channels`.
    pub groups: usize,
}

/// Caller-supplied norm and projection weights.
pub struct UnetAttentionWeights<'a> {
    /// `[channels]` group-norm gain.
    pub gamma: &'a [f32],
    /// `[channels]` group-norm bias.
    pub beta: &'a [f32],
    /// `[channels, channels]` query projection.
    pub wq: &'a [f32],
    /// `[channels, channels]` key projection.
    pub wk: &'a [f32],
    /// `[channels, channels]` value projection.
    pub wv: &'a [f32],
    /// `[channels, channels]` output projection.
    pub wo: &'a [f32],
}

/// Hyperparameters for [`Block`] dispatch on [`UnetAttentionBlock`].
#[derive(Debug, Clone, Copy)]
pub struct UnetAttentionParams {
    /// NCHW spatial-attention geometry.
    pub shape: UnetAttentionShape,
    /// Group-norm epsilon.
    pub eps: f32,
}

/// Group norm → spatial attention → residual add over NCHW tensors.
pub struct UnetAttentionBlock {
    norm: GroupNorm,
    query: MatMul,
    key: MatMul,
    value: MatMul,
    transpose: Transpose,
    attention: Attention,
    output: MatMul,
    add: ElementwiseAdd,
}

impl UnetAttentionBlock {
    /// Eight pipelines; no weights or tokens are bundled.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            norm: GroupNorm::new(Arc::clone(&device))?,
            query: MatMul::new(Arc::clone(&device))?,
            key: MatMul::new(Arc::clone(&device))?,
            value: MatMul::new(Arc::clone(&device))?,
            transpose: Transpose::new(Arc::clone(&device))?,
            attention: Attention::new(Arc::clone(&device))?,
            output: MatMul::new(Arc::clone(&device))?,
            add: ElementwiseAdd::new(device)?,
        })
    }

    /// Run the stage over `batch × channels × height × width` NCHW input.
    pub fn run(
        &self,
        input: &[f32],
        weights: &UnetAttentionWeights<'_>,
        shape: UnetAttentionShape,
        eps: f32,
    ) -> Result<Vec<f32>, VkError> {
        let dims = [shape.batch, shape.channels, shape.height, shape.width];
        let view = TensorView::from_raw(input, &dims);
        let mut cmd = CommandBuffer::new();
        let params = UnetAttentionParams { shape, eps };
        let mut outputs = self.dispatch(weights, &params, &mut cmd, &[view])?;
        outputs
            .pop()
            .map(TensorOutput::into_vec)
            .ok_or_else(|| VkError::Device("unet attention: block returned no output".into()))
    }

    fn execute(
        &self,
        input: &[f32],
        weights: &UnetAttentionWeights<'_>,
        shape: UnetAttentionShape,
        eps: f32,
    ) -> Result<Vec<f32>, VkError> {
        let spatial = shape
            .height
            .checked_mul(shape.width)
            .ok_or_else(|| VkError::Device("unet attention: spatial overflow".into()))?;
        let expected = spatial
            .checked_mul(shape.channels)
            .and_then(|per_batch| per_batch.checked_mul(shape.batch))
            .ok_or_else(|| VkError::Device("unet attention: tensor overflow".into()))?;
        if input.len() != expected || shape.channels == 0 || shape.groups == 0 {
            return Err(VkError::Device(
                "unet attention: input length and shape must agree".into(),
            ));
        }
        let normalized = self.norm.run(
            input,
            weights.gamma,
            weights.beta,
            GroupNormShape {
                batch: shape.batch,
                channels: shape.channels,
                height: shape.height,
                width: shape.width,
                groups: shape.groups,
            },
            eps,
        )?;

        let tokens = nchw_to_sequence(&normalized, shape.batch, shape.channels, spatial);
        let rows = shape.batch * spatial;
        let width = shape.channels;
        let q = self.query.run(&tokens, weights.wq, rows, width, width)?;
        let k = self.key.run(&tokens, weights.wk, rows, width, width)?;
        let k_t = self.transpose.run(&k, rows, width)?;
        let v = self.value.run(&tokens, weights.wv, rows, width, width)?;
        let attended = self.attention.run(
            &q,
            &k_t,
            &v,
            AttentionShape {
                seq_q: rows,
                seq_k: rows,
                head_dim: width,
                value_dim: width,
                heads: 1,
            },
        )?;
        let projected = self.output.run(&attended, weights.wo, rows, width, width)?;
        let residual = self.add.run(&tokens, &projected)?;
        Ok(sequence_to_nchw(
            &residual,
            shape.batch,
            shape.channels,
            spatial,
        ))
    }
}

impl Block for UnetAttentionBlock {
    type Weights<'w> = UnetAttentionWeights<'w>;
    type Params = UnetAttentionParams;
    type Error = VkError;

    fn name(&self) -> &'static str {
        "unet_attention"
    }

    fn dispatch(
        &self,
        weights: &Self::Weights<'_>,
        params: &Self::Params,
        cmd: &mut CommandBuffer,
        inputs: &[TensorView<'_>],
    ) -> Result<Vec<TensorOutput>, Self::Error> {
        let [input] = inputs else {
            return Err(VkError::Device(format!(
                "unet attention: expected 1 input tensor, got {}",
                inputs.len()
            )));
        };
        let data = self.execute(input.as_slice(), weights, params.shape, params.eps)?;
        let outputs = vec![TensorOutput::new(
            data,
            vec![
                params.shape.batch,
                params.shape.channels,
                params.shape.height,
                params.shape.width,
            ],
        )];
        cmd.record(self.name(), inputs, &outputs);
        Ok(outputs)
    }
}

fn nchw_to_sequence(values: &[f32], batch: usize, channels: usize, spatial: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; batch * spatial * channels];
    for n in 0..batch {
        for position in 0..spatial {
            for channel in 0..channels {
                let nchw = (n * channels + channel) * spatial + position;
                out[(n * spatial + position) * channels + channel] = values[nchw];
            }
        }
    }
    out
}

fn sequence_to_nchw(values: &[f32], batch: usize, channels: usize, spatial: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; batch * channels * spatial];
    for n in 0..batch {
        for position in 0..spatial {
            for channel in 0..channels {
                let sequence = (n * spatial + position) * channels + channel;
                out[(n * channels + channel) * spatial + position] = values[sequence];
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "unet_attention/tests.rs"]
mod tests;
