// size-allow: 400
//! One residual-dense block (RRDB) spike over the shared Ash compute ops.
//!
//! This is not a full `RRDBNet` or Real-ESRGAN implementation. `PixelShuffle` is
//! an independent test-only geometry reference, not an upscaler component.

use crate::{
    VkError,
    checkpoint::CheckpointMap,
    compute::ElementwiseAdd,
    conv2d::{Conv2d, ConvShape},
    device::VulkanDevice,
    leaky_relu::LeakyRelu,
    unet_checkpoint::load_tensor,
};
use std::{io, path::Path, sync::Arc};

const CHANNELS: usize = 64;
const GROWTH: usize = 32;
const CONVOLUTIONS: usize = 5;
const RESIDUAL_SCALE: f32 = 0.2;

const fn conv_out_channels(index: usize) -> usize {
    if index + 1 == CONVOLUTIONS {
        CHANNELS
    } else {
        GROWTH
    }
}

/// Fixed `[1, 64, H, W]` geometry for the spike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RrdbShape {
    /// Batch size; the spike accepts only one.
    pub batch: usize,
    /// Spatial height.
    pub height: usize,
    /// Spatial width.
    pub width: usize,
}

/// Weight and bias tensors for one 3×3 convolution.
#[derive(Debug, Clone)]
pub struct ConvWeights {
    /// Row-major `[out_c, in_c, 3, 3]`.
    pub weights: Vec<f32>,
    /// `[out_c]`.
    pub bias: Vec<f32>,
}

/// Five convolutions for `body.0.rdb1`.
#[derive(Debug, Clone)]
pub struct RrdbWeights {
    /// Dense convolutions 1 through 5.
    pub convs: [ConvWeights; CONVOLUTIONS],
}

impl RrdbWeights {
    /// Load and validate the original-layout Real-ESRGAN RRDB keys.
    pub fn from_checkpoint(map: &CheckpointMap, path: &Path) -> io::Result<Self> {
        let mut convs = Vec::with_capacity(CONVOLUTIONS);
        for index in 0..CONVOLUTIONS {
            let in_c = CHANNELS + index * GROWTH;
            let out_c = conv_out_channels(index);
            let stem = format!("body.0.rdb1.conv{}", index + 1);
            let weight_key = format!("{stem}.weight");
            let bias_key = format!("{stem}.bias");
            convs.push(ConvWeights {
                weights: load_tensor(map, path, &weight_key, &[out_c, in_c, 3, 3])?,
                bias: load_tensor(map, path, &bias_key, &[out_c])?,
            });
        }
        Ok(Self {
            convs: convs.try_into().expect("five RRDB convolutions"),
        })
    }
}

/// Reusable pipelines for one RRDB block.
pub struct RrdbBlock {
    conv: Conv2d,
    activation: LeakyRelu,
    add: ElementwiseAdd,
}

impl RrdbBlock {
    /// Build the shared convolution pipeline plus activation and residual add.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            conv: Conv2d::new(Arc::clone(&device))?,
            activation: LeakyRelu::new(Arc::clone(&device))?,
            add: ElementwiseAdd::new(device)?,
        })
    }

    /// Run one RRDB block and return `[1, 64, H, W]` f32.
    pub fn run(
        &self,
        input: &[f32],
        shape: RrdbShape,
        weights: &RrdbWeights,
    ) -> Result<Vec<f32>, VkError> {
        let plane = validate(input, shape, weights)?;
        let mut dense = input.to_vec();
        dense
            .try_reserve_exact((CHANNELS + (CONVOLUTIONS - 1) * GROWTH) * plane)
            .map_err(|_| VkError::Device("rrdb: dense allocation failed".into()))?;
        let mut output = Vec::new();
        for (index, tensors) in weights.convs.iter().enumerate() {
            let out_c = conv_out_channels(index);
            let conv_shape = ConvShape {
                batch: shape.batch,
                in_c: CHANNELS + index * GROWTH,
                out_c,
                in_h: shape.height,
                in_w: shape.width,
                out_h: shape.height,
                out_w: shape.width,
                kernel: 3,
                stride: 1,
                padding: 1,
            };
            let current = self
                .conv
                .run(&dense, &tensors.weights, &tensors.bias, conv_shape)?;
            let current = self.activation.run(&current)?;
            if index + 1 == CONVOLUTIONS {
                output = current;
            } else {
                dense.extend_from_slice(&current);
            }
        }
        let residual = input
            .iter()
            .map(|value| value * RESIDUAL_SCALE)
            .collect::<Vec<_>>();
        self.add.run(&residual, &output)
    }
}

fn validate(input: &[f32], shape: RrdbShape, weights: &RrdbWeights) -> Result<usize, VkError> {
    let invalid = |message: &str| VkError::Device(format!("rrdb: {message}"));
    if shape.batch != 1 || shape.height == 0 || shape.width == 0 {
        return Err(invalid("expected shape [1, 64, H, W] with H/W non-zero"));
    }
    let plane = shape
        .height
        .checked_mul(shape.width)
        .ok_or_else(|| invalid("spatial element overflow"))?;
    let input_len = CHANNELS
        .checked_mul(plane)
        .ok_or_else(|| invalid("input element overflow"))?;
    if input.len() != input_len {
        return Err(invalid("input length does not match [1, 64, H, W]"));
    }
    for (index, tensors) in weights.convs.iter().enumerate() {
        let in_c = CHANNELS + index * GROWTH;
        let out_c = conv_out_channels(index);
        let expected = out_c * in_c * 9;
        if tensors.weights.len() != expected || tensors.bias.len() != out_c {
            return Err(invalid(&format!(
                "conv{} expects weights [{out_c},{in_c},3,3] and bias [{out_c}]",
                index + 1
            )));
        }
    }
    Ok(plane)
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // pixel-shuffle tests assert exact copied values
#[path = "rrdb/tests.rs"]
mod tests;
