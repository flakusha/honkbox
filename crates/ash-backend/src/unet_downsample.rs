//! Strided-convolution downsample block for the `UNet` encoder path.
//!
//! ponytail: plain `Conv2d(stride=2)`, no separate pooling or norm — SD
//! downsamplers use this shape. Upsample + VAE decode are still missing.

use crate::{
    checkpoint::CheckpointMap,
    conv2d::{Conv2d, ConvShape},
    device::VulkanDevice,
    unet_checkpoint::load_tensor,
    unet_stack::UnetStackError,
};
use std::path::Path;
use std::sync::Arc;

/// Geometry for one strided downsample convolution.
#[derive(Debug, Clone, Copy)]
pub struct UnetDownsampleShape {
    /// Batch size.
    pub batch: usize,
    /// Input channels.
    pub in_c: usize,
    /// Output channels.
    pub out_c: usize,
    /// Input height.
    pub in_h: usize,
    /// Input width.
    pub in_w: usize,
    /// Square kernel side.
    pub kernel: usize,
    /// Stride (typically 2).
    pub stride: usize,
    /// Zero padding on each side.
    pub padding: usize,
}

fn output_axis(input: usize, shape: UnetDownsampleShape) -> Result<usize, UnetStackError> {
    let invalid = || UnetStackError::Shape("downsample: invalid output geometry".into());
    if shape.stride == 0 || shape.kernel == 0 {
        return Err(invalid());
    }
    let padded = input.checked_add(shape.padding.checked_mul(2).ok_or_else(invalid)?);
    let padded = padded.ok_or_else(invalid)?;
    if padded < shape.kernel {
        return Err(invalid());
    }
    Ok((padded - shape.kernel) / shape.stride + 1)
}

impl UnetDownsampleShape {
    /// `(out_h, out_w)` implied by the input and stride/padding.
    pub fn output(&self) -> Result<(usize, usize), UnetStackError> {
        Ok((
            output_axis(self.in_h, *self)?,
            output_axis(self.in_w, *self)?,
        ))
    }
}

/// Checkpoint keys for the two downsample tensors.
#[derive(Debug, Clone, Copy)]
pub struct UnetDownsampleKeys<'a> {
    /// `[out_c, in_c, k, k]` convolution kernel.
    pub kernel: &'a str,
    /// `[out_c]` bias.
    pub bias: &'a str,
}

/// Strided convolution over one checkpoint.
pub struct UnetDownsample {
    conv: Conv2d,
}

impl UnetDownsample {
    /// Compile the shared convolution pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, crate::VkError> {
        Ok(Self {
            conv: Conv2d::new(device)?,
        })
    }

    /// Load weights from `map`/`path` and downsample NCHW input.
    pub fn run(
        &self,
        input: &[f32],
        map: &CheckpointMap,
        path: &Path,
        keys: &UnetDownsampleKeys<'_>,
        shape: UnetDownsampleShape,
    ) -> Result<Vec<f32>, UnetStackError> {
        let kernel_shape = [shape.out_c, shape.in_c, shape.kernel, shape.kernel];
        let bias_shape = [shape.out_c];
        for (name, expected) in [
            (keys.kernel, &kernel_shape[..]),
            (keys.bias, &bias_shape[..]),
        ] {
            let meta = map
                .get(name)
                .ok_or_else(|| UnetStackError::Shape(format!("missing tensor '{name}'")))?;
            if meta.shape != expected {
                return Err(UnetStackError::Shape(format!(
                    "tensor '{name}' has shape {:?}, expected {expected:?}",
                    meta.shape
                )));
            }
        }
        let kernel = load_tensor(map, path, keys.kernel, &kernel_shape)?;
        let bias = load_tensor(map, path, keys.bias, &bias_shape)?;
        let (out_h, out_w) = shape.output()?;
        let conv_shape = ConvShape {
            batch: shape.batch,
            in_c: shape.in_c,
            out_c: shape.out_c,
            in_h: shape.in_h,
            in_w: shape.in_w,
            out_h,
            out_w,
            kernel: shape.kernel,
            stride: shape.stride,
            padding: shape.padding,
        };
        Ok(self.conv.run(input, &kernel, &bias, conv_shape)?)
    }
}

#[cfg(test)]
#[path = "unet_downsample/tests.rs"]
mod tests;
