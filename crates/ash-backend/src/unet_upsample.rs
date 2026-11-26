//! Transposed-convolution upsample with skip-connection add for the decoder.
//!
//! ponytail: one conv-transpose + elementwise add per stage; no attention or
//! additional projections here. VAE decode is a separate existing component.

use crate::{
    checkpoint::CheckpointMap,
    compute::ElementwiseAdd,
    conv_transpose::{ConvTranspose2d, ConvTransposeShape},
    device::VulkanDevice,
    unet_checkpoint::load_tensor,
    unet_stack::UnetStackError,
};
use std::path::Path;
use std::sync::Arc;

/// Geometry for one transposed-convolution upsample.
#[derive(Debug, Clone, Copy)]
pub struct UnetUpsampleShape {
    /// Batch size.
    pub batch: usize,
    /// Input channels.
    pub in_c: usize,
    /// Output channels (must match the skip tensor).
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

fn output_axis(input: usize, shape: UnetUpsampleShape) -> Result<usize, UnetStackError> {
    let invalid = || UnetStackError::Shape("upsample: invalid output geometry".into());
    if shape.stride == 0 || input == 0 {
        return Err(invalid());
    }
    let base = (input - 1).checked_mul(shape.stride).ok_or_else(invalid)?;
    let unpadded = base
        .checked_add(shape.kernel)
        .ok_or_else(invalid)?
        .checked_sub(shape.padding.checked_mul(2).ok_or_else(invalid)?)
        .ok_or_else(invalid)?;
    if unpadded == 0 {
        return Err(invalid());
    }
    Ok(unpadded)
}

impl UnetUpsampleShape {
    /// `(out_h, out_w)` implied by the input, stride, padding and kernel.
    pub fn output(&self) -> Result<(usize, usize), UnetStackError> {
        Ok((
            output_axis(self.in_h, *self)?,
            output_axis(self.in_w, *self)?,
        ))
    }
}

/// Checkpoint keys for the two upsample tensors.
#[derive(Debug, Clone, Copy)]
pub struct UnetUpsampleKeys<'a> {
    /// `[in_c, out_c, k, k]` transposed-convolution weights.
    pub kernel: &'a str,
    /// `[out_c]` bias.
    pub bias: &'a str,
}

/// Transposed convolution followed by a skip-connection add.
pub struct UnetUpsample {
    up: ConvTranspose2d,
    add: ElementwiseAdd,
}

impl UnetUpsample {
    /// Compile the transposed-convolution and add pipelines.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, crate::VkError> {
        Ok(Self {
            up: ConvTranspose2d::new(Arc::clone(&device))?,
            add: ElementwiseAdd::new(device)?,
        })
    }

    /// Load weights, upsample NCHW input, then add the matching skip tensor.
    pub fn run(
        &self,
        input: &[f32],
        skip: &[f32],
        map: &CheckpointMap,
        path: &Path,
        keys: &UnetUpsampleKeys<'_>,
        shape: UnetUpsampleShape,
    ) -> Result<Vec<f32>, UnetStackError> {
        let kernel_shape = [shape.in_c, shape.out_c, shape.kernel, shape.kernel];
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
        let skip_len = shape
            .batch
            .checked_mul(shape.out_c)
            .and_then(|n| n.checked_mul(out_h))
            .and_then(|n| n.checked_mul(out_w))
            .ok_or_else(|| UnetStackError::Shape("upsample: skip length overflow".into()))?;
        if skip.len() != skip_len {
            return Err(UnetStackError::Shape(format!(
                "upsample: skip must be {}x{}x{}x{}",
                shape.batch, shape.out_c, out_h, out_w
            )));
        }
        let upsampled = self.up.run(
            input,
            &kernel,
            &bias,
            ConvTransposeShape {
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
            },
        )?;
        Ok(self.add.run(&upsampled, skip)?)
    }
}

#[cfg(test)]
#[path = "unet_upsample/tests.rs"]
mod tests;
