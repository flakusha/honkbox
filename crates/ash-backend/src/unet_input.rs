//! First `UNet` block: `Conv2d → GroupNorm → SiLU` over caller-supplied weights.
//!
//! This is one real block of the diffusion backbone, not a `predict`
//! implementation — no timestep conditioning, attention or residual path yet.

use crate::{
    VkError,
    conv2d::{Conv2d, ConvShape},
    device::VulkanDevice,
    group_norm::{GroupNorm, GroupNormShape},
    silu::Silu,
};
use std::sync::Arc;

/// NCHW geometry for one convolution followed by group norm.
#[derive(Debug, Clone, Copy)]
pub struct UnetInputShape {
    /// NCHW batch size.
    pub batch: usize,
    /// Input channel count.
    pub in_c: usize,
    /// Output channel count.
    pub out_c: usize,
    /// Input height.
    pub in_h: usize,
    /// Input width.
    pub in_w: usize,
    /// Square convolution kernel side.
    pub kernel: usize,
    /// Convolution stride.
    pub stride: usize,
    /// Zero padding on each side.
    pub padding: usize,
    /// Group-norm group count; must divide `out_c`.
    pub groups: usize,
}

impl UnetInputShape {
    /// Output spatial side for one dimension of a square kernel/padding.
    pub fn out_side(input: usize, kernel: usize, stride: usize, padding: usize) -> Option<usize> {
        if kernel == 0 || stride == 0 || input + 2 * padding < kernel {
            return None;
        }
        Some((input + 2 * padding - kernel).checked_add(stride - 1)? / stride + 1)
    }

    fn conv(&self, out_h: usize, out_w: usize) -> ConvShape {
        ConvShape {
            batch: self.batch,
            in_c: self.in_c,
            out_c: self.out_c,
            in_h: self.in_h,
            in_w: self.in_w,
            out_h,
            out_w,
            kernel: self.kernel,
            stride: self.stride,
            padding: self.padding,
        }
    }
}

/// Weights for the convolution and the following affine group norm.
pub struct UnetInputWeights<'a> {
    /// `[out_c, in_c, kernel, kernel]` row-major convolution kernel.
    pub kernel: &'a [f32],
    /// `[out_c]` convolution bias.
    pub bias: &'a [f32],
    /// `[out_c]` group-norm gain.
    pub gamma: &'a [f32],
    /// `[out_c]` group-norm bias.
    pub beta: &'a [f32],
}

/// One `UNet` input block, built from three shared kernels.
pub struct UnetInputBlock {
    conv: Conv2d,
    norm: GroupNorm,
    silu: Silu,
}

impl UnetInputBlock {
    /// Three pipelines: convolution, group norm, `SiLU`.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            conv: Conv2d::new(Arc::clone(&device))?,
            norm: GroupNorm::new(Arc::clone(&device))?,
            silu: Silu::new(device)?,
        })
    }

    /// Run the block over NCHW input, returning NCHW output with `out_c`
    /// channels and `(out_h, out_w)` spatial size.
    pub fn run(
        &self,
        input: &[f32],
        weights: &UnetInputWeights<'_>,
        shape: UnetInputShape,
        eps: f32,
    ) -> Result<Vec<f32>, VkError> {
        let out_h = UnetInputShape::out_side(shape.in_h, shape.kernel, shape.stride, shape.padding)
            .ok_or_else(|| VkError::Device("unet input: invalid output height".into()))?;
        let out_w = UnetInputShape::out_side(shape.in_w, shape.kernel, shape.stride, shape.padding)
            .ok_or_else(|| VkError::Device("unet input: invalid output width".into()))?;
        let spatial = out_h
            .checked_mul(out_w)
            .ok_or_else(|| VkError::Device("unet input: spatial overflow".into()))?;
        let convolved = self.conv.run(
            input,
            weights.kernel,
            weights.bias,
            shape.conv(out_h, out_w),
        )?;
        let normalized = self.norm.run(
            &convolved,
            weights.gamma,
            weights.beta,
            GroupNormShape {
                batch: shape.batch,
                channels: shape.out_c,
                height: out_h,
                width: out_w,
                groups: shape.groups,
            },
            eps,
        )?;
        if normalized.len() != shape.batch * shape.out_c * spatial {
            return Err(VkError::Device(
                "unet input: normalized tensor has unexpected length".into(),
            ));
        }
        self.silu.run(&normalized)
    }
}

#[cfg(test)]
#[path = "unet_input/tests.rs"]
mod tests;
