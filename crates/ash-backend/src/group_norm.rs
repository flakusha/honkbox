//! NCHW group normalization with per-channel affine parameters.

use crate::{
    VkError,
    compute::{GROUP_NORM_SPIRV, GpuBuffer, Kernel, f32_bytes, f32_from_bytes, spirv_words},
    device::{CapacityRequirements, VulkanDevice},
};
use std::sync::Arc;

const ELEMENTS_PER_GROUP: u32 = 64;

/// Shapes for one NCHW group norm. `channels` must divide by `groups`.
#[derive(Debug, Clone, Copy)]
pub struct GroupNormShape {
    /// Batch size (`N`).
    pub batch: usize,
    /// Channel count (`C`).
    pub channels: usize,
    /// Spatial height (`H`).
    pub height: usize,
    /// Spatial width (`W`).
    pub width: usize,
    /// Number of channel groups (`G`).
    pub groups: usize,
}

/// Normalize each `(batch, group)` slice over `C/G × H × W` elements.
pub struct GroupNorm {
    kernel: Kernel,
}

fn validate(
    values: &[f32],
    gamma: &[f32],
    beta: &[f32],
    shape: GroupNormShape,
) -> Result<usize, VkError> {
    let invalid = || VkError::Device("group_norm: invalid shape or buffer length".into());
    let len = shape
        .batch
        .checked_mul(shape.channels)
        .and_then(|n| n.checked_mul(shape.height))
        .and_then(|n| n.checked_mul(shape.width))
        .ok_or_else(invalid)?;
    if shape.batch == 0
        || shape.channels == 0
        || shape.height == 0
        || shape.width == 0
        || shape.groups == 0
        || !shape.channels.is_multiple_of(shape.groups)
        || values.len() != len
        || gamma.len() != shape.channels
        || beta.len() != shape.channels
    {
        return Err(invalid());
    }
    Ok(len)
}

impl GroupNorm {
    /// Compile-time-embedded SPIR-V → shader module, layout and pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(GROUP_NORM_SPIRV))?,
        })
    }

    /// Normalize each group, then apply per-channel `gamma` / `beta`.
    pub fn run(
        &self,
        values: &[f32],
        gamma: &[f32],
        beta: &[f32],
        shape: GroupNormShape,
        eps: f32,
    ) -> Result<Vec<f32>, VkError> {
        let len = validate(values, gamma, beta, shape)?;
        let dim = |value: usize| {
            u32::try_from(value)
                .map_err(|_| VkError::Device("group_norm: dimension exceeds u32".into()))
        };
        let dims = [
            dim(shape.batch)?,
            dim(shape.channels)?,
            dim(shape.height)?,
            dim(shape.width)?,
            dim(shape.groups)?,
            eps.to_bits(),
        ];
        let as_bytes = |count: usize| {
            count
                .checked_mul(size_of::<f32>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| VkError::Device("group_norm: buffer too large".into()))
        };
        let bytes = as_bytes(len)?;
        let affine_len = shape.channels * 2;
        let affine_bytes = as_bytes(affine_len)?;
        let workgroups = u32::try_from(len.div_ceil(ELEMENTS_PER_GROUP as usize))
            .map_err(|_| VkError::Device("group_norm: too many workgroups".into()))?;

        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: bytes.max(affine_bytes).max(24),
            ..CapacityRequirements::default()
        })?;

        let affine: Vec<f32> = gamma.iter().zip(beta).flat_map(|(g, b)| [*g, *b]).collect();
        let input = GpuBuffer::new(&self.kernel.device, &f32_bytes(values))?;
        let affine_buffer = GpuBuffer::new(&self.kernel.device, &f32_bytes(&affine))?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0u8; len * size_of::<f32>()])?;
        let shape_buffer = GpuBuffer::new(
            &self.kernel.device,
            &dims
                .iter()
                .flat_map(|d| d.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let result = self.kernel.dispatch(
            &[input, affine_buffer, output, shape_buffer],
            [bytes, affine_bytes, bytes, 24],
            2,
            len * size_of::<f32>(),
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }
}

#[cfg(test)]
#[path = "group_norm/tests.rs"]
mod tests;
