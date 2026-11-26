//! Stable row-wise softmax on the shared Vulkan compute scaffold.

use crate::{
    VkError,
    compute::{GpuBuffer, Kernel, SOFTMAX_SPIRV, f32_bytes, f32_from_bytes, spirv_words},
    device::{CapacityRequirements, VulkanDevice},
};
use std::sync::Arc;

/// One invocation per row (`local_size_x` of `shaders/softmax.comp`).
const ROWS_PER_GROUP: u32 = 64;

/// Reusable pipeline for `out[row, :] = softmax(values[row, :])`.
pub struct Softmax {
    kernel: Kernel,
}

impl Softmax {
    /// Compile-time-embedded SPIR-V → shader module, layout and pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(SOFTMAX_SPIRV))?,
        })
    }

    /// Normalize each row of a `rows × cols` f32 matrix.
    pub fn run(&self, values: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, VkError> {
        self.run_scaled(values, rows, cols, 1.0)
    }

    /// Scale every score before softmax — attention uses `1/sqrt(head_dim)`.
    ///
    /// The shape is explicit: a flattened buffer cannot tell rows apart.
    pub fn run_scaled(
        &self,
        values: &[f32],
        rows: usize,
        cols: usize,
        scale: f32,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device("softmax: non-empty shape matching the input length required".into())
        };
        let len = rows.checked_mul(cols).ok_or_else(invalid)?;
        if rows == 0 || cols == 0 || values.len() != len {
            return Err(invalid());
        }
        let dims = [
            u32::try_from(rows).map_err(|_| invalid())?,
            u32::try_from(cols).map_err(|_| invalid())?,
        ];
        let bytes = len
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| VkError::Device("softmax: byte length overflow".into()))?;
        let workgroups = u32::try_from(rows.div_ceil(ROWS_PER_GROUP as usize))
            .map_err(|_| VkError::Device("softmax: too many rows".into()))?;
        let bytes_u64 = u64::try_from(bytes)
            .map_err(|_| VkError::Device("softmax: buffer too large".into()))?;

        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: bytes_u64,
            ..CapacityRequirements::default()
        })?;

        let input = GpuBuffer::new(&self.kernel.device, &f32_bytes(values))?;
        let scale = GpuBuffer::new(&self.kernel.device, &scale.to_bits().to_le_bytes())?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0u8; bytes])?;
        let shape = GpuBuffer::new(
            &self.kernel.device,
            &dims
                .iter()
                .flat_map(|d| d.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let result = self.kernel.dispatch(
            &[input, scale, output, shape],
            [bytes_u64, 4, bytes_u64, 8],
            2,
            bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }
}

#[cfg(test)]
#[path = "softmax/tests.rs"]
mod tests;
