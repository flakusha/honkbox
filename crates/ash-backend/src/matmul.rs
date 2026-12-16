//! Second real compute op: row-major matrix multiplication.
//!
//! Uses the same `Kernel` scaffold as elementwise add — only the shader,
//! shape metadata and workgroup geometry differ. Correctness first: the shader
//! is one thread per output element, no tiling or subgroup reduction yet.

use crate::{
    VkError,
    compute::{GpuBuffer, Kernel, MATMUL_SPIRV, f32_bytes, f32_from_bytes, spirv_words},
    device::{CapacityRequirements, VulkanDevice},
};
use std::sync::Arc;

/// `local_size.x` and `local_size.y` from `shaders/matmul.comp`.
const TILE: u32 = 8;

fn invalid_shape() -> VkError {
    VkError::Device("matmul: shapes must be non-zero and match both input lengths".into())
}

/// A weight matrix validated and byte-converted once, for reuse across
/// [`MatMul::run_prepared`] calls.
///
/// ponytail: the rhs device buffer is still allocated and uploaded per
/// dispatch — `Kernel::dispatch` borrows `GpuBuffer<'_>` tied to a device
/// reference, so holding a live device buffer here needs `GpuBuffer` to own
/// its `Arc<VulkanDevice>` in `compute.rs`. Upgrade path when upload shows
/// up as a measured bottleneck: make `GpuBuffer` own the Arc, store it here.
#[derive(Debug)]
pub struct PreparedMatMul {
    rhs_bytes: Vec<u8>,
    inner: usize,
    cols: usize,
}

impl PreparedMatMul {
    /// Validate `rhs` as `[inner, cols]` row-major and cache its bytes.
    ///
    /// # Errors
    ///
    /// [`VkError::Device`] when either dimension is zero, the element count
    /// overflows, or `rhs.len() != inner * cols`.
    pub fn new(rhs: &[f32], inner: usize, cols: usize) -> Result<Self, VkError> {
        let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
        if inner == 0 || cols == 0 || rhs.len() != rhs_len {
            return Err(invalid_shape());
        }
        Ok(Self {
            rhs_bytes: f32_bytes(rhs),
            inner,
            cols,
        })
    }
}

/// Reusable Vulkan pipeline for `C = A * B` (row-major f32 matrices).
pub struct MatMul {
    kernel: Kernel,
}

impl MatMul {
    /// Build the pipeline from the compile-time-embedded SPIR-V.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(MATMUL_SPIRV))?,
        })
    }

    /// Multiply `lhs` (rows × inner) by `rhs` (inner × cols).
    ///
    /// Shape is explicit rather than inferred because a flattened buffer is
    /// ambiguous; mismatches are rejected before any GPU resource is made.
    pub fn run(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        self.run_rhs_bytes(lhs, &f32_bytes(rhs), rows, inner, cols)
    }

    /// Multiply `lhs` (rows × inner) by a [`PreparedMatMul`] rhs.
    ///
    /// Same validation and errors as [`MatMul::run`], minus the per-call
    /// rhs validation and byte conversion.
    pub fn run_prepared(
        &self,
        prepared: &PreparedMatMul,
        lhs: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, VkError> {
        self.run_rhs_bytes(
            lhs,
            &prepared.rhs_bytes,
            rows,
            prepared.inner,
            prepared.cols,
        )
    }

    fn run_rhs_bytes(
        &self,
        lhs: &[f32],
        rhs: &[u8],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let lhs_len = rows.checked_mul(inner).ok_or_else(invalid_shape)?;
        let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
        let output_len = rows.checked_mul(cols).ok_or_else(invalid_shape)?;
        if rows == 0
            || inner == 0
            || cols == 0
            || lhs.len() != lhs_len
            || rhs.len() != rhs_len.checked_mul(size_of::<f32>()).unwrap_or(0)
        {
            return Err(invalid_shape());
        }
        let dims = [
            u32::try_from(rows).map_err(|_| invalid_shape())?,
            u32::try_from(inner).map_err(|_| invalid_shape())?,
            u32::try_from(cols).map_err(|_| invalid_shape())?,
        ];
        let dims_bytes: Vec<u8> = dims.iter().flat_map(|d| d.to_le_bytes()).collect();
        let lhs_bytes = lhs_len
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid_shape)?;
        let rhs_bytes = rhs_len
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid_shape)?;
        let output_bytes = output_len
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid_shape)?;
        let tile = usize::try_from(TILE).expect("8 fits usize");
        let groups_x = u32::try_from(rows.div_ceil(tile)).map_err(|_| invalid_shape())?;
        let groups_y = u32::try_from(cols.div_ceil(tile)).map_err(|_| invalid_shape())?;
        let as_u64 = |len: usize| {
            u64::try_from(len).map_err(|_| VkError::Device("matmul: buffer too large".into()))
        };
        // One storage binding may be as large as the biggest input or output.
        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [groups_x, groups_y, 1],
            storage_range: as_u64(lhs_bytes.max(rhs_bytes).max(output_bytes))?,
            ..CapacityRequirements::default()
        })?;

        let left = GpuBuffer::new(&self.kernel.device, &f32_bytes(lhs))?;
        let right = GpuBuffer::new(&self.kernel.device, rhs)?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0u8; output_bytes])?;
        let shape = GpuBuffer::new(&self.kernel.device, &dims_bytes)?;
        let bytes = self.kernel.dispatch(
            &[left, right, output, shape],
            [
                as_u64(lhs_bytes)?,
                as_u64(rhs_bytes)?,
                as_u64(output_bytes)?,
                as_u64(dims_bytes.len())?,
            ],
            2,
            output_bytes,
            [groups_x, groups_y, 1],
        )?;
        Ok(f32_from_bytes(&bytes))
    }
}

#[cfg(test)]
#[path = "matmul/tests.rs"]
mod tests;
