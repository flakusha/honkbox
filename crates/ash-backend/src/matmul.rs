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
/// [`PreparedMatMul::resident`] uploads the rhs once and keeps the device
/// buffer alive; [`PreparedMatMul::new`] keeps host bytes only and re-uploads
/// per dispatch.
pub struct PreparedMatMul {
    rhs: PreparedRhs,
    inner: usize,
    cols: usize,
}

enum PreparedRhs {
    Bytes(Vec<u8>),
    Resident(GpuBuffer<'static>),
}

/// rhs source for one dispatch: host bytes or an already-resident buffer.
#[derive(Clone, Copy)]
enum Rhs<'a> {
    Bytes(&'a [u8]),
    Buffer(&'a GpuBuffer<'static>),
}

impl PreparedMatMul {
    /// Validate `rhs` as `[inner, cols]` row-major and cache its bytes.
    ///
    /// # Errors
    ///
    /// [`VkError::Device`] when either dimension is zero, the element count
    /// overflows, or `rhs.len() != inner * cols`.
    pub fn new(rhs: &[f32], inner: usize, cols: usize) -> Result<Self, VkError> {
        Ok(Self {
            rhs: PreparedRhs::Bytes(validated_bytes(rhs, inner, cols)?),
            inner,
            cols,
        })
    }

    /// Upload `rhs` once to a device buffer that stays resident across
    /// [`MatMul::run_prepared`] calls.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`PreparedMatMul::new`], plus any buffer
    /// allocation or upload failure.
    pub fn resident(
        device: Arc<VulkanDevice>,
        rhs: &[f32],
        inner: usize,
        cols: usize,
    ) -> Result<Self, VkError> {
        let bytes = validated_bytes(rhs, inner, cols)?;
        Ok(Self {
            rhs: PreparedRhs::Resident(GpuBuffer::resident(device, &bytes)?),
            inner,
            cols,
        })
    }
}

fn validated_bytes(rhs: &[f32], inner: usize, cols: usize) -> Result<Vec<u8>, VkError> {
    let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
    if inner == 0 || cols == 0 || rhs.len() != rhs_len {
        return Err(invalid_shape());
    }
    Ok(f32_bytes(rhs))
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
    /// rhs validation and byte conversion; a resident rhs is not re-uploaded.
    pub fn run_prepared(
        &self,
        prepared: &PreparedMatMul,
        lhs: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, VkError> {
        match &prepared.rhs {
            PreparedRhs::Bytes(rhs) => {
                self.run_rhs(lhs, Rhs::Bytes(rhs), rows, prepared.inner, prepared.cols)
            }
            PreparedRhs::Resident(buffer) => self.run_rhs(
                lhs,
                Rhs::Buffer(buffer),
                rows,
                prepared.inner,
                prepared.cols,
            ),
        }
    }

    fn run_rhs_bytes(
        &self,
        lhs: &[f32],
        rhs: &[u8],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        self.run_rhs(lhs, Rhs::Bytes(rhs), rows, inner, cols)
    }

    fn run_rhs(
        &self,
        lhs: &[f32],
        rhs: Rhs<'_>,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let lhs_len = rows.checked_mul(inner).ok_or_else(invalid_shape)?;
        let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
        let output_len = rows.checked_mul(cols).ok_or_else(invalid_shape)?;
        let rhs_bytes = rhs_len
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid_shape)?;
        if rows == 0
            || inner == 0
            || cols == 0
            || lhs.len() != lhs_len
            || matches!(&rhs, Rhs::Bytes(bytes) if bytes.len() != rhs_bytes)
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
        let output = GpuBuffer::new(&self.kernel.device, &vec![0u8; output_bytes])?;
        let shape = GpuBuffer::new(&self.kernel.device, &dims_bytes)?;
        let sizes = [
            as_u64(lhs_bytes)?,
            as_u64(rhs_bytes)?,
            as_u64(output_bytes)?,
            as_u64(dims_bytes.len())?,
        ];
        let bytes = match rhs {
            Rhs::Bytes(rhs) => {
                let right = GpuBuffer::new(&self.kernel.device, rhs)?;
                self.kernel.dispatch(
                    &[&left, &right, &output, &shape],
                    sizes,
                    2,
                    output_bytes,
                    [groups_x, groups_y, 1],
                )?
            }
            Rhs::Buffer(right) => self.kernel.dispatch(
                &[&left, right, &output, &shape],
                sizes,
                2,
                output_bytes,
                [groups_x, groups_y, 1],
            )?,
        };
        Ok(f32_from_bytes(&bytes))
    }
}

#[cfg(test)]
#[path = "matmul/tests.rs"]
mod tests;
