//! Second real compute op: row-major matrix multiplication.
//!
//! Uses the same `Kernel` scaffold as elementwise add — only the shader,
//! shape metadata and workgroup geometry differ. Correctness first: the shader
//! is one thread per output element, no tiling or subgroup reduction yet.

use crate::{
    VkError,
    compute::{
        GpuBuffer, Kernel, MATMUL_Q8_0_SPIRV, MATMUL_SPIRV, f32_bytes, f32_from_bytes, spirv_words,
    },
    device::{CapacityRequirements, VulkanDevice},
};
use std::sync::{Arc, Mutex};

const Q8_0_BLOCK_VALUES: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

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
    /// Q8_0 blocks in file layout `[cols, inner]` (output rows × input cols),
    /// contiguous along `inner`. Kept resident; never materialized to f32.
    Q8_0Resident(GpuBuffer<'static>),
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

    /// Upload Q8_0-packed `rhs` blocks once. `rhs` is file-layout
    /// `[cols, inner]` (one output row per `inner` values), contiguous along
    /// `inner`, with 32 values per Q8_0 block. The buffer stays resident and
    /// is never materialized to f32.
    ///
    /// # Errors
    ///
    /// Shape/length/layout errors, plus any buffer allocation or upload failure.
    pub fn resident_q8_0(
        device: Arc<VulkanDevice>,
        rhs: &[u8],
        inner: usize,
        cols: usize,
    ) -> Result<Self, VkError> {
        validated_q8_0_bytes(rhs, inner, cols)?;
        Ok(Self {
            rhs: PreparedRhs::Q8_0Resident(GpuBuffer::resident(device, rhs)?),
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

fn validated_q8_0_bytes(rhs: &[u8], inner: usize, cols: usize) -> Result<(), VkError> {
    let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
    if inner == 0 || cols == 0 || !inner.is_multiple_of(Q8_0_BLOCK_VALUES) {
        return Err(VkError::Device(
            "matmul: q8_0 rhs requires non-zero dims and inner multiple of 32".into(),
        ));
    }
    let blocks = rhs_len / Q8_0_BLOCK_VALUES;
    let expected = blocks
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or_else(invalid_shape)?;
    if rhs.len() != expected {
        return Err(invalid_shape());
    }
    // Reject non-finite scales before device work (same contract as dequant_q8_0).
    for (index, block) in rhs.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
        let bits = u16::from_le_bytes([block[0], block[1]]);
        if !crate::checkpoint::half_bits_to_f32(bits).is_finite() {
            return Err(VkError::Device(format!(
                "matmul: q8_0 non-finite scale in block {index}"
            )));
        }
    }
    Ok(())
}

struct ScratchSlot {
    buf: GpuBuffer<'static>,
    cap: usize,
}

#[derive(Default)]
struct MatMulScratch {
    lhs: Option<ScratchSlot>,
    output: Option<ScratchSlot>,
    shape: Option<ScratchSlot>,
    /// Scratch GPU-buffer allocations (grows when capacity is insufficient).
    alloc_count: u64,
    /// Bytes uploaded into already-allocated scratch buffers.
    reused_upload_bytes: u64,
}

impl MatMulScratch {
    fn ensure_slot(
        slot: &mut Option<ScratchSlot>,
        device: &Arc<VulkanDevice>,
        len: usize,
        alloc_count: &mut u64,
    ) -> Result<(), VkError> {
        let needs_alloc = slot.as_ref().is_none_or(|s| s.cap < len);
        if needs_alloc {
            *slot = Some(ScratchSlot {
                buf: GpuBuffer::resident_zeroed(Arc::clone(device), len)?,
                cap: len,
            });
            *alloc_count += 1;
        }
        Ok(())
    }
}

/// Reusable Vulkan pipeline for `C = A * B` (row-major f32 matrices).
pub struct MatMul {
    kernel: Kernel,
    q8_kernel: Kernel,
    scratch: Mutex<MatMulScratch>,
}

impl MatMul {
    /// Build the pipeline from the compile-time-embedded SPIR-V.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        let q8_kernel = Kernel::new(Arc::clone(&device), &spirv_words(MATMUL_Q8_0_SPIRV))?;
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(MATMUL_SPIRV))?,
            q8_kernel,
            scratch: Mutex::new(MatMulScratch::default()),
        })
    }

    /// Scratch GPU-buffer allocations performed (test/diagnostic metric).
    pub fn scratch_alloc_count(&self) -> u64 {
        self.scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .alloc_count
    }

    /// Bytes uploaded into reused scratch buffers (test/diagnostic metric).
    pub fn scratch_reused_upload_bytes(&self) -> u64 {
        self.scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reused_upload_bytes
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
            PreparedRhs::Q8_0Resident(buffer) => {
                self.run_rhs_q8_0(lhs, buffer, rows, prepared.inner, prepared.cols)
            }
        }
    }

    /// Multiply `lhs` (rows × inner) by a Q8_0-packed rhs in file layout
    /// `[cols, inner]` (one output row per `inner` values). Uploads rhs for
    /// this call only; use [`PreparedMatMul::resident_q8_0`] +
    /// [`MatMul::run_prepared`] to keep it resident across calls.
    ///
    /// # Errors
    ///
    /// Shape/layout errors or any Vulkan dispatch failure.
    pub fn run_q8_0(
        &self,
        lhs: &[f32],
        rhs_q8_0: &[u8],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let prepared = PreparedMatMul::resident_q8_0(
            Arc::clone(&self.q8_kernel.device),
            rhs_q8_0,
            inner,
            cols,
        )?;
        self.run_prepared(&prepared, lhs, rows)
    }

    fn run_rhs_q8_0(
        &self,
        lhs: &[f32],
        rhs: &GpuBuffer<'_>,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let lhs_len = rows.checked_mul(inner).ok_or_else(invalid_shape)?;
        let output_len = rows.checked_mul(cols).ok_or_else(invalid_shape)?;
        let rhs_elements = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
        if rows == 0
            || inner == 0
            || cols == 0
            || lhs.len() != lhs_len
            || !inner.is_multiple_of(Q8_0_BLOCK_VALUES)
        {
            return Err(invalid_shape());
        }
        let rhs_blocks = rhs_elements / Q8_0_BLOCK_VALUES;
        let rhs_bytes = rhs_blocks
            .checked_mul(Q8_0_BLOCK_BYTES)
            .ok_or_else(invalid_shape)?;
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
        self.q8_kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [groups_x, groups_y, 1],
            storage_range: as_u64(lhs_bytes.max(rhs_bytes).max(output_bytes))?,
            ..CapacityRequirements::default()
        })?;

        let lhs_data = f32_bytes(lhs);
        let sizes = [
            as_u64(lhs_bytes)?,
            as_u64(rhs_bytes)?,
            as_u64(output_bytes)?,
            as_u64(dims_bytes.len())?,
        ];
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = &self.q8_kernel.device;
        let mut allocs = 0u64;
        MatMulScratch::ensure_slot(&mut scratch.lhs, device, lhs_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.output, device, output_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.shape, device, dims_bytes.len(), &mut allocs)?;
        scratch.alloc_count += allocs;
        let reused = allocs == 0;
        let lhs_buf = &scratch.lhs.as_ref().expect("ensured").buf;
        let out_buf = &scratch.output.as_ref().expect("ensured").buf;
        let shape_buf = &scratch.shape.as_ref().expect("ensured").buf;
        lhs_buf.write(&lhs_data)?;
        shape_buf.write(&dims_bytes)?;
        let bytes = self.q8_kernel.dispatch(
            &[lhs_buf, rhs, out_buf, shape_buf],
            sizes,
            2,
            output_bytes,
            [groups_x, groups_y, 1],
        )?;
        if reused {
            scratch.reused_upload_bytes += (lhs_data.len() + dims_bytes.len()) as u64;
        }
        drop(scratch);
        Ok(f32_from_bytes(&bytes))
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

        let lhs_data = f32_bytes(lhs);
        let sizes = [
            as_u64(lhs_bytes)?,
            as_u64(rhs_bytes)?,
            as_u64(output_bytes)?,
            as_u64(dims_bytes.len())?,
        ];
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = &self.kernel.device;
        let mut allocs = 0u64;
        MatMulScratch::ensure_slot(&mut scratch.lhs, device, lhs_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.output, device, output_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.shape, device, dims_bytes.len(), &mut allocs)?;
        scratch.alloc_count += allocs;
        let reused = allocs == 0;
        let lhs_buf = &scratch.lhs.as_ref().expect("ensured").buf;
        let out_buf = &scratch.output.as_ref().expect("ensured").buf;
        let shape_buf = &scratch.shape.as_ref().expect("ensured").buf;
        lhs_buf.write(&lhs_data)?;
        shape_buf.write(&dims_bytes)?;
        let bytes = match rhs {
            Rhs::Bytes(rhs) => {
                let right = GpuBuffer::new(&self.kernel.device, rhs)?;
                self.kernel.dispatch(
                    &[lhs_buf, &right, out_buf, shape_buf],
                    sizes,
                    2,
                    output_bytes,
                    [groups_x, groups_y, 1],
                )?
            }
            Rhs::Buffer(right) => self.kernel.dispatch(
                &[lhs_buf, right, out_buf, shape_buf],
                sizes,
                2,
                output_bytes,
                [groups_x, groups_y, 1],
            )?,
        };
        if reused {
            scratch.reused_upload_bytes += (lhs_data.len() + dims_bytes.len()) as u64;
        }
        drop(scratch);
        Ok(f32_from_bytes(&bytes))
    }
}

#[cfg(test)]
#[path = "matmul/tests.rs"]
mod tests;
