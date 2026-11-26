//! Test-only int8 cooperative-matrix GEMM baseline.
//!
//! NOT a public inference opt-in: the `coopmat` Cargo feature is not forwarded
//! by any server feature, and no runtime flag exists. The purpose is to
//! measure `VK_KHR_cooperative_matrix` against the scalar f32 matmul on the
//! same device and report ratios, not to change default behaviour.
//!
//! ponytail: one 16x16x16 subgroup tile, per-row/per-output-channel int8
//! scales, 32-wide grouped scales, and expert IDs constant within a tile.
//! Upstream op coverage stays out of scope; add it with a real consumer.

use crate::{
    VkError,
    compute::{
        COOPMAT_GROUPED_ID_SPIRV, COOPMAT_GROUPED_SPIRV, COOPMAT_ID_SPIRV, COOPMAT_SPIRV,
        GpuBuffer, Kernel, spirv_words,
    },
    device::{CapacityRequirements, PhysicalDeviceInfo, VulkanDevice},
    matmul::MatMul,
    raw,
};
use ash::{Entry, Instance, vk};
use std::{env, sync::Arc};

/// Probed driver support for the baseline's exact shader contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoopMatCaps {
    /// Tile width/inner/columns (all 16 in this baseline).
    pub tile: [u32; 3],
    /// Signed int8 A operand is supported.
    pub a_sint8: bool,
    /// Signed int8 B operand is supported.
    pub b_sint8: bool,
    /// Signed int32 accumulator/result is supported.
    pub acc_sint32: bool,
}

impl CoopMatCaps {
    /// True when `rows × inner × cols` fits this tile contract.
    pub fn supports(&self, rows: usize, inner: usize, cols: usize) -> bool {
        self.a_sint8
            && self.b_sint8
            && self.acc_sint32
            && [rows, inner, cols]
                .iter()
                .zip(self.tile)
                .all(|(&dim, tile)| {
                    dim != 0 && usize::try_from(tile).is_ok_and(|tile| tile != 0 && dim % tile == 0)
                })
    }
}

/// Probe the selected device for the exact int8/i32 16x16x16 subgroup shape.
///
/// Returns `None` (never an error) when the extension, feature bit or shape is
/// missing: the scalar fallback then owns the whole run.
pub fn probe(entry: &Entry, instance: &Instance, info: &PhysicalDeviceInfo) -> Option<CoopMatCaps> {
    if !info.has_extension("VK_KHR_cooperative_matrix") {
        return None;
    }
    let mut feature = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    raw::physical_device_coopmat_features(instance, info.handle, &mut feature);
    if feature.cooperative_matrix == 0 {
        return None;
    }
    let properties = raw::cooperative_matrix_properties(entry, instance, info.handle).ok()?;
    let supported = properties.iter().any(|property| {
        property.m_size == 16
            && property.n_size == 16
            && property.k_size == 16
            && property.a_type == vk::ComponentTypeKHR::SINT8
            && property.b_type == vk::ComponentTypeKHR::SINT8
            && property.c_type == vk::ComponentTypeKHR::SINT32
            && property.result_type == vk::ComponentTypeKHR::SINT32
            && property.scope == vk::ScopeKHR::SUBGROUP
    });
    supported.then_some(CoopMatCaps {
        tile: [16, 16, 16],
        a_sint8: true,
        b_sint8: true,
        acc_sint32: true,
    })
}

/// Test-only device selector used for same-window A/B measurements.
///
/// `HONKBOX_ASH_BENCH_DEVICE_INDEX` picks one enumerated physical device; an
/// unset/invalid value uses the normal preference order.
#[doc(hidden)]
pub fn bench_device() -> Result<Arc<VulkanDevice>, VkError> {
    let index = env::var("HONKBOX_ASH_BENCH_DEVICE_INDEX")
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    Ok(Arc::new(VulkanDevice::headless_index(index)?))
}

fn invalid_shape() -> VkError {
    VkError::Device("coopmat: shapes must be non-zero and match both input lengths".into())
}

/// Quantize one contiguous slice to signed int8 with a single scale.
fn quantize_slice(values: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = values.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let quantized = values
        .iter()
        .map(|&v| (v / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (quantized, scale)
}

/// Per-row (token) quantization of a `rows × inner` row-major matrix.
pub fn quantize_rows(values: &[f32], rows: usize, inner: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(values.len(), rows * inner, "rows × inner input length");
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(rows);
    for row in values.chunks(inner) {
        let (quantized, scale) = quantize_slice(row);
        codes.extend(quantized);
        scales.push(scale);
    }
    (codes, scales)
}

/// Per-column (output channel) quantization of an `inner × cols` matrix.
pub fn quantize_columns(values: &[f32], inner: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(values.len(), inner * cols, "inner × cols input length");
    let mut codes = vec![0_i8; values.len()];
    let mut scales = Vec::with_capacity(cols);
    for col in 0..cols {
        let column: Vec<f32> = (0..inner).map(|row| values[row * cols + col]).collect();
        let (quantized, scale) = quantize_slice(&column);
        for (row, &code) in quantized.iter().enumerate() {
            codes[row * cols + col] = code;
        }
        scales.push(scale);
    }
    (codes, scales)
}

/// Apply per-row × per-column scales to an i32 accumulator buffer.
#[allow(clippy::cast_precision_loss)]
pub fn dequantize(
    accumulators: &[i32],
    row_scales: &[f32],
    col_scales: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(accumulators.len(), rows * cols, "output length");
    assert_eq!(row_scales.len(), rows, "one scale per row");
    assert_eq!(col_scales.len(), cols, "one scale per column");
    accumulators
        .chunks(cols)
        .enumerate()
        .flat_map(|(row, values)| {
            values
                .iter()
                .enumerate()
                .map(move |(col, &value)| (value as f32) * row_scales[row] * col_scales[col])
        })
        .collect()
}

/// True when every 16-row tile selects one expert (the shader's contract).
pub fn tile_uniform_ids(ids: &[usize], tile: usize) -> bool {
    assert!(tile != 0, "tile size must be non-zero");
    ids.chunks(tile)
        .all(|chunk| chunk.iter().all(|&id| id == chunk[0]))
}

/// Apply per-row scales and the selected expert's per-column scales.
#[allow(clippy::cast_precision_loss)]
pub fn dequantize_with_experts(
    accumulators: &[i32],
    row_scales: &[f32],
    expert_col_scales: &[f32],
    ids: &[usize],
    cols: usize,
) -> Vec<f32> {
    assert_eq!(row_scales.len(), ids.len(), "one scale and id per row");
    assert_eq!(
        expert_col_scales.len() % cols,
        0,
        "expert-major scale table"
    );
    accumulators
        .chunks(cols)
        .enumerate()
        .flat_map(|(row, values)| {
            let base = ids[row] * cols;
            values.iter().enumerate().map(move |(col, &value)| {
                (value as f32) * row_scales[row] * expert_col_scales[base + col]
            })
        })
        .collect()
}

/// Shared group width; each group covers two 16-wide shader tiles.
pub const GROUP_SIZE: usize = 32;

fn grouped_shape(inner: usize) -> Result<usize, VkError> {
    if inner == 0 || !inner.is_multiple_of(GROUP_SIZE) {
        return Err(VkError::Device(
            "coopmat: inner must be a non-zero multiple of 32".into(),
        ));
    }
    Ok(inner / GROUP_SIZE)
}

/// Quantize `vectors × inner` values with one symmetric scale per k group.
///
/// The scale is shared by every vector in a group so the shader can scale the
/// group's exact i32 accumulator by one scalar before adding it to f32.
pub fn quantize_grouped(values: &[f32], vectors: usize, inner: usize) -> (Vec<i8>, Vec<f32>) {
    let groups = grouped_shape(inner).expect("grouped inner size");
    assert_eq!(
        values.len(),
        vectors * inner,
        "vectors × inner input length"
    );
    let mut scales = vec![0.0_f32; groups];
    for vector in values.chunks(inner) {
        for (group, chunk) in vector.chunks(GROUP_SIZE).enumerate() {
            let max_abs = chunk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            scales[group] = scales[group].max(max_abs / 127.0);
        }
    }
    for scale in &mut scales {
        if *scale == 0.0 {
            *scale = 1.0;
        }
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let codes = values
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let group = (index % inner) / GROUP_SIZE;
            (value / scales[group]).round().clamp(-127.0, 127.0) as i8
        })
        .collect();
    (codes, scales)
}

/// Decode an f32 output buffer from the GPU.
pub fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(
        bytes.len() % size_of::<f32>(),
        0,
        "f32 output is word-aligned"
    );
    bytes
        .as_chunks::<{ size_of::<f32>() }>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// Decode an i32 accumulator buffer from the GPU.
pub fn i32_from_bytes(bytes: &[u8]) -> Vec<i32> {
    assert_eq!(
        bytes.len() % size_of::<i32>(),
        0,
        "i32 output is word-aligned"
    );
    bytes
        .as_chunks::<{ size_of::<i32>() }>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

/// Int8 cooperative-matrix GEMM with a scalar f32 fallback.
pub struct CoopMatMul {
    kernel: Kernel,
    grouped: Kernel,
    fallback: MatMul,
    caps: CoopMatCaps,
}

impl CoopMatMul {
    /// Build both pipelines; fails explicitly when the device lacks the shape.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        let caps = device.coopmat.ok_or(VkError::InsufficientCapacity {
            capability: "VK_KHR_cooperative_matrix: SINT8xSINT8→SINT32 16x16x16",
            required: 1,
            available: 0,
        })?;
        Ok(Self {
            kernel: Kernel::new(Arc::clone(&device), &spirv_words(COOPMAT_SPIRV))?,
            grouped: Kernel::new(Arc::clone(&device), &spirv_words(COOPMAT_GROUPED_SPIRV))?,
            fallback: MatMul::new(device)?,
            caps,
        })
    }

    /// Multiply `lhs` (rows × inner) by `rhs` (inner × cols).
    ///
    /// Shape or capability mismatches route to the existing f32 matmul.
    /// Inputs use per-row and per-output-column int8 scales; [`dequantize`]
    /// applies them after the exact i32 accumulation.
    pub fn run(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let lhs_len = rows.checked_mul(inner).ok_or_else(invalid_shape)?;
        let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
        let output_len = rows.checked_mul(cols).ok_or_else(invalid_shape)?;
        if rows == 0 || inner == 0 || cols == 0 || lhs.len() != lhs_len || rhs.len() != rhs_len {
            return Err(invalid_shape());
        }
        if !self.caps.supports(rows, inner, cols) {
            return self.fallback.run(lhs, rhs, rows, inner, cols);
        }
        let (left_q, row_scales) = quantize_rows(lhs, rows, inner);
        let (right_q, col_scales) = quantize_columns(rhs, inner, cols);
        let dims = [
            u32::try_from(rows).map_err(|_| invalid_shape())?,
            u32::try_from(inner).map_err(|_| invalid_shape())?,
            u32::try_from(cols).map_err(|_| invalid_shape())?,
        ];
        let dims_bytes: Vec<u8> = dims.iter().flat_map(|d| d.to_le_bytes()).collect();
        let as_u64 = |len: usize| {
            u64::try_from(len).map_err(|_| VkError::Device("coopmat: buffer too large".into()))
        };
        let lhs_bytes: Vec<u8> = left_q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rhs_bytes: Vec<u8> = right_q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let lhs_len = as_u64(lhs_bytes.len())?;
        let rhs_len = as_u64(rhs_bytes.len())?;
        let output_usize = output_len
            .checked_mul(size_of::<i32>())
            .ok_or_else(invalid_shape)?;
        let output_bytes = as_u64(output_usize)?;
        let groups = u32::try_from((rows / 16) * (cols / 16)).map_err(|_| invalid_shape())?;
        self.kernel.device.info.admit(&CapacityRequirements {
            storage_8_bit: true,
            shader_int8: true,
            required_extensions: &["VK_KHR_cooperative_matrix"],
            workgroup_count: [groups, 1, 1],
            storage_range: lhs_len.max(rhs_len).max(output_bytes),
            ..CapacityRequirements::default()
        })?;

        let left = GpuBuffer::new(&self.kernel.device, &lhs_bytes)?;
        let right = GpuBuffer::new(&self.kernel.device, &rhs_bytes)?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0u8; output_usize])?;
        let shape = GpuBuffer::new(&self.kernel.device, &dims_bytes)?;
        let bytes = self.kernel.dispatch(
            &[left, right, output, shape],
            [lhs_len, rhs_len, output_bytes, as_u64(dims_bytes.len())?],
            2,
            output_usize,
            [groups, 1, 1],
        )?;
        Ok(dequantize(
            &i32_from_bytes(&bytes),
            &row_scales,
            &col_scales,
            rows,
            cols,
        ))
    }

    /// Grouped variant: `inner` must be a multiple of [`GROUP_SIZE`].
    pub fn run_grouped(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let groups = grouped_shape(inner)?;
        let lhs_len = rows.checked_mul(inner).ok_or_else(invalid_shape)?;
        let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
        if rows == 0 || cols == 0 || lhs.len() != lhs_len || rhs.len() != rhs_len {
            return Err(invalid_shape());
        }
        if !self.caps.supports(rows, inner, cols) {
            return Err(VkError::Device(
                "coopmat: grouped shape unsupported by device".into(),
            ));
        }
        let (left_q, left_scales) = quantize_grouped(lhs, rows, inner);
        let (right_q, right_scales) = quantize_grouped(rhs, cols, inner);
        let dims = [
            u32::try_from(rows).map_err(|_| invalid_shape())?,
            u32::try_from(inner).map_err(|_| invalid_shape())?,
            u32::try_from(cols).map_err(|_| invalid_shape())?,
            u32::try_from(GROUP_SIZE).map_err(|_| invalid_shape())?,
        ];
        let mut scale_table = left_scales;
        scale_table.extend(right_scales);
        debug_assert_eq!(scale_table.len(), 2 * groups);
        let scale_bytes: Vec<u8> = scale_table.iter().flat_map(|s| s.to_le_bytes()).collect();
        let dims_bytes: Vec<u8> = dims.iter().flat_map(|d| d.to_le_bytes()).collect();
        let as_u64 = |len: usize| {
            u64::try_from(len).map_err(|_| VkError::Device("coopmat: buffer too large".into()))
        };
        let lhs_bytes: Vec<u8> = left_q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rhs_bytes: Vec<u8> = right_q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let output_usize = rows
            .checked_mul(cols)
            .and_then(|len| len.checked_mul(size_of::<f32>()))
            .ok_or_else(invalid_shape)?;
        let lhs_bytes_len = as_u64(lhs_bytes.len())?;
        let rhs_bytes_len = as_u64(rhs_bytes.len())?;
        let output_bytes = as_u64(output_usize)?;
        let workgroups = u32::try_from((rows / 16) * (cols / 16)).map_err(|_| invalid_shape())?;
        self.kernel.device.info.admit(&CapacityRequirements {
            storage_8_bit: true,
            shader_int8: true,
            required_extensions: &["VK_KHR_cooperative_matrix"],
            workgroup_count: [workgroups, 1, 1],
            storage_range: lhs_bytes_len.max(rhs_bytes_len).max(output_bytes),
            ..CapacityRequirements::default()
        })?;

        let left = GpuBuffer::new(&self.kernel.device, &lhs_bytes)?;
        let right = GpuBuffer::new(&self.kernel.device, &rhs_bytes)?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0_u8; output_usize])?;
        let shape = GpuBuffer::new(&self.kernel.device, &dims_bytes)?;
        let scales = GpuBuffer::new(&self.kernel.device, &scale_bytes)?;
        let bytes = self.grouped.dispatch5(
            &[left, right, output, shape, scales],
            [
                lhs_bytes_len,
                rhs_bytes_len,
                output_bytes,
                as_u64(dims_bytes.len())?,
                as_u64(scale_bytes.len())?,
            ],
            2,
            output_usize,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&bytes))
    }
}

/// `MUL_MAT_ID`: one weight matrix per expert, selected by a row id.
///
/// ponytail: the shader tile covers 16 rows, so every such tile must name one
/// expert. Mixed tiles fall back to the host dot product instead of silently
/// applying one expert to another token's row; add per-row gather when `MoE`
/// routing needs mixed tiles.
pub struct CoopMatMulId {
    kernel: Kernel,
    grouped: Kernel,
    caps: CoopMatCaps,
}

impl CoopMatMulId {
    /// Build the expert-selecting pipeline; fails when the shape is absent.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        let caps = device.coopmat.ok_or(VkError::InsufficientCapacity {
            capability: "VK_KHR_cooperative_matrix: SINT8xSINT8→SINT32 16x16x16",
            required: 1,
            available: 0,
        })?;
        Ok(Self {
            kernel: Kernel::new(Arc::clone(&device), &spirv_words(COOPMAT_ID_SPIRV))?,
            grouped: Kernel::new(device, &spirv_words(COOPMAT_GROUPED_ID_SPIRV))?,
            caps,
        })
    }

    /// Multiply `lhs` (rows × inner) by `rhs_stack[ids[row]]` (inner × cols).
    ///
    /// Scale tables are per-row for `lhs` and per-expert/per-output-column for
    /// the weights. Out-of-range ids are errors; mixed tiles use the host
    /// scalar path, which is always numerically correct.
    // Explicit shapes avoid a request struct for one test-only op.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        lhs: &[f32],
        rhs_stack: &[f32],
        ids: &[usize],
        rows: usize,
        inner: usize,
        cols: usize,
        experts: usize,
    ) -> Result<Vec<f32>, VkError> {
        let lhs_len = rows.checked_mul(inner).ok_or_else(invalid_shape)?;
        let rhs_len = experts
            .checked_mul(inner)
            .and_then(|len| len.checked_mul(cols))
            .ok_or_else(invalid_shape)?;
        if rows == 0
            || inner == 0
            || cols == 0
            || experts == 0
            || lhs.len() != lhs_len
            || rhs_stack.len() != rhs_len
            || ids.len() != rows
            || ids.iter().any(|&id| id >= experts)
        {
            return Err(invalid_shape());
        }
        if !self.caps.supports(rows, inner, cols) || !tile_uniform_ids(ids, 16) {
            return Ok(scalar_mul_mat_id(lhs, rhs_stack, ids, rows, inner, cols));
        }

        let (left_q, row_scales) = quantize_rows(lhs, rows, inner);
        let mut right_q = Vec::with_capacity(rhs_len);
        let mut col_scales = Vec::with_capacity(experts * cols);
        for expert in 0..experts {
            let start = expert * inner * cols;
            let (codes, scales) =
                quantize_columns(&rhs_stack[start..start + inner * cols], inner, cols);
            right_q.extend(codes);
            col_scales.extend(scales);
        }
        let mut metadata = Vec::with_capacity(4 + rows);
        for value in [rows, inner, cols, experts]
            .iter()
            .copied()
            .chain(ids.iter().copied())
        {
            metadata.push(u32::try_from(value).map_err(|_| invalid_shape())?);
        }
        let metadata_bytes: Vec<u8> = metadata.iter().flat_map(|v| v.to_le_bytes()).collect();
        let as_u64 = |len: usize| {
            u64::try_from(len).map_err(|_| VkError::Device("coopmat: buffer too large".into()))
        };
        let lhs_bytes: Vec<u8> = left_q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rhs_bytes: Vec<u8> = right_q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let lhs_len = as_u64(lhs_bytes.len())?;
        let rhs_len = as_u64(rhs_bytes.len())?;
        let output_usize = rows
            .checked_mul(cols)
            .and_then(|len| len.checked_mul(size_of::<i32>()))
            .ok_or_else(invalid_shape)?;
        let output_bytes = as_u64(output_usize)?;
        let groups = u32::try_from((rows / 16) * (cols / 16)).map_err(|_| invalid_shape())?;
        self.kernel.device.info.admit(&CapacityRequirements {
            storage_8_bit: true,
            shader_int8: true,
            required_extensions: &["VK_KHR_cooperative_matrix"],
            workgroup_count: [groups, 1, 1],
            storage_range: lhs_len.max(rhs_len).max(output_bytes),
            ..CapacityRequirements::default()
        })?;

        let left = GpuBuffer::new(&self.kernel.device, &lhs_bytes)?;
        let right = GpuBuffer::new(&self.kernel.device, &rhs_bytes)?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0_u8; output_usize])?;
        let shape = GpuBuffer::new(&self.kernel.device, &metadata_bytes)?;
        let bytes = self.kernel.dispatch(
            &[left, right, output, shape],
            [
                lhs_len,
                rhs_len,
                output_bytes,
                as_u64(metadata_bytes.len())?,
            ],
            2,
            output_usize,
            [groups, 1, 1],
        )?;
        Ok(dequantize_with_experts(
            &i32_from_bytes(&bytes),
            &row_scales,
            &col_scales,
            ids,
            cols,
        ))
    }

    /// Grouped variant with the same tile-uniform expert-id contract.
    #[allow(clippy::too_many_arguments)]
    pub fn run_grouped(
        &self,
        lhs: &[f32],
        rhs_stack: &[f32],
        ids: &[usize],
        rows: usize,
        inner: usize,
        cols: usize,
        experts: usize,
    ) -> Result<Vec<f32>, VkError> {
        let groups = grouped_shape(inner)?;
        let lhs_len = rows.checked_mul(inner).ok_or_else(invalid_shape)?;
        let rhs_len = experts
            .checked_mul(inner)
            .and_then(|len| len.checked_mul(cols))
            .ok_or_else(invalid_shape)?;
        if rows == 0
            || cols == 0
            || experts == 0
            || lhs.len() != lhs_len
            || rhs_stack.len() != rhs_len
            || ids.len() != rows
            || ids.iter().any(|&id| id >= experts)
        {
            return Err(invalid_shape());
        }
        if !self.caps.supports(rows, inner, cols) || !tile_uniform_ids(ids, 16) {
            return Ok(scalar_mul_mat_id(lhs, rhs_stack, ids, rows, inner, cols));
        }
        let (left_q, left_scales) = quantize_grouped(lhs, rows, inner);
        let mut right_q = Vec::with_capacity(rhs_len);
        let mut scale_table = left_scales;
        for expert in 0..experts {
            let start = expert * inner * cols;
            let (codes, scales) =
                quantize_grouped(&rhs_stack[start..start + inner * cols], cols, inner);
            right_q.extend(codes);
            scale_table.extend(scales);
        }
        debug_assert_eq!(scale_table.len(), (experts + 1) * groups);
        let mut metadata = Vec::with_capacity(5 + rows);
        for value in [rows, inner, cols, GROUP_SIZE, experts]
            .iter()
            .copied()
            .chain(ids.iter().copied())
        {
            metadata.push(u32::try_from(value).map_err(|_| invalid_shape())?);
        }
        let metadata_bytes: Vec<u8> = metadata.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scale_bytes: Vec<u8> = scale_table.iter().flat_map(|s| s.to_le_bytes()).collect();
        let as_u64 = |len: usize| {
            u64::try_from(len).map_err(|_| VkError::Device("coopmat: buffer too large".into()))
        };
        let lhs_bytes: Vec<u8> = left_q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rhs_bytes: Vec<u8> = right_q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let output_usize = rows
            .checked_mul(cols)
            .and_then(|len| len.checked_mul(size_of::<f32>()))
            .ok_or_else(invalid_shape)?;
        let lhs_bytes_len = as_u64(lhs_bytes.len())?;
        let rhs_bytes_len = as_u64(rhs_bytes.len())?;
        let output_bytes = as_u64(output_usize)?;
        let workgroups = u32::try_from((rows / 16) * (cols / 16)).map_err(|_| invalid_shape())?;
        self.kernel.device.info.admit(&CapacityRequirements {
            storage_8_bit: true,
            shader_int8: true,
            required_extensions: &["VK_KHR_cooperative_matrix"],
            workgroup_count: [workgroups, 1, 1],
            storage_range: lhs_bytes_len.max(rhs_bytes_len).max(output_bytes),
            ..CapacityRequirements::default()
        })?;

        let left = GpuBuffer::new(&self.kernel.device, &lhs_bytes)?;
        let right = GpuBuffer::new(&self.kernel.device, &rhs_bytes)?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0_u8; output_usize])?;
        let shape = GpuBuffer::new(&self.kernel.device, &metadata_bytes)?;
        let scales = GpuBuffer::new(&self.kernel.device, &scale_bytes)?;
        let bytes = self.grouped.dispatch5(
            &[left, right, output, shape, scales],
            [
                lhs_bytes_len,
                rhs_bytes_len,
                output_bytes,
                as_u64(metadata_bytes.len())?,
                as_u64(scale_bytes.len())?,
            ],
            2,
            output_usize,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&bytes))
    }
}

/// Host fallback for unsupported shapes or mixed-expert tiles.
fn scalar_mul_mat_id(
    lhs: &[f32],
    rhs_stack: &[f32],
    ids: &[usize],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<f32> {
    (0..rows)
        .flat_map(|row| {
            let base = ids[row] * inner * cols;
            (0..cols).map(move |col| {
                (0..inner)
                    .map(|k| lhs[row * inner + k] * rhs_stack[base + k * cols + col])
                    .sum::<f32>()
            })
        })
        .collect()
}

#[cfg(test)]
#[path = "coopmat/tests.rs"]
mod tests;
