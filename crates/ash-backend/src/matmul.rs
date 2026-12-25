//! Second real compute op: row-major matrix multiplication.
//!
//! Uses the same `Kernel` scaffold as elementwise add — only the shader,
//! shape metadata and workgroup geometry differ. Correctness first: the shader
//! is one thread per output element, no tiling or subgroup reduction yet.

#[cfg(feature = "shader-q4k")]
use crate::compute::MATMUL_Q4K_SPIRV;
#[cfg(feature = "shader-q5k")]
use crate::compute::MATMUL_Q5K_SPIRV;
#[cfg(feature = "shader-q6k")]
use crate::compute::MATMUL_Q6K_SPIRV;
use crate::{
    VkError,
    compute::{
        GpuBuffer, Kernel, MATMUL_IQ4_XS_SPIRV, MATMUL_NT_SPIRV, MATMUL_Q8_0_SPIRV, MATMUL_SPIRV,
        f32_bytes, f32_from_bytes, spirv_words,
    },
    dequant_q8_0::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES},
    device::{CapacityRequirements, VulkanDevice},
};
#[cfg(feature = "shader-f16-storage")]
use crate::{
    compute::MATMUL_F16_STORAGE_SPIRV,
    device::{DeviceFeatures, RequestedFeatures},
};
use std::sync::{Arc, Mutex};

/// `local_size.x` and `local_size.y` from `shaders/matmul.comp`.
const TILE: u32 = 8;

/// Values per GGML `IQ4_XS` super-block.
const IQ4_XS_BLOCK_VALUES: usize = 256;
/// Bytes per GGML `IQ4_XS` super-block: F16 `d`, 2-byte `scales_h`,
/// 4 packed `scales_l` bytes and 128 nibble bytes.
const IQ4_XS_BLOCK_BYTES: usize = 136;

/// Values per GGML `Q4_K` super-block.
#[cfg(feature = "shader-q4k")]
const Q4_K_BLOCK_VALUES: usize = 256;
/// Bytes per GGML `Q4_K` super-block: `d`/`dmin` f16, 12 packed 6-bit
/// scales/mins and 128 bytes of 4-bit quants.
#[cfg(feature = "shader-q4k")]
const Q4_K_BLOCK_BYTES: usize = 144;

/// Values per GGML `Q6_K` super-block.
#[cfg(feature = "shader-q6k")]
const Q6_K_BLOCK_VALUES: usize = 256;
/// Bytes per GGML `Q6_K` super-block: 128 low-nibble bytes, 64 two-bit high
/// bytes, 16 signed int8 scales and `d` f16 at the end.
#[cfg(feature = "shader-q6k")]
const Q6_K_BLOCK_BYTES: usize = 210;

/// Values per GGML `Q5_K` super-block.
#[cfg(feature = "shader-q5k")]
const Q5_K_BLOCK_VALUES: usize = 256;
/// Bytes per GGML `Q5_K` super-block: `d`/`dmin` f16, 12 packed 6-bit
/// scales/mins, 32 high-bit bytes and 128 low-nibble bytes.
#[cfg(feature = "shader-q5k")]
const Q5_K_BLOCK_BYTES: usize = 176;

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
    /// Zero-padded to a 32-bit word so the shader's word-based byte reads
    /// cannot cross the descriptor range on an odd block count.
    Q8_0Resident(GpuBuffer<'static>),
    /// F16 halves in file layout `[cols, inner]`, packed two per 32-bit word
    /// (low half first) and kept resident. The shader unpacks each half to
    /// F32 and accumulates in F32; zero-padded to a word for the same
    /// descriptor reason as Q8_0.
    #[cfg(feature = "shader-f16-storage")]
    F16StorageResident(GpuBuffer<'static>),
    /// Q4_K super-blocks in file layout `[cols, inner]`, kept resident and
    /// never materialized to f32. 144-byte blocks are whole words, so the
    /// exact byte range is already safe for the shader's word-based reads.
    #[cfg(feature = "shader-q4k")]
    Q4KResident(GpuBuffer<'static>),
    /// Q6_K super-blocks in file layout `[cols, inner]`, kept resident and
    /// never materialized to f32. A 210-byte block is 52.5 words, so the
    /// descriptor range is zero-padded to a word boundary.
    #[cfg(feature = "shader-q6k")]
    Q6KResident(GpuBuffer<'static>),
    /// Q5_K super-blocks in file layout `[cols, inner]`, kept resident and
    /// never materialized to f32. 176-byte blocks are whole words, so the
    /// exact byte range is already safe for the shader's word-based reads.
    #[cfg(feature = "shader-q5k")]
    Q5KResident(GpuBuffer<'static>),
    /// IQ4_XS super-blocks in file layout `[cols, inner]`, kept resident and
    /// never materialized to f32. 136-byte blocks are 34 whole words.
    Iq4XsResident(GpuBuffer<'static>),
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
    /// Upload IQ4_XS-packed `rhs` super-blocks once. `rhs` is file-layout
    /// `[cols, inner]` (one output row per `inner` values), contiguous along
    /// `inner`, with 256 values per IQ4_XS block. The buffer stays resident and
    /// is never materialized to f32.
    ///
    /// # Errors
    ///
    /// Shape/length/layout errors, plus any buffer allocation or upload failure.
    pub fn resident_iq4_xs(
        device: Arc<VulkanDevice>,
        rhs: &[u8],
        inner: usize,
        cols: usize,
    ) -> Result<Self, VkError> {
        validated_iq4_xs_bytes(rhs, inner, cols)?;
        Ok(Self {
            rhs: PreparedRhs::Iq4XsResident(GpuBuffer::resident(device, rhs)?),
            inner,
            cols,
        })
    }

    pub fn resident_q8_0(
        device: Arc<VulkanDevice>,
        rhs: &[u8],
        inner: usize,
        cols: usize,
    ) -> Result<Self, VkError> {
        validated_q8_0_bytes(rhs, inner, cols)?;
        // The shader reads whole words: pad the 34-byte block tail to a word.
        let padded = q8_0_word_padded_bytes(rhs.len());
        let buffer = GpuBuffer::resident_zeroed(device, padded)?;
        buffer.write(rhs)?;
        Ok(Self {
            rhs: PreparedRhs::Q8_0Resident(buffer),
            inner,
            cols,
        })
    }

    /// Upload Q4_K-packed `rhs` super-blocks once. `rhs` is file-layout
    /// `[cols, inner]` (one output row per `inner` values), contiguous along
    /// `inner`, with 256 values per Q4_K block. The buffer stays resident and
    /// is never materialized to f32.
    ///
    /// # Errors
    ///
    /// Shape/length/layout errors, plus any buffer allocation or upload failure.
    #[cfg(feature = "shader-q4k")]
    pub fn resident_q4k(
        device: Arc<VulkanDevice>,
        rhs: &[u8],
        inner: usize,
        cols: usize,
    ) -> Result<Self, VkError> {
        validated_q4k_bytes(rhs, inner, cols)?;
        Ok(Self {
            rhs: PreparedRhs::Q4KResident(GpuBuffer::resident(device, rhs)?),
            inner,
            cols,
        })
    }

    /// Upload Q6_K-packed `rhs` super-blocks once. `rhs` is file-layout
    /// `[cols, inner]` (one output row per `inner` values), contiguous along
    /// `inner`, with 256 values per Q6_K block. The buffer stays resident and
    /// is never materialized to f32.
    ///
    /// # Errors
    ///
    /// Shape/length/layout errors, plus any buffer allocation or upload failure.
    #[cfg(feature = "shader-q6k")]
    pub fn resident_q6k(
        device: Arc<VulkanDevice>,
        rhs: &[u8],
        inner: usize,
        cols: usize,
    ) -> Result<Self, VkError> {
        validated_q6k_bytes(rhs, inner, cols)?;
        // The shader reads whole words and 210 bytes is 52.5 words: bind the
        // zero-padded word range so no read crosses the descriptor.
        let padded = q6k_word_padded_bytes(rhs.len());
        let buffer = GpuBuffer::resident_zeroed(device, padded)?;
        buffer.write(rhs)?;
        Ok(Self {
            rhs: PreparedRhs::Q6KResident(buffer),
            inner,
            cols,
        })
    }

    /// Upload Q5_K-packed `rhs` super-blocks once. `rhs` is file-layout
    /// `[cols, inner]` (one output row per `inner` values), contiguous along
    /// `inner`, with 256 values per Q5_K block. The buffer stays resident and
    /// is never materialized to f32.
    ///
    /// # Errors
    ///
    /// Shape/length/layout errors, plus any buffer allocation or upload failure.
    #[cfg(feature = "shader-q5k")]
    pub fn resident_q5k(
        device: Arc<VulkanDevice>,
        rhs: &[u8],
        inner: usize,
        cols: usize,
    ) -> Result<Self, VkError> {
        validated_q5k_bytes(rhs, inner, cols)?;
        Ok(Self {
            rhs: PreparedRhs::Q5KResident(GpuBuffer::resident(device, rhs)?),
            inner,
            cols,
        })
    }

    /// Upload F16 `rhs` halves once. `rhs` is file-layout `[cols, inner]`
    /// (one output row per `inner` values) contiguous along `inner`, packed
    /// two per 32-bit word. The shader unpacks to F32 and accumulates in
    /// F32; the buffer stays resident and is never expanded to F32 on the
    /// host.
    ///
    /// # Errors
    ///
    /// Shape/length errors, a device that does not report
    /// `storageBuffer16BitAccess`, or any buffer allocation/upload failure.
    #[cfg(feature = "shader-f16-storage")]
    pub fn resident_f16_storage(
        device: Arc<VulkanDevice>,
        rhs: &[u16],
        inner: usize,
        cols: usize,
    ) -> Result<Self, VkError> {
        validated_f16_storage(rhs, inner, cols)?;
        require_storage_16(&device.info.features)?;
        let bytes: Vec<u8> = rhs.iter().flat_map(|half| half.to_le_bytes()).collect();
        let padded = f16_word_padded_bytes(bytes.len());
        let buffer = GpuBuffer::resident_zeroed(device, padded)?;
        buffer.write(&bytes)?;
        Ok(Self {
            rhs: PreparedRhs::F16StorageResident(buffer),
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
    Ok(f32_bytes(rhs).to_vec())
}

fn validated_iq4_xs_bytes(rhs: &[u8], inner: usize, cols: usize) -> Result<(), VkError> {
    if inner == 0 || cols == 0 || !inner.is_multiple_of(IQ4_XS_BLOCK_VALUES) {
        return Err(invalid_shape());
    }
    let expected = (inner / IQ4_XS_BLOCK_VALUES)
        .checked_mul(cols)
        .and_then(|blocks| blocks.checked_mul(IQ4_XS_BLOCK_BYTES))
        .ok_or_else(invalid_shape)?;
    if rhs.len() != expected {
        return Err(invalid_shape());
    }
    Ok(())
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

/// Descriptor-range length for packed Q8_0 bytes.
///
/// `byte_at` in the Q8_0 shaders reads whole 32-bit words, but a 34-byte block
/// count can end two bytes into a word (odd block counts). Rounding the bound
/// range up to a word keeps every read inside the descriptor; the extra bytes
/// are zero padding, never part of a block.
fn q8_0_word_padded_bytes(bytes: usize) -> usize {
    bytes.next_multiple_of(std::mem::size_of::<u32>())
}

#[cfg(feature = "shader-q4k")]
fn validated_q4k_bytes(rhs: &[u8], inner: usize, cols: usize) -> Result<(), VkError> {
    let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
    if inner == 0 || cols == 0 || !inner.is_multiple_of(Q4_K_BLOCK_VALUES) {
        return Err(VkError::Device(
            "matmul: q4_k rhs requires non-zero dims and inner multiple of 256".into(),
        ));
    }
    let blocks = rhs_len / Q4_K_BLOCK_VALUES;
    let expected = blocks
        .checked_mul(Q4_K_BLOCK_BYTES)
        .ok_or_else(invalid_shape)?;
    if rhs.len() != expected {
        return Err(invalid_shape());
    }
    // Reject non-finite super-block scales before device work (same contract
    // as q4k_stub::decode).
    for (index, block) in rhs.as_chunks::<Q4_K_BLOCK_BYTES>().0.iter().enumerate() {
        let d = crate::checkpoint::half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = crate::checkpoint::half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        if !d.is_finite() || !dmin.is_finite() {
            return Err(VkError::Device(format!(
                "matmul: q4_k non-finite scale in block {index}"
            )));
        }
    }
    Ok(())
}

/// Descriptor-range length for packed Q6_K bytes.
///
/// A 210-byte block is 52.5 words, so an odd block count ends two bytes into
/// a word. Rounding the bound range up to a word keeps every `byte_at` read
/// inside the descriptor; the extra bytes are zero padding, never part of a
/// block.
#[cfg(feature = "shader-q6k")]
fn q6k_word_padded_bytes(bytes: usize) -> usize {
    bytes.next_multiple_of(std::mem::size_of::<u32>())
}

#[cfg(feature = "shader-q6k")]
fn validated_q6k_bytes(rhs: &[u8], inner: usize, cols: usize) -> Result<(), VkError> {
    let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
    if inner == 0 || cols == 0 || !inner.is_multiple_of(Q6_K_BLOCK_VALUES) {
        return Err(VkError::Device(
            "matmul: q6_k rhs requires non-zero dims and inner multiple of 256".into(),
        ));
    }
    let blocks = rhs_len / Q6_K_BLOCK_VALUES;
    let expected = blocks
        .checked_mul(Q6_K_BLOCK_BYTES)
        .ok_or_else(invalid_shape)?;
    if rhs.len() != expected {
        return Err(invalid_shape());
    }
    // Reject non-finite super-block scales before device work (same contract
    // as the GGUF row decode).
    for (index, block) in rhs.as_chunks::<Q6_K_BLOCK_BYTES>().0.iter().enumerate() {
        let d = crate::checkpoint::half_bits_to_f32(u16::from_le_bytes([block[208], block[209]]));
        if !d.is_finite() {
            return Err(VkError::Device(format!(
                "matmul: q6_k non-finite scale in block {index}"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "shader-q5k")]
fn validated_q5k_bytes(rhs: &[u8], inner: usize, cols: usize) -> Result<(), VkError> {
    let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
    if inner == 0 || cols == 0 || !inner.is_multiple_of(Q5_K_BLOCK_VALUES) {
        return Err(VkError::Device(
            "matmul: q5_k rhs requires non-zero dims and inner multiple of 256".into(),
        ));
    }
    let blocks = rhs_len / Q5_K_BLOCK_VALUES;
    let expected = blocks
        .checked_mul(Q5_K_BLOCK_BYTES)
        .ok_or_else(invalid_shape)?;
    if rhs.len() != expected {
        return Err(invalid_shape());
    }
    // Reject non-finite super-block scales before device work (same contract
    // as the GGUF row decode).
    for (index, block) in rhs.as_chunks::<Q5_K_BLOCK_BYTES>().0.iter().enumerate() {
        let d = crate::checkpoint::half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = crate::checkpoint::half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        if !d.is_finite() || !dmin.is_finite() {
            return Err(VkError::Device(format!(
                "matmul: q5_k non-finite scale in block {index}"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "shader-f16-storage")]
fn validated_f16_storage(rhs: &[u16], inner: usize, cols: usize) -> Result<(), VkError> {
    let rhs_len = inner.checked_mul(cols).ok_or_else(invalid_shape)?;
    if inner == 0 || cols == 0 || rhs.len() != rhs_len {
        return Err(invalid_shape());
    }
    Ok(())
}

/// Descriptor-range length for F16 halves: the shader reads whole 32-bit
/// words, so an odd half count (last word half-filled) needs the byte range
/// rounded up to a word; the extra bytes are zero padding.
#[cfg(feature = "shader-f16-storage")]
fn f16_word_padded_bytes(bytes: usize) -> usize {
    bytes.next_multiple_of(std::mem::size_of::<u32>())
}

/// Request `storageBuffer16BitAccess` through the existing
/// [`RequestedFeatures`] API. Device creation currently enables no optional
/// features (a separate lane owns that), so this is an admission check: the
/// shader keeps F16 in 32-bit words and does every multiply/accumulate in
/// F32, and a device without the bit is refused instead of silently falling
/// back.
#[cfg(feature = "shader-f16-storage")]
fn require_storage_16(features: &DeviceFeatures) -> Result<(), VkError> {
    RequestedFeatures {
        storage_16_bit: true,
        ..RequestedFeatures::NONE
    }
    .validate(features)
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
    iq4_xs_kernel: Kernel,
    q8_kernel: Kernel,
    #[cfg(feature = "shader-f16-storage")]
    f16_storage_kernel: Kernel,
    #[cfg(feature = "shader-q4k")]
    q4k_kernel: Kernel,
    #[cfg(feature = "shader-q6k")]
    q6k_kernel: Kernel,
    #[cfg(feature = "shader-q5k")]
    q5k_kernel: Kernel,
    scratch: Mutex<MatMulScratch>,
}

impl MatMul {
    /// Build the pipeline from the compile-time-embedded SPIR-V.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        let iq4_xs_kernel = Kernel::new(Arc::clone(&device), &spirv_words(MATMUL_IQ4_XS_SPIRV))?;
        let q8_kernel = Kernel::new(Arc::clone(&device), &spirv_words(MATMUL_Q8_0_SPIRV))?;
        #[cfg(feature = "shader-f16-storage")]
        let f16_storage_kernel =
            Kernel::new(Arc::clone(&device), &spirv_words(MATMUL_F16_STORAGE_SPIRV))?;
        #[cfg(feature = "shader-q4k")]
        let q4k_kernel = Kernel::new(Arc::clone(&device), &spirv_words(MATMUL_Q4K_SPIRV))?;
        #[cfg(feature = "shader-q6k")]
        let q6k_kernel = Kernel::new(Arc::clone(&device), &spirv_words(MATMUL_Q6K_SPIRV))?;
        #[cfg(feature = "shader-q5k")]
        let q5k_kernel = Kernel::new(Arc::clone(&device), &spirv_words(MATMUL_Q5K_SPIRV))?;
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(MATMUL_SPIRV))?,
            iq4_xs_kernel,
            q8_kernel,
            #[cfg(feature = "shader-f16-storage")]
            f16_storage_kernel,
            #[cfg(feature = "shader-q4k")]
            q4k_kernel,
            #[cfg(feature = "shader-q6k")]
            q6k_kernel,
            #[cfg(feature = "shader-q5k")]
            q5k_kernel,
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
        self.run_rhs_bytes(lhs, f32_bytes(rhs), rows, inner, cols)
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
            #[cfg(feature = "shader-f16-storage")]
            PreparedRhs::F16StorageResident(buffer) => {
                self.run_rhs_f16_storage(lhs, buffer, rows, prepared.inner, prepared.cols)
            }
            #[cfg(feature = "shader-q4k")]
            PreparedRhs::Q4KResident(buffer) => {
                self.run_rhs_q4k(lhs, buffer, rows, prepared.inner, prepared.cols)
            }
            #[cfg(feature = "shader-q6k")]
            PreparedRhs::Q6KResident(buffer) => {
                self.run_rhs_q6k(lhs, buffer, rows, prepared.inner, prepared.cols)
            }
            #[cfg(feature = "shader-q5k")]
            PreparedRhs::Q5KResident(buffer) => {
                self.run_rhs_q5k(lhs, buffer, rows, prepared.inner, prepared.cols)
            }
            PreparedRhs::Iq4XsResident(buffer) => {
                self.run_rhs_iq4_xs(lhs, buffer, rows, prepared.inner, prepared.cols)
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

    /// Multiply `lhs` (rows × inner) by an F16-storage rhs in file layout
    /// `[cols, inner]` (one output row per `inner` values), unpacked to F32
    /// with F32 accumulation. Uploads rhs for this call only; use
    /// [`PreparedMatMul::resident_f16_storage`] + [`MatMul::run_prepared`] to
    /// keep it resident across calls.
    ///
    /// # Errors
    ///
    /// Shape/layout errors, a device without `storageBuffer16BitAccess`, or
    /// any Vulkan dispatch failure.
    #[cfg(feature = "shader-f16-storage")]
    pub fn run_f16_storage(
        &self,
        lhs: &[f32],
        rhs_f16: &[u16],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let prepared = PreparedMatMul::resident_f16_storage(
            Arc::clone(&self.f16_storage_kernel.device),
            rhs_f16,
            inner,
            cols,
        )?;
        self.run_prepared(&prepared, lhs, rows)
    }

    /// Multiply `lhs` (rows × inner) by a Q4_K-packed rhs in file layout
    /// `[cols, inner]` (one output row per `inner` values), decoded directly
    /// in the kernel with F32 accumulation. Uploads rhs for this call only;
    /// use [`PreparedMatMul::resident_q4k`] + [`MatMul::run_prepared`] to keep
    /// it resident across calls.
    ///
    /// # Errors
    ///
    /// Shape/layout errors or any Vulkan dispatch failure.
    #[cfg(feature = "shader-q4k")]
    pub fn run_q4k(
        &self,
        lhs: &[f32],
        rhs_q4k: &[u8],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let prepared = PreparedMatMul::resident_q4k(
            Arc::clone(&self.q4k_kernel.device),
            rhs_q4k,
            inner,
            cols,
        )?;
        self.run_prepared(&prepared, lhs, rows)
    }

    /// Multiply `lhs` (rows × inner) by a Q6_K-packed rhs in file layout
    /// `[cols, inner]` (one output row per `inner` values), decoded directly
    /// in the kernel with F32 accumulation. Uploads rhs for this call only;
    /// use [`PreparedMatMul::resident_q6k`] + [`MatMul::run_prepared`] to keep
    /// it resident across calls.
    ///
    /// # Errors
    ///
    /// Shape/layout errors or any Vulkan dispatch failure.
    #[cfg(feature = "shader-q6k")]
    pub fn run_q6k(
        &self,
        lhs: &[f32],
        rhs_q6k: &[u8],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let prepared = PreparedMatMul::resident_q6k(
            Arc::clone(&self.q6k_kernel.device),
            rhs_q6k,
            inner,
            cols,
        )?;
        self.run_prepared(&prepared, lhs, rows)
    }

    /// Multiply `lhs` (rows × inner) by a Q5_K-packed rhs in file layout
    /// `[cols, inner]` (one output row per `inner` values), decoded directly
    /// in the kernel with F32 accumulation. Uploads rhs for this call only;
    /// use [`PreparedMatMul::resident_q5k`] + [`MatMul::run_prepared`] to keep
    /// it resident across calls.
    ///
    /// # Errors
    ///
    /// Shape/layout errors or any Vulkan dispatch failure.
    #[cfg(feature = "shader-q5k")]
    pub fn run_q5k(
        &self,
        lhs: &[f32],
        rhs_q5k: &[u8],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let prepared = PreparedMatMul::resident_q5k(
            Arc::clone(&self.q5k_kernel.device),
            rhs_q5k,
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
        // Word-based shader reads: bind the zero-padded word range, not the
        // exact 34-byte block count (an odd count ends two bytes into a word).
        let rhs_bytes = q8_0_word_padded_bytes(
            rhs_blocks
                .checked_mul(Q8_0_BLOCK_BYTES)
                .ok_or_else(invalid_shape)?,
        );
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
        lhs_buf.write(lhs_data)?;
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

    #[cfg(feature = "shader-q4k")]
    fn run_rhs_q4k(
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
            || !inner.is_multiple_of(Q4_K_BLOCK_VALUES)
        {
            return Err(invalid_shape());
        }
        let rhs_blocks = rhs_elements / Q4_K_BLOCK_VALUES;
        // A 144-byte block is a whole number of words, so the exact byte
        // count is already word aligned: `byte_at` can never read past the
        // descriptor (last byte -> word (len-1)/4 = len/4 - 1).
        let rhs_bytes = rhs_blocks
            .checked_mul(Q4_K_BLOCK_BYTES)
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
        self.q4k_kernel.device.info.admit(&CapacityRequirements {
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
        let device = &self.q4k_kernel.device;
        let mut allocs = 0u64;
        MatMulScratch::ensure_slot(&mut scratch.lhs, device, lhs_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.output, device, output_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.shape, device, dims_bytes.len(), &mut allocs)?;
        scratch.alloc_count += allocs;
        let reused = allocs == 0;
        let lhs_buf = &scratch.lhs.as_ref().expect("ensured").buf;
        let out_buf = &scratch.output.as_ref().expect("ensured").buf;
        let shape_buf = &scratch.shape.as_ref().expect("ensured").buf;
        lhs_buf.write(lhs_data)?;
        shape_buf.write(&dims_bytes)?;
        let bytes = self.q4k_kernel.dispatch(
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

    #[cfg(feature = "shader-q6k")]
    fn run_rhs_q6k(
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
            || !inner.is_multiple_of(Q6_K_BLOCK_VALUES)
        {
            return Err(invalid_shape());
        }
        let rhs_blocks = rhs_elements / Q6_K_BLOCK_VALUES;
        // Word-based shader reads: bind the zero-padded word range, not the
        // exact 210-byte block count (52.5 words per block).
        let rhs_bytes = q6k_word_padded_bytes(
            rhs_blocks
                .checked_mul(Q6_K_BLOCK_BYTES)
                .ok_or_else(invalid_shape)?,
        );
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
        self.q6k_kernel.device.info.admit(&CapacityRequirements {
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
        let device = &self.q6k_kernel.device;
        let mut allocs = 0u64;
        MatMulScratch::ensure_slot(&mut scratch.lhs, device, lhs_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.output, device, output_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.shape, device, dims_bytes.len(), &mut allocs)?;
        scratch.alloc_count += allocs;
        let reused = allocs == 0;
        let lhs_buf = &scratch.lhs.as_ref().expect("ensured").buf;
        let out_buf = &scratch.output.as_ref().expect("ensured").buf;
        let shape_buf = &scratch.shape.as_ref().expect("ensured").buf;
        lhs_buf.write(lhs_data)?;
        shape_buf.write(&dims_bytes)?;
        let bytes = self.q6k_kernel.dispatch(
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

    fn run_rhs_iq4_xs(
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
            || !inner.is_multiple_of(IQ4_XS_BLOCK_VALUES)
        {
            return Err(invalid_shape());
        }
        let rhs_bytes = rhs_elements / IQ4_XS_BLOCK_VALUES * IQ4_XS_BLOCK_BYTES;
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
        self.iq4_xs_kernel
            .device
            .info
            .admit(&CapacityRequirements {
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
        let device = &self.iq4_xs_kernel.device;
        let mut allocs = 0u64;
        MatMulScratch::ensure_slot(&mut scratch.lhs, device, lhs_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.output, device, output_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.shape, device, dims_bytes.len(), &mut allocs)?;
        scratch.alloc_count += allocs;
        let reused = allocs == 0;
        let lhs_buf = &scratch.lhs.as_ref().expect("ensured").buf;
        let out_buf = &scratch.output.as_ref().expect("ensured").buf;
        let shape_buf = &scratch.shape.as_ref().expect("ensured").buf;
        lhs_buf.write(lhs_data)?;
        shape_buf.write(&dims_bytes)?;
        let bytes = self.iq4_xs_kernel.dispatch(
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

    #[cfg(feature = "shader-q5k")]
    fn run_rhs_q5k(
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
            || !inner.is_multiple_of(Q5_K_BLOCK_VALUES)
        {
            return Err(invalid_shape());
        }
        let rhs_blocks = rhs_elements / Q5_K_BLOCK_VALUES;
        // A 176-byte block is a whole number of words, so the exact byte
        // count is already word aligned: `byte_at` can never read past the
        // descriptor (last byte -> word (len-1)/4 = len/4 - 1).
        let rhs_bytes = rhs_blocks
            .checked_mul(Q5_K_BLOCK_BYTES)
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
        self.q5k_kernel.device.info.admit(&CapacityRequirements {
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
        let device = &self.q5k_kernel.device;
        let mut allocs = 0u64;
        MatMulScratch::ensure_slot(&mut scratch.lhs, device, lhs_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.output, device, output_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.shape, device, dims_bytes.len(), &mut allocs)?;
        scratch.alloc_count += allocs;
        let reused = allocs == 0;
        let lhs_buf = &scratch.lhs.as_ref().expect("ensured").buf;
        let out_buf = &scratch.output.as_ref().expect("ensured").buf;
        let shape_buf = &scratch.shape.as_ref().expect("ensured").buf;
        lhs_buf.write(lhs_data)?;
        shape_buf.write(&dims_bytes)?;
        let bytes = self.q5k_kernel.dispatch(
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

    #[cfg(feature = "shader-f16-storage")]
    fn run_rhs_f16_storage(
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
        if rows == 0 || inner == 0 || cols == 0 || lhs.len() != lhs_len {
            return Err(invalid_shape());
        }
        // Word-based shader reads: bind the zero-padded word range, not the
        // exact half count (an odd count ends two bytes into a word).
        let rhs_bytes = f16_word_padded_bytes(
            rhs_elements
                .checked_mul(size_of::<u16>())
                .ok_or_else(invalid_shape)?,
        );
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
        self.f16_storage_kernel
            .device
            .info
            .admit(&CapacityRequirements {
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
        let device = &self.f16_storage_kernel.device;
        let mut allocs = 0u64;
        MatMulScratch::ensure_slot(&mut scratch.lhs, device, lhs_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.output, device, output_bytes, &mut allocs)?;
        MatMulScratch::ensure_slot(&mut scratch.shape, device, dims_bytes.len(), &mut allocs)?;
        scratch.alloc_count += allocs;
        let reused = allocs == 0;
        let lhs_buf = &scratch.lhs.as_ref().expect("ensured").buf;
        let out_buf = &scratch.output.as_ref().expect("ensured").buf;
        let shape_buf = &scratch.shape.as_ref().expect("ensured").buf;
        lhs_buf.write(lhs_data)?;
        shape_buf.write(&dims_bytes)?;
        let bytes = self.f16_storage_kernel.dispatch(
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
        lhs_buf.write(lhs_data)?;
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

/// Row-major `C = A * B` where `B` is stored in GGUF file order `[cols, inner]`.
///
/// Avoids transposing multi-gigabyte decoded GGUF weights on the host.
pub struct MatMulNt {
    kernel: Kernel,
}

impl MatMulNt {
    /// Build the pipeline from the compile-time-embedded SPIR-V.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(MATMUL_NT_SPIRV))?,
        })
    }

    /// Multiply `lhs` (`rows x inner`) by `rhs` stored as `[cols, inner]`.
    ///
    /// # Errors
    ///
    /// Shape/layout errors or any Vulkan dispatch failure.
    pub fn run(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let lhs_len = rows.checked_mul(inner).ok_or_else(invalid_shape)?;
        let rhs_len = cols.checked_mul(inner).ok_or_else(invalid_shape)?;
        let output_len = rows.checked_mul(cols).ok_or_else(invalid_shape)?;
        if rows == 0 || inner == 0 || cols == 0 || lhs.len() != lhs_len || rhs.len() != rhs_len {
            return Err(invalid_shape());
        }
        let as_u32 = |v: usize| u32::try_from(v).map_err(|_| invalid_shape());
        let dims = [as_u32(rows)?, as_u32(inner)?, as_u32(cols)?];
        let dims_bytes: Vec<u8> = dims.iter().flat_map(|d| d.to_le_bytes()).collect();
        let as_u64 = |v: usize| {
            u64::try_from(v).map_err(|_| VkError::Device("matmul_nt: buffer too large".into()))
        };
        let output_byte_len = output_len
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid_shape)?;
        let lhs_bytes = as_u64(
            lhs_len
                .checked_mul(size_of::<f32>())
                .ok_or_else(invalid_shape)?,
        )?;
        let rhs_bytes = as_u64(
            rhs_len
                .checked_mul(size_of::<f32>())
                .ok_or_else(invalid_shape)?,
        )?;
        let output_bytes = as_u64(output_byte_len)?;
        let tile = usize::try_from(TILE).expect("8 fits usize");
        let groups_x = as_u32(rows.div_ceil(tile))?;
        let groups_y = as_u32(cols.div_ceil(tile))?;
        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [groups_x, groups_y, 1],
            storage_range: lhs_bytes.max(rhs_bytes).max(output_bytes),
            ..CapacityRequirements::default()
        })?;
        let lhs_buf = GpuBuffer::new(&self.kernel.device, f32_bytes(lhs))?;
        let rhs_buf = GpuBuffer::new(&self.kernel.device, f32_bytes(rhs))?;
        let out_buf = GpuBuffer::resident_zeroed(Arc::clone(&self.kernel.device), output_byte_len)?;
        let shape_buf = GpuBuffer::new(&self.kernel.device, &dims_bytes)?;
        let bytes = self.kernel.dispatch(
            &[&lhs_buf, &rhs_buf, &out_buf, &shape_buf],
            [
                lhs_bytes,
                rhs_bytes,
                output_bytes,
                as_u64(dims_bytes.len())?,
            ],
            2,
            output_byte_len,
            [groups_x, groups_y, 1],
        )?;
        Ok(f32_from_bytes(&bytes))
    }
}

#[cfg(test)]
#[path = "matmul/tests.rs"]
mod tests;
