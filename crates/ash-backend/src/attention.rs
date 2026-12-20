//! Scaled dot-product attention composed from the matmul + softmax kernels.
//!
//! Q/V are token-major (`[token, head, width]`), K is head-blocked
//! (`[head, head_dim, seq_k]`), and output is token-major
//! (`[token, head, value_dim]`). K's transpose is the caller's decision.

use crate::{
    VkError,
    compute::{
        GpuBuffer, Kernel, MASKED_ATTENTION_F16_SPIRV, MASKED_ATTENTION_Q8_0_SPIRV,
        MASKED_ATTENTION_SPIRV, f32_bytes, f32_from_bytes, spirv_words,
    },
    dequant_q8_0::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES},
    device::{CapacityRequirements, VulkanDevice},
    matmul::MatMul,
    softmax::Softmax,
};
use std::sync::Arc;

/// Matrix shapes for one or more attention heads.
#[derive(Debug, Clone, Copy)]
pub struct AttentionShape {
    /// Query rows.
    pub seq_q: usize,
    /// Key/value rows.
    pub seq_k: usize,
    /// Per-head query/key width.
    pub head_dim: usize,
    /// Per-head value width.
    pub value_dim: usize,
    /// Number of heads concatenated in each input matrix.
    pub heads: usize,
}

/// `softmax(Q · Kᵀ / sqrt(head_dim)) · V`.
pub struct Attention {
    scores: MatMul,
    probabilities: Softmax,
    output: MatMul,
}

fn validate_shapes(
    q: &[f32],
    k_t: &[f32],
    v: &[f32],
    shape: AttentionShape,
) -> Result<(), VkError> {
    let invalid =
        || VkError::Device("attention: non-empty shapes must match all input lengths".into());
    let dim = shape
        .head_dim
        .checked_mul(shape.heads)
        .ok_or_else(invalid)?;
    let value = shape
        .value_dim
        .checked_mul(shape.heads)
        .ok_or_else(invalid)?;
    let q_len = shape.seq_q.checked_mul(dim).ok_or_else(invalid)?;
    let k_len = dim.checked_mul(shape.seq_k).ok_or_else(invalid)?;
    let v_len = shape.seq_k.checked_mul(value).ok_or_else(invalid)?;
    if shape.seq_q == 0
        || shape.seq_k == 0
        || shape.head_dim == 0
        || shape.value_dim == 0
        || shape.heads == 0
        || q.len() != q_len
        || k_t.len() != k_len
        || v.len() != v_len
    {
        return Err(invalid());
    }
    Ok(())
}

impl Attention {
    /// Three pipelines: score matmul, scaled softmax, output matmul.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            scores: MatMul::new(Arc::clone(&device))?,
            probabilities: Softmax::new(Arc::clone(&device))?,
            output: MatMul::new(device)?,
        })
    }

    /// Run `heads` parallel heads over token-major Q/V and head-blocked Kᵀ.
    ///
    /// ponytail: split/concat on the host; no dedicated shader until a
    /// profiled real checkpoint shows the copies dominate.
    pub fn run(
        &self,
        q: &[f32],
        k_t: &[f32],
        v: &[f32],
        shape: AttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        self.run_masked(q, k_t, v, shape, None)
    }

    /// Additive `seq_q × seq_k` mask applied to scaled scores before softmax;
    /// `-INFINITY` blocks a key. Each query needs at least one unmasked key.
    pub fn run_masked(
        &self,
        q: &[f32],
        k_t: &[f32],
        v: &[f32],
        shape: AttentionShape,
        mask: Option<&[f32]>,
    ) -> Result<Vec<f32>, VkError> {
        validate_shapes(q, k_t, v, shape)?;
        if let Some(mask) = mask {
            let len = shape
                .seq_q
                .checked_mul(shape.seq_k)
                .ok_or_else(|| VkError::Device("attention: mask length overflow".into()))?;
            if mask.len() != len {
                return Err(VkError::Device(
                    "attention: mask must be seq_q * seq_k".into(),
                ));
            }
        }
        if shape.heads == 1 {
            return self.run_single(q, k_t, v, shape, mask);
        }
        let k_stride = shape
            .head_dim
            .checked_mul(shape.seq_k)
            .ok_or_else(|| VkError::Device("attention: head stride overflow".into()))?;
        let capacity = shape
            .seq_q
            .checked_mul(shape.heads)
            .and_then(|tokens| tokens.checked_mul(shape.value_dim))
            .ok_or_else(|| VkError::Device("attention: output overflow".into()))?;
        let mut out = vec![0.0; capacity];
        for head in 0..shape.heads {
            let k_start = head * k_stride;
            let mut q_head = Vec::with_capacity(shape.seq_q * shape.head_dim);
            for token in 0..shape.seq_q {
                let start = token * shape.heads * shape.head_dim + head * shape.head_dim;
                q_head.extend_from_slice(&q[start..start + shape.head_dim]);
            }
            let mut v_head = Vec::with_capacity(shape.seq_k * shape.value_dim);
            for token in 0..shape.seq_k {
                let start = token * shape.heads * shape.value_dim + head * shape.value_dim;
                v_head.extend_from_slice(&v[start..start + shape.value_dim]);
            }
            let head_out = self.run_single(
                &q_head,
                &k_t[k_start..k_start + k_stride],
                &v_head,
                AttentionShape { heads: 1, ..shape },
                mask,
            )?;
            for token in 0..shape.seq_q {
                let src = token * shape.value_dim;
                let dst = token * shape.heads * shape.value_dim + head * shape.value_dim;
                out[dst..dst + shape.value_dim]
                    .copy_from_slice(&head_out[src..src + shape.value_dim]);
            }
        }
        Ok(out)
    }

    fn run_single(
        &self,
        q: &[f32],
        k_t: &[f32],
        v: &[f32],
        shape: AttentionShape,
        mask: Option<&[f32]>,
    ) -> Result<Vec<f32>, VkError> {
        // Head dimensions are far below u16::MAX in every model we target;
        // the bound keeps the f32 conversion lossless for clippy and math.
        let dim = u16::try_from(shape.head_dim)
            .map_err(|_| VkError::Device("attention: head_dim exceeds u16::MAX".into()))?;
        let scale = 1.0 / f32::from(dim).sqrt();
        let scores = self
            .scores
            .run(q, k_t, shape.seq_q, shape.head_dim, shape.seq_k)?;
        let weights = match mask {
            Some(mask) => {
                let masked: Vec<f32> = scores
                    .iter()
                    .zip(mask)
                    .map(|(score, bias)| score * scale + bias)
                    .collect();
                self.probabilities.run(&masked, shape.seq_q, shape.seq_k)?
            }
            None => self
                .probabilities
                .run_scaled(&scores, shape.seq_q, shape.seq_k, scale)?,
        };
        self.output
            .run(&weights, v, shape.seq_q, shape.seq_k, shape.value_dim)
    }
}

/// `local_size_x` of `shaders/masked_attention.comp`.
const MASKED_ATTENTION_LOCAL_SIZE: u32 = 64;

/// Encoded byte length of `n` values stored as `Q8_0` blocks (tail padded).
pub(crate) fn q8_0_block_bytes(n: usize) -> usize {
    n.div_ceil(Q8_0_BLOCK_VALUES) * Q8_0_BLOCK_BYTES
}

/// Shapes for one fused masked GQA attention dispatch.
#[derive(Debug, Clone, Copy)]
pub struct MaskedAttentionShape {
    /// Query rows (decode: one, or a short chunk).
    pub query_rows: usize,
    /// Key/value rows visible so far.
    pub key_rows: usize,
    /// Query heads.
    pub heads: usize,
    /// Key/value heads; `heads` must be a multiple of it.
    pub kv_heads: usize,
    /// Per-head query/key/value width.
    pub head_dim: usize,
}

/// Device-resident K/V staging for the f32 masked-attention decode path.
///
/// One packed `q || K || V` storage buffer sized to `capacity` key rows keeps
/// the prefix on the device, so a decode step uploads only its query and the
/// newly appended K/V row. The buffer grows by doubling (re-staging the synced
/// prefix once), and `synced` tracks the leading rows that mirror the host K/V
/// so a rewind or a rolled-back dispatch never reads stale rows.
pub struct ResidentKv {
    capacity: usize,
    kv_width: usize,
    query_width: usize,
    packed: Option<GpuBuffer<'static>>,
    synced: usize,
    uploaded: u64,
}

/// Smallest resident allocation; growth doubles from here.
const MIN_RESIDENT_ROWS: usize = 8;

impl ResidentKv {
    /// Empty staging with no device buffer yet.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            capacity: 0,
            kv_width: 0,
            query_width: 0,
            packed: None,
            synced: 0,
            uploaded: 0,
        }
    }

    /// Key rows the buffer can hold without reallocating.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Leading key rows known to mirror the host K/V.
    #[must_use]
    pub const fn synced(&self) -> usize {
        self.synced
    }

    /// Bytes uploaded into the resident buffer since creation.
    #[must_use]
    pub const fn uploaded(&self) -> u64 {
        self.uploaded
    }

    /// Forget rows past `rows` (rewind or rolled-back dispatch).
    pub fn truncate(&mut self, rows: usize) {
        self.synced = self.synced.min(rows);
    }

    /// Packed buffer size in bytes for the current capacity.
    fn packed_bytes(&self) -> usize {
        (self.query_width + 2 * self.capacity * self.kv_width) * size_of::<f32>()
    }

    fn buffer(&self) -> Result<&GpuBuffer<'static>, VkError> {
        self.packed
            .as_ref()
            .ok_or_else(|| VkError::Device("masked attention: resident buffer not prepared".into()))
    }

    /// Grow by doubling until `rows` key rows fit, preserving synced rows.
    fn prepare(
        &mut self,
        device: &Arc<VulkanDevice>,
        rows: usize,
        kv_width: usize,
        query_width: usize,
    ) -> Result<(), VkError> {
        if self.kv_width != kv_width || self.query_width != query_width {
            *self = Self {
                kv_width,
                query_width,
                ..Self::empty()
            };
        }
        if rows <= self.capacity && self.packed.is_some() {
            return Ok(());
        }
        let capacity = rows
            .max(self.capacity.saturating_mul(2))
            .max(MIN_RESIDENT_ROWS);
        let kv_bytes = kv_width
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        let query_bytes = query_width
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        let new_len = capacity
            .checked_mul(kv_bytes)
            .and_then(|kv| kv.checked_mul(2))
            .and_then(|both| both.checked_add(query_bytes))
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        let bytes = match &self.packed {
            Some(old) => {
                let old_data = crate::raw::read_host_memory(
                    device.logical(),
                    old.memory,
                    self.packed_bytes(),
                )?;
                let mut bytes = vec![0_u8; new_len];
                bytes[..query_bytes].copy_from_slice(&old_data[..query_bytes]);
                let keep = self.synced * kv_bytes;
                bytes[query_bytes..query_bytes + keep]
                    .copy_from_slice(&old_data[query_bytes..query_bytes + keep]);
                let old_values = query_bytes + self.capacity * kv_bytes;
                let new_values = query_bytes + capacity * kv_bytes;
                bytes[new_values..new_values + keep]
                    .copy_from_slice(&old_data[old_values..old_values + keep]);
                bytes
            }
            None => vec![0_u8; new_len],
        };
        self.packed = Some(GpuBuffer::resident(Arc::clone(device), &bytes)?);
        self.capacity = capacity;
        let uploaded = u64::try_from(new_len)
            .map_err(|_| VkError::Device("masked attention: buffer too large".into()))?;
        self.uploaded = self.uploaded.saturating_add(uploaded);
        Ok(())
    }

    /// Write one contiguous float range at `float_offset`.
    fn write_floats(&mut self, float_offset: usize, values: &[f32]) -> Result<(), VkError> {
        let bytes = f32_bytes(values);
        let offset = float_offset
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        self.buffer()?.write_at(offset, &bytes)?;
        let uploaded = u64::try_from(bytes.len())
            .map_err(|_| VkError::Device("masked attention: buffer too large".into()))?;
        self.uploaded = self.uploaded.saturating_add(uploaded);
        Ok(())
    }

    fn write_query(&mut self, q: &[f32]) -> Result<(), VkError> {
        self.write_floats(0, q)
    }

    /// Mirror the whole prefix after a desync or a reallocation.
    fn stage_prefix(&mut self, keys: &[f32], values: &[f32], rows: usize) -> Result<(), VkError> {
        let len = rows
            .checked_mul(self.kv_width)
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        self.write_floats(self.query_width, &keys[..len])?;
        let values_offset = self.query_width + self.capacity * self.kv_width;
        self.write_floats(values_offset, &values[..len])?;
        self.synced = rows;
        Ok(())
    }

    /// Append the row at `row`, keeping the synced prefix in step.
    fn append_row(&mut self, row: usize, key: &[f32], value: &[f32]) -> Result<(), VkError> {
        let key_offset = self.query_width + row * self.kv_width;
        self.write_floats(key_offset, key)?;
        let value_offset = self.query_width + self.capacity * self.kv_width + row * self.kv_width;
        self.write_floats(value_offset, value)?;
        self.synced = row + 1;
        Ok(())
    }
}

impl std::fmt::Debug for ResidentKv {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResidentKv")
            .field("capacity", &self.capacity)
            .field("kv_width", &self.kv_width)
            .field("query_width", &self.query_width)
            .field("synced", &self.synced)
            .field("uploaded", &self.uploaded)
            .finish_non_exhaustive()
    }
}

/// Device-resident K/V staging for the stored-form (F16 and Q8_0) decode
/// paths.
///
/// One packed `K || V` byte buffer sized to `capacity` key rows keeps the
/// stored blocks on the device, so a decode step uploads only its query and
/// the newly appended K/V row. K lives in the first `capacity * row_bytes`
/// bytes and V in the matching second region. The stored-form shaders derive
/// the value base from the dispatched key-row word and have no separate
/// capacity word, so the resident dispatch reports `capacity` rows and masks
/// the live tail. `synced` tracks the leading rows that mirror the host K/V,
/// so a rewind or a rolled-back dispatch never reads stale rows.
pub struct ResidentKvBlocks {
    capacity: usize,
    row_bytes: usize,
    packed: Option<GpuBuffer<'static>>,
    synced: usize,
    uploaded: u64,
    /// Test-only fault injection for the capacity-fallback contract: a real
    /// `InsufficientCapacity` needs a device without host-visible coherent
    /// memory or a multi-gigabyte request, neither of which a test can portably
    /// produce.
    #[cfg(test)]
    forced_capacity_failure: bool,
}

impl ResidentKvBlocks {
    /// Empty staging with no device buffer yet.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            capacity: 0,
            row_bytes: 0,
            packed: None,
            synced: 0,
            uploaded: 0,
            #[cfg(test)]
            forced_capacity_failure: false,
        }
    }

    /// Key rows the buffer can hold without reallocating.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Leading key rows known to mirror the host K/V.
    #[must_use]
    pub const fn synced(&self) -> usize {
        self.synced
    }

    /// Bytes uploaded into the resident buffer since creation.
    #[must_use]
    pub const fn uploaded(&self) -> u64 {
        self.uploaded
    }

    /// Forget rows past `rows` (rewind or rolled-back dispatch).
    pub fn truncate(&mut self, rows: usize) {
        self.synced = self.synced.min(rows);
    }

    /// Force the next [`Self::prepare`] to report a capacity failure.
    #[cfg(test)]
    fn force_capacity_failure(&mut self) {
        self.forced_capacity_failure = true;
    }

    /// Packed buffer size in bytes: one K region plus one V region, rounded
    /// up to a shader word.
    fn packed_bytes(&self) -> usize {
        let bytes = self
            .capacity
            .saturating_mul(self.row_bytes)
            .saturating_mul(2);
        bytes.checked_add(3).map_or(bytes, |rounded| rounded & !3)
    }

    fn buffer(&self) -> Result<&GpuBuffer<'static>, VkError> {
        self.packed
            .as_ref()
            .ok_or_else(|| VkError::Device("masked attention: resident buffer not prepared".into()))
    }

    /// Grow by doubling until `rows` key rows fit, preserving synced rows.
    fn prepare(
        &mut self,
        device: &Arc<VulkanDevice>,
        rows: usize,
        row_bytes: usize,
    ) -> Result<(), VkError> {
        #[cfg(test)]
        if self.forced_capacity_failure {
            return Err(VkError::InsufficientCapacity {
                capability: "forced-for-test",
                required: 1,
                available: 0,
            });
        }
        if self.row_bytes != row_bytes {
            *self = Self {
                row_bytes,
                ..Self::empty()
            };
        }
        if rows <= self.capacity && self.packed.is_some() {
            return Ok(());
        }
        let capacity = rows
            .max(self.capacity.saturating_mul(2))
            .max(MIN_RESIDENT_ROWS);
        let new_len = capacity
            .checked_mul(row_bytes)
            .and_then(|kv| kv.checked_mul(2))
            .and_then(|both| both.checked_add(3))
            .map(|rounded| rounded & !3)
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        let bytes = match &self.packed {
            Some(old) => {
                let old_data = crate::raw::read_host_memory(
                    device.logical(),
                    old.memory,
                    self.packed_bytes(),
                )?;
                let mut bytes = vec![0_u8; new_len];
                let keep = self.synced * row_bytes;
                let old_values = self.capacity * row_bytes;
                let new_values = capacity * row_bytes;
                bytes[..keep].copy_from_slice(&old_data[..keep]);
                bytes[new_values..new_values + keep]
                    .copy_from_slice(&old_data[old_values..old_values + keep]);
                bytes
            }
            None => vec![0_u8; new_len],
        };
        self.packed = Some(GpuBuffer::resident(Arc::clone(device), &bytes)?);
        self.capacity = capacity;
        let uploaded = u64::try_from(new_len)
            .map_err(|_| VkError::Device("masked attention: buffer too large".into()))?;
        self.uploaded = self.uploaded.saturating_add(uploaded);
        Ok(())
    }

    /// Write `bytes` at `offset`, accounting the upload.
    fn write_bytes(&mut self, offset: usize, bytes: &[u8]) -> Result<(), VkError> {
        self.buffer()?.write_at(offset, bytes)?;
        let uploaded = u64::try_from(bytes.len())
            .map_err(|_| VkError::Device("masked attention: buffer too large".into()))?;
        self.uploaded = self.uploaded.saturating_add(uploaded);
        Ok(())
    }

    /// Append the stored row at `row`, keeping the synced prefix in step.
    fn append_row(&mut self, row: usize, key: &[u8], value: &[u8]) -> Result<(), VkError> {
        let offset = row
            .checked_mul(self.row_bytes)
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        self.write_bytes(offset, key)?;
        let value_offset = self
            .capacity
            .checked_mul(self.row_bytes)
            .and_then(|base| base.checked_add(offset))
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        self.write_bytes(value_offset, value)?;
        self.synced = row + 1;
        Ok(())
    }

    /// Mirror the whole prefix after a desync or a reallocation.
    fn stage_prefix(&mut self, keys: &[u8], values: &[u8], rows: usize) -> Result<(), VkError> {
        let len = rows
            .checked_mul(self.row_bytes)
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        self.write_bytes(0, &keys[..len])?;
        let offset = self
            .capacity
            .checked_mul(self.row_bytes)
            .ok_or_else(|| VkError::Device("masked attention: buffer too large".into()))?;
        self.write_bytes(offset, &values[..len])?;
        self.synced = rows;
        Ok(())
    }
}

impl std::fmt::Debug for ResidentKvBlocks {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResidentKvBlocks")
            .field("capacity", &self.capacity)
            .field("row_bytes", &self.row_bytes)
            .field("synced", &self.synced)
            .field("uploaded", &self.uploaded)
            .finish_non_exhaustive()
    }
}

/// Fused masked grouped-query attention with an online softmax.
///
/// One invocation owns one `(query row, query head)` and walks the key axis in
/// order, so the update recurrence matches the host reference
/// `llm::qwen35::masked_attention_rows`, which stays the reference path.
pub struct MaskedAttention {
    kernel: Kernel,
    half_kernel: Kernel,
    q8_kernel: Kernel,
}

impl MaskedAttention {
    /// Compile-time-embedded SPIR-V → shader module, layout and pipelines.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            kernel: Kernel::new(Arc::clone(&device), &spirv_words(MASKED_ATTENTION_SPIRV))?,
            half_kernel: Kernel::new(
                Arc::clone(&device),
                &spirv_words(MASKED_ATTENTION_F16_SPIRV),
            )?,
            q8_kernel: Kernel::new(device, &spirv_words(MASKED_ATTENTION_Q8_0_SPIRV))?,
        })
    }

    /// Attend `query_rows` rows over `key_rows` keys.
    ///
    /// `q` is `[query_rows, heads, head_dim]`, `k` and `v` are
    /// `[key_rows, kv_heads, head_dim]`, `mask` is the additive
    /// `[query_rows, key_rows]` row (`-INFINITY` blocks a key) and the output
    /// is `[query_rows, heads, head_dim]`.
    pub fn run(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        mask: &[f32],
        shape: MaskedAttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device(
                "masked attention: non-empty shapes matching all input lengths required".into(),
            )
        };
        let MaskedAttentionShape {
            query_rows,
            key_rows,
            heads,
            kv_heads,
            head_dim,
        } = shape;
        let query_width = heads.checked_mul(head_dim).ok_or_else(invalid)?;
        let kv_width = kv_heads.checked_mul(head_dim).ok_or_else(invalid)?;
        let query_len = query_rows.checked_mul(query_width).ok_or_else(invalid)?;
        let key_len = key_rows.checked_mul(kv_width).ok_or_else(invalid)?;
        let mask_len = query_rows.checked_mul(key_rows).ok_or_else(invalid)?;
        if query_rows == 0
            || key_rows == 0
            || heads == 0
            || kv_heads == 0
            || head_dim == 0
            || heads % kv_heads != 0
            || q.len() != query_len
            || k.len() != key_len
            || v.len() != key_len
            || mask.len() != mask_len
        {
            return Err(invalid());
        }
        if mask
            .iter()
            .any(|value| value.is_nan() || *value == f32::INFINITY)
        {
            return Err(VkError::Device(
                "masked attention: mask must be finite or negative infinity".into(),
            ));
        }
        let mut dims = [0_u32; 5];
        for (slot, value) in dims
            .iter_mut()
            .zip([query_rows, key_rows, heads, kv_heads, head_dim])
        {
            *slot = u32::try_from(value)
                .map_err(|_| VkError::Device("masked attention: dimension exceeds u32".into()))?;
        }
        let packed: Vec<f32> = q.iter().chain(k).chain(v).copied().collect();
        let packed_bytes = f32_bytes(&packed);
        let mask_bytes = f32_bytes(mask);
        // The shader strides K/V by capacity; staging packs exactly key_rows.
        let params_bytes: Vec<u8> = dims
            .iter()
            .copied()
            .chain([dims[1]])
            .flat_map(u32::to_le_bytes)
            .collect();
        let output_bytes = query_len
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid)?;
        let invocations = query_rows.checked_mul(heads).ok_or_else(invalid)?;
        let workgroups = u32::try_from(invocations.div_ceil(MASKED_ATTENTION_LOCAL_SIZE as usize))
            .map_err(|_| VkError::Device("masked attention: too many workgroups".into()))?;
        let storage = [
            packed_bytes.len(),
            mask_bytes.len(),
            output_bytes,
            params_bytes.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let storage = u64::try_from(storage)
            .map_err(|_| VkError::Device("masked attention: buffer too large".into()))?;
        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: storage,
            ..CapacityRequirements::default()
        })?;
        let size = |len: usize| {
            u64::try_from(len)
                .map_err(|_| VkError::Device("masked attention: buffer too large".into()))
        };
        let sizes = [
            size(packed_bytes.len())?,
            size(mask_bytes.len())?,
            size(output_bytes)?,
            size(params_bytes.len())?,
        ];
        let packed_buffer = GpuBuffer::new(&self.kernel.device, &packed_bytes)?;
        let mask_buffer = GpuBuffer::new(&self.kernel.device, &mask_bytes)?;
        let output_buffer = GpuBuffer::new(&self.kernel.device, &vec![0_u8; output_bytes])?;
        let params_buffer = GpuBuffer::new(&self.kernel.device, &params_bytes)?;
        let result = self.kernel.dispatch(
            &[packed_buffer, mask_buffer, output_buffer, params_buffer],
            sizes,
            2,
            output_bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }

    /// Attend over stored f16 K/V without decoding them to f32 first.
    ///
    /// `k` and `v` are raw f16 bits in `[key_rows, kv_heads, head_dim]` order;
    /// `q`, `mask` and the output shape match [`Self::run`].
    pub fn run_f16(
        &self,
        q: &[f32],
        k: &[u16],
        v: &[u16],
        mask: &[f32],
        shape: MaskedAttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device(
                "masked attention: non-empty shapes matching all input lengths required".into(),
            )
        };
        let (dims, [query_len, key_len, mask_len]) = shape.dims()?;
        if q.len() != query_len
            || k.len() != key_len
            || v.len() != key_len
            || mask.len() != mask_len
        {
            return Err(invalid());
        }
        if mask
            .iter()
            .any(|value| value.is_nan() || *value == f32::INFINITY)
        {
            return Err(VkError::Device(
                "masked attention: mask must be finite or negative infinity".into(),
            ));
        }
        let mut query_mask = Vec::with_capacity(query_len + mask_len);
        query_mask.extend_from_slice(q);
        query_mask.extend_from_slice(mask);
        let query_mask_bytes = f32_bytes(&query_mask);
        let halves: Vec<u16> = k.iter().chain(v).copied().collect();
        let mut words = Vec::with_capacity(halves.len().div_ceil(2));
        for pair in halves.chunks(2) {
            let high = pair.get(1).map_or(0, |&value| u32::from(value) << 16);
            words.push(u32::from(pair[0]) | high);
        }
        let word_bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let params_bytes: Vec<u8> = dims.iter().flat_map(|value| value.to_le_bytes()).collect();
        let output_bytes = query_len
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid)?;
        let invocations = shape
            .query_rows
            .checked_mul(shape.heads)
            .ok_or_else(invalid)?;
        let workgroups = u32::try_from(invocations.div_ceil(MASKED_ATTENTION_LOCAL_SIZE as usize))
            .map_err(|_| VkError::Device("masked attention: too many workgroups".into()))?;
        let storage = [
            query_mask_bytes.len(),
            word_bytes.len(),
            output_bytes,
            params_bytes.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let storage = u64::try_from(storage)
            .map_err(|_| VkError::Device("masked attention: buffer too large".into()))?;
        self.half_kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: storage,
            ..CapacityRequirements::default()
        })?;
        let size = |len: usize| {
            u64::try_from(len)
                .map_err(|_| VkError::Device("masked attention: buffer too large".into()))
        };
        let sizes = [
            size(query_mask_bytes.len())?,
            size(word_bytes.len())?,
            size(output_bytes)?,
            size(params_bytes.len())?,
        ];
        let query_mask_buffer = GpuBuffer::new(&self.half_kernel.device, &query_mask_bytes)?;
        let word_buffer = GpuBuffer::new(&self.half_kernel.device, &word_bytes)?;
        let output_buffer = GpuBuffer::new(&self.half_kernel.device, &vec![0_u8; output_bytes])?;
        let params_buffer = GpuBuffer::new(&self.half_kernel.device, &params_bytes)?;
        let result = self.half_kernel.dispatch(
            &[query_mask_buffer, word_buffer, output_buffer, params_buffer],
            sizes,
            2,
            output_bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }

    /// Attend over stored Q8_0 K/V without decoding them to f32 first.
    ///
    /// `k` and `v` are raw Q8_0 blocks in `[key_rows, kv_heads, head_dim]`
    /// order: each head row is `head_dim` values as 34-byte blocks (`f16`
    /// scale plus 32 `int8` quants), tail-padded to a block multiple. `q`,
    /// `mask` and the output shape match [`Self::run`].
    pub fn run_q8_0(
        &self,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        mask: &[f32],
        shape: MaskedAttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device(
                "masked attention: non-empty shapes matching all input lengths required".into(),
            )
        };
        let (dims, [query_len, _, mask_len]) = shape.dims()?;
        let kv_bytes = shape
            .key_rows
            .checked_mul(shape.kv_heads)
            .and_then(|rows| rows.checked_mul(q8_0_block_bytes(shape.head_dim)))
            .ok_or_else(invalid)?;
        let total_bytes = kv_bytes.checked_mul(2).ok_or_else(invalid)?;
        if q.len() != query_len
            || k.len() != kv_bytes
            || v.len() != kv_bytes
            || mask.len() != mask_len
        {
            return Err(invalid());
        }
        if u32::try_from(total_bytes).is_err() {
            return Err(VkError::Device(
                "masked attention: dimension exceeds u32".into(),
            ));
        }
        if mask
            .iter()
            .any(|value| value.is_nan() || *value == f32::INFINITY)
        {
            return Err(VkError::Device(
                "masked attention: mask must be finite or negative infinity".into(),
            ));
        }
        let mut query_mask = Vec::with_capacity(query_len + mask_len);
        query_mask.extend_from_slice(q);
        query_mask.extend_from_slice(mask);
        let query_mask_bytes = f32_bytes(&query_mask);
        let mut blocks = Vec::with_capacity(total_bytes);
        blocks.extend_from_slice(k);
        blocks.extend_from_slice(v);
        let params_bytes: Vec<u8> = dims.iter().flat_map(|value| value.to_le_bytes()).collect();
        let output_bytes = query_len
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid)?;
        let invocations = shape
            .query_rows
            .checked_mul(shape.heads)
            .ok_or_else(invalid)?;
        let workgroups = u32::try_from(invocations.div_ceil(MASKED_ATTENTION_LOCAL_SIZE as usize))
            .map_err(|_| VkError::Device("masked attention: too many workgroups".into()))?;
        let storage = [
            query_mask_bytes.len(),
            blocks.len(),
            output_bytes,
            params_bytes.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let storage = u64::try_from(storage)
            .map_err(|_| VkError::Device("masked attention: buffer too large".into()))?;
        self.q8_kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: storage,
            ..CapacityRequirements::default()
        })?;
        let size = |len: usize| {
            u64::try_from(len)
                .map_err(|_| VkError::Device("masked attention: buffer too large".into()))
        };
        let sizes = [
            size(query_mask_bytes.len())?,
            size(blocks.len())?,
            size(output_bytes)?,
            size(params_bytes.len())?,
        ];
        let query_mask_buffer = GpuBuffer::new(&self.q8_kernel.device, &query_mask_bytes)?;
        let block_buffer = GpuBuffer::new(&self.q8_kernel.device, &blocks)?;
        let output_buffer = GpuBuffer::new(&self.q8_kernel.device, &vec![0_u8; output_bytes])?;
        let params_buffer = GpuBuffer::new(&self.q8_kernel.device, &params_bytes)?;
        let result = self.q8_kernel.dispatch(
            &[
                query_mask_buffer,
                block_buffer,
                output_buffer,
                params_buffer,
            ],
            sizes,
            2,
            output_bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }

    /// Attend one decode row over a device-resident f32 K/V prefix.
    ///
    /// `keys`/`values` are the full contiguous `[key_rows, kv_heads, head_dim]`
    /// prefix, used only to (re)stage the resident buffer; once it is in sync
    /// only the query and the appended row are uploaded. Only
    /// `query_rows == 1` is supported; prefill chunks keep using [`Self::run`].
    #[allow(clippy::too_many_lines)] // one dispatch: stage, upload, admit, bind
    pub fn run_resident(
        &self,
        resident: &mut ResidentKv,
        q: &[f32],
        keys: &[f32],
        values: &[f32],
        mask: &[f32],
        shape: MaskedAttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device(
                "masked attention: non-empty shapes matching all input lengths required".into(),
            )
        };
        if shape.query_rows != 1 {
            return Err(invalid());
        }
        if shape.key_rows == 0 {
            return Err(invalid());
        }
        let (dims, [query_len, key_len, mask_len]) = shape.dims()?;
        if q.len() != query_len
            || keys.len() != key_len
            || values.len() != key_len
            || mask.len() != mask_len
        {
            return Err(invalid());
        }
        if mask
            .iter()
            .any(|value| value.is_nan() || *value == f32::INFINITY)
        {
            return Err(VkError::Device(
                "masked attention: mask must be finite or negative infinity".into(),
            ));
        }
        let kv_width = shape
            .kv_heads
            .checked_mul(shape.head_dim)
            .ok_or_else(invalid)?;
        let query_width = shape
            .heads
            .checked_mul(shape.head_dim)
            .ok_or_else(invalid)?;
        resident.prepare(&self.kernel.device, shape.key_rows, kv_width, query_width)?;
        let row = shape.key_rows - 1;
        if resident.synced() == row {
            let start = row * kv_width;
            resident.append_row(
                row,
                &keys[start..start + kv_width],
                &values[start..start + kv_width],
            )?;
        } else {
            resident.stage_prefix(keys, values, shape.key_rows)?;
        }
        resident.write_query(q)?;
        let capacity = u32::try_from(resident.capacity())
            .map_err(|_| VkError::Device("masked attention: dimension exceeds u32".into()))?;
        let params_bytes: Vec<u8> = dims
            .iter()
            .copied()
            .chain([capacity])
            .flat_map(u32::to_le_bytes)
            .collect();
        let mask_bytes = f32_bytes(mask);
        let output_bytes = query_len
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid)?;
        let workgroups = u32::try_from(shape.heads.div_ceil(MASKED_ATTENTION_LOCAL_SIZE as usize))
            .map_err(|_| VkError::Device("masked attention: too many workgroups".into()))?;
        let packed_bytes = resident.packed_bytes();
        let storage = [
            packed_bytes,
            mask_bytes.len(),
            output_bytes,
            params_bytes.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let storage = u64::try_from(storage)
            .map_err(|_| VkError::Device("masked attention: buffer too large".into()))?;
        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: storage,
            ..CapacityRequirements::default()
        })?;
        let size = |len: usize| {
            u64::try_from(len)
                .map_err(|_| VkError::Device("masked attention: buffer too large".into()))
        };
        let sizes = [
            size(packed_bytes)?,
            size(mask_bytes.len())?,
            size(output_bytes)?,
            size(params_bytes.len())?,
        ];
        let mask_buffer = GpuBuffer::new(&self.kernel.device, &mask_bytes)?;
        let output_buffer = GpuBuffer::new(&self.kernel.device, &vec![0_u8; output_bytes])?;
        let params_buffer = GpuBuffer::new(&self.kernel.device, &params_bytes)?;
        let result = self.kernel.dispatch(
            &[
                resident.buffer()?,
                &mask_buffer,
                &output_buffer,
                &params_buffer,
            ],
            sizes,
            2,
            output_bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }

    /// Attend one decode row over a device-resident f16 K/V prefix.
    ///
    /// `keys`/`values` are the packed `[key_rows, kv_heads, head_dim]` f16 bits,
    /// used only to (re)stage the resident buffer; once it is in sync only the
    /// query and the appended row are uploaded. Only `query_rows == 1` is
    /// supported; prefill chunks keep using [`Self::run_f16`].
    pub fn run_f16_resident(
        &self,
        resident: &mut ResidentKvBlocks,
        q: &[f32],
        keys: &[u16],
        values: &[u16],
        mask: &[f32],
        shape: MaskedAttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device(
                "masked attention: non-empty shapes matching all input lengths required".into(),
            )
        };
        if shape.query_rows != 1 || shape.key_rows == 0 {
            return Err(invalid());
        }
        let (_, [query_len, key_len, mask_len]) = shape.dims()?;
        if q.len() != query_len
            || keys.len() != key_len
            || values.len() != key_len
            || mask.len() != mask_len
        {
            return Err(invalid());
        }
        if mask
            .iter()
            .any(|value| value.is_nan() || *value == f32::INFINITY)
        {
            return Err(VkError::Device(
                "masked attention: mask must be finite or negative infinity".into(),
            ));
        }
        let kv_width = shape
            .kv_heads
            .checked_mul(shape.head_dim)
            .ok_or_else(invalid)?;
        let row_bytes = kv_width.checked_mul(2).ok_or_else(invalid)?;
        resident.prepare(&self.half_kernel.device, shape.key_rows, row_bytes)?;
        let row = shape.key_rows - 1;
        if resident.synced() == row {
            let start = row.checked_mul(kv_width).ok_or_else(invalid)?;
            let key: Vec<u8> = keys[start..start + kv_width]
                .iter()
                .flat_map(|half| half.to_le_bytes())
                .collect();
            let value: Vec<u8> = values[start..start + kv_width]
                .iter()
                .flat_map(|half| half.to_le_bytes())
                .collect();
            resident.append_row(row, &key, &value)?;
        } else {
            let len = shape.key_rows.checked_mul(kv_width).ok_or_else(invalid)?;
            let key: Vec<u8> = keys[..len]
                .iter()
                .flat_map(|half| half.to_le_bytes())
                .collect();
            let value: Vec<u8> = values[..len]
                .iter()
                .flat_map(|half| half.to_le_bytes())
                .collect();
            resident.stage_prefix(&key, &value, shape.key_rows)?;
        }
        Self::dispatch_resident_blocks(&self.half_kernel, resident, q, mask, shape)
    }

    /// Attend one decode row over a device-resident Q8_0 K/V prefix.
    ///
    /// `k`/`v` are the packed `[key_rows, kv_heads, head_dim]` Q8_0 blocks, used
    /// only to (re)stage the resident buffer; once it is in sync only the query
    /// and the appended row are uploaded. Only `query_rows == 1` is supported;
    /// prefill chunks keep using [`Self::run_q8_0`].
    pub fn run_q8_0_resident(
        &self,
        resident: &mut ResidentKvBlocks,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        mask: &[f32],
        shape: MaskedAttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device(
                "masked attention: non-empty shapes matching all input lengths required".into(),
            )
        };
        if shape.query_rows != 1 || shape.key_rows == 0 {
            return Err(invalid());
        }
        let (_, [query_len, _, mask_len]) = shape.dims()?;
        let row_bytes = shape
            .kv_heads
            .checked_mul(q8_0_block_bytes(shape.head_dim))
            .ok_or_else(invalid)?;
        let kv_bytes = shape.key_rows.checked_mul(row_bytes).ok_or_else(invalid)?;
        if q.len() != query_len
            || k.len() != kv_bytes
            || v.len() != kv_bytes
            || mask.len() != mask_len
        {
            return Err(invalid());
        }
        if mask
            .iter()
            .any(|value| value.is_nan() || *value == f32::INFINITY)
        {
            return Err(VkError::Device(
                "masked attention: mask must be finite or negative infinity".into(),
            ));
        }
        resident.prepare(&self.q8_kernel.device, shape.key_rows, row_bytes)?;
        let row = shape.key_rows - 1;
        if resident.synced() == row {
            let start = row.checked_mul(row_bytes).ok_or_else(invalid)?;
            resident.append_row(
                row,
                &k[start..start + row_bytes],
                &v[start..start + row_bytes],
            )?;
        } else {
            resident.stage_prefix(&k[..kv_bytes], &v[..kv_bytes], shape.key_rows)?;
        }
        Self::dispatch_resident_blocks(&self.q8_kernel, resident, q, mask, shape)
    }

    /// Admit, bind and dispatch one stored-form resident decode row.
    ///
    /// The dispatched key-row word is the resident capacity and the mask is
    /// padded with `-INFINITY` past the live prefix, because the stored-form
    /// shaders derive the value base from that word and have no separate
    /// capacity word.
    fn dispatch_resident_blocks(
        kernel: &Kernel,
        resident: &ResidentKvBlocks,
        q: &[f32],
        mask: &[f32],
        shape: MaskedAttentionShape,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device(
                "masked attention: non-empty shapes matching all input lengths required".into(),
            )
        };
        let dims = shape.dims()?.0;
        let capacity = u32::try_from(resident.capacity())
            .map_err(|_| VkError::Device("masked attention: dimension exceeds u32".into()))?;
        let packed_bytes = resident.packed_bytes();
        if u32::try_from(packed_bytes).is_err() {
            return Err(VkError::Device(
                "masked attention: dimension exceeds u32".into(),
            ));
        }
        let mut padded = Vec::with_capacity(resident.capacity());
        padded.extend_from_slice(mask);
        padded.resize(resident.capacity(), f32::NEG_INFINITY);
        let mut query_mask = Vec::with_capacity(q.len() + padded.len());
        query_mask.extend_from_slice(q);
        query_mask.extend_from_slice(&padded);
        let query_mask_bytes = f32_bytes(&query_mask);
        let params_bytes: Vec<u8> = dims
            .iter()
            .copied()
            .enumerate()
            .map(|(index, value)| if index == 1 { capacity } else { value })
            .flat_map(u32::to_le_bytes)
            .collect();
        let output_bytes = q.len().checked_mul(size_of::<f32>()).ok_or_else(invalid)?;
        let workgroups = u32::try_from(shape.heads.div_ceil(MASKED_ATTENTION_LOCAL_SIZE as usize))
            .map_err(|_| VkError::Device("masked attention: too many workgroups".into()))?;
        let storage = [
            query_mask_bytes.len(),
            packed_bytes,
            output_bytes,
            params_bytes.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let storage = u64::try_from(storage)
            .map_err(|_| VkError::Device("masked attention: buffer too large".into()))?;
        kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: storage,
            ..CapacityRequirements::default()
        })?;
        let size = |len: usize| {
            u64::try_from(len)
                .map_err(|_| VkError::Device("masked attention: buffer too large".into()))
        };
        let sizes = [
            size(query_mask_bytes.len())?,
            size(packed_bytes)?,
            size(output_bytes)?,
            size(params_bytes.len())?,
        ];
        let query_mask_buffer = GpuBuffer::new(&kernel.device, &query_mask_bytes)?;
        let output_buffer = GpuBuffer::new(&kernel.device, &vec![0_u8; output_bytes])?;
        let params_buffer = GpuBuffer::new(&kernel.device, &params_bytes)?;
        let result = kernel.dispatch(
            &[
                &query_mask_buffer,
                resident.buffer()?,
                &output_buffer,
                &params_buffer,
            ],
            sizes,
            2,
            output_bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }
}

impl MaskedAttentionShape {
    /// Validate head geometry and return the shader words plus flat lengths.
    fn dims(self) -> Result<([u32; 5], [usize; 3]), VkError> {
        let invalid = || {
            VkError::Device(
                "masked attention: non-empty shapes matching all input lengths required".into(),
            )
        };
        if self.query_rows == 0
            || self.key_rows == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || !self.heads.is_multiple_of(self.kv_heads)
        {
            return Err(invalid());
        }
        let query_width = self.heads.checked_mul(self.head_dim).ok_or_else(invalid)?;
        let kv_width = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(invalid)?;
        let query_len = self
            .query_rows
            .checked_mul(query_width)
            .ok_or_else(invalid)?;
        let key_len = self.key_rows.checked_mul(kv_width).ok_or_else(invalid)?;
        let mask_len = self
            .query_rows
            .checked_mul(self.key_rows)
            .ok_or_else(invalid)?;
        let fields = [
            self.query_rows,
            self.key_rows,
            self.heads,
            self.kv_heads,
            self.head_dim,
        ];
        let mut dims = [0_u32; 5];
        for (slot, value) in dims.iter_mut().zip(fields) {
            *slot = u32::try_from(value)
                .map_err(|_| VkError::Device("masked attention: dimension exceeds u32".into()))?;
        }
        Ok((dims, [query_len, key_len, mask_len]))
    }
}

#[cfg(test)]
#[path = "attention/tests.rs"]
mod tests;
