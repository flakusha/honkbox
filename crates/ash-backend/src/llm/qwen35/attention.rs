//! Qwen3.5 gated-attention KV decode over shared request-local state.

use super::{
    DecoderOps, Qwen35AttentionWeights, Qwen35Geometry, area, invalid, kv_head_for,
    project_attention, require_finite, require_len, rotate_attention, validate_attention_weights,
};
use crate::VkError;
use crate::attention::{ResidentKv, ResidentKvBlocks};
use crate::llm::state::{
    KvPlan, LayerPlan, LayerUpdate, MaskMode, SequenceState, StatePlan, TokenUpdate, check_cancel,
};
use crate::matmul::MatMul;
use honkbox_llm_worker::{LlmError, RequestCancel};
use std::borrow::Cow;

const LAYER: &str = "qwen35.attention";

/// Default key-block width for the tiled host attention path.
const DEFAULT_KEY_BLOCK: usize = 64;

#[allow(clippy::needless_pass_by_value)]
fn state_error(error: LlmError) -> VkError {
    VkError::Device(format!("qwen35 attention state: {error}"))
}

/// KV cache storage dtype for Qwen3.5 attention state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen35KvDtype {
    /// f32 (default, existing behavior).
    #[default]
    F32,
    /// f16 (half precision).
    F16,
    /// Q8_0 block quantization (34 bytes per 32 values).
    Q8_0,
}

impl Qwen35KvDtype {
    /// Stored element-width sentinel used by the shared state plan.
    #[must_use]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q8_0 => 0,
        }
    }

    /// Resolve an explicit element-width request, refusing unknown widths.
    ///
    /// A KV storage dtype is never silently downgraded or upgraded: an
    /// unsupported request is an error, not a fallback to f32.
    pub fn from_element_bytes(element_bytes: usize) -> Result<Self, VkError> {
        match element_bytes {
            4 => Ok(Self::F32),
            2 => Ok(Self::F16),
            0 => Ok(Self::Q8_0),
            other => Err(invalid(
                "kv dtype",
                &format!(
                    "unsupported element width {other}; expected 4 (f32), 2 (f16), or 0 (q8_0)"
                ),
            )),
        }
    }
}

/// Request-local Qwen3.5 gated-attention K/V cache.
///
/// The shared [`SequenceState`] owns positions, exact rewind, deep-copy isolation
/// and cancellation checkpoints. This type owns only the Qwen projection math.
#[derive(Debug)]
pub struct Qwen35AttentionState {
    sequence: SequenceState,
    /// Device-resident f32 K/V staging for the masked-attention decode path.
    resident: Option<ResidentKv>,
    /// Device-resident stored-form (f16/Q8_0) K/V staging for decode.
    resident_blocks: Option<ResidentKvBlocks>,
    /// Key-block width for the tiled host attention path.
    key_block: usize,
}

// Copies never share device K/V: the resident staging is request-scoped and is
// rebuilt lazily from the host sequence on first GPU attention.
#[allow(clippy::non_canonical_clone_impl)]
impl Clone for Qwen35AttentionState {
    fn clone(&self) -> Self {
        // The device staging mirrors the host K/V; a copy rebuilds it lazily
        // instead of sharing a buffer.
        Self {
            sequence: self.sequence.clone(),
            resident: None,
            resident_blocks: None,
            key_block: self.key_block,
        }
    }
}

/// Additive mask source for one query row over its causal key prefix.
///
/// `Ranges` names only the kept cells, so a sparse row costs
/// `ranges.len()` entries instead of one value per context token; `Dense`
/// keeps the original full row.
#[derive(Debug, Clone)]
pub(super) enum MaskRow<'a> {
    /// One additive value per key.
    Dense(Cow<'a, [f32]>),
    /// Sorted, merged, half-open kept ranges; every other key is blocked.
    Ranges(&'a [(u32, u32)]),
}

impl MaskRow<'_> {
    /// Reject a row that does not describe exactly `key_rows` keys.
    fn validate(&self, key_rows: usize) -> Result<(), VkError> {
        const FIELD: &str = "attention";
        match self {
            Self::Dense(row) => {
                require_len(row.len(), key_rows, "mask")?;
                if row
                    .iter()
                    .any(|value| value.is_nan() || *value == f32::INFINITY)
                {
                    return Err(invalid(FIELD, "mask must be finite or negative infinity"));
                }
            }
            Self::Ranges(ranges) => {
                let mut end = 0;
                for &(start, stop) in *ranges {
                    let (start, stop) = (start as usize, stop as usize);
                    if start < end || stop <= start || stop > key_rows {
                        return Err(invalid(
                            "mask_ranges",
                            "must be sorted, merged, non-empty and within the key prefix",
                        ));
                    }
                    end = stop;
                }
            }
        }
        Ok(())
    }

    /// Write the additive values for `[start, start + out.len())` into `out`.
    fn fill(&self, start: usize, out: &mut [f32]) {
        match self {
            Self::Dense(row) => out.copy_from_slice(&row[start..start + out.len()]),
            Self::Ranges(ranges) => {
                out.fill(f32::NEG_INFINITY);
                let mut index = ranges.partition_point(|&(_, stop)| (stop as usize) <= start);
                while let Some(&(low, high)) = ranges.get(index) {
                    let low = (low as usize).max(start);
                    let high = (high as usize).min(start + out.len());
                    if low >= high {
                        break;
                    }
                    out[low - start..high - start].fill(0.0);
                    index += 1;
                }
            }
        }
    }

    /// The dense row the packed attention arms need; ranges are rejected so a
    /// sparse call never silently expands to an `O(context)` row.
    fn dense_row(&self) -> Result<&[f32], VkError> {
        match self {
            Self::Dense(row) => Ok(row),
            Self::Ranges(_) => Err(invalid(
                "mask_ranges",
                "packed attention needs a dense mask row",
            )),
        }
    }
}

/// Fixed per-dispatch scratch for [`tiled_attention_row`].
///
/// Every buffer is sized by the key block, never by the context length, so a
/// decode over a long prefix allocates the same bytes as one over a short
/// prefix.
#[derive(Debug)]
struct TiledAttentionScratch {
    keys: Vec<f32>,
    values: Vec<f32>,
    scores: Vec<f32>,
    mask: Vec<f32>,
    acc: Vec<f32>,
    max_score: Vec<f32>,
    sum_exp: Vec<f32>,
}

impl TiledAttentionScratch {
    fn new(key_block: usize, kv_dim: usize, heads: usize, head_dim: usize) -> Self {
        Self {
            keys: vec![0.0; key_block * kv_dim],
            values: vec![0.0; key_block * kv_dim],
            scores: vec![0.0; key_block],
            mask: vec![0.0; key_block],
            acc: vec![0.0; heads * head_dim],
            max_score: vec![f32::NEG_INFINITY; heads],
            sum_exp: vec![0.0; heads],
        }
    }

    /// Scratch bytes: a function of the tile and head geometry only.
    #[cfg(test)]
    fn bytes(key_block: usize, kv_dim: usize, heads: usize, head_dim: usize) -> usize {
        let floats = 2 * key_block * kv_dim + 2 * key_block + heads * head_dim + 2 * heads;
        floats * std::mem::size_of::<f32>()
    }
}

/// Tiled single-row grouped-query attention with an online softmax.
///
/// Walks the key axis in `key_block`-sized tiles and asks `fill` for one tile
/// of token-major K/V (`[token, kv_head, head_dim]`) at a time. Only one tile
/// of K/V, one tile of scores, one tile of mask values and one accumulator per
/// query head are live, so per-dispatch scratch is bounded by `key_block`, not
/// the context length. The mask is a [`MaskRow`]: a dense row or the kept key
/// ranges, so a sparse selection never materializes an `O(context)` row.
/// The update recurrence matches the reference `masked_attention_rows`, so
/// the same tile width reproduces it bit for bit.
#[allow(clippy::too_many_arguments, clippy::float_cmp)] // rescale == 1.0 is the exact exp(0) identity shortcut
fn tiled_attention_row(
    q: &[f32],
    mask: &MaskRow<'_>,
    out: &mut [f32],
    key_rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    key_block: usize,
    mut fill: impl FnMut(usize, &mut [f32], &mut [f32]) -> Result<(), VkError>,
) -> Result<(), VkError> {
    const FIELD: &str = "attention";
    if key_block == 0 {
        return Err(invalid("key_block", "must be positive"));
    }
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(invalid("heads", "must be a positive multiple of kv_heads"));
    }
    let per_row = area(heads, head_dim, FIELD)?;
    let kv_dim = area(kv_heads, head_dim, FIELD)?;
    require_len(q.len(), per_row, "query")?;
    require_len(out.len(), per_row, "output")?;
    mask.validate(key_rows)?;
    let mut scratch = TiledAttentionScratch::new(key_block, kv_dim, heads, head_dim);
    let scale = (head_dim as f32).sqrt();
    let mut col = 0;
    while col < key_rows {
        let tile_len = (key_rows - col).min(key_block);
        let tile_values = tile_len * kv_dim;
        mask.fill(col, &mut scratch.mask[..tile_len]);
        fill(
            col,
            &mut scratch.keys[..tile_values],
            &mut scratch.values[..tile_values],
        )?;
        for head in 0..heads {
            let base = head * head_dim;
            let kv_base = kv_head_for(heads, kv_heads, head) * head_dim;
            let mut tile_max = f32::NEG_INFINITY;
            for (row, slot) in scratch.scores[..tile_len].iter_mut().enumerate() {
                let k_off = row * kv_dim + kv_base;
                let mut dot = 0.0_f32;
                for dim in 0..head_dim {
                    dot += q[base + dim] * scratch.keys[k_off + dim];
                }
                let score = dot / scale + scratch.mask[row];
                *slot = score;
                tile_max = tile_max.max(score);
            }
            let new_max = scratch.max_score[head].max(tile_max);
            if !new_max.is_finite() {
                continue;
            }
            let rescale = if scratch.max_score[head].is_finite() {
                (scratch.max_score[head] - new_max).exp()
            } else {
                0.0
            };
            if rescale != 1.0 {
                scratch.sum_exp[head] *= rescale;
                for value in &mut scratch.acc[base..base + head_dim] {
                    *value *= rescale;
                }
            }
            for (row, &score) in scratch.scores[..tile_len].iter().enumerate() {
                let weight = (score - new_max).exp();
                scratch.sum_exp[head] += weight;
                let v_off = row * kv_dim + kv_base;
                for dim in 0..head_dim {
                    scratch.acc[base + dim] += weight * scratch.values[v_off + dim];
                }
            }
            scratch.max_score[head] = new_max;
        }
        col += tile_len;
    }
    for head in 0..heads {
        let base = head * head_dim;
        if !scratch.max_score[head].is_finite() {
            return Err(invalid(FIELD, "scores must be finite"));
        }
        let sum_exp = scratch.sum_exp[head];
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return Err(invalid(FIELD, "softmax denominator invalid"));
        }
        let inv_sum = 1.0 / sum_exp;
        for dim in 0..head_dim {
            out[base + dim] = scratch.acc[base + dim] * inv_sum;
        }
    }
    Ok(())
}

impl Qwen35AttentionState {
    /// Allocate an empty cache for one validated geometry (f32 KV).
    pub fn new(geometry: &Qwen35Geometry) -> Result<Self, VkError> {
        Self::with_element_bytes(geometry, 4)
    }

    /// Allocate an empty cache with f16 KV storage (2 bytes per element).
    pub fn new_f16(geometry: &Qwen35Geometry) -> Result<Self, VkError> {
        Self::with_element_bytes(geometry, 2)
    }

    /// Allocate an empty cache with Q8_0 KV storage (34 bytes per 32 values).
    pub fn new_q8_0(geometry: &Qwen35Geometry) -> Result<Self, VkError> {
        Self::with_element_bytes(geometry, 0)
    }

    /// Allocate an empty cache with the selected KV storage dtype.
    pub fn new_with_kv_dtype(
        geometry: &Qwen35Geometry,
        kv_dtype: Qwen35KvDtype,
    ) -> Result<Self, VkError> {
        Self::with_element_bytes(geometry, kv_dtype.element_bytes())
    }

    fn with_element_bytes(
        geometry: &Qwen35Geometry,
        element_bytes: usize,
    ) -> Result<Self, VkError> {
        let kv_dtype = Qwen35KvDtype::from_element_bytes(element_bytes)?;
        geometry.validate()?;
        let plan = StatePlan::new(vec![LayerPlan::Kv(KvPlan {
            name: LAYER.into(),
            query_heads: geometry.heads,
            kv_heads: geometry.kv_heads,
            head_dim: geometry.head_dim,
            value_dim: geometry.head_dim,
            context_capacity: geometry.max_tokens,
            sliding_window: None,
            element_bytes: kv_dtype.element_bytes(),
        })])
        .map_err(state_error)?;
        Ok(Self {
            sequence: SequenceState::new(plan, 0).map_err(state_error)?,
            resident: None,
            resident_blocks: None,
            key_block: DEFAULT_KEY_BLOCK,
        })
    }

    /// Number of committed tokens.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sequence.len()
    }

    /// Whether no token has been committed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sequence.is_empty()
    }

    /// Key-block width used by the tiled host attention path.
    #[must_use]
    pub fn key_block(&self) -> usize {
        self.key_block
    }

    /// Set the key-block width for the tiled host attention path.
    ///
    /// The result is unchanged up to floating-point reassociation; smaller
    /// blocks only shrink per-dispatch scratch. Zero is rejected.
    pub fn set_key_block(&mut self, key_block: usize) -> Result<(), VkError> {
        if key_block == 0 {
            return Err(invalid("key_block", "must be positive"));
        }
        self.key_block = key_block;
        Ok(())
    }

    /// Configured host-RAM KV spill budget in bytes (`0` = disabled, default).
    #[must_use]
    pub fn host_spill_budget(&self) -> usize {
        self.sequence.host_spill_cap_bytes()
    }

    /// Enable or disable the bounded host-RAM KV spill tier with a hard
    /// `cap_bytes` budget.
    ///
    /// `0` leaves the tier disabled, which is the default and changes nothing.
    /// A positive budget caps resident KV payload bytes: once an append would
    /// exceed it, the oldest token moves from resident KV into the spill tier
    /// (or is dropped FIFO once the tier is full), so spilled tokens stay
    /// recoverable by [`Self::rewind`] until the tier evicts them.
    ///
    /// A budget below one token block is refused here, when it is applied,
    /// with a named error, and the current budget stays unchanged. Applying a
    /// budget discards any payloads already spilled, so set it before
    /// appending.
    pub fn set_host_spill_budget(&mut self, cap_bytes: usize) -> Result<(), VkError> {
        let sequence = self
            .sequence
            .clone()
            .with_host_spill_budget(cap_bytes)
            .map_err(state_error)?;
        self.sequence = sequence;
        Ok(())
    }

    /// Allocated KV element storage in bytes for the committed tokens.
    pub fn kv_bytes(&self) -> Result<u64, VkError> {
        self.sequence
            .bytes()
            .map(|bytes| bytes.kv_bytes)
            .map_err(state_error)
    }

    /// Deep-copy this cache without sharing K/V or positions.
    #[must_use]
    pub fn copy(&self) -> Self {
        Self {
            sequence: self.sequence.copy(),
            resident: None,
            resident_blocks: None,
            key_block: self.key_block,
        }
    }

    /// Reset the cache while retaining its validated plan.
    pub fn clear(&mut self) {
        self.sequence.clear();
        if let Some(resident) = &mut self.resident {
            resident.truncate(0);
        }
        if let Some(resident) = &mut self.resident_blocks {
            resident.truncate(0);
        }
    }

    /// Rewind to an exact logical token count.
    pub fn rewind(&mut self, target: usize) -> Result<(), VkError> {
        self.sequence.rewind(target).map_err(state_error)?;
        if let Some(resident) = &mut self.resident {
            resident.truncate(target);
        }
        if let Some(resident) = &mut self.resident_blocks {
            resident.truncate(target);
        }
        Ok(())
    }

    /// Append one valid token and return its gated-attention row.
    ///
    /// Cancellation or any attention failure restores the pre-token checkpoint.
    pub fn append(
        &mut self,
        x: &[f32],
        geometry: &Qwen35Geometry,
        weights: &Qwen35AttentionWeights,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.append_masked(x, geometry, weights, None, cancel)
    }

    /// Append one valid token under a caller-supplied additive mask row over
    /// the token's causal key prefix, or the causal mask when `mask` is `None`.
    ///
    /// Cancellation or any attention failure restores the pre-token checkpoint.
    pub fn append_masked(
        &mut self,
        x: &[f32],
        geometry: &Qwen35Geometry,
        weights: &Qwen35AttentionWeights,
        mask: Option<&[f32]>,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.append_masked_with(
            x,
            geometry,
            weights,
            mask.map(|row| MaskRow::Dense(Cow::Borrowed(row))),
            &DecoderOps::cpu(),
            cancel,
        )
    }

    /// GPU twin of [`Self::append_masked`]: the input and output projections
    /// dispatch on `matmul`; the attention core and mask stay on the host.
    pub fn append_masked_gpu(
        &mut self,
        x: &[f32],
        geometry: &Qwen35Geometry,
        weights: &Qwen35AttentionWeights,
        mask: Option<&[f32]>,
        matmul: &MatMul,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.append_masked_with(
            x,
            geometry,
            weights,
            mask.map(|row| MaskRow::Dense(Cow::Borrowed(row))),
            &DecoderOps::matmul(matmul),
            cancel,
        )
    }

    /// Append one valid token under a block-sparse additive mask: `kept` lists
    /// the attended key ranges (sorted, merged, half-open, in the causal
    /// prefix) and every other key is blocked.
    ///
    /// The host tiled attention path consumes the ranges tile by tile, so
    /// per-dispatch mask memory is `O(kept.len() + key_block)`, never
    /// `O(context)`. The packed attention arms (f16, Q8_0, device
    /// `MaskedAttention`) need a dense row and reject ranges with an error
    /// instead of expanding them.
    ///
    /// Cancellation or any attention failure restores the pre-token checkpoint.
    pub fn append_sparse_masked(
        &mut self,
        x: &[f32],
        geometry: &Qwen35Geometry,
        weights: &Qwen35AttentionWeights,
        kept: &[(u32, u32)],
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.append_masked_with(
            x,
            geometry,
            weights,
            Some(MaskRow::Ranges(kept)),
            &DecoderOps::cpu(),
            cancel,
        )
    }

    /// GPU twin of [`Self::append_sparse_masked`]: the input and output
    /// projections dispatch on `matmul`; the attention core and mask stay on
    /// the host.
    pub fn append_sparse_masked_gpu(
        &mut self,
        x: &[f32],
        geometry: &Qwen35Geometry,
        weights: &Qwen35AttentionWeights,
        kept: &[(u32, u32)],
        matmul: &MatMul,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.append_masked_with(
            x,
            geometry,
            weights,
            Some(MaskRow::Ranges(kept)),
            &DecoderOps::matmul(matmul),
            cancel,
        )
    }

    pub(super) fn append_masked_with(
        &mut self,
        x: &[f32],
        geometry: &Qwen35Geometry,
        weights: &Qwen35AttentionWeights,
        mask: Option<MaskRow<'_>>,
        projection: &DecoderOps<'_>,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        check_cancel(cancel).map_err(state_error)?;
        geometry.validate()?;
        let plan = self.sequence.plan().kv(LAYER).map_err(state_error)?;
        if plan.query_heads != geometry.heads
            || plan.kv_heads != geometry.kv_heads
            || plan.head_dim != geometry.head_dim
            || plan.value_dim != geometry.head_dim
            || plan.context_capacity != geometry.max_tokens
        {
            return Err(invalid("geometry", "does not match state plan"));
        }
        // Copied out so the plan borrow ends before the KV decode below.
        let kv_element_bytes = plan.element_bytes;
        if self.sequence.len() >= geometry.max_tokens {
            return Err(invalid("tokens", "outside 1..=max_tokens"));
        }
        let hidden = geometry.hidden;
        let head_dim = geometry.head_dim;
        let kv_heads = geometry.kv_heads;
        let kv_dim = area(kv_heads, head_dim, "kv_dim")?;
        let q_width = geometry.q_width();
        require_len(x.len(), hidden, "x")?;
        require_finite(x, "x")?;
        validate_attention_weights(geometry, weights)?;
        let projections = project_attention(x, 1, geometry, weights, projection)?;
        let position = self.sequence.next_position();
        let (qr, kr) = rotate_attention(&projections, 1, position, geometry, weights, projection)?;
        let update = TokenUpdate {
            segment: 0,
            layers: vec![LayerUpdate {
                key: kr,
                value: projections.v,
                convolution: Vec::new(),
                matrices: Vec::new(),
            }],
        };
        let checkpoint = self.sequence.copy();
        self.sequence.decode(update, cancel).map_err(state_error)?;
        let result = (|| -> Result<Vec<f32>, VkError> {
            let views = self.sequence.attention_views(LAYER).map_err(state_error)?;
            let key_rows = views.positions.len();
            let mask = self.resolve_mask(mask, key_rows)?;
            let shape = crate::attention::MaskedAttentionShape {
                query_rows: 1,
                key_rows,
                heads: geometry.heads,
                kv_heads,
                head_dim,
            };
            let mut attended = match projection.attention {
                Some(attention) if kv_element_bytes == Qwen35KvDtype::F16.element_bytes() => {
                    let mask = mask.dense_row()?;
                    let halves = self
                        .sequence
                        .attention_half_views(LAYER)
                        .map_err(state_error)?;
                    let mut half_keys = vec![0_u16; key_rows * kv_dim];
                    let mut half_values = vec![0_u16; key_rows * kv_dim];
                    for token in 0..key_rows {
                        for head in 0..kv_heads {
                            let source = token * head_dim;
                            let target = token * kv_dim + head * head_dim;
                            half_keys[target..target + head_dim]
                                .copy_from_slice(&halves.keys[head][source..source + head_dim]);
                            half_values[target..target + head_dim]
                                .copy_from_slice(&halves.values[head][source..source + head_dim]);
                        }
                    }
                    let resident = self
                        .resident_blocks
                        .get_or_insert_with(ResidentKvBlocks::empty);
                    match attention.run_f16_resident(
                        resident,
                        &qr,
                        &half_keys,
                        &half_values,
                        mask,
                        shape,
                    ) {
                        Ok(rows) => rows,
                        Err(VkError::InsufficientCapacity { .. }) => {
                            self.resident_blocks = None;
                            attention.run_f16(&qr, &half_keys, &half_values, mask, shape)?
                        }
                        Err(error) => return Err(error),
                    }
                }
                Some(attention) if kv_element_bytes == Qwen35KvDtype::Q8_0.element_bytes() => {
                    let mask = mask.dense_row()?;
                    let blocks = self
                        .sequence
                        .attention_q8_views(LAYER)
                        .map_err(state_error)?;
                    let block_bytes = crate::attention::q8_0_block_bytes(head_dim);
                    let block_width = kv_heads * block_bytes;
                    let mut key_blocks = vec![0_u8; key_rows * block_width];
                    let mut value_blocks = vec![0_u8; key_rows * block_width];
                    for token in 0..key_rows {
                        for head in 0..kv_heads {
                            let source = token * block_bytes;
                            let target = token * block_width + head * block_bytes;
                            key_blocks[target..target + block_bytes]
                                .copy_from_slice(&blocks.keys[head][source..source + block_bytes]);
                            value_blocks[target..target + block_bytes].copy_from_slice(
                                &blocks.values[head][source..source + block_bytes],
                            );
                        }
                    }
                    let resident = self
                        .resident_blocks
                        .get_or_insert_with(ResidentKvBlocks::empty);
                    match attention.run_q8_0_resident(
                        resident,
                        &qr,
                        &key_blocks,
                        &value_blocks,
                        mask,
                        shape,
                    ) {
                        Ok(rows) => rows,
                        Err(VkError::InsufficientCapacity { .. }) => {
                            self.resident_blocks = None;
                            attention.run_q8_0(&qr, &key_blocks, &value_blocks, mask, shape)?
                        }
                        Err(error) => return Err(error),
                    }
                }
                Some(attention) => {
                    let mask = mask.dense_row()?;
                    let mut keys = vec![0.0; key_rows * kv_dim];
                    let mut values = vec![0.0; key_rows * kv_dim];
                    for token in 0..key_rows {
                        for head in 0..kv_heads {
                            let source = token * head_dim;
                            let target = token * kv_dim + head * head_dim;
                            keys[target..target + head_dim]
                                .copy_from_slice(&views.keys[head][source..source + head_dim]);
                            values[target..target + head_dim]
                                .copy_from_slice(&views.values[head][source..source + head_dim]);
                        }
                    }
                    let resident = self.resident.get_or_insert_with(ResidentKv::empty);
                    match attention.run_resident(resident, &qr, &keys, &values, mask, shape) {
                        Ok(rows) => rows,
                        // The resident buffer could not be admitted: drop it and
                        // keep the existing per-dispatch staging path.
                        Err(VkError::InsufficientCapacity { .. }) => {
                            self.resident = None;
                            attention.run(&qr, &keys, &values, mask, shape)?
                        }
                        Err(error) => return Err(error),
                    }
                }
                None => {
                    let mut attended = vec![0.0; q_width];
                    tiled_attention_row(
                        &qr,
                        &mask,
                        &mut attended,
                        key_rows,
                        geometry.heads,
                        kv_heads,
                        head_dim,
                        self.key_block,
                        |start, keys, values| {
                            let len = keys.len() / kv_dim;
                            for (head, (key_head, value_head)) in
                                views.keys.iter().zip(&views.values).enumerate()
                            {
                                let target = head * head_dim;
                                for token in 0..len {
                                    let source = (start + token) * head_dim;
                                    let offset = token * kv_dim + target;
                                    keys[offset..offset + head_dim]
                                        .copy_from_slice(&key_head[source..source + head_dim]);
                                    values[offset..offset + head_dim]
                                        .copy_from_slice(&value_head[source..source + head_dim]);
                                }
                            }
                            Ok(())
                        },
                    )?;
                    attended
                }
            };
            for (value, &raw) in attended.iter_mut().zip(&projections.gate) {
                *value *= 1.0 / (1.0 + (-raw).exp());
            }
            let mut out = vec![0.0; hidden];
            projection.run_into(&attended, &weights.out, &mut out, 1, q_width, hidden)?;
            require_finite(&out, "output")?;
            Ok(out)
        })();
        match result {
            Ok(out) => {
                if cancel.is_cancelled() {
                    self.sequence = checkpoint;
                    self.truncate_resident();
                    return Err(invalid("attention", "cancelled"));
                }
                Ok(out)
            }
            Err(failure) => {
                self.sequence = checkpoint;
                self.truncate_resident();
                Err(failure)
            }
        }
    }

    /// Drop resident rows the restored sequence no longer owns.
    fn truncate_resident(&mut self) {
        let rows = self.sequence.len();
        if let Some(resident) = &mut self.resident {
            resident.truncate(rows);
        }
        if let Some(resident) = &mut self.resident_blocks {
            resident.truncate(rows);
        }
    }

    /// Resolve the additive mask: the caller's row or ranges, or the causal
    /// dense mask.
    fn resolve_mask<'a>(
        &self,
        mask: Option<MaskRow<'a>>,
        key_rows: usize,
    ) -> Result<MaskRow<'a>, VkError> {
        match mask {
            Some(row) => {
                if let MaskRow::Dense(dense) = &row {
                    require_len(dense.len(), key_rows, "mask")?;
                }
                Ok(row)
            }
            None => Ok(MaskRow::Dense(Cow::Owned(
                self.sequence
                    .mask(LAYER, self.sequence.len() - 1, 1, MaskMode::Causal)
                    .map_err(state_error)?
                    .values,
            ))),
        }
    }
}

#[cfg(test)]
#[path = "attention/tests.rs"]
mod tests;
