//! Qwen3.5 gated-attention KV decode over shared request-local state.

use super::{
    DecoderOps, Qwen35AttentionWeights, Qwen35Geometry, area, expand_attention_kv, invalid,
    masked_attention_rows, project_attention, require_finite, require_len, rotate_attention,
    validate_attention_weights,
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
        }
    }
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
        self.append_masked_with(x, geometry, weights, mask, &DecoderOps::cpu(), cancel)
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
            mask,
            &DecoderOps::matmul(matmul),
            cancel,
        )
    }

    pub(super) fn append_masked_with(
        &mut self,
        x: &[f32],
        geometry: &Qwen35Geometry,
        weights: &Qwen35AttentionWeights,
        mask: Option<&[f32]>,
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
            let shape = crate::attention::MaskedAttentionShape {
                query_rows: 1,
                key_rows,
                heads: geometry.heads,
                kv_heads,
                head_dim,
            };
            let mut attended = match projection.attention {
                Some(attention) if kv_element_bytes == Qwen35KvDtype::F16.element_bytes() => {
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
                        &mask,
                        shape,
                    ) {
                        Ok(rows) => rows,
                        Err(VkError::InsufficientCapacity { .. }) => {
                            self.resident_blocks = None;
                            attention.run_f16(&qr, &half_keys, &half_values, &mask, shape)?
                        }
                        Err(error) => return Err(error),
                    }
                }
                Some(attention) if kv_element_bytes == Qwen35KvDtype::Q8_0.element_bytes() => {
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
                        &mask,
                        shape,
                    ) {
                        Ok(rows) => rows,
                        Err(VkError::InsufficientCapacity { .. }) => {
                            self.resident_blocks = None;
                            attention.run_q8_0(&qr, &key_blocks, &value_blocks, &mask, shape)?
                        }
                        Err(error) => return Err(error),
                    }
                }
                Some(attention) => {
                    let resident = self.resident.get_or_insert_with(ResidentKv::empty);
                    match attention.run_resident(resident, &qr, &keys, &values, &mask, shape) {
                        Ok(rows) => rows,
                        // The resident buffer could not be admitted: drop it and
                        // keep the existing per-dispatch staging path.
                        Err(VkError::InsufficientCapacity { .. }) => {
                            self.resident = None;
                            attention.run(&qr, &keys, &values, &mask, shape)?
                        }
                        Err(error) => return Err(error),
                    }
                }
                None => {
                    let (k, v) = expand_attention_kv(
                        &keys,
                        &values,
                        key_rows,
                        geometry.heads,
                        kv_heads,
                        head_dim,
                    )?;
                    let mut attended = vec![0.0; q_width];
                    masked_attention_rows(
                        &qr,
                        &k,
                        &v,
                        &mask,
                        &mut attended,
                        1,
                        key_rows,
                        geometry.heads,
                        head_dim,
                        "attention",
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

    /// Resolve the additive mask row: the caller's row, or the causal mask.
    fn resolve_mask<'a>(
        &self,
        mask: Option<&'a [f32]>,
        key_rows: usize,
    ) -> Result<Cow<'a, [f32]>, VkError> {
        match mask {
            Some(row) => {
                require_len(row.len(), key_rows, "mask")?;
                Ok(Cow::Borrowed(row))
            }
            None => Ok(Cow::Owned(
                self.sequence
                    .mask(LAYER, self.sequence.len() - 1, 1, MaskMode::Causal)
                    .map_err(state_error)?
                    .values,
            )),
        }
    }
}

#[cfg(test)]
#[path = "attention/tests.rs"]
mod tests;
