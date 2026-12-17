//! Qwen3.5 gated-attention KV decode over shared request-local state.

use super::{
    DecoderOps, Qwen35AttentionWeights, Qwen35Geometry, area, expand_attention_kv, invalid,
    masked_attention_rows, project_attention, require_finite, require_len, rotate_attention,
    validate_attention_weights,
};
use crate::VkError;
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

/// Request-local Qwen3.5 gated-attention K/V cache.
///
/// The shared [`SequenceState`] owns positions, exact rewind, deep-copy isolation
/// and cancellation checkpoints. This type owns only the Qwen projection math.
#[derive(Debug, Clone)]
pub struct Qwen35AttentionState {
    sequence: SequenceState,
}

impl Qwen35AttentionState {
    /// Allocate an empty cache for one validated geometry.
    pub fn new(geometry: &Qwen35Geometry) -> Result<Self, VkError> {
        geometry.validate()?;
        let plan = StatePlan::new(vec![LayerPlan::Kv(KvPlan {
            name: LAYER.into(),
            query_heads: geometry.heads,
            kv_heads: geometry.kv_heads,
            head_dim: geometry.head_dim,
            value_dim: geometry.head_dim,
            context_capacity: geometry.max_tokens,
            sliding_window: None,
            element_bytes: 4,
        })])
        .map_err(state_error)?;
        Ok(Self {
            sequence: SequenceState::new(plan, 0).map_err(state_error)?,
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

    /// Deep-copy this cache without sharing K/V or positions.
    #[must_use]
    pub fn copy(&self) -> Self {
        Self {
            sequence: self.sequence.copy(),
        }
    }

    /// Reset the cache while retaining its validated plan.
    pub fn clear(&mut self) {
        self.sequence.clear();
    }

    /// Rewind to an exact logical token count.
    pub fn rewind(&mut self, target: usize) -> Result<(), VkError> {
        self.sequence.rewind(target).map_err(state_error)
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
            let (k, v) =
                expand_attention_kv(&keys, &values, key_rows, geometry.heads, kv_heads, head_dim)?;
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
                    return Err(invalid("attention", "cancelled"));
                }
                Ok(out)
            }
            Err(failure) => {
                self.sequence = checkpoint;
                Err(failure)
            }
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
