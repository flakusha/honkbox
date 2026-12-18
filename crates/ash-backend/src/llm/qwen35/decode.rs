//! Token and chunk decode over the portable Qwen3.5 dense reference.
//!
//! The same decoder ops, residual/FFN path and per-layer `SequenceState` caches
//! used by prefill drive every step. Dense projections and decoder primitives
//! run through the [`DecoderOps`] seam: the CPU oracles by default, or
//! caller-supplied device-bound pipelines via the `_gpu`/`_device` entry
//! points. The embedding gather, recurrent GDN scan, attention masking and
//! softmax, gating and residual math stay on the host. No
//! checkpoint, sampler, worker or cross-request cache is involved.

use super::{
    DecoderOps, Qwen35AttentionState, Qwen35DenseWeights, Qwen35GdnState, Qwen35Geometry,
    Qwen35KvDtype, apply_ffn_with, area, gdn_decode_with, invalid, require_finite, rms_norm_with,
    validate_dense_weights,
};
use crate::VkError;
use crate::llm::state::check_cancel;
use crate::matmul::MatMul;
use honkbox_llm_worker::{LlmError, RequestCancel};

#[allow(clippy::needless_pass_by_value)]
fn state_error(error: LlmError) -> VkError {
    VkError::Device(format!("qwen35 dense state: {error}"))
}

#[derive(Debug, Clone)]
enum LayerState {
    Gdn(Qwen35GdnState),
    Attention(Qwen35AttentionState),
}

impl LayerState {
    fn len(&self) -> usize {
        match self {
            Self::Gdn(state) => state.tokens(),
            Self::Attention(state) => state.len(),
        }
    }

    fn rewind(&mut self, target: usize) -> Result<(), VkError> {
        match self {
            Self::Gdn(state) => state.rewind(target),
            Self::Attention(state) => state.rewind(target),
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Gdn(state) => state.clear(),
            Self::Attention(state) => state.clear(),
        }
    }
}

/// Request-local dense Qwen3.5 decode state.
///
/// Each hybrid layer owns one shared `SequenceState`; this container only keeps
/// their lifetimes aligned and rolls the whole token back if a later layer fails.
#[derive(Debug, Clone)]
pub struct Qwen35DenseState {
    layers: Vec<LayerState>,
}

impl Qwen35DenseState {
    /// Validate weights and allocate empty per-layer caches (default f32 KV).
    pub fn new(geometry: &Qwen35Geometry, weights: &Qwen35DenseWeights) -> Result<Self, VkError> {
        Self::new_with_kv_dtype(geometry, weights, Qwen35KvDtype::F32)
    }

    /// Validate weights and allocate empty per-layer caches with the selected KV dtype.
    pub fn new_with_kv_dtype(
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        kv_dtype: Qwen35KvDtype,
    ) -> Result<Self, VkError> {
        geometry.validate()?;
        validate_dense_weights(geometry, weights)?;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            let state = if layer.gdn.is_some() {
                LayerState::Gdn(Qwen35GdnState::new(geometry)?)
            } else if layer.attention.is_some() {
                LayerState::Attention(Qwen35AttentionState::new_with_kv_dtype(geometry, kv_dtype)?)
            } else {
                return Err(invalid("layer", "missing hybrid branch"));
            };
            layers.push(state);
        }
        Ok(Self { layers })
    }

    /// Number of tokens committed to every layer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, LayerState::len)
    }

    /// Whether no token has been committed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Allocated KV element storage in bytes summed over attention layers.
    pub fn kv_bytes(&self) -> Result<u64, VkError> {
        let mut total = 0_u64;
        for layer in &self.layers {
            if let LayerState::Attention(state) = layer {
                total = total
                    .checked_add(state.kv_bytes()?)
                    .ok_or_else(|| invalid("bytes", "KV byte overflow"))?;
            }
        }
        Ok(total)
    }

    /// Persistent state bytes across every layer: KV element storage for
    /// attention layers plus the full recurrent/position/metadata accounting
    /// of GDN layers.
    pub fn bytes(&self) -> Result<u64, VkError> {
        let mut total = 0_u64;
        for layer in &self.layers {
            let bytes = match layer {
                LayerState::Gdn(state) => state.bytes()?,
                LayerState::Attention(state) => state.kv_bytes()?,
            };
            total = total
                .checked_add(bytes)
                .ok_or_else(|| invalid("bytes", "state byte overflow"))?;
        }
        Ok(total)
    }

    /// Deep-copy all layer caches and exact rewind snapshots.
    #[must_use]
    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// Reset every layer while retaining its validated plan.
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    /// Restore every layer to the same exact logical token count.
    pub fn rewind(&mut self, target: usize) -> Result<(), VkError> {
        if self.layers.iter().any(|layer| layer.len() < target) {
            return Err(invalid("tokens", "rewind target exceeds state"));
        }
        for layer in &mut self.layers {
            layer.rewind(target)?;
        }
        Ok(())
    }

    /// Append one valid token and return its final normalized hidden row.
    pub fn decode_token(
        &mut self,
        token: u32,
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk(&[token], &[true], geometry, weights, cancel)
    }

    /// GPU twin of [`Self::decode_token`]: dense projections dispatch on
    /// `matmul`; the rest of the step is identical to the CPU path.
    pub fn decode_token_gpu(
        &mut self,
        token: u32,
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        matmul: &MatMul,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk_gpu(&[token], &[true], geometry, weights, matmul, cancel)
    }

    /// GPU/device twin of [`Self::decode_token`] over the full seam.
    pub fn decode_token_device(
        &mut self,
        token: u32,
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        ops: &DecoderOps<'_>,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk_device(&[token], &[true], geometry, weights, ops, cancel)
    }

    /// Append a non-empty chunk of valid tokens and return normalized hidden rows.
    ///
    /// The chunk is atomic: cancellation, invalid input or any later-layer
    /// failure restores every cache to its pre-chunk token count.
    pub fn decode_chunk(
        &mut self,
        tokens: &[u32],
        valid: &[bool],
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk_device(tokens, valid, geometry, weights, &DecoderOps::cpu(), cancel)
    }

    /// GPU twin of [`Self::decode_chunk`]: dense projections dispatch on
    /// `matmul`; decoder primitives stay on the host.
    pub fn decode_chunk_gpu(
        &mut self,
        tokens: &[u32],
        valid: &[bool],
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        matmul: &MatMul,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk_device(
            tokens,
            valid,
            geometry,
            weights,
            &DecoderOps::matmul(matmul),
            cancel,
        )
    }

    /// Append a chunk through the full decoder-op seam: device pipelines when
    /// supplied, host reference otherwise. No silent fallback.
    pub fn decode_chunk_device(
        &mut self,
        tokens: &[u32],
        valid: &[bool],
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        ops: &DecoderOps<'_>,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk_with(tokens, valid, geometry, weights, ops, cancel)
    }

    fn decode_chunk_with(
        &mut self,
        tokens: &[u32],
        valid: &[bool],
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        ops: &DecoderOps<'_>,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        check_cancel(cancel).map_err(state_error)?;
        geometry.validate()?;
        if tokens.is_empty() {
            return Err(invalid("tokens", "decode chunk must be non-empty"));
        }
        if valid.len() != tokens.len() {
            return Err(invalid("valid", "must match tokens length"));
        }
        if valid.iter().any(|valid| !valid) {
            return Err(invalid("valid", "decode chunks require valid rows"));
        }
        let vocab = validate_dense_weights(geometry, weights)?;
        for &token in tokens {
            if token as usize >= vocab {
                return Err(invalid("token", "out of embedding range"));
            }
        }
        let end = self
            .len()
            .checked_add(tokens.len())
            .ok_or_else(|| invalid("tokens", "length overflow"))?;
        if end > geometry.max_tokens {
            return Err(invalid("tokens", "exceeds geometry.max_tokens"));
        }
        if self.layers.len() != weights.layers.len() {
            return Err(invalid("layers", "does not match state plan"));
        }

        let previous = self.len();
        let hidden = geometry.hidden;
        let mut out = vec![0.0; area(tokens.len(), hidden, "hidden rows")?];
        let mut x = vec![0.0; hidden];
        let mut normed = vec![0.0; hidden];
        let mut gate_up = vec![0.0; area(geometry.ffn_width, 2, "gate_up")?];
        let mut activated = vec![0.0; geometry.ffn_width];
        let mut down = vec![0.0; hidden];
        let result = (|| -> Result<(), VkError> {
            for (row, &token) in tokens.iter().enumerate() {
                check_cancel(cancel).map_err(state_error)?;
                let start = token as usize * hidden;
                x.copy_from_slice(&weights.embedding[start..start + hidden]);
                for (index, layer) in weights.layers.iter().enumerate() {
                    check_cancel(cancel).map_err(state_error)?;
                    rms_norm_with(
                        &x,
                        &mut normed,
                        1,
                        hidden,
                        &layer.pre_norm,
                        geometry.eps,
                        ops,
                    )?;
                    let delta = match (&mut self.layers[index], &layer.gdn, &layer.attention) {
                        (LayerState::Gdn(state), Some(gdn), None) => {
                            gdn_decode_with(state, &normed, true, geometry, gdn, ops, cancel)?
                        }
                        (LayerState::Attention(state), None, Some(attention)) => state
                            .append_masked_with(&normed, geometry, attention, None, ops, cancel)?,
                        _ => return Err(invalid("layers", "hybrid branch does not match state")),
                    };
                    for (value, &delta) in x.iter_mut().zip(&delta) {
                        *value += delta;
                    }
                    check_cancel(cancel).map_err(state_error)?;
                    apply_ffn_with(
                        &mut x,
                        &mut normed,
                        &mut gate_up,
                        &mut activated,
                        &mut down,
                        1,
                        geometry,
                        layer,
                        ops,
                    )?;
                    require_finite(&x, "hidden")?;
                }
                check_cancel(cancel).map_err(state_error)?;
                rms_norm_with(
                    &x,
                    &mut out[row * hidden..(row + 1) * hidden],
                    1,
                    hidden,
                    &weights.final_norm,
                    geometry.eps,
                    ops,
                )?;
            }
            check_cancel(cancel).map_err(state_error)?;
            Ok(())
        })();
        if let Err(error) = result {
            for layer in &mut self.layers {
                layer.rewind(previous)?;
            }
            return Err(error);
        }
        Ok(out)
    }
}
