//! Token and chunk decode over the portable Qwen3.5 dense reference.
//!
//! The same decoder ops, residual/FFN path and per-layer `SequenceState` caches
//! used by prefill drive every step. Dense projections run through the
//! `Projection` seam: the CPU oracles by default, or a caller-supplied
//! device-bound `MatMul` via the `_gpu` twins. The embedding gather, recurrent
//! GDN scan, attention core, norms and residual math stay on the host. No
//! checkpoint, sampler, worker or cross-request cache is involved.

use super::{
    Projection, Qwen35AttentionState, Qwen35DenseWeights, Qwen35GdnState, Qwen35Geometry,
    apply_ffn_with, area, gdn_decode, gdn_decode_gpu, invalid, require_finite,
    validate_dense_weights,
};
use crate::VkError;
use crate::llm::state::check_cancel;
use crate::matmul::MatMul;
use crate::model::decoder_ops::rms_norm;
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
    /// Validate weights and allocate empty per-layer caches.
    pub fn new(geometry: &Qwen35Geometry, weights: &Qwen35DenseWeights) -> Result<Self, VkError> {
        geometry.validate()?;
        validate_dense_weights(geometry, weights)?;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            let state = if layer.gdn.is_some() {
                LayerState::Gdn(Qwen35GdnState::new(geometry)?)
            } else if layer.attention.is_some() {
                LayerState::Attention(Qwen35AttentionState::new(geometry)?)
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
        self.decode_chunk_with(tokens, valid, geometry, weights, &Projection::Cpu, cancel)
    }

    /// GPU twin of [`Self::decode_chunk`]: every dense projection dispatches on
    /// `matmul`; the recurrent scan, attention core and norms stay on the host.
    pub fn decode_chunk_gpu(
        &mut self,
        tokens: &[u32],
        valid: &[bool],
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        matmul: &MatMul,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk_with(
            tokens,
            valid,
            geometry,
            weights,
            &Projection::Gpu(matmul),
            cancel,
        )
    }

    fn decode_chunk_with(
        &mut self,
        tokens: &[u32],
        valid: &[bool],
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
        projection: &Projection<'_>,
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
                    rms_norm(&x, &mut normed, 1, hidden, &layer.pre_norm, geometry.eps)?;
                    let delta = match (&mut self.layers[index], &layer.gdn, &layer.attention) {
                        (LayerState::Gdn(state), Some(gdn), None) => match projection {
                            Projection::Cpu => {
                                gdn_decode(state, &normed, true, geometry, gdn, cancel)?
                            }
                            Projection::Gpu(matmul) => {
                                gdn_decode_gpu(state, &normed, true, geometry, gdn, matmul, cancel)?
                            }
                        },
                        (LayerState::Attention(state), None, Some(attention)) => match projection {
                            Projection::Cpu => {
                                state.append(&normed, geometry, attention, cancel)?
                            }
                            Projection::Gpu(matmul) => state.append_masked_gpu(
                                &normed, geometry, attention, None, matmul, cancel,
                            )?,
                        },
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
                        projection,
                    )?;
                    require_finite(&x, "hidden")?;
                }
                check_cancel(cancel).map_err(state_error)?;
                rms_norm(
                    &x,
                    &mut out[row * hidden..(row + 1) * hidden],
                    1,
                    hidden,
                    &weights.final_norm,
                    geometry.eps,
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
