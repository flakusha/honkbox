//! Reduced 16-layer `lfm2` stack: the admitted schedule composed over the
//! shared block proofs with one hybrid state.
//!
//! Pinned graph order (`vendor/llama-cpp-sys-4-0.11.0/llama.cpp/src/models/
//! lfm2.cpp`, `llama_model_lfm2::graph<iswa>::graph`): every layer computes
//! `x + operator(rms_norm(x, attn_norm))` and then adds
//! `ffn(rms_norm(·, ffn_norm))`, where the operator is the short convolution
//! ([`super::shortconv`]) or the grouped attention ([`super::gqa`]). A final
//! RMS norm closes the stack; its gain is the GGUF tensor named
//! `token_embd_norm` (`llama-arch.cpp:509`). The output head that follows is
//! out of scope here.
//!
//! This file owns composition only. Every arithmetic step comes from the
//! shared block proofs and `decoder_ops`; the state is caller-owned and is
//! reset or rolled back as one unit.

#[path = "stack/layer.rs"]
mod layer;
#[path = "stack/weights.rs"]
mod weights;

pub use weights::{LayerWeights, StackGeometry, StackWeights};

use super::{
    gqa::{KvScratch, gqa_attention},
    shortconv::ConvScratch,
    spec::{MAX_CONTEXT, RMS_EPS, Schedule},
};
use crate::{VkError, model::decoder_ops};

use layer::{ffn_of, ffn_width, residual_ffn};

fn named(field: &str, detail: impl std::fmt::Display) -> VkError {
    VkError::Device(format!("lfm2 stack: {field} {detail}"))
}

/// Hybrid state of one sequence: a two-token convolution state per
/// convolution layer and a KV cache per attention layer, in schedule order.
#[derive(Debug, Clone, PartialEq)]
pub struct StackState {
    conv: Vec<ConvScratch>,
    kv: Vec<KvScratch>,
}

/// Hidden state after the embedding and after every block, in schedule order.
#[derive(Debug, Clone, PartialEq)]
pub struct StackTrace {
    /// `layers + 1` states of `tokens * width` each; entry `0` is the input.
    pub states: Vec<Vec<f32>>,
    /// Final normed state after the last block, one row per token.
    pub output: Vec<f32>,
}

impl StackState {
    /// Zeroed state for the convolution and attention layers of `weights`.
    pub fn new(weights: &StackWeights) -> Self {
        let conv = weights
            .layers
            .iter()
            .filter_map(|layer| match layer {
                LayerWeights::Conv { conv, .. } => Some(ConvScratch::new(conv.width)),
                LayerWeights::Gqa { .. } => None,
            })
            .collect();
        let kv = weights
            .layers
            .iter()
            .filter_map(|layer| match layer {
                LayerWeights::Conv { .. } => None,
                LayerWeights::Gqa { gqa, .. } => Some(KvScratch::new(gqa.kv_heads, gqa.head_dim)),
            })
            .collect();
        Self { conv, kv }
    }

    /// Clear every convolution state and KV cache, as a new request would.
    pub fn reset(&mut self) {
        for state in &mut self.conv {
            state.reset();
        }
        for cache in &mut self.kv {
            cache.clear();
        }
    }

    /// Copy of the whole hybrid state for a later [`Self::restore`].
    #[must_use]
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    /// Copy `snapshot` into this state; the layer counts must match.
    pub fn restore(&mut self, snapshot: &Self) -> Result<(), VkError> {
        if snapshot.conv.len() != self.conv.len() || snapshot.kv.len() != self.kv.len() {
            return Err(named("snapshot", "layer counts must match"));
        }
        for (state, saved) in self.conv.iter_mut().zip(&snapshot.conv) {
            state.restore(saved)?;
        }
        for (cache, saved) in self.kv.iter_mut().zip(&snapshot.kv) {
            cache.restore(saved)?;
        }
        Ok(())
    }

    /// Convolution layers held by this state.
    pub fn conv_layer_count(&self) -> usize {
        self.conv.len()
    }

    /// Attention layers held by this state.
    pub fn attn_layer_count(&self) -> usize {
        self.kv.len()
    }

    /// Two-token convolution state of convolution layer `layer`, numbered in
    /// schedule order among the convolution layers.
    pub fn conv_state(&self, layer: usize) -> Option<&[f32]> {
        self.conv.get(layer).map(ConvScratch::state)
    }

    /// Tokens cached by attention layer `layer`, numbered in schedule order
    /// among the attention layers.
    pub fn kv_len(&self, layer: usize) -> Option<usize> {
        self.kv.get(layer).map(KvScratch::len)
    }
}

/// Every check of one [`forward`] call; returns `(tokens, width)`. A refusal
/// here leaves the state untouched.
fn check(
    x: &[f32],
    position: u64,
    weights: &StackWeights,
    schedule: &Schedule,
    state: &StackState,
    out: &[f32],
) -> Result<(usize, usize), VkError> {
    let width = weights.validate(schedule)?;
    if x.is_empty() || !x.len().is_multiple_of(width) {
        return Err(named(
            "token shape",
            format!(
                "input length {} must be a non-zero multiple of the width {width}",
                x.len()
            ),
        ));
    }
    let tokens = x.len() / width;
    if out.len() != x.len() {
        return Err(named(
            "output length",
            format!("{} must be {}", out.len(), x.len()),
        ));
    }
    if !x.iter().all(|value| value.is_finite()) {
        return Err(named("input", "must be finite"));
    }
    let end = position
        .checked_add(u64::try_from(tokens).map_err(|_| named("token count", "exceeds u64"))?)
        .ok_or_else(|| named("context_length", "position overflow"))?;
    let cap = u64::try_from(MAX_CONTEXT).map_err(|_| named("context_length", "exceeds u64"))?;
    if end > cap {
        return Err(named(
            "context_length",
            format!("{end} exceeds {MAX_CONTEXT}"),
        ));
    }
    let conv_layers = state.conv.len();
    let expected = weights
        .layers
        .iter()
        .filter(|layer| matches!(layer, LayerWeights::Conv { .. }))
        .count();
    if conv_layers != expected || state.kv.len() != weights.layers.len() - expected {
        return Err(named(
            "state",
            format!(
                "holds {conv_layers} convolution and {} attention layers for a stack of {}",
                state.kv.len(),
                weights.layers.len()
            ),
        ));
    }
    if state
        .kv
        .iter()
        .any(|cache| u64::try_from(cache.len()).map_or(true, |len| len != position))
    {
        return Err(named(
            "position/cache",
            format!("every KV cache must hold {position} tokens"),
        ));
    }
    Ok((tokens, width))
}

/// Append already-embedded token rows `x` (`tokens × width`) at `position`,
/// updating `state`; returns every block boundary, and the final normed state
/// in `out`. Shape, finiteness and position checks complete before any state
/// element is written.
pub fn forward(
    x: &[f32],
    position: u64,
    weights: &StackWeights,
    schedule: &Schedule,
    state: &mut StackState,
    out: &mut [f32],
) -> Result<StackTrace, VkError> {
    let (tokens, width) = check(x, position, weights, schedule, state, out)?;
    let mut states = Vec::with_capacity(schedule.layers.len() + 1);
    states.push(x.to_vec());
    let mut current = x.to_vec();
    let (mut conv_index, mut kv_index) = (0_usize, 0_usize);
    for layer in &weights.layers {
        let input = std::mem::take(&mut current);
        let mut normed = vec![0.0; input.len()];
        let mut operated = vec![0.0; input.len()];
        match layer {
            LayerWeights::Gqa { attn_norm, gqa } => {
                decoder_ops::rms_norm(&input, &mut normed, tokens, width, attn_norm, RMS_EPS)?;
                gqa_attention(
                    &normed,
                    position,
                    gqa,
                    &mut state.kv[kv_index],
                    &mut operated,
                )?;
                kv_index += 1;
            }
            LayerWeights::Conv {
                attn_norm, conv, ..
            } => {
                decoder_ops::rms_norm(&input, &mut normed, tokens, width, attn_norm, RMS_EPS)?;
                state.conv[conv_index].forward(&normed, conv, &mut operated)?;
                conv_index += 1;
            }
        }
        let residual: Vec<f32> = input
            .iter()
            .zip(operated)
            .map(|(&value, extra)| value + extra)
            .collect();
        current = residual_ffn(&residual, tokens, width, ffn_width(layer), ffn_of(layer))?;
        states.push(current.clone());
    }
    let mut normed = vec![0.0; current.len()];
    decoder_ops::rms_norm(
        &current,
        &mut normed,
        tokens,
        width,
        &weights.output_norm,
        RMS_EPS,
    )?;
    out.copy_from_slice(&normed);
    Ok(StackTrace {
        states,
        output: normed,
    })
}

#[cfg(test)]
#[path = "stack/tests.rs"]
mod tests;
