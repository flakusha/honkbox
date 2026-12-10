//! Weights of the composed `lfm2` stack: synthetic fixtures, the per-layer
//! tensor inventory and whole-stack admission against the schedule.

use super::{
    layer::{ffn_of, validate_attention, validate_conv},
    named,
};
use crate::{
    VkError,
    lfm2::{
        gqa::GqaWeights,
        math::{next_f32, next_u64},
        shortconv::ConvWeights,
        spec::{LayerKind, Schedule},
    },
};

/// Deterministic signed fixture draw of `len` values from `seed`.
fn draw(seed: &mut u64, len: usize) -> Vec<f32> {
    (0..len).map(|_| next_f32(seed)).collect()
}

/// Every tensor of one layer, for the finiteness sweep.
fn tensors(layer: &LayerWeights) -> Vec<&[f32]> {
    match layer {
        LayerWeights::Conv {
            attn_norm,
            conv,
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            ..
        } => vec![
            attn_norm.as_slice(),
            conv.in_proj.as_slice(),
            conv.conv.as_slice(),
            conv.out_proj.as_slice(),
            ffn_norm.as_slice(),
            ffn_gate.as_slice(),
            ffn_up.as_slice(),
            ffn_down.as_slice(),
        ],
        LayerWeights::Gqa { attn_norm, gqa } => vec![
            attn_norm.as_slice(),
            gqa.wqkv.as_slice(),
            gqa.q_norm.as_slice(),
            gqa.k_norm.as_slice(),
            gqa.wo.as_slice(),
            gqa.ffn_norm.as_slice(),
            gqa.ffn_gate.as_slice(),
            gqa.ffn_up.as_slice(),
            gqa.ffn_down.as_slice(),
        ],
    }
}

/// Reduced geometry of a synthetic stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackGeometry {
    /// Hidden width shared by every layer.
    pub width: usize,
    /// Feed-forward width shared by every layer.
    pub ffn_width: usize,
    /// Query heads of the attention layers.
    pub q_heads: usize,
    /// KV heads of the attention layers.
    pub kv_heads: usize,
    /// Per-head width of the attention layers.
    pub head_dim: usize,
}

/// Weights of one scheduled layer.
#[derive(Debug, Clone)]
pub enum LayerWeights {
    /// Short-convolution layer: operator norm, convolution operator and FFN.
    Conv {
        /// `[width]` gain of the operator norm.
        attn_norm: Vec<f32>,
        /// Convolution operator.
        conv: ConvWeights,
        /// Feed-forward width.
        ffn_width: usize,
        /// `[width]` gain of the feed-forward norm.
        ffn_norm: Vec<f32>,
        /// `[ffn_width, width]` gate projection.
        ffn_gate: Vec<f32>,
        /// `[ffn_width, width]` up projection.
        ffn_up: Vec<f32>,
        /// `[width, ffn_width]` down projection.
        ffn_down: Vec<f32>,
    },
    /// Attention layer: operator norm plus the shared attention block.
    Gqa {
        /// `[width]` gain of the operator norm.
        attn_norm: Vec<f32>,
        /// Attention block weights, including its FFN.
        gqa: GqaWeights,
    },
}

/// Weights of the composed stack, in schedule order.
#[derive(Debug, Clone)]
pub struct StackWeights {
    /// One entry per scheduled layer.
    pub layers: Vec<LayerWeights>,
    /// `[width]` gain of the final norm: the GGUF tensor `token_embd_norm`.
    pub output_norm: Vec<f32>,
}

impl StackWeights {
    /// Deterministic synthetic stack for `schedule`; no checkpoint is read.
    /// Every layer owns its fixture stream, so no two tensors share values.
    pub fn synthetic(schedule: &Schedule, geometry: StackGeometry, seed: u64) -> Self {
        let StackGeometry {
            width,
            ffn_width,
            q_heads,
            kv_heads,
            head_dim,
        } = geometry;
        let mut seed = seed;
        let layers = schedule
            .layers
            .iter()
            .map(|kind| match kind {
                LayerKind::Conv => {
                    let conv = ConvWeights::synthetic(width, next_u64(&mut seed));
                    LayerWeights::Conv {
                        attn_norm: draw(&mut seed, width),
                        conv,
                        ffn_width,
                        ffn_norm: draw(&mut seed, width),
                        ffn_gate: draw(&mut seed, ffn_width * width),
                        ffn_up: draw(&mut seed, ffn_width * width),
                        ffn_down: draw(&mut seed, width * ffn_width),
                    }
                }
                LayerKind::Gqa => {
                    let gqa = GqaWeights::synthetic(
                        width,
                        q_heads,
                        kv_heads,
                        head_dim,
                        ffn_width,
                        next_u64(&mut seed),
                    );
                    LayerWeights::Gqa {
                        attn_norm: draw(&mut seed, width),
                        gqa,
                    }
                }
            })
            .collect();
        Self {
            layers,
            output_norm: draw(&mut seed, width),
        }
    }

    /// False when any tensor of the stack is not finite.
    fn is_finite(&self) -> bool {
        self.output_norm
            .iter()
            .chain(self.layers.iter().flat_map(tensors).flatten())
            .all(|value| value.is_finite())
    }

    /// Refuse a stack that does not match `schedule` by name, before any
    /// math; returns the shared hidden width.
    pub fn validate(&self, schedule: &Schedule) -> Result<usize, VkError> {
        if self.layers.len() != schedule.layers.len() {
            return Err(named(
                "layer count",
                format!("{} must be {}", self.layers.len(), schedule.layers.len()),
            ));
        }
        let width = match self.layers.first() {
            Some(LayerWeights::Conv { conv, .. }) => conv.width,
            Some(LayerWeights::Gqa { gqa, .. }) => gqa.width,
            None => return Err(named("layer count", "must be non-zero")),
        };
        if width == 0 {
            return Err(named("layer", "0 width must be non-zero"));
        }
        for (index, (layer, kind)) in self.layers.iter().zip(&schedule.layers).enumerate() {
            let got = match layer {
                LayerWeights::Conv {
                    conv, ffn_width, ..
                } => {
                    validate_conv(index, width, conv, *ffn_width, ffn_of(layer))?;
                    LayerKind::Conv
                }
                LayerWeights::Gqa { attn_norm, gqa } => {
                    validate_attention(index, width, attn_norm, gqa)?;
                    LayerKind::Gqa
                }
            };
            if got != *kind {
                return Err(named(
                    "layer",
                    format!("{index} is {kind:?} in the schedule but {got:?} in the weights"),
                ));
            }
        }
        if self.output_norm.len() != width {
            return Err(named(
                "output_norm",
                format!("length {} must be {width}", self.output_norm.len()),
            ));
        }
        if !self.is_finite() {
            return Err(named("weights", "must be finite"));
        }
        Ok(width)
    }
}
