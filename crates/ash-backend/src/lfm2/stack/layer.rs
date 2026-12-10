//! Per-layer plumbing of the `lfm2` stack: feed-forward views, shape checks
//! and the shared feed-forward residual. No composition lives here.

use super::{named, weights::LayerWeights};
use crate::{
    VkError,
    lfm2::{
        gqa::GqaWeights,
        math::matmul,
        shortconv::ConvWeights,
        spec::{CONV_KERNEL, RMS_EPS},
    },
    model::decoder_ops,
};

/// Borrowed feed-forward tensors of one layer.
#[derive(Clone, Copy)]
pub(super) struct Ffn<'a> {
    pub(super) norm: &'a [f32],
    pub(super) gate: &'a [f32],
    pub(super) up: &'a [f32],
    pub(super) down: &'a [f32],
}

/// Borrowed feed-forward tensors of one attention block.
pub(super) fn gqa_ffn(gqa: &GqaWeights) -> Ffn<'_> {
    Ffn {
        norm: &gqa.ffn_norm,
        gate: &gqa.ffn_gate,
        up: &gqa.ffn_up,
        down: &gqa.ffn_down,
    }
}

/// Borrowed feed-forward tensors of one layer.
pub(super) fn ffn_of(layer: &LayerWeights) -> Ffn<'_> {
    match layer {
        LayerWeights::Conv {
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            ..
        } => Ffn {
            norm: ffn_norm,
            gate: ffn_gate,
            up: ffn_up,
            down: ffn_down,
        },
        LayerWeights::Gqa { gqa, .. } => gqa_ffn(gqa),
    }
}

/// Feed-forward width of one layer.
pub(super) fn ffn_width(layer: &LayerWeights) -> usize {
    match layer {
        LayerWeights::Conv { ffn_width, .. } => *ffn_width,
        LayerWeights::Gqa { gqa, .. } => gqa.ffn_width,
    }
}

/// Checked product of `dims`, named for the layer being validated.
pub(super) fn elements(index: usize, label: &str, dims: &[usize]) -> Result<usize, VkError> {
    dims.iter().try_fold(1_usize, |product, dim| {
        product
            .checked_mul(*dim)
            .ok_or_else(|| named("layer", format!("{index} {label} element count overflow")))
    })
}

/// Shape checks of one feed-forward, shared by both layer kinds.
pub(super) fn validate_ffn(
    index: usize,
    label: &str,
    width: usize,
    ffn_width: usize,
    ffn: Ffn<'_>,
) -> Result<(), VkError> {
    let wide = elements(index, label, &[ffn_width, width])?;
    let shaped = ffn_width != 0
        && ffn.norm.len() == width
        && ffn.gate.len() == wide
        && ffn.up.len() == wide
        && ffn.down.len() == wide;
    if shaped {
        Ok(())
    } else {
        Err(named(
            "layer",
            format!("{index} {label} shape does not match its width"),
        ))
    }
}

/// Shape checks of the short-convolution operator of one layer.
pub(super) fn validate_conv(
    index: usize,
    width: usize,
    conv: &ConvWeights,
    ffn_width: usize,
    ffn: Ffn<'_>,
) -> Result<(), VkError> {
    validate_ffn(index, "feed-forward", width, ffn_width, ffn)?;
    let shaped = conv.width == width
        && conv.in_proj.len() == elements(index, "convolution", &[3, width, width])?
        && conv.conv.len() == elements(index, "convolution", &[width, CONV_KERNEL])?
        && conv.out_proj.len() == elements(index, "convolution", &[width, width])?;
    if shaped {
        Ok(())
    } else {
        Err(named(
            "layer",
            format!("{index} convolution width and shape must be {width}"),
        ))
    }
}

/// Shape checks of one attention layer.
pub(super) fn validate_attention(
    index: usize,
    width: usize,
    attn_norm: &[f32],
    gqa: &GqaWeights,
) -> Result<(), VkError> {
    validate_ffn(
        index,
        "attention feed-forward",
        gqa.width,
        gqa.ffn_width,
        gqa_ffn(gqa),
    )?;
    let GqaWeights {
        width: own,
        q_heads,
        kv_heads,
        head_dim,
        wqkv,
        q_norm,
        k_norm,
        wo,
        ..
    } = gqa;
    if *q_heads == 0 || *kv_heads == 0 || *head_dim == 0 {
        return Err(named(
            "layer",
            format!("{index} attention shape must be non-zero"),
        ));
    }
    let query = elements(index, "attention", &[*q_heads, *head_dim])?;
    let keyed = elements(index, "attention", &[*kv_heads, *head_dim])?;
    let shaped = *own == width
        && attn_norm.len() == width
        && wqkv.len() == elements(index, "attention", &[query + 2 * keyed, *own])?
        && q_norm.len() == *head_dim
        && k_norm.len() == *head_dim
        && wo.len() == elements(index, "attention", &[*own, query])?;
    if shaped {
        Ok(())
    } else {
        Err(named(
            "layer",
            format!("{index} attention shape does not match its width"),
        ))
    }
}

/// `x + down(swiglu(gate(n), up(n)))` with `n = rms_norm(x, norm)`.
pub(super) fn residual_ffn(
    x: &[f32],
    tokens: usize,
    width: usize,
    ffn_width: usize,
    ffn: Ffn<'_>,
) -> Result<Vec<f32>, VkError> {
    let mut normed = vec![0.0; x.len()];
    decoder_ops::rms_norm(x, &mut normed, tokens, width, ffn.norm, RMS_EPS)?;
    let gate = matmul(&normed, ffn.gate, tokens, width, ffn_width)?;
    let up = matmul(&normed, ffn.up, tokens, width, ffn_width)?;
    let mut activated = vec![0.0; gate.len()];
    decoder_ops::swiglu(&gate, &up, &mut activated)?;
    let delta = matmul(&activated, ffn.down, tokens, ffn_width, width)?;
    Ok(x.iter()
        .zip(delta)
        .map(|(&value, extra)| value + extra)
        .collect())
}
