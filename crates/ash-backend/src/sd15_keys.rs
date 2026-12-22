//! SD 1.5 tensor names for the stages this backend actually implements.
//!
//! Keys follow the single-file checkpoint layout (`model.diffusion_model.…`,
//! `first_stage_model.decoder.…`). The vendored stable-diffusion.cpp model
//! headers use the same suffixes after stripping those prefixes. This is a
//! partial map, not a claim of full SD 1.5 parity: only the time embedding,
//! first convolution, middle cross-attention and VAE decoder projection that
//! the current toy stages consume are listed. New families get their own map.

use crate::{checkpoint::CheckpointMap, unet_checkpoint::load_tensor};
use std::io;
use std::path::Path;

/// `UNet` first convolution.
pub const UNET_INPUT_WEIGHT: &str = "model.diffusion_model.input_blocks.0.0.weight";
/// Bias of the `UNet` first convolution.
pub const UNET_INPUT_BIAS: &str = "model.diffusion_model.input_blocks.0.0.bias";
/// First timestep linear layer.
pub const TIME_EMBED_0_WEIGHT: &str = "model.diffusion_model.time_embed.0.weight";
/// Bias of the first timestep linear layer.
pub const TIME_EMBED_0_BIAS: &str = "model.diffusion_model.time_embed.0.bias";
/// Second timestep linear layer.
pub const TIME_EMBED_2_WEIGHT: &str = "model.diffusion_model.time_embed.2.weight";
/// Bias of the second timestep linear layer.
pub const TIME_EMBED_2_BIAS: &str = "model.diffusion_model.time_embed.2.bias";

/// Middle-block self-attention query projection.
pub const SELF_ATTN_Q: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn1.to_q.weight";
/// Middle-block cross-attention query projection.
pub const CROSS_ATTN_Q: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_q.weight";
/// Middle-block cross-attention key projection.
pub const CROSS_ATTN_K: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_k.weight";
/// Middle-block cross-attention value projection.
pub const CROSS_ATTN_V: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_v.weight";
/// Middle-block cross-attention output projection.
pub const CROSS_ATTN_OUT: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_out.0.weight";
/// Bias of the middle-block self-attention query projection.
pub const SELF_ATTN_Q_BIAS: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn1.to_q.bias";
/// Bias of the middle-block cross-attention query projection. Real
/// single-file SD 1.5 checkpoints do not store `attn2.to_q`/`to_k`/`to_v`
/// biases (all 16 attention blocks are bias-less there); see
/// [`load_optional_bias`].
pub const CROSS_ATTN_Q_BIAS: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_q.bias";
/// Bias of the middle-block cross-attention key projection (absent in real
/// SD 1.5 checkpoints; see [`CROSS_ATTN_Q_BIAS`]).
pub const CROSS_ATTN_K_BIAS: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_k.bias";
/// Bias of the middle-block cross-attention value projection (absent in
/// real SD 1.5 checkpoints; see [`CROSS_ATTN_Q_BIAS`]).
pub const CROSS_ATTN_V_BIAS: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_v.bias";
/// Bias of the middle-block cross-attention output projection.
pub const CROSS_ATTN_OUT_BIAS: &str =
    "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_out.0.bias";
/// VAE decoder entry convolution.
pub const VAE_DECODER_IN: &str = "first_stage_model.decoder.conv_in.weight";
/// VAE decoder output convolution.
pub const VAE_DECODER_OUT: &str = "first_stage_model.decoder.conv_out.weight";

/// Every key this partial map requires before inference can be attempted.
/// The `attn2.to_q`/`to_k`/`to_v` biases are deliberately absent: real
/// SD 1.5 checkpoints are bias-less there ([`load_optional_bias`]).
pub const REQUIRED: &[&str] = &[
    UNET_INPUT_WEIGHT,
    UNET_INPUT_BIAS,
    TIME_EMBED_0_WEIGHT,
    TIME_EMBED_0_BIAS,
    TIME_EMBED_2_WEIGHT,
    TIME_EMBED_2_BIAS,
    SELF_ATTN_Q,
    CROSS_ATTN_Q,
    CROSS_ATTN_K,
    CROSS_ATTN_V,
    CROSS_ATTN_OUT,
    VAE_DECODER_IN,
    VAE_DECODER_OUT,
];

fn convertible(dtype: &str) -> bool {
    matches!(dtype, "F32" | "F16" | "BF16")
}

/// Missing or unconvertible tensors discovered in a checkpoint header.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct KeyAudit {
    /// Required names absent from the header.
    pub missing: Vec<&'static str>,
    /// Required names whose dtype cannot become f32.
    pub unconvertible: Vec<&'static str>,
}

impl KeyAudit {
    /// True when every required key is present and convertible.
    pub fn is_ready(&self) -> bool {
        self.missing.is_empty() && self.unconvertible.is_empty()
    }
}

/// Inspect a header without reading any tensor payload.
pub fn audit(map: &CheckpointMap) -> KeyAudit {
    let mut report = KeyAudit::default();
    for name in REQUIRED {
        match map.get(name) {
            None => report.missing.push(name),
            Some(meta) if !convertible(&meta.dtype) => report.unconvertible.push(name),
            Some(_) => {}
        }
    }
    report
}

/// SD 1.5 keeps `to_k` and `to_v` separate; local cross-attention wants them
/// stacked as `[2·dim, dim]`. Row order is K then V, matching `FusedQkv`.
pub fn load_fused_kv(
    map: &CheckpointMap,
    path: &Path,
    key_name: &str,
    value_name: &str,
    dim: usize,
) -> io::Result<Vec<f32>> {
    let shape = [dim, dim];
    let mut key = load_tensor(map, path, key_name, &shape)?;
    let value = load_tensor(map, path, value_name, &shape)?;
    key.extend_from_slice(&value);
    Ok(key)
}

/// Load a bias tensor that real SD 1.5 attention projections do not store:
/// checkpoint-wide, `attn1`/`attn2` `to_q`/`to_k`/`to_v` have weights only
/// (16/16 blocks each in a DreamShaper8_LCM header dump); only `to_out.0`
/// carries a bias, and it stays required via [`load_tensor`]. Absent ->
/// zeros of the declared shape; present -> shape-checked load, so a
/// checkpoint that does store the bias keeps its exact values.
pub fn load_optional_bias(
    map: &CheckpointMap,
    path: &Path,
    name: &str,
    shape: &[usize],
) -> io::Result<Vec<f32>> {
    if map.get(name).is_none() {
        let len = shape
            .iter()
            .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("optional bias shape overflow: {name}"),
                )
            })?;
        return Ok(vec![0.0; len]);
    }
    load_tensor(map, path, name, shape)
}

/// SD 1.5 stores `to_k`/`to_v` biases separately (when it stores them at
/// all — real checkpoints are bias-less, see [`load_optional_bias`]);
/// stack them K then V to match [`load_fused_kv`] and
/// [`crate::cross_attention::FusedQkv`]. Each half independently falls
/// back to zeros when absent.
pub fn load_fused_kv_bias(
    map: &CheckpointMap,
    path: &Path,
    key_name: &str,
    value_name: &str,
    dim: usize,
) -> io::Result<Vec<f32>> {
    let mut key = load_optional_bias(map, path, key_name, &[dim])?;
    let value = load_optional_bias(map, path, value_name, &[dim])?;
    key.extend_from_slice(&value);
    Ok(key)
}

#[cfg(test)]
#[path = "sd15_keys/tests.rs"]
mod tests;
