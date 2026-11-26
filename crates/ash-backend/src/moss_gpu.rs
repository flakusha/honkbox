// size-allow: 300
//! Vulkan path for one synthetic MOSS-Image block.
//!
//! Projections and attention reuse the existing MatMul/Attention pipelines;
//! norms, modulation, gates, 4D `RoPE` and `SiTU` stay host-side. No checkpoint,
//! device selection or model file is touched here.

// Provenance: the 4-axis RoPE and SiTU expressions mirror the pinned MIT
// stable-diffusion.cpp reference translated in `moss_image.rs`.
#![allow(clippy::cast_precision_loss)]

use crate::VkError;
use crate::attention::{Attention, AttentionShape};
use crate::device::VulkanDevice;
use crate::dit::block::{DitBlockWeights, gate_residual, modulation, rms_norm_rows};
use crate::matmul::MatMul;
use crate::model::decoder_ops::qk_norm;
use crate::moss_image::{
    MossTinyConfig, MossTinyWeights, invalid, moss_positions, require_finite, require_len, rope_4d,
    situ, time_features,
};
use std::sync::Arc;

const RMS_EPS: f32 = 1e-5;

/// Reusable GPU pipelines for the CPU-referenced MOSS block.
pub struct MossGpu {
    matmul: MatMul,
    attention: Attention,
}

impl MossGpu {
    /// Build the matmul and attention pipelines from embedded SPIR-V.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            matmul: MatMul::new(Arc::clone(&device))?,
            attention: Attention::new(device)?,
        })
    }

    /// GPU counterpart of [`crate::moss_image::single_block`].
    // ponytail: host gates/copies stay until a profiled checkpoint proves they dominate.
    pub fn single_block(
        &self,
        image: &[f32],
        text: &[f32],
        timestep: f32,
        skip: &[usize],
        spec: &MossTinyConfig,
        weights: &MossTinyWeights,
    ) -> Result<Vec<f32>, VkError> {
        spec.validate()?;
        let sites = spec.image_sites()?;
        let width = spec.width;
        require_len(image.len(), sites * width, "image states")?;
        if text.is_empty() || !text.len().is_multiple_of(width) {
            return Err(invalid("text states", "must be a non-empty width multiple"));
        }
        let text_rows = text.len() / width;
        require_finite(image, "image states")?;
        require_finite(text, "text states")?;
        validate_weights(spec, weights)?;

        let features = time_features(timestep, spec.freq_dim)?;
        let mut hidden = self
            .matmul
            .run(&features, &weights.time0, 1, spec.freq_dim, width)?;
        for value in &mut hidden {
            *value /= 1.0 + (-*value).exp();
        }
        let cond = self.matmul.run(&hidden, &weights.time2, 1, width, width)?;
        require_finite(&cond, "time conditioning")?;
        let head_cond = self.matmul.run(&cond, &weights.head, 1, width, 2 * width)?;
        require_finite(&head_cond, "head conditioning")?;

        let positions = moss_positions(sites, text_rows, spec.height, spec.width_sites);
        let mut refined = text.to_vec();
        for block in &weights.text {
            refined = self.text_block(&refined, &positions[sites..], spec, block)?;
        }
        let mut joined = image.to_vec();
        joined.extend_from_slice(&refined);
        if !skip.contains(&0) {
            joined = self.joint_block(&joined, &cond, &positions, spec, &weights.block)?;
        }
        self.final_head(&joined, &head_cond, sites, spec, &weights.final_linear)
    }

    fn attend(
        &self,
        positions: &[[f32; 4]],
        spec: &MossTinyConfig,
        qkv: &[f32],
        gain: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, VkError> {
        let width = spec.width;
        let per = rows * width;
        require_len(qkv.len(), 3 * per, "qkv")?;
        let (q, rest) = qkv.split_at(per);
        let (k, v) = rest.split_at(per);
        let mut qn = vec![0.0; per];
        let mut kn = vec![0.0; per];
        qk_norm(q, &mut qn, rows, spec.heads, spec.head_dim, gain, RMS_EPS)?;
        qk_norm(k, &mut kn, rows, spec.heads, spec.head_dim, gain, RMS_EPS)?;
        let mut qr = vec![0.0; per];
        let mut kr = vec![0.0; per];
        rope_4d(&qn, positions, &mut qr, rows, spec.heads, spec.head_dim)?;
        rope_4d(&kn, positions, &mut kr, rows, spec.heads, spec.head_dim)?;

        // Attention takes head-blocked Kᵀ; MOSS weights use token-major K.
        let stride = spec.head_dim * rows;
        let mut k_t = vec![0.0; spec.heads * stride];
        for head in 0..spec.heads {
            for token in 0..rows {
                for dim in 0..spec.head_dim {
                    let src = token * width + head * spec.head_dim + dim;
                    k_t[head * stride + dim * rows + token] = kr[src];
                }
            }
        }
        self.attention.run(
            &qr,
            &k_t,
            v,
            AttentionShape {
                seq_q: rows,
                seq_k: rows,
                head_dim: spec.head_dim,
                value_dim: spec.head_dim,
                heads: spec.heads,
            },
        )
    }

    fn text_block(
        &self,
        x: &[f32],
        positions: &[[f32; 4]],
        spec: &MossTinyConfig,
        weights: &crate::moss_image::MossTextWeights,
    ) -> Result<Vec<f32>, VkError> {
        let rows = positions.len();
        let width = spec.width;
        let per = rows * width;
        require_len(x.len(), per, "text")?;
        let one = vec![1.0; spec.head_dim];
        let mut norm = vec![0.0; per];
        rms_norm_rows(x, &mut norm, rows, width, RMS_EPS)?;
        let qkv = self
            .matmul
            .run(&norm, &weights.qkv, rows, width, 3 * width)?;
        let attended = self.attend(positions, spec, &qkv, &one, rows)?;
        let projected = self
            .matmul
            .run(&attended, &weights.out, rows, width, width)?;
        let mut after_attn = vec![0.0; per];
        let ones = vec![1.0; width];
        gate_residual(&projected, x, &ones, &mut after_attn, rows, width)?;
        let mut norm2 = vec![0.0; per];
        rms_norm_rows(&after_attn, &mut norm2, rows, width, RMS_EPS)?;
        let up_gate = self
            .matmul
            .run(&norm2, &weights.ffn, rows, width, 2 * spec.ffn_width)?;
        let mut activated = vec![0.0; rows * spec.ffn_width];
        situ(&up_gate, &mut activated)?;
        let down = self
            .matmul
            .run(&activated, &weights.ffn_down, rows, spec.ffn_width, width)?;
        let mut out = vec![0.0; per];
        gate_residual(&down, &after_attn, &ones, &mut out, rows, width)?;
        Ok(out)
    }

    fn joint_block(
        &self,
        x: &[f32],
        cond: &[f32],
        positions: &[[f32; 4]],
        spec: &MossTinyConfig,
        weights: &DitBlockWeights,
    ) -> Result<Vec<f32>, VkError> {
        require_finite(cond, "conditioning")?;
        let rows = positions.len();
        let width = spec.width;
        let per = rows * width;
        require_len(x.len(), per, "joint tokens")?;
        let ada = self.matmul.run(cond, &weights.ada, 1, width, 6 * width)?;
        let (shift_a, rest) = ada.split_at(width);
        let (scale_a, rest) = rest.split_at(width);
        let (gate_a, rest) = rest.split_at(width);
        let (shift_f, rest) = rest.split_at(width);
        let (scale_f, gate_f) = rest.split_at(width);

        let mut norm = vec![0.0; per];
        rms_norm_rows(x, &mut norm, rows, width, RMS_EPS)?;
        let mut modulated = vec![0.0; per];
        modulation(&norm, shift_a, scale_a, &mut modulated, rows, width)?;
        let qkv = self
            .matmul
            .run(&modulated, &weights.qkv, rows, width, 3 * width)?;
        let attended = self.attend(positions, spec, &qkv, &weights.qk_gain, rows)?;
        let projected = self
            .matmul
            .run(&attended, &weights.out, rows, width, width)?;
        let mut after_attn = vec![0.0; per];
        gate_residual(&projected, x, gate_a, &mut after_attn, rows, width)?;
        let mut norm2 = vec![0.0; per];
        rms_norm_rows(&after_attn, &mut norm2, rows, width, RMS_EPS)?;
        let mut ffn_in = vec![0.0; per];
        modulation(&norm2, shift_f, scale_f, &mut ffn_in, rows, width)?;
        let up_gate = self
            .matmul
            .run(&ffn_in, &weights.ffn, rows, width, 2 * spec.ffn_width)?;
        let mut activated = vec![0.0; rows * spec.ffn_width];
        situ(&up_gate, &mut activated)?;
        let down = self
            .matmul
            .run(&activated, &weights.ffn_down, rows, spec.ffn_width, width)?;
        let mut out = vec![0.0; per];
        gate_residual(&down, &after_attn, gate_f, &mut out, rows, width)?;
        Ok(out)
    }

    fn final_head(
        &self,
        x: &[f32],
        head: &[f32],
        sites: usize,
        spec: &MossTinyConfig,
        final_linear: &[f32],
    ) -> Result<Vec<f32>, VkError> {
        let width = spec.width;
        require_len(head.len(), 2 * width, "head modulation")?;
        let image = &x[..sites * width];
        let mut norm = vec![0.0; image.len()];
        rms_norm_rows(image, &mut norm, sites, width, RMS_EPS)?;
        let mut modulated = vec![0.0; image.len()];
        modulation(
            &norm,
            &head[..width],
            &head[width..],
            &mut modulated,
            sites,
            width,
        )?;
        self.matmul
            .run(&modulated, final_linear, sites, width, spec.latent_channels)
    }
}

fn validate_weights(spec: &MossTinyConfig, weights: &MossTinyWeights) -> Result<(), VkError> {
    let width = spec.width;
    let ffn = spec.ffn_width;
    require_len(weights.time0.len(), spec.freq_dim * width, "time0")?;
    require_len(weights.time2.len(), width * width, "time2")?;
    require_len(weights.head.len(), width * 2 * width, "head")?;
    require_len(
        weights.final_linear.len(),
        width * spec.latent_channels,
        "final_linear",
    )?;
    require_len(weights.block.ada.len(), width * 6 * width, "block.ada")?;
    require_len(weights.block.qkv.len(), width * 3 * width, "block.qkv")?;
    require_len(weights.block.qk_gain.len(), spec.head_dim, "block.qk_gain")?;
    require_len(weights.block.out.len(), width * width, "block.out")?;
    require_len(weights.block.ffn.len(), width * 2 * ffn, "block.ffn")?;
    require_len(weights.block.ffn_down.len(), ffn * width, "block.ffn_down")?;
    for block in &weights.text {
        require_len(block.qkv.len(), width * 3 * width, "text.qkv")?;
        require_len(block.out.len(), width * width, "text.out")?;
        require_len(block.ffn.len(), width * 2 * ffn, "text.ffn")?;
        require_len(block.ffn_down.len(), ffn * width, "text.ffn_down")?;
    }
    Ok(())
}
