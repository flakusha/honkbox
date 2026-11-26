// size-allow: 900
// Synthetic MOSS block proof and caller-supplied stack execution.
//! Synthetic MOSS-Image single-stream flow-DiT block proof.
//!
//! Provenance: the 4-axis position vector and `SiTU` expression are translated
//! from the pinned MIT `stable-diffusion.cpp` reference
//! (`model/diffusion/moss_image.hpp:241-250`, `core/ggml_extend.cpp:120-138`).
//! Text states and latents are supplied directly: no encoder, VAE, checkpoint,
//! device or cross-request state is touched by this module.

// Indices come from bounded synthetic fixtures; f32 rounding is part of the proof.
#![allow(clippy::cast_precision_loss)]

use crate::VkError;
use crate::dit::block::{
    DitBlockWeights, attention_rows, gate_residual, matmul_rows, modulation, rms_norm_rows,
};
use crate::dit::flow::euler_step;
use crate::model::decoder_ops::qk_norm;

const RMS_EPS: f32 = 1e-5;
const ROPE_THETA: f32 = 10_000.0;

pub(crate) fn invalid(field: &str, detail: &str) -> VkError {
    VkError::Device(format!("moss_single_block: {field} {detail}"))
}

pub(crate) fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(
            field,
            &format!("length {actual} must be {expected}"),
        ))
    }
}

pub(crate) fn require_finite(values: &[f32], field: &str) -> Result<(), VkError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid(field, "must be finite"))
    }
}

/// Tile geometry of the tiny CPU proof. This is deliberately not checkpoint geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MossTinyConfig {
    /// Model width `W`.
    pub width: usize,
    /// Attention head count.
    pub heads: usize,
    /// Per-head width, divisible by four for the 4D position split.
    pub head_dim: usize,
    /// Feed-forward hidden width.
    pub ffn_width: usize,
    /// Timestep feature width, split evenly into cos/sin halves.
    pub freq_dim: usize,
    /// Image grid rows.
    pub height: usize,
    /// Image grid columns.
    pub width_sites: usize,
    /// Velocity channels per image site.
    pub latent_channels: usize,
}

impl MossTinyConfig {
    /// Reject inconsistent or zero geometry before allocating any tensor.
    pub fn validate(&self) -> Result<(), VkError> {
        for (field, value) in [
            ("width", self.width),
            ("heads", self.heads),
            ("head_dim", self.head_dim),
            ("ffn_width", self.ffn_width),
            ("freq_dim", self.freq_dim),
            ("height", self.height),
            ("width_sites", self.width_sites),
            ("latent_channels", self.latent_channels),
        ] {
            if value == 0 {
                return Err(invalid(field, "must be non-zero"));
            }
        }
        if self.width != self.heads * self.head_dim {
            return Err(invalid("width", "must equal heads * head_dim"));
        }
        if !self.head_dim.is_multiple_of(4) {
            return Err(invalid("head_dim", "must be a multiple of four"));
        }
        if !self.freq_dim.is_multiple_of(2) {
            return Err(invalid("freq_dim", "must be even"));
        }
        Ok(())
    }

    /// Number of image tokens in the tiny grid.
    pub fn image_sites(&self) -> Result<usize, VkError> {
        self.validate()?;
        self.height
            .checked_mul(self.width_sites)
            .ok_or_else(|| invalid("height", "image site count overflow"))
    }
}

/// Weights of one MOSS text-refiner block; shape keys are validation-only.
#[derive(Debug, Clone, Default)]
pub struct MossTextWeights {
    /// `[W, 3W]` QKV projection.
    pub qkv: Vec<f32>,
    /// `[W, W]` attention output projection.
    pub out: Vec<f32>,
    /// `[W, 2*ffn_width]` `SiTU` up/gate projection.
    pub ffn: Vec<f32>,
    /// `[ffn_width, W]` FFN down projection.
    pub ffn_down: Vec<f32>,
}

/// All tiny-fixture weights. No loader reads a checkpoint or a file.
#[derive(Debug)]
pub struct MossTinyWeights {
    /// `[freq_dim, W]` timestep embedding projection.
    pub time0: Vec<f32>,
    /// `[W, W]` timestep hidden projection.
    pub time2: Vec<f32>,
    /// `[W, 2W]` final-head modulation projection.
    pub head: Vec<f32>,
    /// Two caller-state text refiners, applied in order.
    pub text: [MossTextWeights; 2],
    /// Joint block weights, including the six-way `AdaLN` projection.
    pub block: DitBlockWeights,
    /// `[W, latent_channels]` final velocity head.
    pub final_linear: Vec<f32>,
}

/// Weights for a full synthetic stack sharing one text binder and final head.
#[derive(Debug)]
pub struct MossStackWeights {
    /// `[freq_dim, W]` timestep embedding projection.
    pub time0: Vec<f32>,
    /// `[W, W]` timestep hidden projection.
    pub time2: Vec<f32>,
    /// `[W, 2W]` final-head modulation projection.
    pub head: Vec<f32>,
    /// Two caller-state text refiners, applied in order.
    pub text: [MossTextWeights; 2],
    /// Joint block weights in execution order; index is the zero-based layer.
    pub blocks: Vec<DitBlockWeights>,
    /// `[latent_channels, W]` latent-to-model projection.
    pub latent_in: Vec<f32>,
    /// `[W, latent_channels]` final velocity head.
    pub final_linear: Vec<f32>,
}

/// Half-cos/half-sin timestep frequencies from the pinned MOSS reference.
pub fn time_features(timestep: f32, freq_dim: usize) -> Result<Vec<f32>, VkError> {
    if freq_dim == 0 || !freq_dim.is_multiple_of(2) {
        return Err(invalid("freq_dim", "must be even and non-zero"));
    }
    if !timestep.is_finite() {
        return Err(invalid("timestep", "must be finite"));
    }
    let half = freq_dim / 2;
    let mut out = vec![0.0; freq_dim];
    let (cosines, sines) = out.split_at_mut(half);
    for (i, slot) in cosines.iter_mut().enumerate() {
        let angle = timestep * ROPE_THETA.powf(-(i as f32) / half as f32);
        let (sin, cos) = angle.sin_cos();
        *slot = cos;
        sines[i] = sin;
    }
    Ok(out)
}

/// Four-axis position vectors: image rows use text offset plus centered x/y;
/// text rows use their token index on the second axis only.
pub fn moss_positions(
    sites: usize,
    text_rows: usize,
    height: usize,
    width: usize,
) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(sites + text_rows);
    for index in 0..sites {
        let row = index / width;
        let col = index % width;
        out.push([
            0.0,
            text_rows as f32,
            row as f32 - (height - 1) as f32 / 2.0,
            col as f32 - (width - 1) as f32 / 2.0,
        ]);
    }
    for token in 0..text_rows {
        out.push([0.0, token as f32, 0.0, 0.0]);
    }
    out
}

/// Axis-local half-split rotation for `[rows, heads, head_dim]`.
// ponytail: axis-isolated pairs, not upstream's interleaved `embed_nd`; replace if bit-parity ever matters
pub fn rope_4d(
    values: &[f32],
    positions: &[[f32; 4]],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(), VkError> {
    if heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(invalid(
            "head_dim",
            "head_dim must be a non-zero multiple of four",
        ));
    }
    let per_row = heads * head_dim;
    let len = rows * per_row;
    require_len(values.len(), len, "values")?;
    require_len(out.len(), len, "output")?;
    require_len(positions.len(), rows, "positions")?;
    require_finite(values, "values")?;
    if positions
        .iter()
        .any(|point| point.iter().any(|v| !v.is_finite()))
    {
        return Err(invalid("positions", "must be finite"));
    }
    // Odd axis_dim leaves tail channels with no rotation pair; keep them.
    out.copy_from_slice(values);
    let axis_dim = head_dim / 4;
    let half_axis = axis_dim / 2;
    let frequencies: Vec<f32> = (0..half_axis)
        .map(|i| ROPE_THETA.powf(-2.0 * i as f32 / axis_dim as f32))
        .collect();
    for (row, position) in positions.iter().enumerate() {
        for head in 0..heads {
            let base = (row * heads + head) * head_dim;
            for (axis, &coordinate) in position.iter().enumerate() {
                for (i, &frequency) in frequencies.iter().enumerate() {
                    let low = base + axis * axis_dim + i;
                    let high = low + half_axis;
                    let (sin, cos) = (coordinate * frequency).sin_cos();
                    let x = values[low];
                    let y = values[high];
                    out[low] = x * cos - y * sin;
                    out[high] = y * cos + x * sin;
                }
            }
        }
    }
    Ok(())
}

/// `4*tanh(gate/4)*sigmoid(gate) * 25*tanh(hidden/25)` for `[hidden, gate]` pairs.
pub fn situ(up_gate: &[f32], out: &mut [f32]) -> Result<(), VkError> {
    require_finite(up_gate, "up_gate")?;
    if up_gate.len() != out.len() * 2 {
        return Err(invalid("up_gate", "length must be twice output"));
    }
    let gate_offset = out.len();
    for (i, slot) in out.iter_mut().enumerate() {
        let hidden = up_gate[i];
        let gate = up_gate[gate_offset + i];
        let gate_part = 4.0 * (gate / 4.0).tanh() / (1.0 + (-gate).exp());
        let hidden_part = 25.0 * (hidden / 25.0).tanh();
        *slot = gate_part * hidden_part;
    }
    Ok(())
}

/// Shifted flow sigma `shift*u/(1+(shift-1)*u)`; descending in `u`.
pub fn moss_sigma(u: f32, shift: f32) -> Result<f32, VkError> {
    if !u.is_finite() || !shift.is_finite() || shift <= 0.0 {
        return Err(invalid("sigma", "u finite and shift positive required"));
    }
    let sigma = shift * u / (1.0 + (shift - 1.0) * u);
    if !sigma.is_finite() {
        return Err(invalid("sigma", "result must be finite"));
    }
    Ok(sigma)
}

fn text_block(
    x: &[f32],
    positions: &[[f32; 4]],
    spec: &MossTinyConfig,
    weights: &MossTextWeights,
) -> Result<Vec<f32>, VkError> {
    let rows = positions.len();
    let width = spec.width;
    let per = rows * width;
    require_len(x.len(), per, "text")?;
    let mut norm = vec![0.0; per];
    rms_norm_rows(x, &mut norm, rows, width, RMS_EPS)?;
    let mut qkv = vec![0.0; rows * 3 * width];
    matmul_rows(&norm, &weights.qkv, &mut qkv, rows, width, 3 * width)?;
    let qk_len = rows * spec.heads * spec.head_dim;
    let (q, rest) = qkv.split_at(qk_len);
    let (k, v) = rest.split_at(qk_len);
    let mut qn = vec![0.0; qk_len];
    let mut kn = vec![0.0; qk_len];
    let zero_gain = vec![1.0; spec.head_dim];
    qk_norm(
        q,
        &mut qn,
        rows,
        spec.heads,
        spec.head_dim,
        &zero_gain,
        RMS_EPS,
    )?;
    qk_norm(
        k,
        &mut kn,
        rows,
        spec.heads,
        spec.head_dim,
        &zero_gain,
        RMS_EPS,
    )?;
    let mut qr = vec![0.0; qk_len];
    let mut kr = vec![0.0; qk_len];
    rope_4d(&qn, positions, &mut qr, rows, spec.heads, spec.head_dim)?;
    rope_4d(&kn, positions, &mut kr, rows, spec.heads, spec.head_dim)?;
    let mut attended = vec![0.0; per];
    attention_rows(
        &qr,
        &kr,
        v,
        None,
        &mut attended,
        rows,
        spec.heads,
        spec.head_dim,
    )?;
    let mut projected = vec![0.0; per];
    matmul_rows(&attended, &weights.out, &mut projected, rows, width, width)?;
    let mut after_attn = vec![0.0; per];
    let one = vec![1.0; width];
    gate_residual(&projected, x, &one, &mut after_attn, rows, width)?;
    let mut norm2 = vec![0.0; per];
    rms_norm_rows(&after_attn, &mut norm2, rows, width, RMS_EPS)?;
    let mut up_gate = vec![0.0; rows * 2 * spec.ffn_width];
    matmul_rows(
        &norm2,
        &weights.ffn,
        &mut up_gate,
        rows,
        width,
        2 * spec.ffn_width,
    )?;
    let mut activated = vec![0.0; rows * spec.ffn_width];
    situ(&up_gate, &mut activated)?;
    let mut down = vec![0.0; per];
    matmul_rows(
        &activated,
        &weights.ffn_down,
        &mut down,
        rows,
        spec.ffn_width,
        width,
    )?;
    let mut out = vec![0.0; per];
    gate_residual(&down, &after_attn, &one, &mut out, rows, width)?;
    Ok(out)
}

fn joint_block(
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
    let mut ada = vec![0.0; 6 * width];
    matmul_rows(cond, &weights.ada, &mut ada, 1, width, 6 * width)?;
    let (shift_a, rest) = ada.split_at(width);
    let (scale_a, rest) = rest.split_at(width);
    let (gate_a, rest) = rest.split_at(width);
    let (shift_f, rest) = rest.split_at(width);
    let (scale_f, gate_f) = rest.split_at(width);

    let mut norm = vec![0.0; per];
    rms_norm_rows(x, &mut norm, rows, width, RMS_EPS)?;
    let mut modulated = vec![0.0; per];
    modulation(&norm, shift_a, scale_a, &mut modulated, rows, width)?;
    let qk_len = rows * spec.heads * spec.head_dim;
    let mut qkv = vec![0.0; rows * 3 * width];
    matmul_rows(&modulated, &weights.qkv, &mut qkv, rows, width, 3 * width)?;
    let (q, rest) = qkv.split_at(qk_len);
    let (k, v) = rest.split_at(qk_len);
    let mut qn = vec![0.0; qk_len];
    let mut kn = vec![0.0; qk_len];
    qk_norm(
        q,
        &mut qn,
        rows,
        spec.heads,
        spec.head_dim,
        &weights.qk_gain,
        RMS_EPS,
    )?;
    qk_norm(
        k,
        &mut kn,
        rows,
        spec.heads,
        spec.head_dim,
        &weights.qk_gain,
        RMS_EPS,
    )?;
    let mut qr = vec![0.0; qk_len];
    let mut kr = vec![0.0; qk_len];
    rope_4d(&qn, positions, &mut qr, rows, spec.heads, spec.head_dim)?;
    rope_4d(&kn, positions, &mut kr, rows, spec.heads, spec.head_dim)?;
    let mut attended = vec![0.0; per];
    attention_rows(
        &qr,
        &kr,
        v,
        None,
        &mut attended,
        rows,
        spec.heads,
        spec.head_dim,
    )?;
    let mut projected = vec![0.0; per];
    matmul_rows(&attended, &weights.out, &mut projected, rows, width, width)?;
    let mut after_attn = vec![0.0; per];
    gate_residual(&projected, x, gate_a, &mut after_attn, rows, width)?;

    let mut norm2 = vec![0.0; per];
    rms_norm_rows(&after_attn, &mut norm2, rows, width, RMS_EPS)?;
    let mut ffn_in = vec![0.0; per];
    modulation(&norm2, shift_f, scale_f, &mut ffn_in, rows, width)?;
    let mut up_gate = vec![0.0; rows * 2 * spec.ffn_width];
    matmul_rows(
        &ffn_in,
        &weights.ffn,
        &mut up_gate,
        rows,
        width,
        2 * spec.ffn_width,
    )?;
    let mut activated = vec![0.0; rows * spec.ffn_width];
    situ(&up_gate, &mut activated)?;
    let mut down = vec![0.0; per];
    matmul_rows(
        &activated,
        &weights.ffn_down,
        &mut down,
        rows,
        spec.ffn_width,
        width,
    )?;
    let mut out = vec![0.0; per];
    gate_residual(&down, &after_attn, gate_f, &mut out, rows, width)?;
    Ok(out)
}

fn final_head(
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
    let mut out = vec![0.0; sites * spec.latent_channels];
    matmul_rows(
        &modulated,
        final_linear,
        &mut out,
        sites,
        width,
        spec.latent_channels,
    )?;
    Ok(out)
}

/// Production branch policy: only the negative traversal skips zero-based layer 22.
pub fn negative_skip_layers() -> Vec<usize> {
    vec![22]
}

/// Same policy clamped to stacks that actually contain layer 22.
pub fn negative_skip_layers_for_depth(depth: usize) -> Vec<usize> {
    if depth > 22 {
        negative_skip_layers()
    } else {
        Vec::new()
    }
}

/// One synthetic block plus final head. `skip` contains zero-based layer indices.
pub fn single_block(
    image: &[f32],
    text: &[f32],
    timestep: f32,
    skip: &[usize],
    spec: &MossTinyConfig,
    weights: &MossTinyWeights,
) -> Result<Vec<f32>, VkError> {
    run_stack(
        image,
        text,
        timestep,
        skip,
        spec,
        &weights.time0,
        &weights.time2,
        &weights.head,
        &weights.text,
        std::slice::from_ref(&weights.block),
        &weights.final_linear,
    )
    .map(|(velocity, _)| velocity)
}

#[allow(clippy::too_many_arguments)]
fn run_stack(
    image: &[f32],
    text: &[f32],
    timestep: f32,
    skip: &[usize],
    spec: &MossTinyConfig,
    time0: &[f32],
    time2: &[f32],
    head_projection: &[f32],
    text_blocks: &[MossTextWeights],
    blocks: &[DitBlockWeights],
    final_linear: &[f32],
) -> Result<(Vec<f32>, usize), VkError> {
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
    require_len(time0.len(), spec.freq_dim * width, "time0")?;
    require_len(time2.len(), width * width, "time2")?;
    require_len(head_projection.len(), width * 2 * width, "head")?;
    require_len(
        final_linear.len(),
        width * spec.latent_channels,
        "final_linear",
    )?;

    let features = time_features(timestep, spec.freq_dim)?;
    let mut hidden = vec![0.0; width];
    matmul_rows(&features, time0, &mut hidden, 1, spec.freq_dim, width)?;
    for value in &mut hidden {
        *value /= 1.0 + (-*value).exp();
    }
    let mut cond = vec![0.0; width];
    matmul_rows(&hidden, time2, &mut cond, 1, width, width)?;
    require_finite(&cond, "time conditioning")?;
    let mut head_cond = vec![0.0; 2 * width];
    matmul_rows(&cond, head_projection, &mut head_cond, 1, width, 2 * width)?;
    require_finite(&head_cond, "head conditioning")?;

    let positions = moss_positions(sites, text_rows, spec.height, spec.width_sites);
    let mut refined = text.to_vec();
    for block in text_blocks {
        refined = text_block(&refined, &positions[sites..], spec, block)?;
    }
    let mut joined = image.to_vec();
    joined.extend_from_slice(&refined);
    let mut layers_run = 0;
    for (index, block) in blocks.iter().enumerate() {
        if !skip.contains(&index) {
            joined = joint_block(&joined, &cond, &positions, spec, block)?;
            layers_run += 1;
        }
    }
    let velocity = final_head(&joined, &head_cond, sites, spec, final_linear)?;
    Ok((velocity, layers_run))
}

/// Run a caller-supplied MOSS stack and report how many layers actually ran.
pub fn stacked_block_with_count(
    image: &[f32],
    text: &[f32],
    timestep: f32,
    skip: &[usize],
    spec: &MossTinyConfig,
    weights: &MossStackWeights,
) -> Result<(Vec<f32>, usize), VkError> {
    run_stack(
        image,
        text,
        timestep,
        skip,
        spec,
        &weights.time0,
        &weights.time2,
        &weights.head,
        &weights.text,
        &weights.blocks,
        &weights.final_linear,
    )
}

/// Run a caller-supplied MOSS stack of blocks.
pub fn stacked_block(
    image: &[f32],
    text: &[f32],
    timestep: f32,
    skip: &[usize],
    spec: &MossTinyConfig,
    weights: &MossStackWeights,
) -> Result<Vec<f32>, VkError> {
    stacked_block_with_count(image, text, timestep, skip, spec, weights)
        .map(|(velocity, _)| velocity)
}

/// Explicit Euler update over one shifted-flow interval.
pub fn flow_step(
    latent: &[f32],
    velocity: &[f32],
    sigma: f32,
    sigma_next: f32,
) -> Result<Vec<f32>, VkError> {
    euler_step(latent, velocity, sigma, sigma_next)
        .map_err(|error| invalid("flow", &error.to_string()))
}

#[cfg(test)]
#[path = "moss_image/tests.rs"]
mod tests;
