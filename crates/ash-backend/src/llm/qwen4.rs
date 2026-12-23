//! Portable Qwen4 (`qwen4exp`) hybrid reference skeleton.
//!
//! Caller-owned references, not a model runtime: token IDs, valid masks and
//! f32 weights are supplied by the caller. The geometry is derived entirely from
//! checkpoint metadata (block count, `full_attention_interval`, hyper-connection
//! count/low rank, mrope sections); nothing here assumes the 40-layer
//! Qwen4-35B-A3B shape.
//!
//! The block rhythm is `full_attention_interval - 1` Gated DeltaNet layers to
//! one QSA layer. The GDN and dense attention math is reused from the Qwen3.5
//! reference ([`crate::llm::qwen35`]); this module adds the Qwen4-only pieces:
//! multi-stream hyper-connections, interleaved partial mrope for the text path,
//! the QSA indexer and sparse-attention pack ([`qsa`]), and dense-or-MoE FFN
//! composition.
//!
//! Dense projections have GPU twins dispatching on a caller-supplied
//! device-bound matmul ([`crate::matmul::MatMul`]); recurrent GDN/QSA scans,
//! masking, pooling and softmax, norms, routing and hyper-connections stay on
//! the host.

// size-allow: 1300
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

pub mod lazy;
pub mod loader;
pub mod moe_offload;
pub mod mtp;
pub mod ple;
pub mod qsa;

use crate::llm::qwen35::ResidentWeights;
use crate::llm::qwen35::{
    DecoderOps, GdnDims, Qwen35AttentionWeights, Qwen35GdnState, Qwen35GdnWeights, Qwen35Geometry,
    gdn_decode_device_dims, gdn_prefill_device_dims, swiglu_with, validate_gdn_weights,
};
use crate::llm::state::check_cancel;
use crate::matmul::MatMul;
use crate::model::decoder_ops::swiglu;
use crate::moe_route_stub::route_inkling2;
use crate::{VkError, dit::block::matmul_rows};
use honkbox_llm_worker::{LlmError, RequestCancel};
use honkbox_residency::{DemandSource, MemoryDemand};
use ple::{PleHistory, PleWeights};
use qsa::{QsaGeometry, QsaIndexerWeights, QsaState};

/// GGUF architecture this family loads: Qwen4 GGUFs carry the `qwen4exp` id.
pub const ARCHITECTURE: &str = "qwen4exp";

fn invalid(field: &str, detail: &str) -> VkError {
    VkError::Device(format!("qwen4: {field} {detail}"))
}

fn state_error(error: &LlmError) -> VkError {
    VkError::Device(format!("qwen4 state: {error}"))
}

fn area(a: usize, b: usize, field: &str) -> Result<usize, VkError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(field, "element count overflow"))
}

fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(
            field,
            &format!("length {actual} must be {expected}"),
        ))
    }
}

fn require_finite(values: &[f32], field: &str) -> Result<(), VkError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid(field, "must be finite"))
    }
}

/// One dense `[rows, inner] × [inner, cols]` projection: the CPU oracle
/// (`matmul_rows`), or the caller's device-bound [`MatMul`].
///
/// The GPU arm repeats the oracle's length and finiteness admission, then
/// propagates dispatch errors; there is no CPU fallback.
fn project(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
    matmul: Option<&MatMul>,
    prepared: Option<&ResidentWeights>,
) -> Result<Vec<f32>, VkError> {
    if let Some(matmul) = matmul {
        require_len(lhs.len(), area(rows, inner, "lhs")?, "lhs")?;
        require_len(rhs.len(), area(inner, cols, "rhs")?, "rhs")?;
        require_finite(lhs, "lhs")?;
        require_finite(rhs, "rhs")?;
        return match prepared {
            Some(prepared) => prepared.project_f32(matmul, lhs, rhs, rows, inner, cols),
            None => matmul.run(lhs, rhs, rows, inner, cols),
        };
    }
    let mut out = vec![0.0; area(rows, cols, "projection")?];
    matmul_rows(lhs, rhs, &mut out, rows, inner, cols)?;
    Ok(out)
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

/// Which token mixer one block carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4BlockKind {
    /// Gated DeltaNet linear-attention block.
    GatedDeltaNet,
    /// Qwen Sparse Attention block: indexer-selected sparse attention over the
    /// Qwen3.5 KV machinery.
    Qsa,
}

/// Interleaved mrope section lengths in rotary pairs (`mrope_section`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MropeSections {
    /// Pairs assigned to the time axis.
    pub time: usize,
    /// Pairs assigned to the height axis.
    pub height: usize,
    /// Pairs assigned to the width axis.
    pub width: usize,
}

impl MropeSections {
    fn total(&self) -> usize {
        self.time + self.height + self.width
    }
}

/// Per-token mrope position triple. Text-only decoding uses one position for
/// all three axes; the vision path supplies distinct ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MropePositions {
    /// Time (token) position.
    pub time: u64,
    /// Height position.
    pub height: u64,
    /// Width position.
    pub width: u64,
}

impl MropePositions {
    /// One text position on every axis.
    #[must_use]
    pub fn text(position: u64) -> Self {
        Self {
            time: position,
            height: position,
            width: position,
        }
    }

    fn axis(&self, axis: usize) -> u64 {
        match axis {
            1 => self.height,
            2 => self.width,
            _ => self.time,
        }
    }
}

/// Metadata-derived geometry of one Qwen4 hybrid reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4Geometry {
    /// Hidden width and, with `head_dim`, the query-head count.
    pub hidden: usize,
    /// Query head count.
    pub heads: usize,
    /// Shared key/value head count for grouped-query attention.
    pub kv_heads: usize,
    /// Width of one attention key head (`attention.key_length`).
    pub head_dim: usize,
    /// Query projection width: `head_count * key_length`.
    pub q_width: usize,
    /// Key projection width: `head_count_kv * key_length`.
    pub k_width: usize,
    /// Value projection width: `head_count_kv * value_length`.
    pub v_width: usize,
    /// Gated DeltaNet recurrent inner width (`ssm.inner_size`).
    pub gdn_inner: usize,
    /// Rotary width at the front of every head (partial mrope).
    pub rotary_dim: usize,
    /// RoPE base.
    pub theta: f32,
    /// Norm epsilon shared by the grouped hyper-connection norm and QKNorm.
    pub eps: f32,
    /// Depthwise causal convolution kernel for GDN projections.
    pub gdn_kernel: usize,
    /// Width of one dense or per-expert SwiGLU intermediate.
    pub ffn_width: usize,
    /// Largest prefill/decode length admitted by this reference.
    pub max_tokens: usize,
    /// Block count from `block_count` (40 for Qwen4-35B-A3B, never assumed).
    pub layers: usize,
    /// One QSA block every `full_attention_interval` blocks.
    pub full_attention_interval: usize,
    /// Hyper-connection residual stream count (`hc_count`).
    pub hc_count: usize,
    /// Hyper-connection low rank (`hc_lowrank`).
    pub hc_lowrank: usize,
    /// Interleaved mrope section lengths.
    pub mrope_sections: MropeSections,
    /// Sparse-attention indexer and pooling geometry.
    pub qsa: QsaGeometry,
}

impl Qwen4Geometry {
    /// Reject inconsistent geometry before any allocation or projection.
    pub fn validate(&self) -> Result<(), VkError> {
        for (name, value) in [
            ("hidden", self.hidden),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("q_width", self.q_width),
            ("k_width", self.k_width),
            ("v_width", self.v_width),
            ("gdn_inner", self.gdn_inner),
            ("rotary_dim", self.rotary_dim),
            ("gdn_kernel", self.gdn_kernel),
            ("ffn_width", self.ffn_width),
            ("max_tokens", self.max_tokens),
            ("layers", self.layers),
            ("full_attention_interval", self.full_attention_interval),
            ("hc_lowrank", self.hc_lowrank),
        ] {
            if value == 0 {
                return Err(invalid(name, "must be non-zero"));
            }
        }
        if self.hc_count <= 1 {
            return Err(invalid("hc_count", "must be greater than one"));
        }
        if self.q_width != self.heads.checked_mul(self.head_dim).unwrap_or(0) {
            return Err(invalid("q_width", "must equal heads * head_dim"));
        }
        if self.k_width != self.kv_heads.checked_mul(self.head_dim).unwrap_or(0) {
            return Err(invalid("k_width", "must equal kv_heads * head_dim"));
        }
        if !self.v_width.is_multiple_of(self.kv_heads) {
            return Err(invalid("v_width", "must split into kv_heads value heads"));
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(invalid("kv_heads", "must divide heads"));
        }
        if self.rotary_dim > self.head_dim || !self.rotary_dim.is_multiple_of(2) {
            return Err(invalid("rotary_dim", "must be even and <= head_dim"));
        }
        self.qsa.validate()?;
        if self.qsa.head_dim < self.rotary_dim {
            return Err(invalid(
                "qsa.head_dim",
                "must fit the rotary width applied to indexer keys",
            ));
        }
        if self.mrope_sections.total() == 0 || self.mrope_sections.total() > self.rotary_dim / 2 {
            return Err(invalid(
                "mrope_sections",
                "must be non-zero and fit the rotary pairs",
            ));
        }
        if !self.theta.is_finite() || self.theta <= 0.0 {
            return Err(invalid("theta", "must be finite and positive"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(invalid("eps", "must be finite and positive"));
        }
        Ok(())
    }

    /// Width of all hyper-connection streams together.
    #[must_use]
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden
    }

    /// Mixer kind of block `index`; `index` must be below [`Self::layers`].
    #[must_use]
    pub fn layer_kind(&self, index: usize) -> Qwen4BlockKind {
        debug_assert!(index < self.layers);
        if (index + 1).is_multiple_of(self.full_attention_interval) {
            Qwen4BlockKind::Qsa
        } else {
            Qwen4BlockKind::GatedDeltaNet
        }
    }

    /// The Qwen3.5 hybrid-op view shared with the reused GDN/attention math.
    #[must_use]
    pub fn hybrid_geometry(&self) -> Qwen35Geometry {
        Qwen35Geometry {
            hidden: self.hidden,
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            rotary_dim: self.rotary_dim,
            theta: self.theta,
            eps: self.eps,
            gdn_kernel: self.gdn_kernel,
            gdn_key_heads: 0,
            gdn_value_heads: 0,
            gdn_head_dim: 0,
            ffn_width: self.ffn_width,
            max_tokens: self.max_tokens,
        }
    }
}

/// Axis a rotary pair belongs to under the interleaved mrope cycle.
///
/// Mirrors the reference `apply_interleaved_mrope`: pairs cycle through
/// time/height/width, each axis claiming `3 * section` pairs, and any leftover
/// pair falls back to the time axis (the vision "extra" position).
fn mrope_axis(sections: MropeSections, pair: usize) -> usize {
    let sector = pair % sections.total();
    let axis = sector % 3;
    let limit = match axis {
        1 => 3 * sections.height,
        2 => 3 * sections.width,
        _ => 3 * sections.time,
    };
    if sector < limit { axis } else { 0 }
}

/// Apply interleaved partial mrope over `[rows, heads, head_dim]` rows.
///
/// Pair `i` rotates `(i, i + rotary_dim / 2)` by
/// `theta^(-2i / rotary_dim) * position(axis(i))`; dimensions at and beyond
/// `rotary_dim` are copied unchanged. For text positions (all axes equal) this
/// is exactly the standard partial RoPE the Qwen3.5 attention path applies.
pub fn mrope(
    values: &[f32],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    sections: MropeSections,
    positions: &[MropePositions],
) -> Result<(), VkError> {
    let per_row = area(heads, head_dim, "heads * head_dim")?;
    let len = area(rows, per_row, "rows * heads * head_dim")?;
    require_len(values.len(), len, "values")?;
    require_len(out.len(), len, "output")?;
    require_len(positions.len(), rows, "positions")?;
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(invalid(
            "rotary_dim",
            "must be even, non-zero and <= head_dim",
        ));
    }
    if sections.total() == 0 || sections.total() > rotary_dim / 2 {
        return Err(invalid(
            "sections",
            "must be non-zero and fit the rotary pairs",
        ));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(invalid("theta", "must be finite and positive"));
    }
    require_finite(values, "values")?;

    let half = rotary_dim / 2;
    let frequencies: Vec<f32> = (0..half)
        .map(|pair| theta.powf(-2.0 * pair as f32 / rotary_dim as f32))
        .collect();
    require_finite(&frequencies, "rotary frequencies")?;
    for row in 0..rows {
        let position = positions[row];
        for head in 0..heads {
            let base = row * per_row + head * head_dim;
            out[base + rotary_dim..base + head_dim]
                .copy_from_slice(&values[base + rotary_dim..base + head_dim]);
            for (pair, &frequency) in frequencies.iter().enumerate() {
                let axis = mrope_axis(sections, pair);
                let angle = position.axis(axis) as f32 * frequency;
                let (sin, cos) = angle.sin_cos();
                let x = values[base + pair];
                let y = values[base + half + pair];
                out[base + pair] = x * cos - y * sin;
                out[base + half + pair] = x * sin + y * cos;
            }
        }
    }
    Ok(())
}

/// Caller-owned weights of one hyper-connection mixer.
#[derive(Debug, Clone)]
pub struct Qwen4HyperConnectionWeights {
    /// Grouped RMSNorm gain `[hc_count * hidden]` (one gamma per stream value).
    pub norm: Vec<f32>,
    /// Low-rank down projection `[hc_lowrank, hc_count * hidden]`.
    pub down: Vec<f32>,
    /// Low-rank up projection `[hc_count * hidden, hc_lowrank]`.
    pub up: Vec<f32>,
    /// Post-block scatter projection `[hc_count, hc_count * hidden]`; empty for
    /// the head mixer, which carries no residual write-back.
    pub inject: Vec<f32>,
}

/// Mixed block input plus the per-stream scatter gate.
#[derive(Debug, Clone)]
pub struct Qwen4HyperConnectionOutput {
    /// Mixed stream `[hidden]` fed to the block.
    pub mixed: Vec<f32>,
    /// Per-stream gate `[hc_count]`; empty when the mixer has no inject.
    pub inject: Vec<f32>,
}

fn validate_hc(
    geometry: &Qwen4Geometry,
    weights: &Qwen4HyperConnectionWeights,
    field: &str,
) -> Result<(), VkError> {
    let hc_dim = geometry.hc_dim();
    let lowrank = geometry.hc_lowrank;
    require_len(weights.norm.len(), hc_dim, &format!("{field}.norm"))?;
    require_len(
        weights.down.len(),
        area(lowrank, hc_dim, "hc down")?,
        &format!("{field}.down"),
    )?;
    require_len(
        weights.up.len(),
        area(hc_dim, lowrank, "hc up")?,
        &format!("{field}.up"),
    )?;
    if !weights.inject.is_empty() {
        require_len(
            weights.inject.len(),
            area(geometry.hc_count, hc_dim, "hc inject")?,
            &format!("{field}.inject"),
        )?;
    }
    for (name, values) in [
        ("norm", &weights.norm),
        ("down", &weights.down),
        ("up", &weights.up),
        ("inject", &weights.inject),
    ] {
        require_finite(values, &format!("{field}.{name}"))?;
    }
    Ok(())
}

/// Pre-block hyper-connection mixing: grouped RMSNorm, low-rank gates, and the
/// stream mean that becomes the block input.
pub fn hyper_connection_pre(
    streams: &[f32],
    geometry: &Qwen4Geometry,
    weights: &Qwen4HyperConnectionWeights,
) -> Result<Qwen4HyperConnectionOutput, VkError> {
    geometry.validate()?;
    let hidden = geometry.hidden;
    let hc = geometry.hc_count;
    let lowrank = geometry.hc_lowrank;
    let hc_dim = geometry.hc_dim();
    require_len(streams.len(), hc_dim, "streams")?;
    require_finite(streams, "streams")?;
    validate_hc(geometry, weights, "hyper_connection")?;

    // Grouped RMSNorm: one reduction per stream, one gamma per stream value.
    let mut xn = vec![0.0; hc_dim];
    for stream in 0..hc {
        let row = &streams[stream * hidden..(stream + 1) * hidden];
        let mean_square = row.iter().map(|value| value * value).sum::<f32>() / hidden as f32;
        let inv = (mean_square + geometry.eps).sqrt().recip();
        for (dim, &value) in row.iter().enumerate() {
            let index = stream * hidden + dim;
            xn[index] = value * inv * weights.norm[index];
        }
    }

    let scale = 1.0 / hc as f32;
    let mut lo = vec![0.0; lowrank];
    for rank in 0..lowrank {
        let row = &weights.down[rank * hc_dim..(rank + 1) * hc_dim];
        lo[rank] = silu(row.iter().zip(&xn).map(|(a, b)| a * b).sum::<f32>() * scale);
    }
    let mut gate = vec![0.0; hc_dim];
    for index in 0..hc_dim {
        let row = &weights.up[index * lowrank..(index + 1) * lowrank];
        gate[index] = row.iter().zip(&lo).map(|(a, b)| a * b).sum();
    }

    let mut mixed = vec![0.0; hidden];
    for stream in 0..hc {
        for dim in 0..hidden {
            let index = stream * hidden + dim;
            mixed[dim] += xn[index] * sigmoid(gate[index]);
        }
    }
    for value in &mut mixed {
        *value *= scale;
    }

    let mut inject = Vec::new();
    if !weights.inject.is_empty() {
        inject = vec![0.0; hc];
        for stream in 0..hc {
            let row = &weights.inject[stream * hc_dim..(stream + 1) * hc_dim];
            inject[stream] = row.iter().zip(&xn).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
    }
    Ok(Qwen4HyperConnectionOutput { mixed, inject })
}

/// Post-block hyper-connection write-back: every stream adds the same block
/// output scaled by its own gate (`2 * sigmoid(inject)`, so zero is identity).
pub fn hyper_connection_post(
    streams: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    geometry: &Qwen4Geometry,
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let hc = geometry.hc_count;
    require_len(streams.len(), geometry.hc_dim(), "streams")?;
    require_len(block_out.len(), hidden, "block_out")?;
    require_len(inject.len(), hc, "inject")?;
    require_finite(block_out, "block_out")?;
    require_finite(inject, "inject")?;
    for stream in 0..hc {
        let weight = 2.0 * sigmoid(inject[stream]);
        for dim in 0..hidden {
            streams[stream * hidden + dim] += block_out[dim] * weight;
        }
    }
    Ok(())
}

/// One SwiGLU expert: fused gate/up `[hidden, 2 * ffn]` and down `[ffn, hidden]`.
#[derive(Debug, Clone)]
pub struct Qwen4ExpertWeights {
    /// Fused gate/up projection, gate rows before up rows.
    pub gate_up: Vec<f32>,
    /// Down projection.
    pub down: Vec<f32>,
}

/// Sigmoid-gated sparse mixture of experts plus one always-on shared expert.
#[derive(Debug, Clone)]
pub struct Qwen4MoeWeights {
    /// Router projection `[hidden, experts]`.
    pub router: Vec<f32>,
    /// Routed experts in index order.
    pub experts: Vec<Qwen4ExpertWeights>,
    /// Always-on shared expert.
    pub shared: Qwen4ExpertWeights,
    /// Experts activated per token.
    pub top_k: usize,
    /// Packed host-resident routed experts; when present, `experts` is empty
    /// and selected experts are read on demand (see `moe_offload`).
    pub host: Option<Box<moe_offload::HostExperts>>,
}

impl Qwen4MoeWeights {
    /// Resident-expert packing demand: the router, the shared expert and one
    /// slot per routed selection, never all experts at once.
    #[must_use]
    pub fn memory_demand(&self, geometry: &Qwen4Geometry) -> MemoryDemand {
        let hidden = geometry.hidden;
        let ffn = geometry.ffn_width;
        let float = std::mem::size_of::<f32>();
        let per_expert = hidden * 2 * ffn + ffn * hidden;
        let scratch = ((3 * ffn + 2 * hidden) * float) as u64;
        let Some(host) = self.host.as_deref() else {
            let resident = self.top_k.saturating_add(1);
            return MemoryDemand {
                weights_bytes: ((self.router.len() + resident * per_expert) * float) as u64,
                scratch_bytes: scratch,
                source: DemandSource::Estimated,
                ..MemoryDemand::default()
            };
        };
        moe_offload::memory_demand(self, host, geometry)
    }
}

/// Per-layer feed-forward: one dense SwiGLU or a sparse MoE.
#[derive(Debug, Clone)]
pub enum Qwen4FfnWeights {
    /// Dense SwiGLU FFN.
    Dense(Qwen4ExpertWeights),
    /// Sigmoid-gated MoE with a shared expert.
    Moe(Qwen4MoeWeights),
}

fn validate_expert(
    geometry: &Qwen4Geometry,
    expert: &Qwen4ExpertWeights,
    field: &str,
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    require_len(
        expert.gate_up.len(),
        area(hidden, 2 * ffn, "gate_up")?,
        &format!("{field}.gate_up"),
    )?;
    require_len(
        expert.down.len(),
        area(ffn, hidden, "down")?,
        &format!("{field}.down"),
    )?;
    require_finite(&expert.gate_up, &format!("{field}.gate_up"))?;
    require_finite(&expert.down, &format!("{field}.down"))
}

fn apply_expert(
    geometry: &Qwen4Geometry,
    expert: &Qwen4ExpertWeights,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let mut gate_up = vec![0.0; 2 * ffn];
    matmul_rows(x, &expert.gate_up, &mut gate_up, 1, hidden, 2 * ffn)?;
    let mut activated = vec![0.0; ffn];
    swiglu(&gate_up[..ffn], &gate_up[ffn..], &mut activated)?;
    matmul_rows(&activated, &expert.down, out, 1, ffn, hidden)
}

/// GPU twin of [`apply_expert`]: both SwiGLU projections dispatch on the
/// caller's device-bound [`MatMul`]; the activation runs through `ops`.
fn apply_expert_gpu(
    geometry: &Qwen4Geometry,
    expert: &Qwen4ExpertWeights,
    x: &[f32],
    out: &mut [f32],
    matmul: &MatMul,
    ops: &DecoderOps<'_>,
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let gate_up = project(
        x,
        &expert.gate_up,
        1,
        hidden,
        2 * ffn,
        Some(matmul),
        ops.resident(),
    )?;
    let activated = swiglu_with(&gate_up[..ffn], &gate_up[ffn..], ops)?;
    out.copy_from_slice(&project(
        &activated,
        &expert.down,
        1,
        ffn,
        hidden,
        Some(matmul),
        ops.resident(),
    )?);
    Ok(())
}

impl Qwen4FfnWeights {
    fn validate(&self, geometry: &Qwen4Geometry) -> Result<(), VkError> {
        match self {
            Self::Dense(expert) => validate_expert(geometry, expert, "ffn"),
            Self::Moe(moe) => {
                let experts = if let Some(host) = moe.host.as_deref() {
                    if !moe.experts.is_empty() {
                        return Err(invalid(
                            "ffn.experts",
                            "must be empty when routed experts are host-offloaded",
                        ));
                    }
                    host.experts()
                } else {
                    let experts = moe.experts.len();
                    if experts == 0 {
                        return Err(invalid("ffn.experts", "must be non-empty"));
                    }
                    for (index, expert) in moe.experts.iter().enumerate() {
                        validate_expert(geometry, expert, &format!("ffn.experts[{index}]"))?;
                    }
                    experts
                };
                require_len(
                    moe.router.len(),
                    area(geometry.hidden, experts, "router")?,
                    "ffn.router",
                )?;
                require_finite(&moe.router, "ffn.router")?;
                if moe.top_k == 0 || moe.top_k > experts {
                    return Err(invalid("ffn.top_k", "must be within 1..=experts"));
                }
                validate_expert(geometry, &moe.shared, "ffn.shared")
            }
        }
    }

    fn apply(&self, geometry: &Qwen4Geometry, x: &[f32], out: &mut [f32]) -> Result<(), VkError> {
        match self {
            Self::Dense(expert) => apply_expert(geometry, expert, x, out),
            Self::Moe(moe) => {
                let hidden = geometry.hidden;
                let experts = moe.experts.len();
                let mut logits = vec![0.0; experts];
                matmul_rows(x, &moe.router, &mut logits, 1, hidden, experts)?;
                // Qwen4 gates with sigmoid scores normalized over the
                // selection; Qwen3.5 MoE gates with softmax over it.
                let routes = route_inkling2(&logits, moe.top_k, 1.0)?;
                out.fill(0.0);
                let mut expert_out = vec![0.0; hidden];
                for route in &routes {
                    apply_expert(geometry, &moe.experts[route.expert], x, &mut expert_out)?;
                    for (value, delta) in out.iter_mut().zip(&expert_out) {
                        *value += delta * route.weight;
                    }
                }
                // The shared expert runs alongside every routed selection.
                apply_expert(geometry, &moe.shared, x, &mut expert_out)?;
                for (value, delta) in out.iter_mut().zip(&expert_out) {
                    *value += delta;
                }
                Ok(())
            }
        }
    }

    /// GPU twin of [`apply`]: router and expert projections dispatch on the
    /// caller's device-bound [`MatMul`]; routing, gating and accumulation stay
    /// on the host.
    fn apply_gpu(
        &self,
        geometry: &Qwen4Geometry,
        x: &[f32],
        out: &mut [f32],
        matmul: &MatMul,
        ops: &DecoderOps<'_>,
    ) -> Result<(), VkError> {
        match self {
            Self::Dense(expert) => apply_expert_gpu(geometry, expert, x, out, matmul, ops),
            Self::Moe(moe) => {
                let hidden = geometry.hidden;
                let experts = moe.experts.len();
                let logits = project(
                    x,
                    &moe.router,
                    1,
                    hidden,
                    experts,
                    Some(matmul),
                    ops.resident(),
                )?;
                let routes = route_inkling2(&logits, moe.top_k, 1.0)?;
                out.fill(0.0);
                let mut expert_out = vec![0.0; hidden];
                for route in &routes {
                    apply_expert_gpu(
                        geometry,
                        &moe.experts[route.expert],
                        x,
                        &mut expert_out,
                        matmul,
                        ops,
                    )?;
                    for (value, delta) in out.iter_mut().zip(&expert_out) {
                        *value += delta * route.weight;
                    }
                }
                apply_expert_gpu(geometry, &moe.shared, x, &mut expert_out, matmul, ops)?;
                for (value, delta) in out.iter_mut().zip(&expert_out) {
                    *value += delta;
                }
                Ok(())
            }
        }
    }

    /// Apply to `[rows, hidden]` rows: a host-offloaded MoE groups token rows
    /// by unique selected expert; every other FFN runs one row at a time.
    fn apply_rows(
        &self,
        geometry: &Qwen4Geometry,
        rows: &[f32],
        out: &mut [f32],
    ) -> Result<(), VkError> {
        if let Self::Moe(moe) = self
            && let Some(host) = moe.host.as_deref()
        {
            moe_offload::apply_hosted(moe, host, geometry, rows, out)?;
            return Ok(());
        }
        let hidden = geometry.hidden;
        require_len(out.len(), rows.len(), "ffn out")?;
        if rows.is_empty() || !rows.len().is_multiple_of(hidden) {
            return Err(invalid(
                "ffn rows",
                "must be a non-empty [rows, hidden] run",
            ));
        }
        for (x, out) in rows.chunks_exact(hidden).zip(out.chunks_exact_mut(hidden)) {
            self.apply(geometry, x, out)?;
        }
        Ok(())
    }

    /// GPU twin of [`apply_rows`]: a host-offloaded MoE keeps its staged expert
    /// reads but routes on the device, and every in-device FFN runs its
    /// projections through `matmul` and the SwiGLU activation through `ops`.
    pub fn apply_rows_gpu(
        &self,
        geometry: &Qwen4Geometry,
        rows: &[f32],
        out: &mut [f32],
        matmul: &MatMul,
        ops: &DecoderOps<'_>,
    ) -> Result<(), VkError> {
        if let Self::Moe(moe) = self
            && let Some(host) = moe.host.as_deref()
        {
            moe_offload::apply_hosted_gpu(moe, host, geometry, rows, out, matmul)?;
            return Ok(());
        }
        let hidden = geometry.hidden;
        require_len(out.len(), rows.len(), "ffn out")?;
        if rows.is_empty() || !rows.len().is_multiple_of(hidden) {
            return Err(invalid(
                "ffn rows",
                "must be a non-empty [rows, hidden] run",
            ));
        }
        for (x, out) in rows.chunks_exact(hidden).zip(out.chunks_exact_mut(hidden)) {
            self.apply_gpu(geometry, x, out, matmul, ops)?;
        }
        Ok(())
    }
}

impl ResidentWeights {
    /// Upload the dense projections of one Qwen4 feed-forward so the GPU body
    /// dispatches them through the resident path.
    ///
    /// Host-offloaded experts are streamed on demand and stay unregistered;
    /// the router, shared expert and resident routed experts are prepared.
    ///
    /// # Errors
    ///
    /// Any buffer allocation or upload failure from [`Self::insert`].
    pub fn prepare_qwen4_ffn(
        &mut self,
        geometry: &Qwen4Geometry,
        ffn: &Qwen4FfnWeights,
    ) -> Result<(), VkError> {
        let hidden = geometry.hidden;
        let ffn_width = geometry.ffn_width;
        let width = area(ffn_width, 2, "gate_up")?;
        match ffn {
            Qwen4FfnWeights::Dense(expert) => {
                self.insert_f32(&expert.gate_up, hidden, width)?;
                self.insert_f32(&expert.down, ffn_width, hidden)?;
            }
            Qwen4FfnWeights::Moe(moe) => {
                if moe.host.is_some() {
                    return Ok(());
                }
                self.insert_f32(&moe.router, hidden, moe.experts.len())?;
                for expert in &moe.experts {
                    self.insert_f32(&expert.gate_up, hidden, width)?;
                    self.insert_f32(&expert.down, ffn_width, hidden)?;
                }
                self.insert_f32(&moe.shared.gate_up, hidden, width)?;
                self.insert_f32(&moe.shared.down, ffn_width, hidden)?;
            }
        }
        Ok(())
    }
}

/// Weights of one Qwen4 block: two hyper-connection mixers, one hybrid token
/// mixer and one feed-forward.
#[derive(Debug, Clone)]
pub struct Qwen4LayerWeights {
    /// Mixer before the token-mixing branch.
    pub hc_attn: Qwen4HyperConnectionWeights,
    /// Mixer before the feed-forward branch.
    pub hc_ffn: Qwen4HyperConnectionWeights,
    /// Gated DeltaNet branch; exactly one hybrid branch must be present.
    pub gdn: Option<Qwen35GdnWeights>,
    /// Key/value head layout of the GDN branch, when present.
    pub gdn_dims: Option<GdnDims>,
    /// QSA attention branch; exactly one hybrid branch must be present.
    pub attention: Option<Qwen35AttentionWeights>,
    /// QSA indexer projections; present exactly on QSA layers.
    pub indexer: Option<QsaIndexerWeights>,
    /// Dense or MoE feed-forward.
    pub ffn: Qwen4FfnWeights,
    /// Optional PLE n-gram table and convolution; at most one layer carries it.
    pub ple: Option<PleWeights>,
}

/// Caller-owned weights for one Qwen4 reference.
#[derive(Debug, Clone)]
pub struct Qwen4DenseWeights {
    /// Token embedding table `[vocab, hidden]`; vocabulary is inferred.
    pub embedding: Vec<f32>,
    /// Blocks in execution order; length must match [`Qwen4Geometry::layers`].
    pub layers: lazy::Layers,
    /// Final hyper-connection mixer carrying the output norm.
    pub hc_head: Qwen4HyperConnectionWeights,
    /// Output projection `[hidden, vocab]`; `None` ties it to `embedding`.
    pub output_head: Option<Vec<f32>>,
    /// Optional single MTP draft block plus its draft head.
    pub mtp: Option<mtp::MtpWeights>,
}

/// At most one PLE module, on a linear-attention layer, matching the model.
fn validate_ple(geometry: &Qwen4Geometry, weights: &Qwen4DenseWeights) -> Result<(), VkError> {
    if !weights.layers.is_resident() {
        // Lazy blocks are validated when materialized; the PLE index is known
        // from metadata.
        if let Some(index) = weights.layers.ple_layer()
            && geometry.layer_kind(index) == Qwen4BlockKind::Qsa
        {
            return Err(invalid(
                &format!("layers[{index}]"),
                "PLE must sit on a linear-attention layer",
            ));
        }
        return Ok(());
    }
    let mut ple_layers = 0;
    for (index, layer) in weights.layers.iter().enumerate() {
        let layer = layer?;
        let Some(ple) = &layer.ple else { continue };
        ple_layers += 1;
        ple.validate(geometry)?;
        if geometry.layer_kind(index) == Qwen4BlockKind::Qsa {
            return Err(invalid(
                &format!("layers[{index}]"),
                "PLE must sit on a linear-attention layer",
            ));
        }
    }
    if ple_layers > 1 {
        return Err(invalid("ple", "at most one PLE layer is supported"));
    }
    Ok(())
}

fn validate_dense_weights(
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
) -> Result<usize, VkError> {
    let hidden = geometry.hidden;
    let vocab = weights.embedding.len().checked_div(hidden).unwrap_or(0);
    if vocab == 0 || weights.embedding.len() != vocab.checked_mul(hidden).unwrap_or(0) {
        return Err(invalid(
            "embedding",
            "must be a non-empty [vocab, hidden] table",
        ));
    }
    require_finite(&weights.embedding, "embedding")?;
    if weights.layers.len() != geometry.layers {
        return Err(invalid("layers", "must match geometry.layers"));
    }
    if weights.layers.is_resident() {
        for (index, layer) in weights.layers.iter().enumerate() {
            let layer = layer?;
            validate_layer(geometry, index, &layer)?;
        }
    }
    validate_ple(geometry, weights)?;
    if let Some(mtp) = &weights.mtp {
        mtp.validate(geometry)?;
    }
    validate_hc(geometry, &weights.hc_head, "hc_head")?;
    if !weights.hc_head.inject.is_empty() {
        return Err(invalid("hc_head.inject", "must be empty"));
    }
    if let Some(head) = &weights.output_head {
        require_len(
            head.len(),
            area(hidden, vocab, "output_head")?,
            "output_head",
        )?;
        require_finite(head, "output_head")?;
    }
    Ok(vocab)
}

/// One block's contract against the geometry: exactly one hybrid branch of
/// the layer's kind, a shaped indexer, both hyper-connection mixers and a
/// valid feed-forward.
///
/// # Errors
///
/// [`VkError::Invalid`] naming the first contradiction, or any nested
/// validation failure.
pub(super) fn validate_layer(
    geometry: &Qwen4Geometry,
    index: usize,
    layer: &Qwen4LayerWeights,
) -> Result<(), VkError> {
    let tag = format!("layers[{index}]");
    let qsa = geometry.layer_kind(index) == Qwen4BlockKind::Qsa;
    if layer.gdn.is_some() == layer.attention.is_some() {
        return Err(invalid(&tag, "must have exactly one hybrid branch"));
    }
    if qsa != layer.attention.is_some() || qsa != layer.indexer.is_some() {
        return Err(invalid(&tag, "hybrid branch does not match layer kind"));
    }
    if let Some(indexer) = &layer.indexer {
        indexer.validate(geometry)?;
    }
    if let Some(gdn) = &layer.gdn {
        let dims = layer
            .gdn_dims
            .as_ref()
            .ok_or_else(|| invalid(&tag, "GDN branch is missing its head layout"))?;
        validate_gdn_weights(&geometry.hybrid_geometry(), dims, gdn)?;
    } else if layer.gdn_dims.is_some() {
        return Err(invalid(&tag, "head layout without a GDN branch"));
    }
    validate_hc(geometry, &layer.hc_attn, &format!("{tag}.hc_attn"))?;
    validate_hc(geometry, &layer.hc_ffn, &format!("{tag}.hc_ffn"))?;
    layer.ffn.validate(geometry)
}

fn hc_pre_rows(
    streams: &[f32],
    rows: usize,
    geometry: &Qwen4Geometry,
    weights: &Qwen4HyperConnectionWeights,
) -> Result<(Vec<f32>, Vec<f32>), VkError> {
    let hidden = geometry.hidden;
    let hc_dim = geometry.hc_dim();
    require_len(streams.len(), area(rows, hc_dim, "streams")?, "streams")?;
    let mut mixed = vec![0.0; rows * hidden];
    let mut inject = vec![0.0; rows * geometry.hc_count];
    for row in 0..rows {
        let output = hyper_connection_pre(
            &streams[row * hc_dim..(row + 1) * hc_dim],
            geometry,
            weights,
        )?;
        mixed[row * hidden..(row + 1) * hidden].copy_from_slice(&output.mixed);
        if !output.inject.is_empty() {
            let base = row * geometry.hc_count;
            inject[base..base + geometry.hc_count].copy_from_slice(&output.inject);
        }
    }
    Ok((mixed, inject))
}

fn hc_post_rows(
    streams: &mut [f32],
    rows: usize,
    block_out: &[f32],
    inject: &[f32],
    geometry: &Qwen4Geometry,
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let hc = geometry.hc_count;
    let hc_dim = geometry.hc_dim();
    require_len(streams.len(), area(rows, hc_dim, "streams")?, "streams")?;
    require_len(
        block_out.len(),
        area(rows, hidden, "block_out")?,
        "block_out",
    )?;
    require_len(inject.len(), area(rows, hc, "inject")?, "inject")?;
    for row in 0..rows {
        hyper_connection_post(
            &mut streams[row * hc_dim..(row + 1) * hc_dim],
            &block_out[row * hidden..(row + 1) * hidden],
            &inject[row * hc..(row + 1) * hc],
            geometry,
        )?;
    }
    Ok(())
}

fn embed_rows(
    tokens: &[u32],
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
) -> Result<Vec<f32>, VkError> {
    let hidden = geometry.hidden;
    let hc_dim = geometry.hc_dim();
    let vocab = weights.embedding.len().checked_div(hidden).unwrap_or(0);
    let mut streams = vec![0.0; tokens.len() * hc_dim];
    for (row, &token) in tokens.iter().enumerate() {
        if token as usize >= vocab {
            return Err(invalid("token", "out of embedding range"));
        }
        let source = token as usize * hidden;
        for stream in 0..geometry.hc_count {
            let target = row * hc_dim + stream * hidden;
            streams[target..target + hidden]
                .copy_from_slice(&weights.embedding[source..source + hidden]);
        }
    }
    Ok(streams)
}

fn head_rows(
    streams: &[f32],
    rows: usize,
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
) -> Result<Vec<f32>, VkError> {
    let (mixed, _) = hc_pre_rows(streams, rows, geometry, &weights.hc_head)?;
    Ok(mixed)
}

/// Project final hidden rows into vocabulary logits.
pub fn project_logits(
    hidden_rows: &[f32],
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
) -> Result<Vec<f32>, VkError> {
    let (rows, vocab, hidden) = logits_dims(hidden_rows, geometry, weights)?;
    let mut out = vec![0.0; area(rows, vocab, "logits")?];
    match weights.output_head.as_deref() {
        Some(head) => {
            matmul_rows(hidden_rows, head, &mut out, rows, hidden, vocab)?;
        }
        None => {
            for (row, hidden_row) in hidden_rows.chunks_exact(hidden).enumerate() {
                for (token, embedding_row) in weights.embedding.chunks_exact(hidden).enumerate() {
                    out[row * vocab + token] = hidden_row
                        .iter()
                        .zip(embedding_row)
                        .map(|(value, weight)| value * weight)
                        .sum();
                }
            }
        }
    }
    require_finite(&out, "logits")?;
    Ok(out)
}

/// Shared shape validation for both head twins: `(rows, vocab, hidden)`.
fn logits_dims(
    hidden_rows: &[f32],
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
) -> Result<(usize, usize, usize), VkError> {
    geometry.validate()?;
    let hidden = geometry.hidden;
    let vocab = validate_dense_weights(geometry, weights)?;
    let rows = hidden_rows.len().checked_div(hidden).unwrap_or(0);
    if rows == 0 || hidden_rows.len() != rows.checked_mul(hidden).unwrap_or(0) {
        return Err(invalid("hidden_rows", "must be non-empty [rows, hidden]"));
    }
    require_finite(hidden_rows, "hidden_rows")?;
    Ok((rows, vocab, hidden))
}

/// GPU twin of [`project_logits`]: identical validation and result shape, with
/// the head projection dispatched on the caller's device-bound [`MatMul`].
/// A tied head transposes the embedding table once per call. GPU errors
/// propagate — there is no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`project_logits`], plus any dispatch or
/// device-admission failure from [`MatMul::run`].
pub fn project_logits_gpu(
    hidden_rows: &[f32],
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    let (rows, vocab, hidden) = logits_dims(hidden_rows, geometry, weights)?;
    // ponytail: the tied head is transposed per call; MatMul::run uploads the
    // rhs per call anyway. Cache the transposed head in the caller when
    // per-token upload shows up as a measured bottleneck.
    let storage: Vec<f32>;
    let head: &[f32] = if let Some(head) = weights.output_head.as_deref() {
        head
    } else {
        storage = {
            let mut transposed = vec![0.0; area(hidden, vocab, "output_head")?];
            for (token, embedding_row) in weights.embedding.chunks_exact(hidden).enumerate() {
                for (k, value) in embedding_row.iter().enumerate() {
                    transposed[k * vocab + token] = *value;
                }
            }
            transposed
        };
        &storage
    };
    let out = matmul.run(hidden_rows, head, rows, hidden, vocab)?;
    require_finite(&out, "logits")?;
    Ok(out)
}

/// Add the PLE contribution, when the layer carries one, to every stream.
fn add_ple_prefill(
    streams: &mut [f32],
    tokens: &[u32],
    layer: &Qwen4LayerWeights,
    geometry: &Qwen4Geometry,
) -> Result<(), VkError> {
    let Some(ple) = &layer.ple else { return Ok(()) };
    let delta = ple.prefill(tokens, geometry)?;
    for (stream, value) in streams.iter_mut().zip(&delta) {
        *stream += value;
    }
    Ok(())
}

/// Run one Qwen4 prefill over explicit rows; no runtime state is retained.
pub fn prefill(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
) -> Result<Vec<f32>, VkError> {
    prefill_with(tokens, valid, geometry, weights, None, &DecoderOps::cpu())
}

/// GPU twin of [`prefill`]: every dense projection (GDN, QSA indexer and
/// attention, FFN) dispatches on `matmul`; recurrent scans, masking, softmax,
/// norms and routing stay on the host. GPU errors propagate - no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`prefill`], plus any dispatch or device-admission
/// failure from [`MatMul::run`].
pub fn prefill_gpu(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    prefill_with(
        tokens,
        valid,
        geometry,
        weights,
        Some(matmul),
        &DecoderOps::matmul(matmul),
    )
}

fn prefill_with(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
    matmul: Option<&MatMul>,
    ops: &DecoderOps<'_>,
) -> Result<Vec<f32>, VkError> {
    geometry.validate()?;
    if tokens.is_empty() || tokens.len() > geometry.max_tokens {
        return Err(invalid("tokens", "outside 1..=max_tokens"));
    }
    if valid.len() != tokens.len() {
        return Err(invalid("valid", "must match tokens length"));
    }
    validate_dense_weights(geometry, weights)?;
    let rows = tokens.len();
    let hidden = geometry.hidden;
    let hybrid = geometry.hybrid_geometry();
    let mut streams = embed_rows(tokens, geometry, weights)?;
    for layer in weights.layers.iter() {
        let layer = layer?;
        add_ple_prefill(&mut streams, tokens, &layer, geometry)?;
        let (mixed, inject) = hc_pre_rows(&streams, rows, geometry, &layer.hc_attn)?;
        let delta = match (&layer.gdn, &layer.attention) {
            (Some(gdn), None) => {
                let dims = layer
                    .gdn_dims
                    .ok_or_else(|| invalid("layer", "missing GDN head layout"))?;
                gdn_prefill_device_dims(&mixed, valid, &hybrid, gdn, dims, ops)?.0
            }
            (None, Some(attention)) => {
                let indexer = layer
                    .indexer
                    .as_ref()
                    .ok_or_else(|| invalid("layer", "missing indexer"))?;
                match matmul {
                    Some(matmul) => {
                        qsa::prefill_gpu(&mixed, valid, geometry, attention, indexer, matmul)?
                    }
                    None => qsa::prefill(&mixed, valid, geometry, attention, indexer)?,
                }
            }
            _ => return Err(invalid("layer", "missing hybrid branch")),
        };
        hc_post_rows(&mut streams, rows, &delta, &inject, geometry)?;
        let (mixed, inject) = hc_pre_rows(&streams, rows, geometry, &layer.hc_ffn)?;
        let mut ffn_out = vec![0.0; rows * hidden];
        match matmul {
            Some(matmul) => {
                layer
                    .ffn
                    .apply_rows_gpu(geometry, &mixed, &mut ffn_out, matmul, ops)?;
            }
            None => layer.ffn.apply_rows(geometry, &mixed, &mut ffn_out)?,
        }
        hc_post_rows(&mut streams, rows, &ffn_out, &inject, geometry)?;
        require_finite(&streams, "streams")?;
    }
    let out = head_rows(&streams, rows, geometry, weights)?;
    require_finite(&out, "output")?;
    Ok(out)
}

#[derive(Debug, Clone)]
enum Qwen4LayerState {
    Gdn(Qwen35GdnState),
    Qsa(Box<QsaState>),
}

impl Qwen4LayerState {
    fn len(&self) -> usize {
        match self {
            Self::Gdn(state) => state.tokens(),
            Self::Qsa(state) => state.len(),
        }
    }

    fn rewind(&mut self, target: usize) -> Result<(), VkError> {
        match self {
            Self::Gdn(state) => state.rewind(target),
            Self::Qsa(state) => state.rewind(target),
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Gdn(state) => state.clear(),
            Self::Qsa(state) => state.clear(),
        }
    }
}

/// Add one token PLE contribution to the streams, committed to `history`.
fn add_ple_step(
    history: &mut Option<PleHistory>,
    ple: &PleWeights,
    token: u32,
    geometry: &Qwen4Geometry,
    staging: &mut [u8],
    streams: &mut [f32],
) -> Result<(), VkError> {
    let history = history
        .as_mut()
        .ok_or_else(|| invalid("ple", "missing state history"))?;
    let delta = history.step(ple, token, geometry, staging)?;
    for (stream, value) in streams.iter_mut().zip(&delta) {
        *stream += value;
    }
    Ok(())
}

/// Request-local Qwen4 decode state: one shared [`Qwen35GdnState`] or
/// [`Qwen35AttentionState`] per block.
#[derive(Debug, Clone)]
pub struct Qwen4State {
    layers: Vec<Qwen4LayerState>,
    ple: Option<PleHistory>,
}

impl Qwen4State {
    /// Validate weights and allocate empty per-layer caches.
    pub fn new(geometry: &Qwen4Geometry, weights: &Qwen4DenseWeights) -> Result<Self, VkError> {
        geometry.validate()?;
        validate_dense_weights(geometry, weights)?;
        let hybrid = geometry.hybrid_geometry();
        let mut layers = Vec::with_capacity(weights.layers.len());
        for index in 0..weights.layers.len() {
            let state = match weights.layers.kind(index)? {
                Qwen4BlockKind::GatedDeltaNet => {
                    let dims = weights
                        .layers
                        .gdn_dims(index)?
                        .ok_or_else(|| invalid("layers", "missing GDN head layout"))?;
                    Qwen4LayerState::Gdn(Qwen35GdnState::new_dims(&hybrid, &dims)?)
                }
                Qwen4BlockKind::Qsa => Qwen4LayerState::Qsa(Box::new(QsaState::new(geometry)?)),
            };
            layers.push(state);
        }
        let ple = weights
            .layers
            .ple_layer()
            .map(|_| PleHistory::new(geometry.hc_dim()));
        Ok(Self { layers, ple })
    }

    /// Number of tokens committed to every layer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, Qwen4LayerState::len)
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

    /// Persistent state bytes across every block plus the PLE history.
    pub fn bytes(&self) -> Result<u64, VkError> {
        let mut total = 0_u64;
        for layer in &self.layers {
            let bytes = match layer {
                Qwen4LayerState::Gdn(state) => state.bytes()?,
                Qwen4LayerState::Qsa(state) => state.bytes()?,
            };
            total = total
                .checked_add(bytes)
                .ok_or_else(|| invalid("bytes", "state byte overflow"))?;
        }
        if let Some(history) = &self.ple {
            total = total
                .checked_add(history.bytes())
                .ok_or_else(|| invalid("bytes", "state byte overflow"))?;
        }
        Ok(total)
    }

    /// Reset every layer while retaining its validated plan.
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
        if let Some(history) = &mut self.ple {
            history.clear();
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
        if let Some(history) = &mut self.ple {
            history.rewind(target)?;
        }
        Ok(())
    }

    /// Append one valid token and return its final mixed hidden row.
    pub fn decode_token(
        &mut self,
        token: u32,
        geometry: &Qwen4Geometry,
        weights: &Qwen4DenseWeights,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        let rows = self.decode_chunk(&[token], geometry, weights, cancel)?;
        Ok(rows)
    }

    /// GPU twin of [`Self::decode_token`]: the dense projections of the block
    /// body dispatch on `matmul`; recurrent scans, masking, softmax, norms and
    /// routing stay on the host. GPU errors propagate - no CPU fallback.
    ///
    /// # Errors
    ///
    /// The same [`VkError`]s as [`Self::decode_token`], plus any dispatch or
    /// device-admission failure from [`MatMul::run`].
    pub fn decode_token_gpu(
        &mut self,
        token: u32,
        geometry: &Qwen4Geometry,
        weights: &Qwen4DenseWeights,
        matmul: &MatMul,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk_gpu(&[token], geometry, weights, matmul, cancel)
    }

    /// Append a non-empty chunk of valid tokens and return final mixed rows.
    ///
    /// The chunk is atomic: cancellation, invalid input or any later-layer
    /// failure restores every cache to its pre-chunk token count.
    pub fn decode_chunk(
        &mut self,
        tokens: &[u32],
        geometry: &Qwen4Geometry,
        weights: &Qwen4DenseWeights,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk_with(tokens, geometry, weights, None, &DecoderOps::cpu(), cancel)
    }

    /// GPU twin of [`Self::decode_chunk`]: the dense projections of the block
    /// body dispatch on `matmul`; recurrent scans, masking, softmax, norms and
    /// routing stay on the host. GPU errors propagate - no CPU fallback.
    ///
    /// # Errors
    ///
    /// The same [`VkError`]s as [`Self::decode_chunk`], plus any dispatch or
    /// device-admission failure from [`MatMul::run`].
    pub fn decode_chunk_gpu(
        &mut self,
        tokens: &[u32],
        geometry: &Qwen4Geometry,
        weights: &Qwen4DenseWeights,
        matmul: &MatMul,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.decode_chunk_with(
            tokens,
            geometry,
            weights,
            Some(matmul),
            &DecoderOps::matmul(matmul),
            cancel,
        )
    }

    fn decode_chunk_with(
        &mut self,
        tokens: &[u32],
        geometry: &Qwen4Geometry,
        weights: &Qwen4DenseWeights,
        matmul: Option<&MatMul>,
        ops: &DecoderOps<'_>,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        check_cancel(cancel).map_err(|error| state_error(&error))?;
        geometry.validate()?;
        if tokens.is_empty() {
            return Err(invalid("tokens", "decode chunk must be non-empty"));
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
            return Err(invalid("tokens", "exceeds max_tokens"));
        }
        if self.layers.len() != weights.layers.len() {
            return Err(invalid("layers", "does not match state plan"));
        }

        let previous = self.len();
        let hidden = geometry.hidden;
        let hc = geometry.hc_count;
        let hc_dim = geometry.hc_dim();
        let hybrid = geometry.hybrid_geometry();
        let mut out = vec![0.0; area(tokens.len(), hidden, "hidden rows")?];
        let mut streams = vec![0.0; hc_dim];
        let mut staging = Vec::new();
        let result = (|| -> Result<(), VkError> {
            for (row_index, &token) in tokens.iter().enumerate() {
                check_cancel(cancel).map_err(|error| state_error(&error))?;
                let source = token as usize * hidden;
                for stream in 0..hc {
                    streams[stream * hidden..(stream + 1) * hidden]
                        .copy_from_slice(&weights.embedding[source..source + hidden]);
                }
                for (index, layer) in weights.layers.iter().enumerate() {
                    let layer = layer?;
                    check_cancel(cancel).map_err(|error| state_error(&error))?;
                    if let Some(ple) = &layer.ple {
                        if staging.len() < ple.staging_bytes() {
                            staging = vec![0u8; ple.staging_bytes()];
                        }
                        add_ple_step(
                            &mut self.ple,
                            ple,
                            token,
                            geometry,
                            &mut staging,
                            &mut streams,
                        )?;
                    }
                    let mixed = hyper_connection_pre(&streams, geometry, &layer.hc_attn)?;
                    let delta = match (&mut self.layers[index], &layer.gdn, &layer.attention) {
                        (Qwen4LayerState::Gdn(state), Some(gdn), None) => {
                            let dims = layer
                                .gdn_dims
                                .ok_or_else(|| invalid("layers", "missing GDN head layout"))?;
                            gdn_decode_device_dims(
                                state,
                                &mixed.mixed,
                                true,
                                &hybrid,
                                gdn,
                                dims,
                                ops,
                                cancel,
                            )?
                        }
                        (Qwen4LayerState::Qsa(state), None, Some(attention)) => {
                            let indexer = layer
                                .indexer
                                .as_ref()
                                .ok_or_else(|| invalid("layers", "missing indexer"))?;
                            match matmul {
                                Some(matmul) => state.attend_gpu(
                                    &mixed.mixed,
                                    geometry,
                                    attention,
                                    indexer,
                                    matmul,
                                    cancel,
                                )?,
                                None => state.attend(
                                    &mixed.mixed,
                                    geometry,
                                    attention,
                                    indexer,
                                    cancel,
                                )?,
                            }
                        }
                        _ => return Err(invalid("layers", "hybrid branch does not match state")),
                    };
                    hyper_connection_post(&mut streams, &delta, &mixed.inject, geometry)?;
                    let mixed = hyper_connection_pre(&streams, geometry, &layer.hc_ffn)?;
                    let mut ffn_out = vec![0.0; hidden];
                    match matmul {
                        Some(matmul) => layer.ffn.apply_rows_gpu(
                            geometry,
                            &mixed.mixed,
                            &mut ffn_out,
                            matmul,
                            ops,
                        )?,
                        None => layer.ffn.apply(geometry, &mixed.mixed, &mut ffn_out)?,
                    }
                    hyper_connection_post(&mut streams, &ffn_out, &mixed.inject, geometry)?;
                    require_finite(&streams, "streams")?;
                }
                let head = hyper_connection_pre(&streams, geometry, &weights.hc_head)?;
                out[row_index * hidden..(row_index + 1) * hidden].copy_from_slice(&head.mixed);
            }
            check_cancel(cancel).map_err(|error| state_error(&error))?;
            Ok(())
        })();
        if let Err(error) = result {
            for layer in &mut self.layers {
                layer.rewind(previous)?;
            }
            if let Some(history) = &mut self.ple {
                history.rewind(previous)?;
            }
            return Err(error);
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "qwen4/tests.rs"]
pub(crate) mod tests;
