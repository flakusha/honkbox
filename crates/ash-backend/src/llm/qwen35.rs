//! Portable Qwen3.5 hybrid-layer math and dense prefill graph.
//!
//! Caller-owned references, not a model runtime: token IDs, weights and an
//! explicit validity mask are supplied by the caller. No tokenizer, checkpoint,
//! sampler or cross-request state is touched; a caller-supplied device-bound
//! matmul is used only by the `*_gpu` twins. Dense projections and the
//! decoder primitives dispatch through the [`DecoderOps`] seam: when it
//! supplies device-bound pipelines, RMSNorm/QK norm, RoPE, SwiGLU and short
//! convolution run on the device, otherwise on the host reference. The
//! recurrent GDN scan, attention masking and softmax, gating and state
//! bookkeeping stay on the host. `project_logits_gpu`
//! dispatches the output head the same way (see `output`).

// size-allow: 2100
// Hybrid primitives, dense composition and synthetic shape/causality fixtures.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

mod attention;
pub use attention::Qwen35AttentionState;
mod decode;
pub use decode::Qwen35DenseState;
pub mod loader;
mod output;
pub use output::{
    logits, prepare_logits, project_logits, project_logits_gpu, project_logits_gpu_prepared,
};

use std::sync::Arc;

use crate::{
    VkError,
    decoder_ops_gpu::{GdnScan, RmsNorm, Rope, ShortConv, SwiGlu},
    device::VulkanDevice,
    dit::block::matmul_rows,
    matmul::{MatMul, PreparedMatMul},
    model::decoder_ops::{qk_norm, rms_norm, rope, short_conv, swiglu},
};

use crate::llm::state::{
    ConvolutionPlan, LayerPlan, LayerUpdate, MatrixPlan, RecurrentPlan, SequenceState, StatePlan,
    TokenUpdate, check_cancel,
};
use honkbox_llm_worker::{LlmError, RequestCancel};

const GDN_LAYER: &str = "qwen35.gdn";

#[allow(clippy::needless_pass_by_value)]
fn state_error(error: LlmError) -> VkError {
    VkError::Device(format!("qwen35 gdn state: {error}"))
}

fn invalid(field: &str, detail: &str) -> VkError {
    VkError::Device(format!("qwen35: {field} {detail}"))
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

/// Device-resident dense projections keyed by the host weight slice each was
/// uploaded from.
///
/// One [`PreparedMatMul::resident`] per body weight: the upload happens once
/// and [`MatMul::run_prepared`] reuses the device buffer for every token.
/// Slices keep their address and length for the lifetime of the caller-owned
/// weight tables, so `(as_ptr, len)` identifies a weight matrix.
pub struct ResidentWeights {
    entries: Vec<ResidentEntry>,
    device: Arc<VulkanDevice>,
}

struct ResidentEntry {
    key: (usize, usize),
    prepared: PreparedMatMul,
}

impl ResidentWeights {
    /// Empty registry bound to `device`.
    #[must_use]
    pub fn new(device: Arc<VulkanDevice>) -> Self {
        Self {
            entries: Vec::new(),
            device,
        }
    }

    /// Upload `rhs` (`[inner, cols]`) once and keep it resident; a slice
    /// already registered is a no-op.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`PreparedMatMul::new`], plus any buffer
    /// allocation or upload failure.
    pub fn insert(&mut self, rhs: &[f32], inner: usize, cols: usize) -> Result<(), VkError> {
        if self.entry(rhs).is_some() {
            return Ok(());
        }
        let prepared = PreparedMatMul::resident(Arc::clone(&self.device), rhs, inner, cols)?;
        self.entries.push(ResidentEntry {
            key: (rhs.as_ptr().addr(), rhs.len()),
            prepared,
        });
        Ok(())
    }

    /// Dispatch `rhs` through its resident buffer when registered, else
    /// through the per-call upload path.
    pub(crate) fn project(
        &self,
        matmul: &MatMul,
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        match self.entry(rhs) {
            Some(prepared) => matmul.run_prepared(prepared, lhs, rows),
            None => matmul.run(lhs, rhs, rows, inner, cols),
        }
    }

    /// Whether `rhs` is registered (test probe for the resident path).
    #[cfg(test)]
    pub(crate) fn contains(&self, rhs: &[f32]) -> bool {
        self.entry(rhs).is_some()
    }

    /// Resident handle for `rhs`, when it was uploaded by [`Self::insert`].
    fn entry(&self, rhs: &[f32]) -> Option<&PreparedMatMul> {
        let key = (rhs.as_ptr().addr(), rhs.len());
        self.entries
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| &entry.prepared)
    }

    /// Upload every dense projection of `weights` for `geometry`.
    ///
    /// Convolution taps, norms and the lm head are not matrix products and
    /// stay out; the head is prepared separately by
    /// [`super::output::prepare_logits`].
    ///
    /// # Errors
    ///
    /// Any buffer allocation or upload failure from [`Self::insert`].
    pub fn prepare(
        device: Arc<VulkanDevice>,
        geometry: &Qwen35Geometry,
        weights: &Qwen35DenseWeights,
    ) -> Result<Self, VkError> {
        let hidden = geometry.hidden;
        let channels = area(hidden, 3, "projection")?;
        let attention_width = attention_proj_width(geometry)?;
        let width = area(geometry.ffn_width, 2, "gate_up")?;
        let ffn = geometry.ffn_width;
        let mut prepared = Self::new(device);
        for layer in &weights.layers {
            if let Some(gdn) = &layer.gdn {
                prepared.insert(&gdn.qkv, hidden, channels)?;
                prepared.insert(&gdn.gate, hidden, hidden)?;
                prepared.insert(&gdn.beta, hidden, hidden)?;
                prepared.insert(&gdn.alpha, hidden, hidden)?;
                prepared.insert(&gdn.out, hidden, hidden)?;
            } else if let Some(attention) = &layer.attention {
                prepared.insert(&attention.qkv, hidden, attention_width)?;
                prepared.insert(&attention.gate, hidden, hidden)?;
                prepared.insert(&attention.out, hidden, hidden)?;
            }
            prepared.insert(&layer.gate_up, hidden, width)?;
            prepared.insert(&layer.down, ffn, hidden)?;
        }
        Ok(prepared)
    }
}

/// Device-bound decoder pipelines for one request.
///
/// Built once per request session and threaded through every layer. Each
/// optional field keeps the matching op on the host reference path when
/// absent; a supplied pipeline never falls back to the host - dispatch
/// errors propagate.
#[derive(Default)]
pub struct DecoderOps<'a> {
    matmul: Option<&'a MatMul>,
    prepared: Option<&'a ResidentWeights>,
    rms_norm: Option<&'a RmsNorm>,
    rope: Option<&'a Rope>,
    swiglu: Option<&'a SwiGlu>,
    short_conv: Option<&'a ShortConv>,
    gdn_scan: Option<&'a GdnScan>,
}

impl<'a> DecoderOps<'a> {
    /// Host reference: every op runs on the CPU oracle.
    #[must_use]
    pub fn cpu() -> Self {
        Self::default()
    }

    /// Dense projections on the device; decoder primitives stay on the host.
    #[must_use]
    pub fn matmul(matmul: &'a MatMul) -> Self {
        Self {
            matmul: Some(matmul),
            ..Self::default()
        }
    }

    /// Dense projections on the device with resident weight buffers.
    #[must_use]
    pub fn matmul_prepared(matmul: &'a MatMul, prepared: &'a ResidentWeights) -> Self {
        Self {
            prepared: Some(prepared),
            ..Self::matmul(matmul)
        }
    }

    /// Full device seam: dense projections and every decoder primitive.
    #[must_use]
    pub fn device(
        matmul: &'a MatMul,
        rms_norm: &'a RmsNorm,
        rope: &'a Rope,
        swiglu: &'a SwiGlu,
        short_conv: &'a ShortConv,
    ) -> Self {
        Self {
            matmul: Some(matmul),
            prepared: None,
            rms_norm: Some(rms_norm),
            rope: Some(rope),
            swiglu: Some(swiglu),
            short_conv: Some(short_conv),
            gdn_scan: None,
        }
    }

    /// Resident weights carried by this seam, when supplied.
    #[must_use]
    pub(crate) fn resident(&self) -> Option<&'a ResidentWeights> {
        self.prepared
    }

    /// Full device seam with resident weight buffers.
    #[must_use]
    pub fn device_prepared(
        matmul: &'a MatMul,
        rms_norm: &'a RmsNorm,
        rope: &'a Rope,
        swiglu: &'a SwiGlu,
        short_conv: &'a ShortConv,
        prepared: &'a ResidentWeights,
    ) -> Self {
        Self {
            prepared: Some(prepared),
            ..Self::device(matmul, rms_norm, rope, swiglu, short_conv)
        }
    }

    /// Attach the GDN recurrent scan pipeline to this seam.
    #[must_use]
    pub fn with_gdn_scan(mut self, scan: &'a GdnScan) -> Self {
        self.gdn_scan = Some(scan);
        self
    }

    /// Run one dense projection into an explicit output buffer.
    fn run_into(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        out: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<(), VkError> {
        match self.matmul {
            None => matmul_rows(lhs, rhs, out, rows, inner, cols),
            Some(matmul) => {
                let projected = match self.prepared {
                    Some(prepared) => prepared.project(matmul, lhs, rhs, rows, inner, cols)?,
                    None => matmul.run(lhs, rhs, rows, inner, cols)?,
                };
                require_len(out.len(), projected.len(), "projection")?;
                out.copy_from_slice(&projected);
                Ok(())
            }
        }
    }

    /// Run one dense projection into a fresh output buffer.
    fn run(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let mut out = vec![0.0; area(rows, cols, "projection")?];
        self.run_into(lhs, rhs, &mut out, rows, inner, cols)?;
        Ok(out)
    }
}

/// RMSNorm through `ops`, with the host oracle when no pipeline is supplied.
pub(crate) fn rms_norm_with(
    values: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    gain: &[f32],
    eps: f32,
    ops: &DecoderOps<'_>,
) -> Result<(), VkError> {
    match ops.rms_norm {
        Some(gpu) => {
            out.copy_from_slice(&gpu.run(values, rows, cols, gain, eps)?);
            Ok(())
        }
        None => rms_norm(values, out, rows, cols, gain, eps),
    }
}

/// Per-head QK norm through `ops`, with the host oracle when absent.
pub(crate) fn qk_norm_with(
    values: &[f32],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    gain: &[f32],
    eps: f32,
    ops: &DecoderOps<'_>,
) -> Result<(), VkError> {
    match ops.rms_norm {
        Some(gpu) => {
            out.copy_from_slice(&gpu.qk_norm(values, rows, heads, head_dim, gain, eps)?);
            Ok(())
        }
        None => qk_norm(values, out, rows, heads, head_dim, gain, eps),
    }
}

/// Half-split RoPE for one position through `ops`.
pub(crate) fn rope_with(
    values: &[f32],
    out: &mut [f32],
    heads: usize,
    head_dim: usize,
    position: u64,
    rotary_dim: usize,
    theta: f32,
    ops: &DecoderOps<'_>,
) -> Result<(), VkError> {
    match ops.rope {
        Some(gpu) => {
            out.copy_from_slice(&gpu.run(values, 1, heads, head_dim, position, rotary_dim, theta)?);
            Ok(())
        }
        None => rope(values, out, 1, heads, head_dim, position, rotary_dim, theta),
    }
}

/// Causal short convolution through `ops`, with the host oracle when absent.
pub(crate) fn short_conv_with(
    values: &[f32],
    weights: &[f32],
    rows: usize,
    channels: usize,
    time: usize,
    kernel: usize,
    ops: &DecoderOps<'_>,
) -> Result<Vec<f32>, VkError> {
    if let Some(gpu) = ops.short_conv {
        gpu.run(values, weights, rows, channels, time, kernel)
    } else {
        let mut out = vec![0.0; values.len()];
        short_conv(values, &mut out, weights, rows, channels, time, kernel)?;
        Ok(out)
    }
}

/// SwiGLU through `ops`, with the host oracle when absent.
pub(crate) fn swiglu_with(
    gate: &[f32],
    up: &[f32],
    ops: &DecoderOps<'_>,
) -> Result<Vec<f32>, VkError> {
    if let Some(gpu) = ops.swiglu {
        gpu.run(gate, up)
    } else {
        let mut out = vec![0.0; gate.len()];
        swiglu(gate, up, &mut out)?;
        Ok(out)
    }
}

/// Dense `qwen35` geometry shared by both hybrid layer kinds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen35Geometry {
    /// Hidden width and, with `head_dim`, the query-head count.
    pub hidden: usize,
    /// Query head count.
    pub heads: usize,
    /// Shared key/value head count for grouped-query attention.
    pub kv_heads: usize,
    /// Width of one attention head and one recurrent key/value head.
    pub head_dim: usize,
    /// Rotary width at the front of every head (`partial RoPE`).
    pub rotary_dim: usize,
    /// RoPE base.
    pub theta: f32,
    /// Norm epsilon shared by RMSNorm and QKNorm.
    pub eps: f32,
    /// Depthwise causal convolution kernel for GDN projections.
    pub gdn_kernel: usize,
    /// Width of the SwiGLU intermediate in every dense block.
    pub ffn_width: usize,
    /// Largest prefill length admitted by this reference.
    pub max_tokens: usize,
}

impl Qwen35Geometry {
    /// Query projection width: `heads * head_dim`; independent of `hidden`
    /// because real checkpoints project queries wider than the residual.
    #[must_use]
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Shared key/value projection width: `kv_heads * head_dim`.
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Reject inconsistent geometry before any allocation or projection.
    pub fn validate(&self) -> Result<(), VkError> {
        for (name, value) in [
            ("hidden", self.hidden),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("rotary_dim", self.rotary_dim),
            ("gdn_kernel", self.gdn_kernel),
            ("ffn_width", self.ffn_width),
            ("max_tokens", self.max_tokens),
        ] {
            if value == 0 {
                return Err(invalid(name, "must be non-zero"));
            }
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(invalid("kv_heads", "must divide heads"));
        }
        if self.rotary_dim > self.head_dim || !self.rotary_dim.is_multiple_of(2) {
            return Err(invalid("rotary_dim", "must be even and <= head_dim"));
        }
        if !self.theta.is_finite() || self.theta <= 0.0 {
            return Err(invalid("theta", "must be finite and positive"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(invalid("eps", "must be finite and positive"));
        }
        Ok(())
    }
}

/// Caller-owned projections for one Gated DeltaNet layer.
#[derive(Debug, Clone)]
pub struct Qwen35GdnWeights {
    /// `[D, 3D]` joint query/key/value projection.
    pub qkv: Vec<f32>,
    /// `[3D, kernel]` depthwise causal convolution.
    pub conv: Vec<f32>,
    /// `[3D]` convolution bias (zeros when the checkpoint has none).
    pub conv_bias: Vec<f32>,
    /// `[D, D]` output gate projection; SiLU is applied per element.
    pub gate: Vec<f32>,
    /// `[D, D]` beta projection; sigmoid is applied per head mean.
    pub beta: Vec<f32>,
    /// `[D, D]` decay projection; softplus of its head mean plus `dt` is scaled by `a`.
    pub alpha: Vec<f32>,
    /// `[heads]` per-head decay scale `-exp(A_log)` (`ssm_a`).
    pub a: Vec<f32>,
    /// `[heads]` per-head time-step bias (`ssm_dt.bias`).
    pub dt: Vec<f32>,
    /// `[D, D]` output projection over gated recurrent reads.
    pub out: Vec<f32>,
}

/// Caller-owned projections and norms for one gated full-attention layer.
#[derive(Debug, Clone)]
pub struct Qwen35AttentionWeights {
    /// `[D, 3D]` joint query/key/value projection.
    pub qkv: Vec<f32>,
    /// `[D, D]` sigmoid attention-gate projection.
    pub gate: Vec<f32>,
    /// `[head_dim]` per-head query RMSNorm gain.
    pub q_norm: Vec<f32>,
    /// `[head_dim]` per-head key RMSNorm gain.
    pub k_norm: Vec<f32>,
    /// `[D, D]` output projection over gated attention rows.
    pub out: Vec<f32>,
}

fn l2_heads(
    values: &[f32],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    field: &str,
) -> Result<(), VkError> {
    for row in 0..rows {
        for head in 0..heads {
            let start = row * heads * head_dim + head * head_dim;
            let slice = &values[start..start + head_dim];
            let norm = slice.iter().map(|value| value * value).sum::<f32>().sqrt();
            if !norm.is_finite() || norm == 0.0 {
                return Err(invalid(field, "head norm must be finite and non-zero"));
            }
            for (target, value) in out[start..start + head_dim].iter_mut().zip(slice) {
                *target = *value / norm;
            }
        }
    }
    Ok(())
}

fn head_scalar(values: &[f32], head: usize, head_dim: usize) -> f32 {
    let start = head * head_dim;
    let sum: f32 = values[start..start + head_dim].iter().sum();
    sum / head_dim as f32
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// Numerically stable `ln(1 + exp(value))`.
fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        value.exp().ln_1p()
    }
}

fn masked_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mask: &[f32],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    field: &str,
) -> Result<(), VkError> {
    masked_attention_rows(q, k, v, mask, out, rows, rows, heads, head_dim, field)
}

#[allow(clippy::too_many_arguments)]
fn masked_attention_rows(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mask: &[f32],
    out: &mut [f32],
    query_rows: usize,
    key_rows: usize,
    heads: usize,
    head_dim: usize,
    field: &str,
) -> Result<(), VkError> {
    let per_row = area(heads, head_dim, field)?;
    let query_len = area(query_rows, per_row, field)?;
    let key_len = area(key_rows, per_row, field)?;
    require_len(q.len(), query_len, "query")?;
    require_len(k.len(), key_len, "key")?;
    require_len(v.len(), key_len, "value")?;
    require_len(out.len(), query_len, "output")?;
    require_len(mask.len(), area(query_rows, key_rows, "mask")?, "mask")?;
    if mask
        .iter()
        .any(|value| value.is_nan() || *value == f32::INFINITY)
    {
        return Err(invalid(field, "mask must be finite or negative infinity"));
    }
    let scale = (head_dim as f32).sqrt();
    let mut scores = vec![0.0; key_rows];
    for row in 0..query_rows {
        for head in 0..heads {
            let base = head * head_dim;
            for col in 0..key_rows {
                let mut dot = 0.0_f32;
                for dim in 0..head_dim {
                    dot += q[row * per_row + base + dim] * k[col * per_row + base + dim];
                }
                scores[col] = dot / scale + mask[row * key_rows + col];
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !max.is_finite() {
                return Err(invalid(field, "scores must be finite"));
            }
            for score in &mut scores {
                *score = (*score - max).exp();
            }
            let total: f32 = scores.iter().sum();
            if !total.is_finite() || total <= 0.0 {
                return Err(invalid(field, "softmax denominator invalid"));
            }
            for dim in 0..head_dim {
                let mut value = 0.0_f32;
                for (col, score) in scores.iter().enumerate() {
                    value += *score / total * v[col * per_row + base + dim];
                }
                out[row * per_row + base + dim] = value;
            }
        }
    }
    Ok(())
}

/// Caller-owned Gated DeltaNet convolution and recurrent matrix state.
///
/// Shared [`SequenceState`] owns exact rewind snapshots, deep-copy isolation and
/// cancellation checkpoints. This type owns only the Qwen projection math.
#[derive(Debug, Clone)]
pub struct Qwen35GdnState {
    sequence: SequenceState,
}

impl Qwen35GdnState {
    /// Allocate an empty state for one validated geometry.
    pub fn new(geometry: &Qwen35Geometry) -> Result<Self, VkError> {
        geometry.validate()?;
        let channels = area(geometry.hidden, 3, "hidden")?;
        let keep = geometry.gdn_kernel - 1;
        let convolution = (keep > 0).then(|| ConvolutionPlan {
            name: "qwen35.gdn.convolution".into(),
            channels,
            history: keep,
        });
        let matrix_slots = (0..geometry.heads)
            .map(|head| MatrixPlan {
                name: format!("qwen35.gdn.head[{head}]"),
                rows: geometry.head_dim,
                cols: geometry.head_dim,
            })
            .collect();
        let plan = StatePlan::new(vec![LayerPlan::Recurrent(RecurrentPlan {
            name: GDN_LAYER.into(),
            convolution,
            matrix_slots,
            element_bytes: 4,
        })])
        .map_err(state_error)?;
        Ok(Self {
            sequence: SequenceState::new(plan, 0).map_err(state_error)?,
        })
    }

    /// Number of token rows admitted into this state.
    pub fn tokens(&self) -> usize {
        self.sequence.len()
    }

    /// Whether no token has been committed.
    pub fn is_empty(&self) -> bool {
        self.sequence.is_empty()
    }

    /// Deep-copy this state, including exact rewind snapshots.
    #[must_use]
    pub fn copy(&self) -> Self {
        Self {
            sequence: self.sequence.copy(),
        }
    }

    /// Reset this state while retaining its validated plan and allocations.
    pub fn clear(&mut self) {
        self.sequence.clear();
    }

    /// Restore exactly `target` committed tokens.
    pub fn rewind(&mut self, target: usize) -> Result<(), VkError> {
        self.sequence.rewind(target).map_err(state_error)
    }

    /// Recurrent matrices in `[head][key, value]` order.
    pub fn matrix_states(&self) -> &[Vec<f32>] {
        self.sequence
            .recurrent_views(GDN_LAYER)
            .expect("validated GDN plan")
            .matrices
    }

    /// Complete convolution history in `[channel, history]` order.
    pub fn convolution_history(&self) -> &[f32] {
        self.sequence
            .recurrent_views(GDN_LAYER)
            .expect("validated GDN plan")
            .convolution
    }

    fn validate_geometry(&self, geometry: &Qwen35Geometry) -> Result<(), VkError> {
        let LayerPlan::Recurrent(plan) =
            self.sequence.plan().layer(GDN_LAYER).map_err(state_error)?
        else {
            return Err(invalid("geometry", "state plan must be recurrent"));
        };
        let channels = area(geometry.hidden, 3, "hidden")?;
        let keep = geometry.gdn_kernel - 1;
        match &plan.convolution {
            Some(convolution) if keep > 0 => {
                if convolution.channels != channels || convolution.history != keep {
                    return Err(invalid("geometry", "convolution does not match state plan"));
                }
            }
            None if keep == 0 => {}
            _ => return Err(invalid("geometry", "convolution does not match state plan")),
        }
        if plan.matrix_slots.len() != geometry.heads
            || plan
                .matrix_slots
                .iter()
                .any(|slot| slot.rows != geometry.head_dim || slot.cols != geometry.head_dim)
        {
            return Err(invalid("geometry", "matrices do not match state plan"));
        }
        Ok(())
    }
}

struct GdnProjections {
    qkv: Vec<f32>,
    gate: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
}

fn validate_gdn_weights(
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let channels = hidden
        .checked_mul(3)
        .ok_or_else(|| invalid("hidden", "projection width overflow"))?;
    require_len(weights.qkv.len(), area(hidden, channels, "qkv")?, "qkv")?;
    require_len(
        weights.conv.len(),
        area(channels, geometry.gdn_kernel, "conv")?,
        "conv",
    )?;
    require_len(weights.conv_bias.len(), channels, "conv_bias")?;
    require_len(weights.gate.len(), area(hidden, hidden, "gate")?, "gate")?;
    require_len(weights.beta.len(), area(hidden, hidden, "beta")?, "beta")?;
    require_len(weights.alpha.len(), area(hidden, hidden, "alpha")?, "alpha")?;
    require_len(weights.a.len(), geometry.heads, "a")?;
    require_len(weights.dt.len(), geometry.heads, "dt")?;
    require_len(weights.out.len(), area(hidden, hidden, "out")?, "out")?;
    for (name, values) in [
        ("qkv", &weights.qkv),
        ("conv", &weights.conv),
        ("conv_bias", &weights.conv_bias),
        ("gate", &weights.gate),
        ("beta", &weights.beta),
        ("alpha", &weights.alpha),
        ("a", &weights.a),
        ("dt", &weights.dt),
        ("out", &weights.out),
    ] {
        require_finite(values, name)?;
    }
    Ok(())
}

fn project_gdn(
    x: &[f32],
    tokens: usize,
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    projection: &DecoderOps<'_>,
) -> Result<GdnProjections, VkError> {
    let hidden = geometry.hidden;
    let channels = hidden
        .checked_mul(3)
        .ok_or_else(|| invalid("hidden", "projection width overflow"))?;
    let qkv = projection.run(x, &weights.qkv, tokens, hidden, channels)?;
    let gate = projection.run(x, &weights.gate, tokens, hidden, hidden)?;
    let mut beta = projection.run(x, &weights.beta, tokens, hidden, hidden)?;
    for value in &mut beta {
        *value = 1.0 / (1.0 + (-*value).exp());
    }
    let alpha = projection.run(x, &weights.alpha, tokens, hidden, hidden)?;
    require_finite(&alpha, "alpha")?;
    Ok(GdnProjections {
        qkv,
        gate,
        beta,
        alpha,
    })
}

/// Per-head decay and delta step, shared by the host recurrence and the scan
/// driver so the GPU receives exactly the scalars the host path would use.
fn gdn_decay_step(
    alpha_row: &[f32],
    beta_row: &[f32],
    head: usize,
    head_dim: usize,
    a: f32,
    dt: f32,
) -> (f32, f32) {
    let step_size = head_scalar(alpha_row, head, head_dim) + dt;
    let decay = (a * softplus(step_size)).exp();
    let step = head_scalar(beta_row, head, head_dim);
    (decay, step)
}

/// Flatten the `[tokens, heads]` decay/step tables the scan shader consumes.
fn gdn_scan_scalars(
    alpha: &[f32],
    beta: &[f32],
    a: &[f32],
    dt: &[f32],
    tokens: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut decay = Vec::with_capacity(tokens * heads);
    let mut step = Vec::with_capacity(tokens * heads);
    for token in 0..tokens {
        let row = token * hidden;
        for head in 0..heads {
            let (token_decay, token_step) = gdn_decay_step(
                &alpha[row..row + hidden],
                &beta[row..row + hidden],
                head,
                head_dim,
                a[head],
                dt[head],
            );
            decay.push(token_decay);
            step.push(token_step);
        }
    }
    (decay, step)
}

#[allow(clippy::too_many_arguments)]
fn update_gdn(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    alpha: &[f32],
    a: &[f32],
    dt: &[f32],
    states: &mut [Vec<f32>],
    read: &mut [f32],
    token: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
) {
    let row = token * hidden;
    let scale = 1.0 / (head_dim as f32).sqrt();
    for head in 0..heads {
        let head_base = head * head_dim;
        let (decay, step) = gdn_decay_step(
            &alpha[row..row + hidden],
            &beta[row..row + hidden],
            head,
            head_dim,
            a[head],
            dt[head],
        );
        let state = &mut states[head];
        for cell in state.iter_mut() {
            *cell *= decay;
        }
        let mut write = vec![0.0; head_dim];
        for value in 0..head_dim {
            let mut dot = 0.0_f32;
            for key in 0..head_dim {
                dot += state[key * head_dim + value] * k[row + head_base + key];
            }
            write[value] = step * (v[row + head_base + value] - dot);
        }
        for key in 0..head_dim {
            for value in 0..head_dim {
                state[key * head_dim + value] += k[row + head_base + key] * write[value];
            }
        }
        for value in 0..head_dim {
            let mut sum = 0.0_f32;
            for key in 0..head_dim {
                sum += state[key * head_dim + value] * q[row + head_base + key];
            }
            read[row + head_base + value] = sum * scale;
        }
    }
}

/// Model-side read-out gate over the raw scan output `(state . q) / sqrt(dim)`.
fn gate_read(read: &mut [f32], gate: &[f32]) {
    for (value, gate) in read.iter_mut().zip(gate) {
        *value *= silu(*gate);
    }
}
/// Run one Gated DeltaNet prefill over explicit, caller-normalized rows.
///
/// Valid rows update the recurrent state; masked rows return zeros and do not
/// change it. Convolution history includes every admitted row, matching causal
/// prefill semantics. The returned state retains exact per-token rewind snapshots.
pub fn gdn_prefill(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
) -> Result<(Vec<f32>, Qwen35GdnState), VkError> {
    gdn_prefill_with(x, valid, geometry, weights, &DecoderOps::cpu())
}

/// GPU twin of [`gdn_prefill`]: every dense projection dispatches on
/// `matmul`; the recurrent scan, short convolution and state bookkeeping stay
/// on the host. GPU failures propagate - there is no CPU fallback.
pub fn gdn_prefill_gpu(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    matmul: &MatMul,
) -> Result<(Vec<f32>, Qwen35GdnState), VkError> {
    gdn_prefill_with(x, valid, geometry, weights, &DecoderOps::matmul(matmul))
}

/// Twin of [`gdn_prefill`] over an explicit [`DecoderOps`] seam.
pub fn gdn_prefill_device(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    ops: &DecoderOps<'_>,
) -> Result<(Vec<f32>, Qwen35GdnState), VkError> {
    gdn_prefill_with(x, valid, geometry, weights, ops)
}

fn gdn_prefill_with(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    projection: &DecoderOps<'_>,
) -> Result<(Vec<f32>, Qwen35GdnState), VkError> {
    geometry.validate()?;
    let tokens = valid.len();
    if tokens == 0 || tokens > geometry.max_tokens {
        return Err(invalid("tokens", "outside 1..=max_tokens"));
    }
    let mut state = Qwen35GdnState::new(geometry)?;
    let hidden = geometry.hidden;
    let head_dim = geometry.head_dim;
    let heads = geometry.heads;
    let channels = area(hidden, 3, "hidden")?;
    require_len(x.len(), area(tokens, hidden, "x")?, "x")?;
    require_finite(x, "x")?;
    validate_gdn_weights(geometry, weights)?;
    let projections = project_gdn(x, tokens, geometry, weights, projection)?;

    // `short_conv` consumes `[channels, time]`; transpose on both sides so the
    // projection stays row-major `[tokens, channels]` for matmul and callers.
    let mut conv_in = vec![0.0; projections.qkv.len()];
    for token in 0..tokens {
        for channel in 0..channels {
            conv_in[channel * tokens + token] = projections.qkv[token * channels + channel];
        }
    }
    let conv_time = short_conv_with(
        &conv_in,
        &weights.conv,
        1,
        channels,
        tokens,
        geometry.gdn_kernel,
        projection,
    )?;
    let mut conv = vec![0.0; conv_time.len()];
    for token in 0..tokens {
        for channel in 0..channels {
            conv[token * channels + channel] =
                silu(conv_time[channel * tokens + token] + weights.conv_bias[channel]);
        }
    }
    let mut q = vec![0.0; tokens * hidden];
    let mut k = vec![0.0; tokens * hidden];
    let mut v = vec![0.0; tokens * hidden];
    for token in 0..tokens {
        let base = token * channels;
        q[token * hidden..(token + 1) * hidden].copy_from_slice(&conv[base..base + hidden]);
        k[token * hidden..(token + 1) * hidden]
            .copy_from_slice(&conv[base + hidden..base + 2 * hidden]);
        v[token * hidden..(token + 1) * hidden]
            .copy_from_slice(&conv[base + 2 * hidden..base + 3 * hidden]);
    }
    let mut qn = vec![0.0; q.len()];
    let mut kn = vec![0.0; k.len()];
    l2_heads(&q, &mut qn, tokens, heads, head_dim, "query")?;
    l2_heads(&k, &mut kn, tokens, heads, head_dim, "key")?;

    let matrix_len = area(head_dim, head_dim, "state")?;
    let state_len = area(heads, matrix_len, "state")?;
    let mut matrices = vec![vec![0.0; matrix_len]; heads];
    let keep = geometry.gdn_kernel - 1;
    let mut convolution = vec![0.0; area(channels, keep, "conv_history")?];
    let mut updates = Vec::with_capacity(tokens);
    let mut read = vec![0.0; tokens * hidden];
    let scan = match projection.gdn_scan {
        Some(gpu) => {
            let (decay, step) = gdn_scan_scalars(
                &projections.alpha,
                &projections.beta,
                &weights.a,
                &weights.dt,
                tokens,
                hidden,
                heads,
                head_dim,
            );
            let initial = vec![0.0; state_len];
            Some(gpu.run(
                &qn, &kn, &v, &decay, &step, valid, &initial, tokens, heads, head_dim,
            )?)
        }
        None => None,
    };
    if let Some((gpu_read, _)) = &scan {
        read.copy_from_slice(gpu_read);
    }
    for token in 0..tokens {
        if valid[token] && scan.is_none() {
            update_gdn(
                &qn,
                &kn,
                &v,
                &projections.beta,
                &projections.alpha,
                &weights.a,
                &weights.dt,
                &mut matrices,
                &mut read,
                token,
                hidden,
                heads,
                head_dim,
            );
        }
        if let Some((_, history)) = &scan {
            for (head, matrix) in matrices.iter_mut().enumerate() {
                let base = (token + 1) * state_len + head * matrix_len;
                matrix.copy_from_slice(&history[base..base + matrix_len]);
            }
        }
        if keep > 0 {
            for channel in 0..channels {
                let base = channel * keep;
                convolution.copy_within(base + 1..base + keep, base);
                convolution[base + keep - 1] = projections.qkv[token * channels + channel];
            }
        }
        updates.push(TokenUpdate {
            segment: 0,
            layers: vec![LayerUpdate {
                convolution: convolution.clone(),
                matrices: matrices.clone(),
                ..LayerUpdate::default()
            }],
        });
    }
    gate_read(&mut read, &projections.gate);
    let out = projection.run(&read, &weights.out, tokens, hidden, hidden)?;
    require_finite(&out, "output")?;
    state
        .sequence
        .append_prefill(updates, &RequestCancel::new())
        .map_err(state_error)?;
    Ok((out, state))
}

/// Append one caller-normalized row to a Gated DeltaNet state.
///
/// Masked rows return zeros and leave recurrent matrices unchanged, while their
/// convolution inputs remain in history exactly as in a full prefill.
/// Cancellation or any decode failure leaves the pre-token state unchanged.
pub fn gdn_decode(
    state: &mut Qwen35GdnState,
    x: &[f32],
    valid: bool,
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    cancel: &RequestCancel,
) -> Result<Vec<f32>, VkError> {
    gdn_decode_with(
        state,
        x,
        valid,
        geometry,
        weights,
        &DecoderOps::cpu(),
        cancel,
    )
}

/// GPU twin of [`gdn_decode`]: the dense projections dispatch on `matmul`;
/// the recurrent update and state bookkeeping stay on the host.
pub fn gdn_decode_gpu(
    state: &mut Qwen35GdnState,
    x: &[f32],
    valid: bool,
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    matmul: &MatMul,
    cancel: &RequestCancel,
) -> Result<Vec<f32>, VkError> {
    gdn_decode_with(
        state,
        x,
        valid,
        geometry,
        weights,
        &DecoderOps::matmul(matmul),
        cancel,
    )
}

/// Twin of [`gdn_decode`] over an explicit [`DecoderOps`] seam.
pub fn gdn_decode_device(
    state: &mut Qwen35GdnState,
    x: &[f32],
    valid: bool,
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    ops: &DecoderOps<'_>,
    cancel: &RequestCancel,
) -> Result<Vec<f32>, VkError> {
    gdn_decode_with(state, x, valid, geometry, weights, ops, cancel)
}

fn gdn_decode_with(
    state: &mut Qwen35GdnState,
    x: &[f32],
    valid: bool,
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    projection: &DecoderOps<'_>,
    cancel: &RequestCancel,
) -> Result<Vec<f32>, VkError> {
    check_cancel(cancel).map_err(state_error)?;
    geometry.validate()?;
    state.validate_geometry(geometry)?;
    let hidden = geometry.hidden;
    let channels = area(hidden, 3, "hidden")?;
    let keep = geometry.gdn_kernel - 1;
    if state.tokens() > geometry.max_tokens {
        return Err(invalid("tokens", "state exceeds max_tokens"));
    }
    if state.tokens() == geometry.max_tokens {
        return Err(invalid("tokens", "outside 1..=max_tokens"));
    }
    let head_dim = geometry.head_dim;
    let heads = geometry.heads;
    require_len(x.len(), hidden, "x")?;
    require_finite(x, "x")?;
    validate_gdn_weights(geometry, weights)?;
    let projections = project_gdn(x, 1, geometry, weights, projection)?;
    let views = state
        .sequence
        .recurrent_views(GDN_LAYER)
        .map_err(state_error)?;

    // One causal window per channel: `keep` history taps plus the new row.
    let kernel = geometry.gdn_kernel;
    let mut window = vec![0.0; area(channels, kernel, "conv_window")?];
    for channel in 0..channels {
        let base = channel * kernel;
        window[base..base + keep]
            .copy_from_slice(&views.convolution[channel * keep..(channel + 1) * keep]);
        window[base + keep] = projections.qkv[channel];
    }
    let convolved = short_conv_with(
        &window,
        &weights.conv,
        1,
        channels,
        kernel,
        kernel,
        projection,
    )?;
    let mut conv = vec![0.0; channels];
    for channel in 0..channels {
        conv[channel] = silu(convolved[channel * kernel + keep] + weights.conv_bias[channel]);
    }
    let mut q = vec![0.0; hidden];
    let mut k = vec![0.0; hidden];
    let mut v = vec![0.0; hidden];
    q.copy_from_slice(&conv[..hidden]);
    k.copy_from_slice(&conv[hidden..2 * hidden]);
    v.copy_from_slice(&conv[2 * hidden..]);
    let mut qn = vec![0.0; hidden];
    let mut kn = vec![0.0; hidden];
    l2_heads(&q, &mut qn, 1, heads, head_dim, "query")?;
    l2_heads(&k, &mut kn, 1, heads, head_dim, "key")?;

    let matrix_len = area(head_dim, head_dim, "state")?;
    let mut matrices = views.matrices.to_vec();
    let mut read = vec![0.0; hidden];
    if let Some(gpu) = projection.gdn_scan {
        let (decay, step) = gdn_scan_scalars(
            &projections.alpha,
            &projections.beta,
            &weights.a,
            &weights.dt,
            1,
            hidden,
            heads,
            head_dim,
        );
        let initial: Vec<f32> = matrices
            .iter()
            .flat_map(|matrix| matrix.iter().copied())
            .collect();
        let (gpu_read, history) = gpu.run(
            &qn,
            &kn,
            &v,
            &decay,
            &step,
            &[valid],
            &initial,
            1,
            heads,
            head_dim,
        )?;
        read.copy_from_slice(&gpu_read);
        for (head, matrix) in matrices.iter_mut().enumerate() {
            let base = heads * matrix_len + head * matrix_len;
            matrix.copy_from_slice(&history[base..base + matrix_len]);
        }
    } else if valid {
        update_gdn(
            &qn,
            &kn,
            &v,
            &projections.beta,
            &projections.alpha,
            &weights.a,
            &weights.dt,
            &mut matrices,
            &mut read,
            0,
            hidden,
            heads,
            head_dim,
        );
    }
    gate_read(&mut read, &projections.gate);
    let out = projection.run(&read, &weights.out, 1, hidden, hidden)?;
    require_finite(&out, "output")?;

    let mut convolution = views.convolution.to_vec();
    if keep > 0 {
        for channel in 0..channels {
            let base = channel * keep;
            convolution.copy_within(base + 1..base + keep, base);
            convolution[base + keep - 1] = projections.qkv[channel];
        }
    }
    let previous = state.tokens();
    state
        .sequence
        .decode(
            TokenUpdate {
                segment: 0,
                layers: vec![LayerUpdate {
                    convolution,
                    matrices,
                    ..LayerUpdate::default()
                }],
            },
            cancel,
        )
        .map_err(state_error)?;
    if cancel.is_cancelled() {
        state.rewind(previous)?;
        return Err(invalid("gdn", "cancelled"));
    }
    Ok(out)
}
/// Run one gated, grouped-query, causally masked full-attention layer.
struct AttentionProjections {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
}

fn attention_proj_width(geometry: &Qwen35Geometry) -> Result<usize, VkError> {
    let kv_dim = area(geometry.kv_heads, geometry.head_dim, "kv_dim")?;
    let doubled = kv_dim
        .checked_mul(2)
        .ok_or_else(|| invalid("kv_dim", "projection width overflow"))?;
    geometry
        .hidden
        .checked_add(doubled)
        .ok_or_else(|| invalid("hidden", "projection width overflow"))
}

fn validate_attention_weights(
    geometry: &Qwen35Geometry,
    weights: &Qwen35AttentionWeights,
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let proj_width = attention_proj_width(geometry)?;
    require_len(weights.qkv.len(), area(hidden, proj_width, "qkv")?, "qkv")?;
    require_len(weights.gate.len(), area(hidden, hidden, "gate")?, "gate")?;
    require_len(weights.q_norm.len(), geometry.head_dim, "q_norm")?;
    require_len(weights.k_norm.len(), geometry.head_dim, "k_norm")?;
    require_len(weights.out.len(), area(hidden, hidden, "out")?, "out")?;
    for (name, values) in [
        ("qkv", &weights.qkv),
        ("gate", &weights.gate),
        ("q_norm", &weights.q_norm),
        ("k_norm", &weights.k_norm),
        ("out", &weights.out),
    ] {
        require_finite(values, name)?;
    }
    Ok(())
}

fn project_attention(
    x: &[f32],
    tokens: usize,
    geometry: &Qwen35Geometry,
    weights: &Qwen35AttentionWeights,
    projection: &DecoderOps<'_>,
) -> Result<AttentionProjections, VkError> {
    let hidden = geometry.hidden;
    let kv_dim = area(geometry.kv_heads, geometry.head_dim, "kv_dim")?;
    let proj_width = attention_proj_width(geometry)?;
    let qkv = projection.run(x, &weights.qkv, tokens, hidden, proj_width)?;
    let mut q = vec![0.0; tokens * hidden];
    let mut k = vec![0.0; tokens * kv_dim];
    let mut v = vec![0.0; tokens * kv_dim];
    for token in 0..tokens {
        let base = token * proj_width;
        q[token * hidden..(token + 1) * hidden].copy_from_slice(&qkv[base..base + hidden]);
        k[token * kv_dim..(token + 1) * kv_dim]
            .copy_from_slice(&qkv[base + hidden..base + hidden + kv_dim]);
        v[token * kv_dim..(token + 1) * kv_dim]
            .copy_from_slice(&qkv[base + hidden + kv_dim..base + proj_width]);
    }
    let gate = projection.run(x, &weights.gate, tokens, hidden, hidden)?;
    Ok(AttentionProjections { q, k, v, gate })
}

fn rotate_attention(
    projections: &AttentionProjections,
    tokens: usize,
    position_start: u64,
    geometry: &Qwen35Geometry,
    weights: &Qwen35AttentionWeights,
    ops: &DecoderOps<'_>,
) -> Result<(Vec<f32>, Vec<f32>), VkError> {
    let hidden = geometry.hidden;
    let kv_dim = area(geometry.kv_heads, geometry.head_dim, "kv_dim")?;
    let mut qn = vec![0.0; projections.q.len()];
    let mut kn = vec![0.0; projections.k.len()];
    qk_norm_with(
        &projections.q,
        &mut qn,
        tokens,
        geometry.heads,
        geometry.head_dim,
        &weights.q_norm,
        geometry.eps,
        ops,
    )?;
    qk_norm_with(
        &projections.k,
        &mut kn,
        tokens,
        geometry.kv_heads,
        geometry.head_dim,
        &weights.k_norm,
        geometry.eps,
        ops,
    )?;
    let mut qr = vec![0.0; projections.q.len()];
    let mut kr = vec![0.0; projections.k.len()];
    for token in 0..tokens {
        let position = position_start
            .checked_add(token as u64)
            .ok_or_else(|| invalid("position", "overflow"))?;
        let offset = token * hidden;
        let kv_offset = token * kv_dim;
        rope_with(
            &qn[offset..offset + hidden],
            &mut qr[offset..offset + hidden],
            geometry.heads,
            geometry.head_dim,
            position,
            geometry.rotary_dim,
            geometry.theta,
            ops,
        )?;
        rope_with(
            &kn[kv_offset..kv_offset + kv_dim],
            &mut kr[kv_offset..kv_offset + kv_dim],
            geometry.kv_heads,
            geometry.head_dim,
            position,
            geometry.rotary_dim,
            geometry.theta,
            ops,
        )?;
    }
    Ok((qr, kr))
}

fn expand_attention_kv(
    k: &[f32],
    v: &[f32],
    tokens: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), VkError> {
    let hidden = area(heads, head_dim, "hidden")?;
    let kv_dim = area(kv_heads, head_dim, "kv_dim")?;
    require_len(k.len(), area(tokens, kv_dim, "key")?, "key")?;
    require_len(v.len(), area(tokens, kv_dim, "value")?, "value")?;
    let mut kr = vec![0.0; tokens * hidden];
    let mut vr = vec![0.0; tokens * hidden];
    for token in 0..tokens {
        let offset = token * hidden;
        let kv_offset = token * kv_dim;
        for head in 0..heads {
            let source = kv_offset + kv_head_for(heads, kv_heads, head) * head_dim;
            let target = offset + head * head_dim;
            kr[target..target + head_dim].copy_from_slice(&k[source..source + head_dim]);
            vr[target..target + head_dim].copy_from_slice(&v[source..source + head_dim]);
        }
    }
    Ok((kr, vr))
}

/// Run one gated, grouped-query, causally masked full-attention layer.
pub fn gated_attention(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35AttentionWeights,
) -> Result<Vec<f32>, VkError> {
    gated_attention_with(x, valid, geometry, weights, &DecoderOps::cpu())
}

/// GPU twin of [`gated_attention`]: the dense projections dispatch on
/// `matmul`; masking, softmax, RoPE and the gate sigmoid stay on the host.
pub fn gated_attention_gpu(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35AttentionWeights,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    gated_attention_with(x, valid, geometry, weights, &DecoderOps::matmul(matmul))
}

fn gated_attention_with(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35AttentionWeights,
    projection: &DecoderOps<'_>,
) -> Result<Vec<f32>, VkError> {
    geometry.validate()?;
    let tokens = valid.len();
    if tokens == 0 || tokens > geometry.max_tokens {
        return Err(invalid("tokens", "outside 1..=max_tokens"));
    }
    let hidden = geometry.hidden;
    let heads = geometry.heads;
    let head_dim = geometry.head_dim;
    require_len(x.len(), area(tokens, hidden, "x")?, "x")?;
    require_finite(x, "x")?;
    validate_attention_weights(geometry, weights)?;
    let projections = project_attention(x, tokens, geometry, weights, projection)?;
    let (qr, kr_source) = rotate_attention(&projections, tokens, 0, geometry, weights, projection)?;
    let (kr, vr) = expand_attention_kv(
        &kr_source,
        &projections.v,
        tokens,
        heads,
        geometry.kv_heads,
        head_dim,
    )?;

    let mut mask = vec![0.0; area(tokens, tokens, "mask")?];
    for (query, visible) in valid.iter().enumerate() {
        for (key, allowed) in valid.iter().enumerate() {
            mask[query * tokens + key] = if *visible && *allowed && key <= query {
                0.0
            } else {
                -1e30
            };
        }
    }
    let mut attended = vec![0.0; tokens * hidden];
    masked_attention(
        &qr,
        &kr,
        &vr,
        &mask,
        &mut attended,
        tokens,
        heads,
        head_dim,
        "attention",
    )?;
    for (value, &raw) in attended.iter_mut().zip(&projections.gate) {
        *value *= 1.0 / (1.0 + (-raw).exp());
    }
    let out = projection.run(&attended, &weights.out, tokens, hidden, hidden)?;
    require_finite(&out, "output")?;
    Ok(out)
}

/// Weights for one dense Qwen3.5 block: a pre-norm hybrid op and a SwiGLU FFN.
#[derive(Debug)]
pub struct Qwen35LayerWeights {
    /// RMSNorm gain applied before the hybrid op.
    pub pre_norm: Vec<f32>,
    /// RMSNorm gain applied before the FFN.
    pub ffn_norm: Vec<f32>,
    /// Gated DeltaNet branch; exactly one hybrid branch must be present.
    pub gdn: Option<Qwen35GdnWeights>,
    /// Gated attention branch; exactly one hybrid branch must be present.
    pub attention: Option<Qwen35AttentionWeights>,
    /// Fused gate/up projection, `[hidden, 2 * ffn_width]`.
    pub gate_up: Vec<f32>,
    /// Down projection, `[ffn_width, hidden]`.
    pub down: Vec<f32>,
}

/// Caller-owned weights for a dense Qwen3.5 model reference.
#[derive(Debug)]
pub struct Qwen35DenseWeights {
    /// Token embedding table, `[vocab, hidden]`; vocabulary is inferred.
    pub embedding: Vec<f32>,
    /// Dense blocks in execution order.
    pub layers: Vec<Qwen35LayerWeights>,
    /// Final RMSNorm gain applied to hidden rows.
    pub final_norm: Vec<f32>,
    /// Output projection `[vocab, hidden]`; `None` ties it to `embedding`.
    pub output_head: Option<Vec<f32>>,
}

fn check_gain(gain: &[f32], geometry: &Qwen35Geometry, field: &str) -> Result<(), VkError> {
    if gain.len() != geometry.hidden {
        return Err(invalid(field, "must match geometry.hidden"));
    }
    require_finite(gain, field)
}

/// Map a query head to its grouped KV head (HF `repeat_kv` order).
fn kv_head_for(heads: usize, kv_heads: usize, query_head: usize) -> usize {
    query_head / (heads / kv_heads)
}

fn validate_dense_weights(
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Result<usize, VkError> {
    if weights.layers.is_empty() {
        return Err(invalid("layers", "must be non-empty"));
    }
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let vocab = weights.embedding.len().checked_div(hidden).unwrap_or(0);
    if vocab == 0 || weights.embedding.len() != vocab.checked_mul(hidden).unwrap_or(0) {
        return Err(invalid(
            "embedding",
            "must be a non-empty [vocab, hidden] table",
        ));
    }
    require_finite(&weights.embedding, "embedding")?;
    check_gain(&weights.final_norm, geometry, "final_norm")?;
    for (index, layer) in weights.layers.iter().enumerate() {
        let tag = format!("layers[{index}]");
        if layer.gdn.is_some() == layer.attention.is_some() {
            return Err(invalid(&tag, "must have exactly one hybrid branch"));
        }
        check_gain(&layer.pre_norm, geometry, &format!("{tag}.pre_norm"))?;
        check_gain(&layer.ffn_norm, geometry, &format!("{tag}.ffn_norm"))?;
        let expected_gate_up = area(hidden, ffn.checked_mul(2).unwrap_or(0), "gate_up")?;
        if layer.gate_up.len() != expected_gate_up {
            return Err(invalid(&format!("{tag}.gate_up"), "shape mismatch"));
        }
        let expected_down = area(ffn, hidden, "down")?;
        if layer.down.len() != expected_down {
            return Err(invalid(&format!("{tag}.down"), "shape mismatch"));
        }
        require_finite(&layer.gate_up, &format!("{tag}.gate_up"))?;
        require_finite(&layer.down, &format!("{tag}.down"))?;
        if let Some(gdn) = &layer.gdn {
            validate_gdn_weights(geometry, gdn)?;
        } else if let Some(attention) = &layer.attention {
            validate_attention_weights(geometry, attention)?;
        }
    }
    Ok(vocab)
}

#[allow(clippy::too_many_arguments)]
fn apply_ffn_with(
    x: &mut [f32],
    normed: &mut [f32],
    gate_up: &mut [f32],
    activated: &mut [f32],
    down: &mut [f32],
    rows: usize,
    geometry: &Qwen35Geometry,
    layer: &Qwen35LayerWeights,
    projection: &DecoderOps<'_>,
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let width = ffn.checked_mul(2).unwrap_or(0);
    rms_norm_with(
        x,
        normed,
        rows,
        hidden,
        &layer.ffn_norm,
        geometry.eps,
        projection,
    )?;
    projection.run_into(normed, &layer.gate_up, gate_up, rows, hidden, width)?;
    if projection.swiglu.is_none() {
        for row in 0..rows {
            let start = row * width;
            let gate = &gate_up[start..start + ffn];
            let up = &gate_up[start + ffn..start + width];
            swiglu(gate, up, &mut activated[row * ffn..(row + 1) * ffn])?;
        }
    } else {
        // SwiGLU is elementwise: gather the interleaved halves, dispatch once.
        let mut gates = vec![0.0; rows * ffn];
        let mut ups = vec![0.0; rows * ffn];
        for row in 0..rows {
            let start = row * width;
            gates[row * ffn..(row + 1) * ffn].copy_from_slice(&gate_up[start..start + ffn]);
            ups[row * ffn..(row + 1) * ffn].copy_from_slice(&gate_up[start + ffn..start + width]);
        }
        activated.copy_from_slice(&swiglu_with(&gates, &ups, projection)?);
    }
    projection.run_into(activated, &layer.down, down, rows, ffn, hidden)?;
    for (value, delta) in x.iter_mut().zip(down.iter()) {
        *value += delta;
    }
    Ok(())
}

/// Fill hidden rows for caller-supplied token IDs; no LM head or sampler.
///
/// The result is `[tokens.len(), geometry.hidden]` in row-major order. Both the
/// mask and all weights come from the caller, so no runtime state leaks between
/// requests. Padding rows are admitted but do not change earlier rows.
pub fn prefill(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Result<Vec<f32>, VkError> {
    prefill_with(tokens, valid, geometry, weights, &DecoderOps::cpu())
}

/// GPU twin of [`prefill`]: every dense projection dispatches on `matmul`;
/// norms, rotary and the hybrid attention/GDN cores stay on the host.
pub fn prefill_gpu(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    prefill_with(
        tokens,
        valid,
        geometry,
        weights,
        &DecoderOps::matmul(matmul),
    )
}

fn prefill_with(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
    projection: &DecoderOps<'_>,
) -> Result<Vec<f32>, VkError> {
    geometry.validate()?;
    if tokens.is_empty() {
        return Err(invalid("tokens", "must be non-empty"));
    }
    if tokens.len() > geometry.max_tokens {
        return Err(invalid("tokens", "exceeds geometry.max_tokens"));
    }
    if valid.len() != tokens.len() {
        return Err(invalid("valid", "must match tokens length"));
    }
    let vocab = validate_dense_weights(geometry, weights)?;
    for &token in tokens {
        if token as usize >= vocab {
            return Err(invalid("token", "out of embedding range"));
        }
    }
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;

    let rows = tokens.len();
    let mut x = vec![0.0; area(rows, hidden, "hidden rows")?];
    for (row, &token) in tokens.iter().enumerate() {
        let start = token as usize * hidden;
        x[row * hidden..(row + 1) * hidden]
            .copy_from_slice(&weights.embedding[start..start + hidden]);
    }

    let mut normed = vec![0.0; x.len()];
    let width = ffn.checked_mul(2).unwrap_or(0);
    let mut gate_up = vec![0.0; area(rows, width, "gate/up")?];
    let mut activated = vec![0.0; area(rows, ffn, "ffn")?];
    let mut down = vec![0.0; x.len()];
    for layer in &weights.layers {
        rms_norm_with(
            &x,
            &mut normed,
            rows,
            hidden,
            &layer.pre_norm,
            geometry.eps,
            projection,
        )?;
        let hybrid = if let Some(gdn) = &layer.gdn {
            gdn_prefill_with(&normed, valid, geometry, gdn, projection)?.0
        } else if let Some(attention) = &layer.attention {
            gated_attention_with(&normed, valid, geometry, attention, projection)?
        } else {
            return Err(invalid("layer", "missing hybrid branch"));
        };
        for (value, delta) in x.iter_mut().zip(&hybrid) {
            *value += delta;
        }
        apply_ffn_with(
            &mut x,
            &mut normed,
            &mut gate_up,
            &mut activated,
            &mut down,
            rows,
            geometry,
            layer,
            projection,
        )?;
    }

    let mut out = vec![0.0; x.len()];
    rms_norm_with(
        &x,
        &mut out,
        rows,
        hidden,
        &weights.final_norm,
        geometry.eps,
        projection,
    )?;
    Ok(out)
}
#[cfg(test)]
#[path = "qwen35/tests.rs"]
mod tests;
