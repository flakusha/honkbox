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
//! bookkeeping stay on the host unless the seam carries the fused attention
//! kernel. `project_logits_gpu`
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
pub use attention::{Qwen35AttentionState, Qwen35KvDtype};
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
    attention::MaskedAttention,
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

/// One projection matrix: f32 (reference/fallback) or Q8_0 packed bytes in file
/// layout `[cols, inner]` (one output row per `inner` values), contiguous along
/// `inner`.
#[derive(Debug, Clone)]
pub enum ProjectionWeight {
    /// Row-major `[inner, cols]` f32.
    F32(Vec<f32>),
    /// Raw Q8_0 blocks, file-layout `[cols, inner]`.
    Q8_0 {
        /// Packed Q8_0 block bytes.
        bytes: Vec<u8>,
        /// Input dimension (`k`).
        inner: usize,
        /// Output dimension (`n`).
        cols: usize,
    },
    /// Raw K-quant super-blocks (ggml dtype 12 = `Q4_K`, 13 = `Q5_K`,
    /// 14 = `Q6_K`), file-layout `[cols, inner]`, contiguous along `inner`.
    KQuant {
        /// ggml dtype id (12, 13 or 14).
        dtype: u32,
        /// Packed super-block bytes.
        bytes: Vec<u8>,
        /// Input dimension (`k`).
        inner: usize,
        /// Output dimension (`n`).
        cols: usize,
    },
}

impl ProjectionWeight {
    /// Borrow f32 reference-layout data, dequantizing Q8_0 on demand (CPU fallback).
    pub fn as_f32_reference(&self) -> std::borrow::Cow<'_, [f32]> {
        match self {
            Self::F32(v) => std::borrow::Cow::Borrowed(v),
            Self::Q8_0 { bytes, inner, cols } => {
                let elements = inner * cols;
                let file = crate::dequant_q8_0::dequant_q8_0_cpu(bytes, elements)
                    .expect("validated q8_0 projection");
                let mut out = vec![0.0f32; elements];
                for row in 0..*cols {
                    for column in 0..*inner {
                        out[column * *cols + row] = file[row * *inner + column];
                    }
                }
                std::borrow::Cow::Owned(out)
            }
            Self::KQuant {
                dtype,
                bytes,
                inner,
                cols,
            } => {
                let elements = inner * cols;
                let (values_per_block, block_bytes) =
                    crate::checkpoint::row_block(*dtype).expect("validated k-quant dtype");
                let row_bytes = inner / values_per_block * block_bytes;
                let mut file = vec![0.0f32; elements];
                for row in 0..*cols {
                    crate::checkpoint::decode_gguf_row(
                        *dtype,
                        &bytes[row * row_bytes..(row + 1) * row_bytes],
                        &mut file[row * *inner..(row + 1) * *inner],
                    )
                    .expect("validated k-quant projection");
                }
                let mut out = vec![0.0f32; elements];
                for row in 0..*cols {
                    for column in 0..*inner {
                        out[column * *cols + row] = file[row * *inner + column];
                    }
                }
                std::borrow::Cow::Owned(out)
            }
        }
    }

    /// Logical element count (`inner * cols`).
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Q8_0 { inner, cols, .. } | Self::KQuant { inner, cols, .. } => inner * cols,
        }
    }

    /// Whether this holds no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Finite-value check for f32 weights; packed variants are validated at load.
    pub fn require_finite(&self, field: &str) -> Result<(), VkError> {
        match self {
            Self::F32(v) => require_finite(v, field),
            Self::Q8_0 { .. } | Self::KQuant { .. } => Ok(()),
        }
    }

    /// Registry key for resident lookup: host slice address/length + generation.
    pub(crate) fn resident_key(&self, generation: u64) -> (usize, usize, u64) {
        match self {
            Self::F32(v) => (v.as_ptr().addr(), v.len(), generation),
            Self::Q8_0 { bytes, .. } | Self::KQuant { bytes, .. } => {
                (bytes.as_ptr().addr(), bytes.len(), generation)
            }
        }
    }

    /// Dispatch one projection on the device: packed kernels for the packed
    /// variants when their shader feature is compiled in, else the f32
    /// reference bytes (CPU-decoded) through the plain upload path.
    pub(crate) fn run_packed(
        &self,
        matmul: &MatMul,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        match self {
            Self::F32(v) => matmul.run(lhs, v, rows, inner, cols),
            Self::Q8_0 { bytes, .. } => matmul.run_q8_0(lhs, bytes, rows, inner, cols),
            Self::KQuant { dtype, bytes, .. } => {
                #[cfg(feature = "shader-q4k")]
                if *dtype == 12 {
                    return matmul.run_q4k(lhs, bytes, rows, inner, cols);
                }
                #[cfg(feature = "shader-q5k")]
                if *dtype == 13 {
                    return matmul.run_q5k(lhs, bytes, rows, inner, cols);
                }
                #[cfg(feature = "shader-q6k")]
                if *dtype == 14 {
                    return matmul.run_q6k(lhs, bytes, rows, inner, cols);
                }
                let _ = *dtype;
                let reference = self.as_f32_reference();
                matmul.run(lhs, &reference, rows, inner, cols)
            }
        }
    }

    /// Upload this projection once as a resident device buffer, packed when
    /// the matching kernel is compiled in, else as dequantized f32 bytes.
    pub(crate) fn resident_packed(
        &self,
        device: Arc<VulkanDevice>,
        inner: usize,
        cols: usize,
    ) -> Result<PreparedMatMul, VkError> {
        match self {
            Self::F32(v) => PreparedMatMul::resident(device, v, inner, cols),
            Self::Q8_0 { bytes, .. } => PreparedMatMul::resident_q8_0(device, bytes, inner, cols),
            Self::KQuant { dtype, bytes, .. } => {
                #[cfg(feature = "shader-q4k")]
                if *dtype == 12 {
                    return PreparedMatMul::resident_q4k(device, bytes, inner, cols);
                }
                #[cfg(feature = "shader-q5k")]
                if *dtype == 13 {
                    return PreparedMatMul::resident_q5k(device, bytes, inner, cols);
                }
                #[cfg(feature = "shader-q6k")]
                if *dtype == 14 {
                    return PreparedMatMul::resident_q6k(device, bytes, inner, cols);
                }
                let _ = *dtype;
                let reference = self.as_f32_reference();
                PreparedMatMul::resident(device, &reference, inner, cols)
            }
        }
    }
}

impl From<Vec<f32>> for ProjectionWeight {
    fn from(v: Vec<f32>) -> Self {
        Self::F32(v)
    }
}

/// Device-resident dense projections keyed by the host weight slice each was
/// uploaded from and the registry generation it was written at.
///
/// One [`PreparedMatMul::resident`] per body weight: the upload happens once
/// and [`MatMul::run_prepared`] reuses the device buffer for every token.
/// Slices keep their address and length for the lifetime of the caller-owned
/// weight tables, so `(as_ptr, len)` identifies a weight matrix; the
/// generation makes a mutated weight miss instead of reusing stale device
/// bytes ([`Self::bump_generation`]).
pub struct ResidentWeights {
    entries: Vec<ResidentEntry>,
    device: Arc<VulkanDevice>,
    generation: u64,
}

struct ResidentEntry {
    key: (usize, usize, u64),
    prepared: PreparedMatMul,
}

impl ResidentWeights {
    /// Empty registry bound to `device`.
    #[must_use]
    pub fn new(device: Arc<VulkanDevice>) -> Self {
        Self {
            entries: Vec::new(),
            device,
            generation: 1,
        }
    }

    /// Upload `rhs` once and keep it resident; a slice already registered is a no-op.
    ///
    /// # Errors
    ///
    /// Shape errors, plus any buffer allocation or upload failure.
    pub fn insert(
        &mut self,
        rhs: &ProjectionWeight,
        inner: usize,
        cols: usize,
    ) -> Result<(), VkError> {
        if self.entry(rhs).is_some() {
            return Ok(());
        }
        let key = rhs.resident_key(self.generation);
        let prepared = rhs.resident_packed(Arc::clone(&self.device), inner, cols)?;
        self.entries.push(ResidentEntry { key, prepared });
        Ok(())
    }

    /// Dispatch `rhs` through its resident buffer when registered, else
    /// through the per-call upload path.
    pub(crate) fn project(
        &self,
        matmul: &MatMul,
        lhs: &[f32],
        rhs: &ProjectionWeight,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        match self.entry(rhs) {
            Some(prepared) => matmul.run_prepared(prepared, lhs, rows),
            None => rhs.run_packed(matmul, lhs, rows, inner, cols),
        }
    }

    /// Whether `rhs` is registered (test probe for the resident path).
    #[cfg(test)]
    pub(crate) fn contains(&self, rhs: &ProjectionWeight) -> bool {
        self.entry(rhs).is_some()
    }

    /// Compat for f32-only callers (qwen4 path).
    #[cfg(test)]
    pub(crate) fn contains_f32(&self, rhs: &[f32]) -> bool {
        let key = (rhs.as_ptr().addr(), rhs.len(), self.generation);
        self.entries.iter().any(|entry| entry.key == key)
    }

    /// Resident handle for `rhs`, when it was uploaded.
    fn entry(&self, rhs: &ProjectionWeight) -> Option<&PreparedMatMul> {
        let key = rhs.resident_key(self.generation);
        self.entries
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| &entry.prepared)
    }

    /// Compat for f32-only callers (qwen4 path).
    pub(crate) fn project_f32(
        &self,
        matmul: &MatMul,
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VkError> {
        let key = (rhs.as_ptr().addr(), rhs.len(), self.generation);
        if let Some(entry) = self.entries.iter().find(|entry| entry.key == key) {
            return matmul.run_prepared(&entry.prepared, lhs, rows);
        }
        matmul.run(lhs, rhs, rows, inner, cols)
    }

    /// Compat for f32-only callers (qwen4 path).
    pub fn insert_f32(&mut self, rhs: &[f32], inner: usize, cols: usize) -> Result<(), VkError> {
        let key = (rhs.as_ptr().addr(), rhs.len(), self.generation);
        if self.entries.iter().any(|entry| entry.key == key) {
            return Ok(());
        }
        let prepared = PreparedMatMul::resident(Arc::clone(&self.device), rhs, inner, cols)?;
        self.entries.push(ResidentEntry { key, prepared });
        Ok(())
    }

    /// Invalidate every resident entry: later lookups miss and re-upload.
    ///
    /// Call after mutating a weight's host bytes in place. The stale device
    /// buffers are released here, so a mutated weight can never alias the
    /// pre-mutation device data.
    pub fn bump_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.entries.clear();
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
        let dims = GdnDims::from_geometry(geometry);
        let channels = gdn_channels(&dims)?;
        let value_width = dims.value_width()?;
        let attention_width = attention_proj_width(geometry)?;
        let q_width = geometry.q_width();
        let width = area(geometry.ffn_width, 2, "gate_up")?;
        let ffn = geometry.ffn_width;
        let mut prepared = Self::new(device);
        for layer in &weights.layers {
            if let Some(gdn) = &layer.gdn {
                let step_width = gdn.alpha.len() / hidden;
                prepared.insert(&gdn.qkv, hidden, channels)?;
                prepared.insert(&gdn.gate, hidden, value_width)?;
                prepared.insert(&gdn.beta, hidden, step_width)?;
                prepared.insert(&gdn.alpha, hidden, step_width)?;
                prepared.insert(&gdn.out, value_width, hidden)?;
            } else if let Some(attention) = &layer.attention {
                prepared.insert(&attention.qkv, hidden, attention_width)?;
                prepared.insert(&attention.gate, hidden, q_width)?;
                prepared.insert(&attention.out, q_width, hidden)?;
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
    attention: Option<&'a MaskedAttention>,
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
            attention: None,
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

    /// Attach the fused masked GQA attention kernel to this seam.
    #[must_use]
    pub fn with_attention(mut self, attention: &'a MaskedAttention) -> Self {
        self.attention = Some(attention);
        self
    }

    /// Run one dense projection into an explicit output buffer.
    fn run_into(
        &self,
        lhs: &[f32],
        rhs: &ProjectionWeight,
        out: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<(), VkError> {
        match self.matmul {
            None => {
                let rhs = rhs.as_f32_reference();
                matmul_rows(lhs, &rhs, out, rows, inner, cols)
            }
            Some(matmul) => {
                let projected = match self.prepared {
                    Some(prepared) => prepared.project(matmul, lhs, rhs, rows, inner, cols)?,
                    None => rhs.run_packed(matmul, lhs, rows, inner, cols)?,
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
        rhs: &ProjectionWeight,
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
    /// GDN key/query head count (`<arch>.ssm.group_count`); zero with the
    /// other two `gdn_*` fields selects the uniform skeleton layout.
    pub gdn_key_heads: usize,
    /// GDN value head count (`<arch>.ssm.time_step_rank`); see `gdn_key_heads`.
    pub gdn_value_heads: usize,
    /// Width of one GDN head (`<arch>.ssm.state_size`); see `gdn_key_heads`.
    pub gdn_head_dim: usize,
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
        let gdn_set = [
            self.gdn_key_heads > 0,
            self.gdn_value_heads > 0,
            self.gdn_head_dim > 0,
        ];
        if gdn_set.iter().any(|set| *set) && !gdn_set.iter().all(|set| *set) {
            return Err(invalid(
                "gdn_dims",
                "must set all of gdn_key_heads/gdn_value_heads/gdn_head_dim or none",
            ));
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
    /// `[hidden, channels]` joint query/key/value projection, where
    /// `channels = 2 * key_width + value_width` for the layer's [`GdnDims`].
    pub qkv: ProjectionWeight,
    /// `[channels, kernel]` depthwise causal convolution.
    pub conv: Vec<f32>,
    /// `[channels]` convolution bias (zeros when the checkpoint has none).
    pub conv_bias: Vec<f32>,
    /// `[hidden, value_width]` output gate projection; SiLU per element.
    pub gate: ProjectionWeight,
    /// `[hidden, step_width]` beta projection (step width a whole number
    /// of value-head spans); sigmoid is applied per head mean.
    pub beta: ProjectionWeight,
    /// `[hidden, step_width]` decay projection; softplus of its head mean
    /// plus `dt` is scaled by `a`.
    pub alpha: ProjectionWeight,
    /// `[value_heads]` per-head decay scale `-exp(A_log)` (`ssm_a`).
    pub a: Vec<f32>,
    /// `[value_heads]` per-head time-step bias (`ssm_dt.bias`).
    pub dt: Vec<f32>,
    /// `[value_width, hidden]` output projection over gated recurrent reads.
    pub out: ProjectionWeight,
    /// `[value_head_dim]` read-out RMSNorm gain (empty: no norm).
    pub norm: Vec<f32>,
}

/// Caller-owned projections and norms for one gated full-attention layer.
#[derive(Debug, Clone)]
pub struct Qwen35AttentionWeights {
    /// `[D, Q + 2 * KV]` joint query/key/value projection, `Q = heads *
    /// head_dim` wide and `KV = kv_heads * head_dim` per shared head.
    pub qkv: ProjectionWeight,
    /// `[D, Q]` sigmoid attention-gate projection, one value per query
    /// dimension.
    pub gate: ProjectionWeight,
    /// `[head_dim]` per-head query RMSNorm gain.
    pub q_norm: Vec<f32>,
    /// `[head_dim]` per-head key RMSNorm gain.
    pub k_norm: Vec<f32>,
    /// `[Q, D]` output projection over gated attention rows.
    pub out: ProjectionWeight,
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

#[allow(clippy::too_many_arguments, clippy::float_cmp)] // rescale == 1.0 is the exact exp(0) identity shortcut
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
    const KEY_TILE: usize = 64;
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
    let mut tile_scores = [0.0_f32; KEY_TILE];
    let mut acc = vec![0.0_f32; head_dim];
    for row in 0..query_rows {
        for head in 0..heads {
            let base = head * head_dim;
            let q_off = row * per_row + base;
            acc.fill(0.0);
            let mut max_score = f32::NEG_INFINITY;
            let mut sum_exp = 0.0_f32;
            let mut col = 0;
            while col < key_rows {
                let tile_len = (key_rows - col).min(KEY_TILE);
                let mut tile_max = f32::NEG_INFINITY;
                for (i, slot) in tile_scores[..tile_len].iter_mut().enumerate() {
                    let key_row = col + i;
                    let mut dot = 0.0_f32;
                    let k_off = key_row * per_row + base;
                    for dim in 0..head_dim {
                        dot += q[q_off + dim] * k[k_off + dim];
                    }
                    let score = dot / scale + mask[row * key_rows + key_row];
                    *slot = score;
                    tile_max = tile_max.max(score);
                }
                let new_max = max_score.max(tile_max);
                if !new_max.is_finite() {
                    col += tile_len;
                    continue;
                }
                let rescale = if max_score.is_finite() {
                    (max_score - new_max).exp()
                } else {
                    0.0
                };
                if rescale != 1.0 {
                    sum_exp *= rescale;
                    for value in &mut acc {
                        *value *= rescale;
                    }
                }
                for (i, &score) in tile_scores[..tile_len].iter().enumerate() {
                    let w = (score - new_max).exp();
                    sum_exp += w;
                    let v_off = (col + i) * per_row + base;
                    for dim in 0..head_dim {
                        acc[dim] += w * v[v_off + dim];
                    }
                }
                max_score = new_max;
                col += tile_len;
            }
            if !max_score.is_finite() {
                return Err(invalid(field, "scores must be finite"));
            }
            if !sum_exp.is_finite() || sum_exp <= 0.0 {
                return Err(invalid(field, "softmax denominator invalid"));
            }
            let inv_sum = 1.0 / sum_exp;
            let out_off = row * per_row + base;
            for (dim, value) in acc.iter().enumerate() {
                out[out_off + dim] = *value * inv_sum;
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
        Self::new_dims(geometry, &GdnDims::from_geometry(geometry))
    }

    /// Allocate an empty state for one validated geometry and head layout.
    pub fn new_dims(geometry: &Qwen35Geometry, dims: &GdnDims) -> Result<Self, VkError> {
        geometry.validate()?;
        dims.validate()?;
        let channels = gdn_channels(dims)?;
        let keep = geometry.gdn_kernel - 1;
        let convolution = (keep > 0).then(|| ConvolutionPlan {
            name: "qwen35.gdn.convolution".into(),
            channels,
            history: keep,
        });
        let matrix_slots = (0..dims.value_heads)
            .map(|head| MatrixPlan {
                name: format!("qwen35.gdn.head[{head}]"),
                rows: dims.key_head_dim,
                cols: dims.value_head_dim,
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

    /// Persistent state bytes: recurrent slots, exact rewind snapshots,
    /// positions and plan metadata (scratch excluded).
    pub fn bytes(&self) -> Result<u64, VkError> {
        let bytes = self.sequence.bytes_for(1).map_err(state_error)?;
        [
            bytes.kv_bytes,
            bytes.recurrent_bytes,
            bytes.position_bytes,
            bytes.metadata_bytes,
        ]
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .ok_or_else(|| invalid("bytes", "state byte overflow"))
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

    fn validate_dims(&self, geometry: &Qwen35Geometry, dims: &GdnDims) -> Result<(), VkError> {
        let LayerPlan::Recurrent(plan) =
            self.sequence.plan().layer(GDN_LAYER).map_err(state_error)?
        else {
            return Err(invalid("geometry", "state plan must be recurrent"));
        };
        let channels = gdn_channels(dims)?;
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
        if plan.matrix_slots.len() != dims.value_heads
            || plan
                .matrix_slots
                .iter()
                .any(|slot| slot.rows != dims.key_head_dim || slot.cols != dims.value_head_dim)
        {
            return Err(invalid("geometry", "matrices do not match state plan"));
        }
        Ok(())
    }
}

/// Key and value head layout of one Gated DeltaNet layer.
///
/// The skeleton layout uses uniform heads. Real Qwen4 GDN layers use fewer,
/// wider key heads than value heads, and every value head reads key head
/// `value_head % key_heads`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnDims {
    /// Key/query head count.
    pub key_heads: usize,
    /// Value head count (a multiple of `key_heads`).
    pub value_heads: usize,
    /// Width of one key/query head.
    pub key_head_dim: usize,
    /// Width of one value head.
    pub value_head_dim: usize,
}

impl GdnDims {
    /// GDN layout from the geometry: explicit `gdn_*` fields (real
    /// checkpoints, where key/value heads differ from attention heads)
    /// or the uniform skeleton layout from attention heads/width.
    #[must_use]
    pub fn from_geometry(geometry: &Qwen35Geometry) -> Self {
        if geometry.gdn_key_heads > 0 && geometry.gdn_value_heads > 0 && geometry.gdn_head_dim > 0 {
            return Self {
                key_heads: geometry.gdn_key_heads,
                value_heads: geometry.gdn_value_heads,
                key_head_dim: geometry.gdn_head_dim,
                value_head_dim: geometry.gdn_head_dim,
            };
        }
        Self {
            key_heads: geometry.heads,
            value_heads: geometry.heads,
            key_head_dim: geometry.head_dim,
            value_head_dim: geometry.head_dim,
        }
    }

    fn validate(&self) -> Result<(), VkError> {
        for (name, value) in [
            ("key_heads", self.key_heads),
            ("value_heads", self.value_heads),
            ("key_head_dim", self.key_head_dim),
            ("value_head_dim", self.value_head_dim),
        ] {
            if value == 0 {
                return Err(invalid(name, "must be non-zero"));
            }
        }
        if !self.value_heads.is_multiple_of(self.key_heads) {
            return Err(invalid("key_heads", "must divide value_heads"));
        }
        Ok(())
    }

    fn key_width(&self) -> Result<usize, VkError> {
        area(self.key_heads, self.key_head_dim, "dims")
    }

    fn value_width(&self) -> Result<usize, VkError> {
        area(self.value_heads, self.value_head_dim, "dims")
    }

    fn matrix_len(&self) -> Result<usize, VkError> {
        area(self.key_head_dim, self.value_head_dim, "state")
    }

    /// Whether the scan shader can represent this layout: its per-head state
    /// is one `(head, value)` column of a square matrix and it indexes q/k/v by
    /// the same head count, so grouped or asymmetric heads run on the host.
    #[must_use]
    pub fn scan_supported(&self) -> bool {
        self.key_heads == self.value_heads && self.key_head_dim == self.value_head_dim
    }
}

/// Convolution channel count: `2 * key width + value width`.
fn gdn_channels(dims: &GdnDims) -> Result<usize, VkError> {
    let key = dims.key_width()?;
    let value = dims.value_width()?;
    key.checked_mul(2)
        .and_then(|channels| channels.checked_add(value))
        .ok_or_else(|| invalid("dims", "convolution width overflow"))
}

struct GdnProjections {
    qkv: Vec<f32>,
    gate: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
}

pub(crate) fn validate_gdn_weights(
    geometry: &Qwen35Geometry,
    dims: &GdnDims,
    weights: &Qwen35GdnWeights,
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let channels = gdn_channels(dims)?;
    let value = dims.value_width()?;
    require_len(weights.qkv.len(), area(hidden, channels, "qkv")?, "qkv")?;
    require_len(
        weights.conv.len(),
        area(channels, geometry.gdn_kernel, "conv")?,
        "conv",
    )?;
    require_len(weights.conv_bias.len(), channels, "conv_bias")?;
    require_len(weights.gate.len(), area(hidden, value, "gate")?, "gate")?;
    for (name, step) in [("beta", &weights.beta), ("alpha", &weights.alpha)] {
        if step.is_empty() || !step.len().is_multiple_of(hidden) {
            return Err(invalid(name, "must be a whole number of hidden rows"));
        }
        if !(step.len() / hidden).is_multiple_of(dims.value_heads) {
            return Err(invalid(name, "row width must divide across value heads"));
        }
    }
    if weights.beta.len() != weights.alpha.len() {
        return Err(invalid("beta", "must match the alpha width"));
    }
    require_len(weights.a.len(), dims.value_heads, "a")?;
    require_len(weights.dt.len(), dims.value_heads, "dt")?;
    require_len(weights.out.len(), area(value, hidden, "out")?, "out")?;
    if !weights.norm.is_empty() {
        require_len(weights.norm.len(), dims.value_head_dim, "norm")?;
    }
    for (name, values) in [
        ("conv", &weights.conv),
        ("conv_bias", &weights.conv_bias),
        ("a", &weights.a),
        ("dt", &weights.dt),
        ("norm", &weights.norm),
    ] {
        require_finite(values, name)?;
    }
    for (name, values) in [
        ("qkv", &weights.qkv),
        ("gate", &weights.gate),
        ("beta", &weights.beta),
        ("alpha", &weights.alpha),
        ("out", &weights.out),
    ] {
        values.require_finite(name)?;
    }
    Ok(())
}
fn project_gdn(
    x: &[f32],
    tokens: usize,
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    dims: &GdnDims,
    projection: &DecoderOps<'_>,
) -> Result<GdnProjections, VkError> {
    let hidden = geometry.hidden;
    let channels = gdn_channels(dims)?;
    let value = dims.value_width()?;
    let step_width = weights.alpha.len() / hidden;
    let qkv = projection.run(x, &weights.qkv, tokens, hidden, channels)?;
    let gate = projection.run(x, &weights.gate, tokens, hidden, value)?;
    let mut beta = projection.run(x, &weights.beta, tokens, hidden, step_width)?;
    for value in &mut beta {
        *value = 1.0 / (1.0 + (-*value).exp());
    }
    let alpha = projection.run(x, &weights.alpha, tokens, hidden, step_width)?;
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
///
/// One alpha/beta row carries `row.len() / heads` entries per head: the
/// skeleton layout averages over a head's share, the real layout has one.
fn gdn_decay_step(
    alpha_row: &[f32],
    beta_row: &[f32],
    head: usize,
    heads: usize,
    a: f32,
    dt: f32,
) -> (f32, f32) {
    let span = alpha_row.len() / heads;
    let step_size = head_scalar(alpha_row, head, span) + dt;
    let decay = (a * softplus(step_size)).exp();
    let step = head_scalar(beta_row, head, span);
    (decay, step)
}

/// Flatten the `[tokens, heads]` decay/step tables the scan shader consumes.
fn gdn_scan_scalars(
    alpha: &[f32],
    beta: &[f32],
    a: &[f32],
    dt: &[f32],
    tokens: usize,
    heads: usize,
) -> (Vec<f32>, Vec<f32>) {
    let row_width = alpha.len() / tokens;
    let mut decay = Vec::with_capacity(tokens * heads);
    let mut step = Vec::with_capacity(tokens * heads);
    for token in 0..tokens {
        let row = token * row_width;
        for head in 0..heads {
            let (token_decay, token_step) = gdn_decay_step(
                &alpha[row..row + row_width],
                &beta[row..row + row_width],
                head,
                heads,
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
    beta_row: &[f32],
    alpha_row: &[f32],
    a: &[f32],
    dt: &[f32],
    states: &mut [Vec<f32>],
    read: &mut [f32],
    dims: &GdnDims,
) {
    let key_dim = dims.key_head_dim;
    let value_dim = dims.value_head_dim;
    let scale = 1.0 / (key_dim as f32).sqrt();
    let mut write = vec![0.0; value_dim];
    for head in 0..dims.value_heads {
        let key_base = (head % dims.key_heads) * key_dim;
        let value_base = head * value_dim;
        let (decay, step) = gdn_decay_step(
            alpha_row,
            beta_row,
            head,
            dims.value_heads,
            a[head],
            dt[head],
        );
        let state = &mut states[head];
        for cell in state.iter_mut() {
            *cell *= decay;
        }
        for (value, delta) in write.iter_mut().enumerate() {
            let mut dot = 0.0_f32;
            for key in 0..key_dim {
                dot += state[key * value_dim + value] * k[key_base + key];
            }
            *delta = step * (v[value_base + value] - dot);
        }
        for key in 0..key_dim {
            let key_value = k[key_base + key];
            for (value, delta) in write.iter().enumerate() {
                state[key * value_dim + value] += key_value * *delta;
            }
        }
        for (value, out) in read[value_base..value_base + value_dim]
            .iter_mut()
            .enumerate()
        {
            let mut sum = 0.0_f32;
            for key in 0..key_dim {
                sum += state[key * value_dim + value] * q[key_base + key];
            }
            *out = sum * scale;
        }
    }
}

/// Model-side read-out: optional per-head RMSNorm, then the SiLU gate.
fn gate_read_with(
    read: &mut [f32],
    gate: &[f32],
    norm: &[f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
) {
    for token in 0..tokens {
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            let row = &mut read[base..base + head_dim];
            if !norm.is_empty() {
                let mean = row.iter().map(|value| value * value).sum::<f32>() / head_dim as f32;
                let scale = 1.0 / (mean + eps).sqrt();
                for (value, gain) in row.iter_mut().zip(norm) {
                    *value *= scale * gain;
                }
            }
            for (value, gate) in row.iter_mut().zip(&gate[base..base + head_dim]) {
                *value *= silu(*gate);
            }
        }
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

/// Twin of [`gdn_prefill_device`] with an explicit key/value head layout.
pub fn gdn_prefill_device_dims(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    dims: GdnDims,
    ops: &DecoderOps<'_>,
) -> Result<(Vec<f32>, Qwen35GdnState), VkError> {
    gdn_prefill_dims(x, valid, geometry, weights, &dims, ops)
}

fn gdn_prefill_with(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    projection: &DecoderOps<'_>,
) -> Result<(Vec<f32>, Qwen35GdnState), VkError> {
    gdn_prefill_dims(
        x,
        valid,
        geometry,
        weights,
        &GdnDims::from_geometry(geometry),
        projection,
    )
}

fn gdn_prefill_dims(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    dims: &GdnDims,
    projection: &DecoderOps<'_>,
) -> Result<(Vec<f32>, Qwen35GdnState), VkError> {
    geometry.validate()?;
    dims.validate()?;
    let tokens = valid.len();
    if tokens == 0 || tokens > geometry.max_tokens {
        return Err(invalid("tokens", "outside 1..=max_tokens"));
    }
    let mut state = Qwen35GdnState::new_dims(geometry, dims)?;
    let hidden = geometry.hidden;
    let channels = gdn_channels(dims)?;
    let key_width = dims.key_width()?;
    let value_width = dims.value_width()?;
    require_len(x.len(), area(tokens, hidden, "x")?, "x")?;
    require_finite(x, "x")?;
    validate_gdn_weights(geometry, dims, weights)?;
    let projections = project_gdn(x, tokens, geometry, weights, dims, projection)?;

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
    let mut q = vec![0.0; tokens * key_width];
    let mut k = vec![0.0; tokens * key_width];
    let mut v = vec![0.0; tokens * value_width];
    for token in 0..tokens {
        let base = token * channels;
        let key_base = token * key_width;
        let value_base = token * value_width;
        q[key_base..key_base + key_width].copy_from_slice(&conv[base..base + key_width]);
        k[key_base..key_base + key_width]
            .copy_from_slice(&conv[base + key_width..base + 2 * key_width]);
        v[value_base..value_base + value_width]
            .copy_from_slice(&conv[base + 2 * key_width..base + channels]);
    }
    let mut qn = vec![0.0; q.len()];
    let mut kn = vec![0.0; k.len()];
    l2_heads(
        &q,
        &mut qn,
        tokens,
        dims.key_heads,
        dims.key_head_dim,
        "query",
    )?;
    l2_heads(
        &k,
        &mut kn,
        tokens,
        dims.key_heads,
        dims.key_head_dim,
        "key",
    )?;

    let matrix_len = dims.matrix_len()?;
    let state_len = area(dims.value_heads, matrix_len, "state")?;
    let mut matrices = vec![vec![0.0; matrix_len]; dims.value_heads];
    let keep = geometry.gdn_kernel - 1;
    let mut convolution = vec![0.0; area(channels, keep, "conv_history")?];
    let mut updates = Vec::with_capacity(tokens);
    let mut read = vec![0.0; tokens * value_width];
    let scan = match projection.gdn_scan {
        Some(gpu) => {
            if !dims.scan_supported() {
                return Err(invalid("dims", "scan requires equal key/value heads"));
            }
            let (decay, step) = gdn_scan_scalars(
                &projections.alpha,
                &projections.beta,
                &weights.a,
                &weights.dt,
                tokens,
                dims.value_heads,
            );
            let initial = vec![0.0; state_len];
            Some(gpu.run(
                &qn,
                &kn,
                &v,
                &decay,
                &step,
                valid,
                &initial,
                tokens,
                dims.value_heads,
                dims.value_head_dim,
            )?)
        }
        None => None,
    };
    if let Some((gpu_read, _)) = &scan {
        read.copy_from_slice(gpu_read);
    }
    let step_width = projections.alpha.len() / tokens;
    for token in 0..tokens {
        if valid[token] && scan.is_none() {
            let row = token * step_width;
            let key_row = token * key_width;
            let value_row = token * value_width;
            update_gdn(
                &qn[key_row..key_row + key_width],
                &kn[key_row..key_row + key_width],
                &v[value_row..value_row + value_width],
                &projections.beta[row..row + step_width],
                &projections.alpha[row..row + step_width],
                &weights.a,
                &weights.dt,
                &mut matrices,
                &mut read[value_row..value_row + value_width],
                dims,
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
    gate_read_with(
        &mut read,
        &projections.gate,
        &weights.norm,
        tokens,
        dims.value_heads,
        dims.value_head_dim,
        geometry.eps,
    );
    let out = projection.run(&read, &weights.out, tokens, value_width, hidden)?;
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

/// Twin of [`gdn_decode_device`] with an explicit key/value head layout.
pub fn gdn_decode_device_dims(
    state: &mut Qwen35GdnState,
    x: &[f32],
    valid: bool,
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    dims: GdnDims,
    ops: &DecoderOps<'_>,
    cancel: &RequestCancel,
) -> Result<Vec<f32>, VkError> {
    gdn_decode_dims(state, x, valid, geometry, weights, &dims, ops, cancel)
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
    gdn_decode_dims(
        state,
        x,
        valid,
        geometry,
        weights,
        &GdnDims::from_geometry(geometry),
        projection,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn gdn_decode_dims(
    state: &mut Qwen35GdnState,
    x: &[f32],
    valid: bool,
    geometry: &Qwen35Geometry,
    weights: &Qwen35GdnWeights,
    dims: &GdnDims,
    projection: &DecoderOps<'_>,
    cancel: &RequestCancel,
) -> Result<Vec<f32>, VkError> {
    check_cancel(cancel).map_err(state_error)?;
    geometry.validate()?;
    dims.validate()?;
    state.validate_dims(geometry, dims)?;
    let hidden = geometry.hidden;
    let channels = gdn_channels(dims)?;
    let key_width = dims.key_width()?;
    let value_width = dims.value_width()?;
    let keep = geometry.gdn_kernel - 1;
    if state.tokens() > geometry.max_tokens {
        return Err(invalid("tokens", "state exceeds max_tokens"));
    }
    if state.tokens() == geometry.max_tokens {
        return Err(invalid("tokens", "outside 1..=max_tokens"));
    }
    require_len(x.len(), hidden, "x")?;
    require_finite(x, "x")?;
    validate_gdn_weights(geometry, dims, weights)?;
    let projections = project_gdn(x, 1, geometry, weights, dims, projection)?;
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
    let mut q = vec![0.0; key_width];
    let mut k = vec![0.0; key_width];
    let mut v = vec![0.0; value_width];
    q.copy_from_slice(&conv[..key_width]);
    k.copy_from_slice(&conv[key_width..2 * key_width]);
    v.copy_from_slice(&conv[2 * key_width..]);
    let mut qn = vec![0.0; key_width];
    let mut kn = vec![0.0; key_width];
    l2_heads(&q, &mut qn, 1, dims.key_heads, dims.key_head_dim, "query")?;
    l2_heads(&k, &mut kn, 1, dims.key_heads, dims.key_head_dim, "key")?;

    let matrix_len = dims.matrix_len()?;
    let mut matrices = views.matrices.to_vec();
    let mut read = vec![0.0; value_width];
    if let Some(gpu) = projection.gdn_scan {
        if !dims.scan_supported() {
            return Err(invalid("dims", "scan requires equal key/value heads"));
        }
        let (decay, step) = gdn_scan_scalars(
            &projections.alpha,
            &projections.beta,
            &weights.a,
            &weights.dt,
            1,
            dims.value_heads,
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
            dims.value_heads,
            dims.value_head_dim,
        )?;
        read.copy_from_slice(&gpu_read);
        for (head, matrix) in matrices.iter_mut().enumerate() {
            let base = dims.value_heads * matrix_len + head * matrix_len;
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
            dims,
        );
    }
    gate_read_with(
        &mut read,
        &projections.gate,
        &weights.norm,
        1,
        dims.value_heads,
        dims.value_head_dim,
        geometry.eps,
    );
    let out = projection.run(&read, &weights.out, 1, value_width, hidden)?;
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
    let kv_dim = geometry.kv_width();
    let doubled = kv_dim
        .checked_mul(2)
        .ok_or_else(|| invalid("kv_dim", "projection width overflow"))?;
    geometry
        .q_width()
        .checked_add(doubled)
        .ok_or_else(|| invalid("q_width", "projection width overflow"))
}

fn validate_attention_weights(
    geometry: &Qwen35Geometry,
    weights: &Qwen35AttentionWeights,
) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let proj_width = attention_proj_width(geometry)?;
    require_len(weights.qkv.len(), area(hidden, proj_width, "qkv")?, "qkv")?;
    require_len(
        weights.gate.len(),
        area(hidden, geometry.q_width(), "gate")?,
        "gate",
    )?;
    require_len(weights.q_norm.len(), geometry.head_dim, "q_norm")?;
    require_len(weights.k_norm.len(), geometry.head_dim, "k_norm")?;
    require_len(
        weights.out.len(),
        area(geometry.q_width(), hidden, "out")?,
        "out",
    )?;
    for (name, values) in [("q_norm", &weights.q_norm), ("k_norm", &weights.k_norm)] {
        require_finite(values, name)?;
    }
    for (name, values) in [
        ("qkv", &weights.qkv),
        ("gate", &weights.gate),
        ("out", &weights.out),
    ] {
        values.require_finite(name)?;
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
    let q_width = geometry.q_width();
    let kv_dim = geometry.kv_width();
    let proj_width = attention_proj_width(geometry)?;
    let qkv = projection.run(x, &weights.qkv, tokens, hidden, proj_width)?;
    let mut q = vec![0.0; tokens * q_width];
    let mut k = vec![0.0; tokens * kv_dim];
    let mut v = vec![0.0; tokens * kv_dim];
    for token in 0..tokens {
        let base = token * proj_width;
        q[token * q_width..(token + 1) * q_width].copy_from_slice(&qkv[base..base + q_width]);
        k[token * kv_dim..(token + 1) * kv_dim]
            .copy_from_slice(&qkv[base + q_width..base + q_width + kv_dim]);
        v[token * kv_dim..(token + 1) * kv_dim]
            .copy_from_slice(&qkv[base + q_width + kv_dim..base + proj_width]);
    }
    let gate = projection.run(x, &weights.gate, tokens, hidden, q_width)?;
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
    let q_width = geometry.q_width();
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
        let offset = token * q_width;
        let kv_offset = token * kv_dim;
        rope_with(
            &qn[offset..offset + q_width],
            &mut qr[offset..offset + q_width],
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
    let q_width = geometry.q_width();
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
    let mut attended = vec![0.0; tokens * q_width];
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
    let out = projection.run(&attended, &weights.out, tokens, q_width, hidden)?;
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
    pub gate_up: ProjectionWeight,
    /// Down projection, `[ffn_width, hidden]`.
    pub down: ProjectionWeight,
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
    pub output_head: Option<ProjectionWeight>,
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
        layer.gate_up.require_finite(&format!("{tag}.gate_up"))?;
        layer.down.require_finite(&format!("{tag}.down"))?;
        if let Some(gdn) = &layer.gdn {
            validate_gdn_weights(geometry, &GdnDims::from_geometry(geometry), gdn)?;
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
#[path = "qwen35/kv_dtype_quality.rs"]
mod kv_dtype_quality;
#[cfg(test)]
#[path = "qwen35/tests.rs"]
mod tests;
