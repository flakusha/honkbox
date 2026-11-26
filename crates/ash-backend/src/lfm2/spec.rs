//! Strict synthetic admission for dense `general.architecture=lfm2` text.
//!
//! Host metadata only. This file reads no GGUF, leases no device and admits
//! f32 synthetic fixtures exclusively; the shared reader/dequant tickets own
//! every real quant and dtype. Every refusal names the offending field before
//! any schedule, state or weight work is done.

use crate::VkError;

pub const ARCHITECTURE: &str = "lfm2";
pub const LAYER_COUNT: usize = 16;
pub const CONV_LAYERS: usize = 10;
pub const GQA_LAYERS: usize = 6;
pub const WIDTH: usize = 1024;
pub const Q_WIDTH: usize = 1024;
pub const K_WIDTH: usize = 512;
pub const V_WIDTH: usize = 512;
pub const FFN_WIDTH: usize = 4608;
pub const Q_HEADS: usize = 16;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 64;
pub const RMS_EPS: f32 = 1e-5;
pub const ROPE_BASE: f32 = 1e6;
pub const L_CACHE: usize = 3;
pub const CONV_STATE_TOKENS: usize = L_CACHE - 1;
pub const CONV_KERNEL: usize = L_CACHE;
pub const VOCAB_SIZE: usize = 65_536;
pub const BOS: u32 = 1;
pub const EOS: u32 = 7;
/// The local header/card context conflict stays unresolved; cap this proof.
pub const MAX_CONTEXT: usize = 8_192;
pub const ADMITTED_DTYPE: &str = "f32";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Conv,
    Gqa,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    pub layers: Vec<LayerKind>,
    pub conv_indices: Vec<usize>,
    pub gqa_indices: Vec<usize>,
}

/// Operator-declared metadata. The shared reader supplies the per-layer order
/// from `head_count_kv`; L1 checks the verified counts and geometry only.
// ponytail: bool flags mirror GGUF fields; changing the struct shape would be an API change.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct Lfm2Metadata<'a> {
    pub architecture: &'a str,
    pub layer_kinds: &'a [LayerKind],
    pub width: usize,
    pub q_width: usize,
    pub k_width: usize,
    pub v_width: usize,
    pub ffn_width: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_base: f32,
    pub l_cache: usize,
    pub vocab_size: usize,
    pub bos: u32,
    pub eos: u32,
    pub context_length: usize,
    pub dtype: &'a str,
    pub moe: bool,
    pub decision_heads: usize,
    pub colbert: bool,
    pub sliding_window: bool,
    pub causal: bool,
    pub token_embd_norm: bool,
}

fn named(field: &str, detail: impl std::fmt::Display) -> VkError {
    VkError::Device(format!("lfm2 admission: {field} {detail}"))
}

fn expect_usize(field: &str, got: usize, want: usize) -> Result<(), VkError> {
    if got == want {
        Ok(())
    } else {
        Err(named(field, format!("{got} must be {want}")))
    }
}

impl Lfm2Metadata<'_> {
    /// Fail closed with the first named mismatch; returns the layer schedule.
    pub fn admit(&self) -> Result<Schedule, VkError> {
        if self.architecture != ARCHITECTURE {
            return Err(named(
                "general.architecture",
                format!("{:?} is unsupported", self.architecture),
            ));
        }
        if self.moe {
            return Err(named("moe", "is unsupported"));
        }
        if self.decision_heads != 0 {
            return Err(named(
                "decision_head",
                format!("count {} is unsupported", self.decision_heads),
            ));
        }
        if self.colbert {
            return Err(named("colbert", "is unsupported"));
        }
        if self.sliding_window {
            return Err(named("sliding_window", "is unsupported"));
        }
        if !self.causal {
            return Err(named("causal_attn", "must be true"));
        }
        if self.dtype != ADMITTED_DTYPE {
            return Err(named("dtype", format!("{:?} is unsupported", self.dtype)));
        }
        expect_usize("block_count", self.layer_kinds.len(), LAYER_COUNT)?;
        expect_usize("width", self.width, WIDTH)?;
        expect_usize("q_width", self.q_width, Q_WIDTH)?;
        expect_usize("k_width", self.k_width, K_WIDTH)?;
        expect_usize("v_width", self.v_width, V_WIDTH)?;
        expect_usize("ffn_width", self.ffn_width, FFN_WIDTH)?;
        expect_usize("head_count", self.q_heads, Q_HEADS)?;
        expect_usize("head_count_kv", self.kv_heads, KV_HEADS)?;
        expect_usize("head_dim", self.head_dim, HEAD_DIM)?;
        expect_usize("shortconv.l_cache", self.l_cache, L_CACHE)?;
        expect_usize("vocab_size", self.vocab_size, VOCAB_SIZE)?;
        if self.bos != BOS {
            return Err(named("bos_token_id", format!("{} must be {BOS}", self.bos)));
        }
        if self.eos != EOS {
            return Err(named("eos_token_id", format!("{} must be {EOS}", self.eos)));
        }
        if self.rms_eps != RMS_EPS {
            return Err(named(
                "layer_norm_rms_epsilon",
                format!("{} must be {RMS_EPS}", self.rms_eps),
            ));
        }
        if self.rope_base != ROPE_BASE {
            return Err(named(
                "rope.freq_base",
                format!("{} must be {ROPE_BASE}", self.rope_base),
            ));
        }
        if !self.token_embd_norm {
            return Err(named("token_embd_norm", "is required"));
        }
        if self.context_length > MAX_CONTEXT {
            return Err(named(
                "context_length",
                format!("{} exceeds {MAX_CONTEXT}", self.context_length),
            ));
        }

        let mut conv_indices = Vec::new();
        let mut gqa_indices = Vec::new();
        for (index, kind) in self.layer_kinds.iter().enumerate() {
            match kind {
                LayerKind::Conv => conv_indices.push(index),
                LayerKind::Gqa => gqa_indices.push(index),
            }
        }
        expect_usize("conv_layers", conv_indices.len(), CONV_LAYERS)?;
        expect_usize("gqa_layers", gqa_indices.len(), GQA_LAYERS)?;
        Ok(Schedule {
            layers: self.layer_kinds.to_vec(),
            conv_indices,
            gqa_indices,
        })
    }
}

pub const REQUIRED_GLOBAL_TENSORS: [&str; 3] = ["token_embd", "output_norm", "token_embd_norm"];
pub const FORBIDDEN_TENSOR_MARKERS: [&str; 6] =
    ["expert", "exps", "decision", "dense_2_out", "cls", "mmproj"];

/// Names supplied by the shared reader, canonicalised without `.weight`.
pub fn admit_tensors(names: &[&str]) -> Result<(), VkError> {
    for name in names {
        if FORBIDDEN_TENSOR_MARKERS
            .iter()
            .any(|marker| name.contains(marker))
        {
            return Err(named("tensor", format!("{name:?} is unsupported")));
        }
    }
    for required in REQUIRED_GLOBAL_TENSORS {
        if !names.contains(&required) {
            return Err(named("tensor", format!("{required:?} is required")));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "spec/tests.rs"]
mod tests;
