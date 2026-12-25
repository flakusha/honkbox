//! I-A0 mixed-quant reader admission for real `Inkling-2-Mini` GGUFs.
//!
//! Reuses [`crate::inkling2`] for the text-only Mini identity and the
//! 48-visit loop schedule. Accepts only mixed F32 / `Q8_0` / BF16 / `NVFP4`
//! payloads supported by [`crate::checkpoint::decode_gguf_tensor`]; every other
//! architecture, variant, geometry or dtype is refused by name via
//! [`LlmError::Load`]. No weights are materialized here.

use crate::checkpoint::{GgufMap, GgufTensor, GgufValue};
use crate::inkling2::{self, CORE_END, CORE_PASSES, CORE_START, GLOBAL_LAYERS, LAYER_COUNT};
use honkbox_llm_worker::LlmError;
use std::path::Path;

/// Architecture admitted by this loader.
pub const ARCHITECTURE: &str = "inkling2_loop";
/// Exact `general.name` of the admitted text-only Mini checkpoint.
pub const MINI_NAME: &str = "Inkling-2-Mini";
/// Pinned primary GGUF sha256 (`.tmp/intercom/FIXED-step1-i-l1-mini-2026-12-25.md:15`).
pub const MINI_SHA256: &str = "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3";
/// Pinned primary GGUF byte length.
pub const MINI_BYTES: u64 = 17_629_760_736;
/// Resident KV budget cap; the header declares 1_048_576, the session caps
/// state to keep per-request `StateBytes` bounded.
pub const MAX_CONTEXT_TOKENS: usize = 65_536;

/// ggml dtype IDs admitted for `inkling2_loop` weights.
pub const ADMITTED_DTYPES: [u32; 4] = [
    0,  // F32
    8,  // Q8_0
    30, // BF16
    40, // NVFP4
];

/// Metadata-derived geometry of one admitted `inkling2_loop` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometry {
    pub hidden: usize,
    pub ffn: usize,
    pub expert_ffn: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub gate_rank: usize,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub context: usize,
    pub eps: f32,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_varying: usize,
    pub sliding_window: usize,
    pub global_layers: [usize; 4],
    pub route_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,
    pub shortconv_l_cache: usize,
    pub attn_res_block_size: usize,
}

impl Geometry {
    /// Number of query channels per layer.
    #[must_use]
    pub fn q_dim(&self) -> usize {
        self.q_heads * self.head_dim
    }

    /// Number of KV channels per layer.
    #[must_use]
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Derived 48-visit schedule (shared core weights, distinct state slots).
    pub fn schedule(&self) -> Result<inkling2::Schedule, LlmError> {
        inkling2::schedule(self.layers, &self.global_layers, self.loop_count).map_err(|error| {
            LlmError::Load(format!("ash-llm inkling2_loop: schedule refused: {error}"))
        })
    }
}

fn load_error(path: &Path, detail: impl std::fmt::Display) -> LlmError {
    LlmError::Load(format!("ash-llm {}: {detail}", path.display()))
}

fn variant_of_name(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if name == MINI_NAME {
        ""
    } else if lower.contains("uncensored") || lower.contains("heretic") {
        "uncensored"
    } else if lower.contains("dspark") || lower.contains("dflash") {
        "dspark"
    } else if lower.contains("nano") {
        "small"
    } else {
        "unknown"
    }
}

fn string(map: &GgufMap, path: &Path, key: &str) -> Result<String, LlmError> {
    match map.get_metadata(key) {
        Some(GgufValue::String(value)) => Ok(value.clone()),
        Some(_) => Err(load_error(
            path,
            format!("metadata '{key}' must be a string"),
        )),
        None => Err(load_error(path, format!("metadata '{key}' missing"))),
    }
}

fn uint(map: &GgufMap, path: &Path, field: &str) -> Result<usize, LlmError> {
    let key = format!("{ARCHITECTURE}.{field}");
    match map.get_metadata(&key) {
        Some(GgufValue::Uint32(value)) => Ok(*value as usize),
        Some(GgufValue::Uint64(value)) => usize::try_from(*value)
            .map_err(|_| load_error(path, format!("metadata '{key}' exceeds usize"))),
        Some(GgufValue::Int32(value)) => usize::try_from(*value)
            .map_err(|_| load_error(path, format!("metadata '{key}' must be non-negative"))),
        Some(GgufValue::Int64(value)) => usize::try_from(*value)
            .map_err(|_| load_error(path, format!("metadata '{key}' must be non-negative"))),
        Some(GgufValue::Bool(flag)) => Ok(usize::from(*flag)),
        Some(_) => Err(load_error(
            path,
            format!("metadata '{key}' must be an integer or bool"),
        )),
        None => Err(load_error(path, format!("metadata '{key}' missing"))),
    }
}

fn float(map: &GgufMap, path: &Path, field: &str) -> Result<f32, LlmError> {
    let key = format!("{ARCHITECTURE}.{field}");
    match map.get_metadata(&key) {
        Some(GgufValue::Float32(value)) => Ok(*value),
        Some(_) => Err(load_error(
            path,
            format!("metadata '{key}' must be a float32"),
        )),
        None => Err(load_error(path, format!("metadata '{key}' missing"))),
    }
}

fn u32_array(map: &GgufMap, path: &Path, field: &str) -> Result<Vec<u32>, LlmError> {
    let key = format!("{ARCHITECTURE}.{field}");
    let Some(GgufValue::Array {
        elem_type:
            crate::checkpoint::GgufType::Uint32
            | crate::checkpoint::GgufType::Int32
            | crate::checkpoint::GgufType::Bool,
        ..
    }) = map.get_metadata(&key)
    else {
        return Err(load_error(
            path,
            format!("metadata '{key}' must be a uint32, int32 or bool array"),
        ));
    };
    let values = map
        .read_array(path, &key)
        .map_err(|error| load_error(path, format!("metadata '{key}' read failed: {error}")))?
        .ok_or_else(|| load_error(path, format!("metadata '{key}' missing")))?;
    values
        .into_iter()
        .map(|value| match value {
            GgufValue::Uint32(number) => Ok(number),
            GgufValue::Int32(number) => u32::try_from(number)
                .map_err(|_| load_error(path, format!("metadata '{key}' holds a negative int32"))),
            GgufValue::Bool(flag) => Ok(u32::from(flag)),
            _ => Err(load_error(
                path,
                format!("metadata '{key}' holds an unsupported element"),
            )),
        })
        .collect()
}

fn expect_shape(path: &Path, tensor: &GgufTensor, shape: &[usize]) -> Result<(), LlmError> {
    if tensor.shape == shape {
        Ok(())
    } else {
        Err(load_error(
            path,
            format!(
                "tensor '{}' shape {:?} is not {shape:?}",
                tensor.name, tensor.shape
            ),
        ))
    }
}

fn require_tensor<'a>(
    map: &'a GgufMap,
    path: &Path,
    name: &str,
    shape: &[usize],
) -> Result<&'a GgufTensor, LlmError> {
    let tensor = map
        .get(name)
        .ok_or_else(|| load_error(path, format!("tensor '{name}' missing")))?;
    expect_shape(path, tensor, shape)?;
    Ok(tensor)
}

fn check_dtypes(map: &GgufMap, path: &Path) -> Result<(), LlmError> {
    for tensor in map.tensors().values() {
        if !ADMITTED_DTYPES.contains(&tensor.dtype) {
            return Err(load_error(
                path,
                format!(
                    "tensor '{}' dtype {} is unsupported for inkling2_loop (admitted: F32, Q8_0, BF16, NVFP4)",
                    tensor.name, tensor.dtype
                ),
            ));
        }
    }
    Ok(())
}

/// Admit the `inkling2_loop` identity, tokenizer, schedule, geometry and all
/// mixed-quant tensor shapes. Derives dimensions from metadata so both the real
/// Mini checkpoint and synthetic tiny-geometry test bundles take this path.
///
/// # Errors
///
/// [`LlmError::Load`] naming the first refused architecture, variant, dtype,
/// metadata field or tensor shape.
#[allow(clippy::too_many_lines)] // flat, named rejection of each pinned Mini header field
pub fn admit(map: &GgufMap, path: &Path) -> Result<Geometry, LlmError> {
    if map.architecture() != ARCHITECTURE {
        return Err(load_error(
            path,
            format!(
                "architecture '{}' is not '{ARCHITECTURE}'",
                map.architecture()
            ),
        ));
    }
    let name = string(map, path, "general.name")?;
    inkling2::admit("text", variant_of_name(&name))
        .map_err(|error| load_error(path, format!("general.name '{name}': {error}")))?;
    let tokenizer_model = string(map, path, "tokenizer.ggml.model")?;
    if tokenizer_model != "gpt2" {
        return Err(load_error(
            path,
            format!("tokenizer.ggml.model '{tokenizer_model}' is not 'gpt2'"),
        ));
    }
    let tokenizer_pre = string(map, path, "tokenizer.ggml.pre")?;
    if tokenizer_pre != "inkling2" {
        return Err(load_error(
            path,
            format!("tokenizer.ggml.pre '{tokenizer_pre}' is not 'inkling2'"),
        ));
    }
    check_dtypes(map, path)?;

    let layers = uint(map, path, "block_count")?;
    let q_heads_array = u32_array(map, path, "attention.head_count")?;
    let kv_heads_array = u32_array(map, path, "attention.head_count_kv")?;
    let pattern = u32_array(map, path, "attention.sliding_window_pattern")?;
    if q_heads_array.len() != layers || kv_heads_array.len() != layers || pattern.len() != layers {
        return Err(load_error(
            path,
            format!(
                "per-layer arrays must have {layers} entries (got q={}, kv={}, pattern={})",
                q_heads_array.len(),
                kv_heads_array.len(),
                pattern.len()
            ),
        ));
    }
    let uniform = |values: &[u32], field: &str| -> Result<usize, LlmError> {
        let first = values[0];
        if values.iter().any(|&value| value != first) {
            return Err(load_error(
                path,
                format!("{field} varies per layer; only uniform Mini heads are admitted"),
            ));
        }
        usize::try_from(first).map_err(|_| load_error(path, format!("{field} exceeds usize")))
    };
    let q_heads = uniform(&q_heads_array, "attention.head_count")?;
    let kv_heads = uniform(&kv_heads_array, "attention.head_count_kv")?;
    if q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(load_error(
            path,
            format!("attention heads q={q_heads}, kv={kv_heads} are invalid"),
        ));
    }
    let mut globals = Vec::new();
    for (layer, &flag) in pattern.iter().enumerate() {
        if flag == 0 {
            globals.push(layer);
        } else if flag != 1 {
            return Err(load_error(
                path,
                format!("attention.sliding_window_pattern[{layer}] is {flag}, not 0 or 1"),
            ));
        }
    }
    let global_layers: [usize; 4] = globals.as_slice().try_into().map_err(|_| {
        load_error(
            path,
            format!("global attention layers {globals:?} must be {GLOBAL_LAYERS:?}"),
        )
    })?;
    if global_layers != GLOBAL_LAYERS {
        return Err(load_error(
            path,
            format!("global attention layers {global_layers:?} must be {GLOBAL_LAYERS:?}"),
        ));
    }
    let loop_start = uint(map, path, "loop.start")?;
    let loop_end = uint(map, path, "loop.end")?;
    let loop_count = uint(map, path, "loop.count")?;
    if (loop_start, loop_end, loop_count) != (CORE_START, CORE_END, CORE_PASSES) {
        return Err(load_error(
            path,
            format!(
                "loop region ({loop_start}..{loop_end}, {loop_count} passes) must be ({CORE_START}..{CORE_END}, {CORE_PASSES} passes)"
            ),
        ));
    }
    let loop_varying = uint(map, path, "loop.varying")?;
    if loop_varying != 0 {
        return Err(load_error(
            path,
            format!("loop.varying={loop_varying} is unsupported (Mini text only)"),
        ));
    }
    let hidden = uint(map, path, "embedding_length")?;
    let ffn = uint(map, path, "feed_forward_length")?;
    let expert_ffn = uint(map, path, "expert_feed_forward_length")?;
    let head_dim = uint(map, path, "attention.key_length")?;
    let value_dim = uint(map, path, "attention.value_length")?;
    if head_dim == 0 || head_dim != value_dim {
        return Err(load_error(
            path,
            format!("key/value head dim {head_dim}/{value_dim} must be equal and non-zero"),
        ));
    }
    let experts = uint(map, path, "expert_count")?;
    let experts_used = uint(map, path, "expert_used_count")?;
    if experts == 0 || experts_used == 0 || experts_used > experts {
        return Err(load_error(
            path,
            format!("expert_count={experts}, expert_used_count={experts_used} are invalid"),
        ));
    }
    let vocab = uint(map, path, "vocab_size")?;
    let vocab_unpadded = uint(map, path, "vocab_size_unpadded")?;
    if vocab == 0 || vocab_unpadded == 0 || vocab_unpadded > vocab {
        return Err(load_error(
            path,
            format!("vocab_size={vocab}, vocab_size_unpadded={vocab_unpadded} are invalid"),
        ));
    }
    let geometry = Geometry {
        hidden,
        ffn,
        expert_ffn,
        q_heads,
        kv_heads,
        head_dim,
        layers,
        experts,
        experts_used,
        gate_rank: uint(map, path, "loop.gate_rank")?,
        vocab,
        vocab_unpadded,
        context: uint(map, path, "context_length")?.min(MAX_CONTEXT_TOKENS),
        eps: float(map, path, "attention.layer_norm_rms_epsilon")?,
        loop_start,
        loop_end,
        loop_count,
        loop_varying,
        sliding_window: uint(map, path, "attention.sliding_window")?,
        global_layers,
        route_scale: float(map, path, "expert_weights_scale")?,
        situ_beta: float(map, path, "activation.situ_beta")?,
        situ_linear_beta: float(map, path, "activation.situ_linear_beta")?,
        final_logit_softcapping: float(map, path, "final_logit_softcapping")?,
        shortconv_l_cache: uint(map, path, "shortconv.l_cache")?,
        attn_res_block_size: uint(map, path, "attn_res.block_size")?,
    };
    geometry.schedule()?;

    require_tensor(map, path, "token_embd.weight", &[hidden, vocab])?;
    require_tensor(map, path, "output.weight", &[hidden, vocab])?;
    require_tensor(map, path, "output_norm.weight", &[hidden])?;
    require_tensor(map, path, "token_embd_norm.weight", &[hidden])?;
    require_tensor(map, path, "output_res_query.weight", &[hidden])?;
    let q_dim = geometry.q_dim();
    let kv_dim = geometry.kv_dim();
    for layer in 0..layers {
        let blk = |role: &str| format!("blk.{layer}.{role}");
        require_tensor(map, path, &blk("attn_q.weight"), &[hidden, q_dim])?;
        require_tensor(map, path, &blk("attn_k.weight"), &[hidden, kv_dim])?;
        require_tensor(map, path, &blk("attn_v.weight"), &[hidden, kv_dim])?;
        require_tensor(map, path, &blk("attn_gate.weight"), &[hidden, q_dim])?;
        require_tensor(map, path, &blk("attn_output.weight"), &[q_dim, hidden])?;
        require_tensor(map, path, &blk("attn_sink_proj.weight"), &[hidden, q_heads])?;
        require_tensor(map, path, &blk("attn_q_clip.weight"), &[head_dim, q_heads])?;
        require_tensor(map, path, &blk("ffn_norm.weight"), &[hidden])?;
        require_tensor(map, path, &blk("ffn_gate_inp.weight"), &[hidden, experts])?;
        require_tensor(map, path, &blk("exp_probs_b.bias"), &[experts])?;
        require_tensor(
            map,
            path,
            &blk("ffn_gate_up_exps.weight"),
            &[2 * expert_ffn, hidden, experts],
        )?;
        require_tensor(
            map,
            path,
            &blk("ffn_down_exps.weight"),
            &[expert_ffn, hidden, experts],
        )?;
        if let Some(norm) = map.get(&blk("attn_norm.weight")) {
            expect_shape(path, norm, &[hidden])?;
        }
    }
    Ok(geometry)
}

/// Exact real Mini geometry check on top of [`admit`].
///
/// Refuses synthetic or non-Mini dimensions by name before any load; the
/// synthetic tiny-geometry test bundles go through [`admit`] instead.
///
/// # Errors
///
/// [`LlmError::Load`] naming the first mismatched Mini constant.
pub fn admit_mini(map: &GgufMap, path: &Path) -> Result<Geometry, LlmError> {
    let geometry = admit(map, path)?;
    let expected = [
        ("block_count", geometry.layers, LAYER_COUNT),
        ("embedding_length", geometry.hidden, 2304),
        ("feed_forward_length", geometry.ffn, 1152),
        ("expert_feed_forward_length", geometry.expert_ffn, 1152),
        ("attention.head_count", geometry.q_heads, inkling2::Q_HEADS),
        (
            "attention.head_count_kv",
            geometry.kv_heads,
            inkling2::KV_HEADS,
        ),
        (
            "attention.key_length",
            geometry.head_dim,
            inkling2::HEAD_DIM,
        ),
        ("expert_count", geometry.experts, 128),
        ("expert_used_count", geometry.experts_used, 8),
        ("loop.gate_rank", geometry.gate_rank, 64),
        ("vocab_size", geometry.vocab, 201_024),
        ("vocab_size_unpadded", geometry.vocab_unpadded, 200_058),
        (
            "attention.sliding_window",
            geometry.sliding_window,
            inkling2::LOCAL_WINDOW,
        ),
        ("shortconv.l_cache", geometry.shortconv_l_cache, 4),
        ("attn_res.block_size", geometry.attn_res_block_size, 6),
    ];
    for (field, got, want) in expected {
        if got != want {
            return Err(load_error(
                path,
                format!("inkling2_loop Mini '{field}'={got} must be {want}"),
            ));
        }
    }
    let context = uint(map, path, "context_length")?;
    if context != 1_048_576 {
        return Err(load_error(
            path,
            format!("inkling2_loop Mini 'context_length'={context} must be 1048576"),
        ));
    }
    let optional = [
        ("expert_weights_scale", geometry.route_scale, 8.0_f32),
        ("activation.situ_beta", geometry.situ_beta, 4.0_f32),
        (
            "activation.situ_linear_beta",
            geometry.situ_linear_beta,
            25.0_f32,
        ),
        (
            "final_logit_softcapping",
            geometry.final_logit_softcapping,
            30.0_f32,
        ),
    ];
    for (field, got, want) in optional {
        if (got - want).abs() > f32::EPSILON * want.abs().max(1.0) {
            return Err(load_error(
                path,
                format!("inkling2_loop Mini '{field}'={got} must be {want}"),
            ));
        }
    }
    Ok(geometry)
}

/// Optional metadata field, used by tests to assert the real header's tags.
#[must_use]
pub fn metadata_u32(map: &GgufMap, key: &str) -> Option<u32> {
    match map.get_metadata(key) {
        Some(GgufValue::Uint32(value)) => Some(*value),
        _ => None,
    }
}

/// Optional metadata string, used by tests to assert tokenizer tags.
#[must_use]
pub fn metadata_str<'a>(map: &'a GgufMap, key: &str) -> Option<&'a str> {
    match map.get_metadata(key) {
        Some(GgufValue::String(value)) => Some(value.as_str()),
        _ => None,
    }
}
