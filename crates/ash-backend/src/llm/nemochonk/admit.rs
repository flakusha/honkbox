//! Dtype-keyed reader admission for real `nemochonk` GGUF checkpoints.
//!
//! Geometry comes from the 30 `nemochonk.*` header keys and the per-layer
//! `attention.head_count_kv` / `feed_forward_length` /
//! `expert_feed_forward_length` arrays. Every tensor in the file is checked
//! against an exact dtype whitelist and expected shape; any unknown tensor,
//! dtype, geometry variant or tokenizer tag is refused by name via
//! [`LlmError::Load`]. No weights are materialized here.

// Model dimensions are bounded by admission; upstream GDP math uses d/v/r/k/h.
#![allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
use crate::checkpoint::{GgufMap, GgufTensor, GgufType, GgufValue};
use honkbox_llm_worker::LlmError;
use std::collections::HashSet;
use std::path::Path;

/// Architecture admitted by this loader.
pub const ARCHITECTURE: &str = "nemochonk";
/// `tokenizer.ggml.model` tag of the admitted tokenizer.
pub const TOKENIZER_MODEL: &str = "gpt2";
/// `tokenizer.ggml.pre` tag of the admitted tokenizer.
pub const TOKENIZER_PRE: &str = "tekken-num3";
/// Resident KV budget cap; the header declares 1_048_576, and the session
/// caps state to keep per-request `StateBytes` bounded. At this cap the
/// upstream lightning indexer is bypassed (`n_kv <= indexer_top_k`).
pub const MAX_CONTEXT_TOKENS: usize = 2048;

/// ggml dtype IDs admitted for `nemochonk` weights.
///
/// `mxfp4` (39), `nvfp4` (40), FP8 and all other dtypes are refused.
pub const ADMITTED_DTYPES: [u32; 6] = [
    0,  // F32
    1,  // F16
    11, // Q3_K
    12, // Q4_K
    13, // Q5_K
    14, // Q6_K
];

/// FFN role of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnRole {
    None,
    Dense(usize),
    Moe(usize),
}

/// Attention and FFN role of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerRole {
    /// True for a GDP/Mamba2 recurrent layer; false for MQA + lightning indexer.
    pub recurrent: bool,
    pub ffn: FfnRole,
}

/// Metadata-derived geometry of one admitted `nemochonk` checkpoint.
#[derive(Debug, Clone)]
pub struct Geometry {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub context: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_k: usize,
    pub head_v: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ffn: usize,
    pub moe_latent: usize,
    pub hc_count: usize,
    pub norm_rms_eps: f32,
    pub norm_eps: f32,
    pub ssm_conv_kernel: usize,
    pub ssm_group_count: usize,
    pub ssm_state_size: usize,
    pub ssm_householder_count: usize,
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub router_bias_on_logits: bool,
    pub relu_clamp: f32,
    pub roles: Vec<LayerRole>,
}

impl Geometry {
    /// GDP query/key head width (`ssm_state_size * ssm_group_count`).
    #[must_use]
    pub fn gdp_d(&self) -> usize {
        self.ssm_state_size * self.ssm_group_count
    }

    /// GDP value width (`ssm_inner_size`).
    #[must_use]
    pub fn gdp_v(&self) -> usize {
        self.ssm_group_count * 64
    }

    /// Depthwise conv1d channel count of a GDP layer (`d + r * (d + v)`).
    #[must_use]
    pub fn gdp_channels(&self) -> usize {
        let d = self.gdp_d();
        let v = self.gdp_v();
        d + self.ssm_householder_count * (d + v)
    }
}

fn load_error(path: &Path, detail: impl std::fmt::Display) -> LlmError {
    LlmError::Load(format!("ash-llm {}: {detail}", path.display()))
}

fn general_string(map: &GgufMap, path: &Path, key: &str) -> Result<String, LlmError> {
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
        Some(GgufValue::Bool(flag)) => Ok(usize::from(*flag)),
        Some(_) => Err(load_error(
            path,
            format!("metadata '{key}' must be an unsigned integer"),
        )),
        None => Err(load_error(path, format!("metadata '{key}' missing"))),
    }
}

fn float(map: &GgufMap, path: &Path, field: &str) -> Result<f32, LlmError> {
    let key = format!("{ARCHITECTURE}.{field}");
    match map.get_metadata(&key) {
        Some(GgufValue::Float32(value)) => Ok(*value),
        Some(GgufValue::Float64(value)) => Ok(*value as f32),
        Some(_) => Err(load_error(
            path,
            format!("metadata '{key}' must be a float"),
        )),
        None => Err(load_error(path, format!("metadata '{key}' missing"))),
    }
}

fn u32_array(map: &GgufMap, path: &Path, field: &str) -> Result<Vec<u32>, LlmError> {
    let key = format!("{ARCHITECTURE}.{field}");
    let Some(GgufValue::Array {
        elem_type: GgufType::Uint32 | GgufType::Int32,
        ..
    }) = map.get_metadata(&key)
    else {
        return Err(load_error(
            path,
            format!("metadata '{key}' must be a uint32 or int32 array"),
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
            _ => Err(load_error(
                path,
                format!("metadata '{key}' holds an unsupported element"),
            )),
        })
        .collect()
}

fn check_dtypes(map: &GgufMap, path: &Path) -> Result<(), LlmError> {
    for tensor in map.tensors().values() {
        if !ADMITTED_DTYPES.contains(&tensor.dtype) {
            return Err(load_error(
                path,
                format!(
                    "tensor '{}' dtype {} is unsupported for nemochonk (admitted: F32, F16, Q3_K, Q4_K, Q5_K, Q6_K)",
                    tensor.name, tensor.dtype
                ),
            ));
        }
    }
    Ok(())
}

fn require(
    map: &GgufMap,
    path: &Path,
    name: &str,
    shape: &[usize],
    names: &mut HashSet<String>,
) -> Result<(), LlmError> {
    let Some(tensor) = map.get(name) else {
        return Err(load_error(path, format!("tensor '{name}' missing")));
    };
    if tensor.shape != shape {
        return Err(load_error(
            path,
            format!(
                "tensor '{}' shape {:?} is not {shape:?}",
                tensor.name, tensor.shape
            ),
        ));
    }
    names.insert(name.to_owned());
    Ok(())
}

fn check_tensor<'a>(map: &'a GgufMap, path: &Path, name: &str) -> Result<&'a GgufTensor, LlmError> {
    map.get(name)
        .ok_or_else(|| load_error(path, format!("tensor '{name}' missing")))
}

/// Admit the `nemochonk` identity, tokenizer tags, geometry and every tensor
/// shape. Derives dimensions from metadata so both the real checkpoint and
/// synthetic tiny-geometry test bundles take this path.
///
/// # Errors
///
/// [`LlmError::Load`] naming the first refused architecture, dtype, metadata
/// field or tensor shape.
#[allow(clippy::too_many_lines)] // flat, named rejection of each header field and tensor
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
    if general_string(map, path, "tokenizer.ggml.model")? != TOKENIZER_MODEL {
        return Err(load_error(
            path,
            format!("tokenizer.ggml.model must be '{TOKENIZER_MODEL}'"),
        ));
    }
    if general_string(map, path, "tokenizer.ggml.pre")? != TOKENIZER_PRE {
        return Err(load_error(
            path,
            format!("tokenizer.ggml.pre must be '{TOKENIZER_PRE}'"),
        ));
    }
    for key in [
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type",
    ] {
        if map.get_metadata(key).is_none() {
            return Err(load_error(path, format!("metadata '{key}' missing")));
        }
    }
    check_dtypes(map, path)?;

    let layers = uint(map, path, "block_count")?;
    let hidden = uint(map, path, "embedding_length")?;
    let vocab = uint(map, path, "vocab_size")?;
    let context = uint(map, path, "context_length")?;
    let q_heads = uint(map, path, "attention.head_count")?;
    let head_k = uint(map, path, "attention.key_length")?;
    let head_v = uint(map, path, "attention.value_length")?;
    let n_expert = uint(map, path, "expert_count")?;
    let n_expert_used = uint(map, path, "expert_used_count")?;
    let n_expert_shared = uint(map, path, "expert_shared_count")?;
    let moe_latent = uint(map, path, "moe_latent_size")?;
    let hc_count = uint(map, path, "hyper_connection.count")?;
    let ssm_conv_kernel = uint(map, path, "ssm.conv_kernel")?;
    let ssm_group_count = uint(map, path, "ssm.group_count")?;
    let ssm_state_size = uint(map, path, "ssm.state_size")?;
    let ssm_dt_rank = uint(map, path, "ssm.time_step_rank")?;
    let ssm_inner_size = uint(map, path, "ssm.inner_size")?;
    let indexer_head_count = uint(map, path, "attention.indexer.head_count")?;
    let indexer_key_length = uint(map, path, "attention.indexer.key_length")?;
    let indexer_top_k = uint(map, path, "attention.indexer.top_k")?;

    let norm_rms_eps = float(map, path, "attention.layer_norm_rms_epsilon")?;
    let norm_eps = float(map, path, "attention.layer_norm_epsilon")?;
    let expert_weights_scale = float(map, path, "expert_weights_scale")?;
    let expert_weights_norm = uint(map, path, "expert_weights_norm")? == 1;
    let expert_gating_func = uint(map, path, "expert_gating_func")?;
    let router_bias_space = general_string(map, path, "nemochonk.router_bias_space")?;
    let _rope_freq_base = float(map, path, "rope.freq_base")?;

    let kv_heads_per_layer = u32_array(map, path, "attention.head_count_kv")?;
    let dense_ffn = u32_array(map, path, "feed_forward_length")?;
    let expert_ffn_arr = u32_array(map, path, "expert_feed_forward_length")?;
    if kv_heads_per_layer.len() != layers
        || dense_ffn.len() != layers
        || expert_ffn_arr.len() != layers
    {
        return Err(load_error(
            path,
            format!(
                "per-layer arrays must have {layers} entries (got kv={}, ffn={}, ffn_exp={})",
                kv_heads_per_layer.len(),
                dense_ffn.len(),
                expert_ffn_arr.len()
            ),
        ));
    }
    if layers == 0 || hidden == 0 || vocab == 0 || q_heads == 0 || head_k == 0 || head_v == 0 {
        return Err(load_error(path, "invalid base NemoChonk dimensions"));
    }
    if head_k != head_v {
        return Err(load_error(
            path,
            format!("attention head dims k={head_k}, v={head_v} must match"),
        ));
    }
    if ssm_state_size != 128
        || ssm_dt_rank != ssm_group_count
        || ssm_group_count == 0
        || ssm_group_count > 256
        || ssm_inner_size != 64 * ssm_group_count
        || ssm_conv_kernel != 4
        || hc_count != 3
        || expert_gating_func != 2
        || n_expert_shared != 1
        || indexer_top_k == 0
        || indexer_key_length == 0
        || indexer_head_count == 0
        || n_expert == 0
        || n_expert_used == 0
        || n_expert_used > n_expert
        || moe_latent == 0
    {
        return Err(load_error(path, "unsupported NemoChonk configuration"));
    }
    if router_bias_space != "score" && router_bias_space != "logit" {
        return Err(load_error(
            path,
            format!("unsupported router_bias_space '{router_bias_space}'"),
        ));
    }

    let geometry = Geometry {
        hidden,
        vocab,
        layers,
        context,
        q_heads,
        kv_heads: 1,
        head_k,
        head_v,
        n_expert,
        n_expert_used,
        expert_ffn: *expert_ffn_arr
            .iter()
            .find(|&&value| value > 0)
            .ok_or_else(|| load_error(path, "expert_feed_forward_length has no positive entry"))?
            as usize,
        moe_latent,
        hc_count,
        norm_rms_eps,
        norm_eps,
        ssm_conv_kernel,
        ssm_group_count,
        ssm_state_size,
        ssm_householder_count: 3,
        indexer_head_count,
        indexer_key_length,
        indexer_top_k,
        expert_weights_scale,
        expert_weights_norm,
        router_bias_on_logits: router_bias_space == "logit",
        relu_clamp: 16.0,
        roles: Vec::new(),
    };
    let d = geometry.gdp_d();
    let v = geometry.gdp_v();
    let r = geometry.ssm_householder_count;
    let k = geometry.ssm_conv_kernel;
    let h = geometry.ssm_group_count;
    let channels = geometry.gdp_channels();
    let mut roles = Vec::with_capacity(layers);
    for il in 0..layers {
        let kv = kv_heads_per_layer[il];
        let recurrent = if kv == 0 {
            true
        } else if kv == 1 {
            false
        } else {
            return Err(load_error(
                path,
                format!("attention.head_count_kv[{il}] is {kv}, not 0 or 1"),
            ));
        };
        let ffn = if expert_ffn_arr[il] > 0 {
            if usize::try_from(expert_ffn_arr[il]).ok() != Some(geometry.expert_ffn)
                || dense_ffn[il] != 0
            {
                return Err(load_error(
                    path,
                    format!("inconsistent MoE dimensions at layer {il}"),
                ));
            }
            FfnRole::Moe(geometry.expert_ffn)
        } else if dense_ffn[il] > 0 {
            FfnRole::Dense(dense_ffn[il] as usize)
        } else {
            FfnRole::None
        };
        roles.push(LayerRole { recurrent, ffn });
    }

    let mut geometry = geometry;
    geometry.roles = roles;
    let mut names = HashSet::new();
    require(
        map,
        path,
        "token_embd.weight",
        &[hidden, vocab, 1, 1],
        &mut names,
    )?;
    require(
        map,
        path,
        "output.weight",
        &[hidden, vocab, 1, 1],
        &mut names,
    )?;
    require(
        map,
        path,
        "output_norm.weight",
        &[hidden, 1, 1, 1],
        &mut names,
    )?;
    require(
        map,
        path,
        "hc_head_read.weight",
        &[hc_count, 1, 1, 1],
        &mut names,
    )?;

    for (il, role) in geometry.roles.iter().enumerate() {
        let prefix = format!("blk.{il}.");
        let mut check = |suffix: &str, shape: &[usize]| -> Result<(), LlmError> {
            require(map, path, &format!("{prefix}{suffix}"), shape, &mut names)
        };
        check("attn_norm.weight", &[hidden, 1, 1, 1])?;
        check("hc_attn_read.weight", &[hc_count, 1, 1, 1])?;
        check("hc_attn_write.weight", &[hc_count, 1, 1, 1])?;
        check("hc_attn_mix.weight", &[hc_count, hc_count, 1, 1])?;
        if role.recurrent {
            check("attn_q.weight", &[hidden, d, 1, 1])?;
            check("attn_k.weight", &[hidden, d * r, 1, 1])?;
            check("attn_v.weight", &[hidden, v * r, 1, 1])?;
            check("attn_output.weight", &[v, hidden, 1, 1])?;
            check("attn_gate.weight", &[hidden, v, 1, 1])?;
            check("ssm_conv1d.weight", &[k, channels, 1, 1])?;
            check("ssm_alpha.weight", &[hidden, h, 1, 1])?;
            check("ssm_beta.weight", &[hidden, h * r, 1, 1])?;
            check("ssm_a.weight", &[h, 1, 1, 1])?;
            check("ssm_dt.bias", &[h, 1, 1, 1])?;
            check("ssm_norm.weight", &[v, 1, 1, 1])?;
        } else {
            check("attn_q.weight", &[hidden, head_k * q_heads, 1, 1])?;
            check("attn_k.weight", &[hidden, head_k, 1, 1])?;
            check("attn_v.weight", &[hidden, head_v, 1, 1])?;
            check("attn_output.weight", &[head_v * q_heads, hidden, 1, 1])?;
            check("indexer.q_norm.weight", &[hidden, 1, 1, 1])?;
            check("indexer.q_norm.bias", &[hidden, 1, 1, 1])?;
            check("indexer.k_norm.weight", &[indexer_key_length, 1, 1, 1])?;
            check("indexer.k_norm.bias", &[indexer_key_length, 1, 1, 1])?;
            check(
                "indexer.attn_q_b.weight",
                &[hidden, indexer_key_length * indexer_head_count, 1, 1],
            )?;
            check("indexer.attn_k.weight", &[hidden, indexer_key_length, 1, 1])?;
            check("indexer.proj.weight", &[hidden, indexer_head_count, 1, 1])?;
        }
        match role.ffn {
            FfnRole::None => {}
            FfnRole::Dense(ffn) => {
                check("ffn_norm.weight", &[hidden, 1, 1, 1])?;
                check("hc_ffn_read.weight", &[hc_count, 1, 1, 1])?;
                check("hc_ffn_write.weight", &[hc_count, 1, 1, 1])?;
                check("hc_ffn_mix.weight", &[hc_count, hc_count, 1, 1])?;
                check("ffn_up.weight", &[hidden, ffn, 1, 1])?;
                check("ffn_down.weight", &[ffn, hidden, 1, 1])?;
            }
            FfnRole::Moe(ffn) => {
                check("ffn_norm.weight", &[hidden, 1, 1, 1])?;
                check("hc_ffn_read.weight", &[hc_count, 1, 1, 1])?;
                check("hc_ffn_write.weight", &[hc_count, 1, 1, 1])?;
                check("hc_ffn_mix.weight", &[hc_count, hc_count, 1, 1])?;
                check("hc_moe_read.weight", &[hc_count, 1, 1, 1])?;
                check("ffn_pre_exp_norm.weight", &[hidden, 1, 1, 1])?;
                check("ffn_gate_inp.weight", &[hidden, n_expert, 1, 1])?;
                check("exp_probs_b.bias", &[n_expert, 1, 1, 1])?;
                check("ffn_latent_down.weight", &[hidden, moe_latent, 1, 1])?;
                check("ffn_latent_up.weight", &[moe_latent, hidden, 1, 1])?;
                check("ffn_routed_norm.weight", &[moe_latent, 1, 1, 1])?;
                check("ffn_up_exps.weight", &[moe_latent, ffn, n_expert, 1])?;
                check("ffn_down_exps.weight", &[ffn, moe_latent, n_expert, 1])?;
                check("ffn_up_shexp.weight", &[hidden, ffn, 1, 1])?;
                check("ffn_down_shexp.weight", &[ffn, hidden, 1, 1])?;
            }
        }
    }
    let extras: Vec<&str> = map
        .tensors()
        .keys()
        .map(String::as_str)
        .filter(|name| !names.contains(*name))
        .collect();
    if !extras.is_empty() {
        return Err(load_error(
            path,
            format!(
                "unexpected nemochonk tensor(s): {} (first: '{}')",
                extras.len(),
                extras[0]
            ),
        ));
    }
    Ok(geometry)
}

/// Read the exact needed tensor by name; callers only request names that
/// [`admit`] already validated.
pub(super) fn tensor<'a>(
    map: &'a GgufMap,
    path: &Path,
    name: &str,
) -> Result<&'a GgufTensor, LlmError> {
    check_tensor(map, path, name)
}
