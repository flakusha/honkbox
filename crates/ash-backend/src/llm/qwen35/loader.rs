//! GGUF loader for the dense Qwen3.5 reference.
//!
//! Reads one `general.architecture = "qwen35"` GGUF through the shared strict
//! [`GgufMap`] reader, derives [`Qwen35Geometry`] from `<arch>.*` metadata and
//! materializes [`Qwen35DenseWeights`] as f32. Two dimension-order rules apply:
//! GGUF stores `ne` fastest-first, so a `[in, out]` projection is file-major
//! `out`-rows and is transposed into the reference's row-major `[in, out]`;
//! `token_embd`/`output` tables and `[channels, kernel]` convolutions already
//! match the reference layout; the untied `output` head is transposed like
//! every other `[in, out]` projection (`[hidden, vocab]` for `project_logits`).
//!
//! Tensor roles follow the reference operator set; where a role is absent
//! the llama.cpp GGUF names are accepted as aliases (`attn_qkv.weight` /
//! `attn_gate.weight` on GDN layers, or split `ssm_q`/`ssm_k`/`ssm_v`
//! parts concatenated into the fused qkv role — see [`gdn_qkv`]). A GDN
//! layer carries `ssm_qkv.weight`, `ssm_conv1d.weight` (with an optional
//! `ssm_conv1d.bias`), `ssm_gate.weight`, `ssm_beta.weight`, `ssm_alpha.weight`,
//! `ssm_a`, `ssm_dt.bias`, `ssm_out.weight`; an attention layer carries
//! `attn_qkv.weight`, `attn_gate.weight`, `attn_q_norm.weight`, `attn_k_norm.weight`,
//! `attn_out.weight`. Shared roles are `attn_norm`,
//! `post_attention_norm`, `ffn_gate`, `ffn_up`, `ffn_down`, `token_embd`,
//! `output_norm` and the optional untied `output`. `ffn_gate` + `ffn_up` are
//! fused into the reference's `[hidden, 2 * ffn_width]` projection.
//!
//! The tokenizer comes from the GGUF's `tokenizer.ggml.*` arrays (`gpt2` byte
//! BPE, `pre = "qwen35"`, via [`BpeAsset`]). A self-contained test bundle
//! without them stores the assets as two string metadata keys:
//! `honkbox.ash.tokenizer` ([`UnigramAsset`] JSON) and
//! `honkbox.ash.tokenizer_metadata` ([`TokenizerMetadata`] JSON).

use crate::checkpoint::{GgufMap, GgufTensor, GgufValue, decode_gguf_tensor};
use crate::dequant_q8_0::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES};
use crate::llm::qwen35::{
    GdnDims, ProjectionWeight, Qwen35AttentionWeights, Qwen35DenseWeights, Qwen35GdnWeights,
    Qwen35Geometry, Qwen35LayerWeights, gdn_channels,
};
use crate::tokenizer::{
    BpeAsset, PreTokenizer, SpecialTokenMeta, TokenType, Tokenizer, TokenizerMetadata, UnigramAsset,
};
use honkbox_llm_worker::LlmError;
use std::path::Path;

/// Architecture this loader admits.
pub const ARCHITECTURE: &str = "qwen35";
/// Metadata key holding the tokenizer asset JSON.
pub const TOKENIZER_ASSET_KEY: &str = "honkbox.ash.tokenizer";
/// Metadata key holding the tokenizer metadata JSON.
pub const TOKENIZER_METADATA_KEY: &str = "honkbox.ash.tokenizer_metadata";
/// Largest `max_tokens` admitted.
///
/// Attention consumes the causal mask in bounded row blocks (at most
/// `MASK_BLOCK_ELEMENTS` f32 per block) instead of materializing a
/// `context^2` matrix, and recurrent rewind retains sparse checkpoints plus a
/// short per-token window, so neither cost is quadratic in context. The cap is
/// a working-set budget for the remaining linear KV/scratch growth, not a u32
/// overflow limit.
pub const MAX_CONTEXT_TOKENS: usize = 1 << 18;

/// Why a Q8_0 projection tensor cannot stay on the packed kernel path and is
/// dequantized to f32 instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8FallbackReason {
    /// The inner (`input`) dimension is not a multiple of the 32-value Q8_0
    /// block, so packed rows cannot be addressed by the kernel.
    InnerDimNotMultipleOf32,
}

/// Decide whether a Q8_0 projection with this inner dimension stays packed.
///
/// Only consulted for `dtype == 8` tensors; other dtypes take the ordinary f32
/// decode path and are not a fallback.
///
/// # Errors
///
/// [`Q8FallbackReason::InnerDimNotMultipleOf32`] when `input` is not a whole
/// number of 32-value Q8_0 blocks.
pub fn q8_0_packed_shape(input: usize) -> Result<(), Q8FallbackReason> {
    if input.is_multiple_of(Q8_0_BLOCK_VALUES) {
        Ok(())
    } else {
        Err(Q8FallbackReason::InnerDimNotMultipleOf32)
    }
}

/// Fallback counters observed while loading a dense Qwen3.5 model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen35LoadStats {
    /// Q8_0 projections dequantized to f32 because the inner dimension was not
    /// a multiple of 32.
    pub q8_0_projection_fallbacks: usize,
    /// K-quant (Q4_K/Q5_K/Q6_K) projections dequantized to f32 because the
    /// inner dimension was not a multiple of 256.
    pub kquant_projection_fallbacks: usize,
}

/// How packed (direct-kernel) quant weights are selected while loading.
///
/// Set by `HONKBOX_ASH_QUANT_MODE`; [`Auto`](Self::Auto) is the default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QuantMode {
    /// Keep a projection packed when its dtype and shader feature are
    /// available, otherwise decode it once to f32 at load.
    #[default]
    Auto,
    /// Require the packed kernel: fail the load when it is unavailable
    /// instead of silently decoding.
    Force,
    /// Always decode to f32, for A/B comparison against the packed path.
    Off,
}

impl QuantMode {
    /// Environment variable that overrides the mode.
    pub const ENV: &str = "HONKBOX_ASH_QUANT_MODE";

    /// Parse `auto`, `force` or `off` (case-insensitive, trimmed).
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "force" => Some(Self::Force),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    fn from_env() -> Result<Self, LlmError> {
        match std::env::var(Self::ENV) {
            Ok(value) => Self::parse(&value).ok_or_else(|| {
                LlmError::Load(format!(
                    "ash-llm: {}={value:?} is not one of auto|force|off",
                    Self::ENV
                ))
            }),
            Err(std::env::VarError::NotPresent) => Ok(Self::Auto),
            Err(error) => Err(LlmError::Load(format!("ash-llm: {}: {error}", Self::ENV))),
        }
    }
}

/// Whether one projection keeps its packed bytes or decodes to f32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedChoice {
    /// Keep packed bytes for the direct kernel.
    Packed,
    /// Decode to the f32 reference layout at load.
    Reference,
}

/// Why [`QuantMode::Force`] could not keep a projection packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedUnavailable {
    /// The dtype has no packed kernel (only Q8_0/Q4_K/Q5_K/Q6_K do).
    UnsupportedDtype,
    /// The dtype's shader feature is not compiled in.
    ShaderDisabled,
}

/// Whether the shader feature for a packed dtype is compiled in.
///
/// Q8_0 has no optional feature (its kernel always builds with the matmul
/// module); the K-quant kernels are gated by `shader-q4k`/`q5k`/`q6k`.
// The `matches!` rewrite would drop the per-dtype shader feature gating.
#[allow(clippy::match_like_matches_macro)]
fn packed_shader_available(dtype: u32) -> bool {
    match dtype {
        8 => true,
        12 => cfg!(feature = "shader-q4k"),
        13 => cfg!(feature = "shader-q5k"),
        14 => cfg!(feature = "shader-q6k"),
        _ => false,
    }
}

/// Select the packed kernel for `dtype` under `mode`.
///
/// Deterministic and GPU-free: `shader_available` is whether the dtype's
/// shader feature is compiled in. [`QuantMode::Auto`] packs only when the
/// dtype has a kernel and its shader is available; [`QuantMode::Force`]
/// returns [`PackedUnavailable`] instead of decoding; [`QuantMode::Off`]
/// always decodes.
///
/// # Errors
///
/// [`PackedUnavailable`] when `mode` is [`QuantMode::Force`] and the dtype or
/// its shader feature is unavailable.
pub fn select_packed(
    dtype: u32,
    mode: QuantMode,
    shader_available: bool,
) -> Result<PackedChoice, PackedUnavailable> {
    if mode == QuantMode::Off {
        return Ok(PackedChoice::Reference);
    }
    if packed_block(dtype).is_none() {
        return match mode {
            QuantMode::Force => Err(PackedUnavailable::UnsupportedDtype),
            _ => Ok(PackedChoice::Reference),
        };
    }
    if !shader_available {
        return match mode {
            QuantMode::Force => Err(PackedUnavailable::ShaderDisabled),
            _ => Ok(PackedChoice::Reference),
        };
    }
    Ok(PackedChoice::Packed)
}

/// Whether tensor `name` of ggml `dtype` stays packed under [`QuantMode`].
///
/// `Ok(false)` means the mode decodes it to f32 at load (never per token).
fn packed_enabled(path: &Path, name: &str, dtype: u32) -> Result<bool, LlmError> {
    let mode = QuantMode::from_env()?;
    match select_packed(dtype, mode, packed_shader_available(dtype)) {
        Ok(PackedChoice::Packed) => Ok(true),
        Ok(PackedChoice::Reference) => Ok(false),
        Err(reason) => {
            let kernel = match dtype {
                8 => "q8_0",
                13 => "q5_k",
                14 => "q6_k",
                _ => "q4_k",
            };
            let detail = match reason {
                PackedUnavailable::UnsupportedDtype => {
                    format!("no packed {kernel} kernel for dtype {dtype}")
                }
                PackedUnavailable::ShaderDisabled => {
                    format!("shader feature for {kernel} is not compiled in")
                }
            };
            Err(load_error(
                path,
                format!(
                    "tensor '{name}' requires the packed {kernel} kernel ({detail}) but {}=force",
                    QuantMode::ENV
                ),
            ))
        }
    }
}

/// Geometry and f32 weights of one loaded dense Qwen3.5 reference.
#[derive(Debug)]
pub struct Qwen35Model {
    /// Validated geometry.
    pub geometry: Qwen35Geometry,
    /// Validated f32 weights.
    pub weights: Qwen35DenseWeights,
    /// Fallback counters observed during load.
    pub stats: Qwen35LoadStats,
}

/// Tokenizer and its EOS id, read from the bundle's metadata keys.
#[derive(Debug, Clone)]
pub struct Qwen35Tokenizer {
    /// Caller-supplied `qwen35` profile tokenizer.
    pub tokenizer: Tokenizer,
    /// Tokens that end generation; they are never emitted.
    pub eos: Vec<u32>,
}

fn load_error(path: &Path, detail: impl std::fmt::Display) -> LlmError {
    LlmError::Load(format!("ash-llm {}: {detail}", path.display()))
}

fn tensor<'a>(path: &Path, map: &'a GgufMap, name: &str) -> Result<&'a GgufTensor, LlmError> {
    map.get(name)
        .ok_or_else(|| load_error(path, format!("tensor '{name}' missing")))
}

fn expect_shape(path: &Path, tensor: &GgufTensor, shape: &[usize]) -> Result<(), LlmError> {
    if tensor.shape == shape {
        Ok(())
    } else {
        Err(load_error(
            path,
            format!(
                "tensor '{}' has shape {:?}, expected {shape:?}",
                tensor.name, tensor.shape
            ),
        ))
    }
}

/// Decode one tensor to f32 in file (`ne`) order after an exact shape check.
fn values(path: &Path, map: &GgufMap, name: &str, shape: &[usize]) -> Result<Vec<f32>, LlmError> {
    let entry = tensor(path, map, name)?;
    expect_shape(path, entry, shape)?;
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read failed: {error}")))?;
    decode_gguf_tensor(&bytes, entry)
        .map_err(|error| load_error(path, format!("tensor '{name}' decode failed: {error}")))
}

/// Read and validate a packed Q8_0 projection tensor.
fn read_packed_q8_0(
    path: &Path,
    map: &GgufMap,
    name: &str,
    input: usize,
    output: usize,
) -> Result<ProjectionWeight, LlmError> {
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read failed: {error}")))?;
    let expected = (input * output / Q8_0_BLOCK_VALUES) * Q8_0_BLOCK_BYTES;
    if bytes.len() != expected {
        return Err(load_error(
            path,
            format!("tensor '{name}' q8_0 payload length mismatch"),
        ));
    }
    // Validate scales before keeping the bytes.
    crate::dequant_q8_0::validate(&bytes, input * output)
        .map_err(|error| load_error(path, format!("tensor '{name}' q8_0 invalid: {error}")))?;
    Ok(ProjectionWeight::Q8_0 {
        bytes,
        inner: input,
        cols: output,
    })
}

/// `(values_per_block, bytes_per_block)` for a packed-able quant dtype
/// (Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14), else `None`.
fn packed_block(dtype: u32) -> Option<(usize, usize)> {
    match dtype {
        8 => Some((Q8_0_BLOCK_VALUES, Q8_0_BLOCK_BYTES)),
        12..=14 => crate::checkpoint::row_block(dtype),
        _ => None,
    }
}

/// Read and validate a packed K-quant (Q4_K/Q5_K/Q6_K) projection tensor.
fn read_packed_kquant(
    path: &Path,
    map: &GgufMap,
    name: &str,
    input: usize,
    output: usize,
    dtype: u32,
) -> Result<ProjectionWeight, LlmError> {
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read failed: {error}")))?;
    let (values_per_block, block_bytes) = crate::checkpoint::row_block(dtype)
        .ok_or_else(|| load_error(path, format!("tensor '{name}' unsupported dtype {dtype}")))?;
    let expected = (input * output / values_per_block) * block_bytes;
    if bytes.len() != expected || !input.is_multiple_of(values_per_block) {
        return Err(load_error(
            path,
            format!("tensor '{name}' k-quant payload length mismatch"),
        ));
    }
    // Validate scales before keeping the bytes (same contract as the
    // device-kernel validators: Q4_K/Q5_K carry d/dmin first, Q6_K carries
    // its scale at the tail of each 210-byte block).
    let scale_words: &[(usize, usize)] = if dtype == 14 {
        &[(208, 210)]
    } else {
        &[(0, 2), (2, 4)]
    };
    for (index, block) in bytes.chunks_exact(block_bytes).enumerate() {
        for &(lo, hi) in scale_words {
            let bits = u16::from_le_bytes([block[lo], block[hi - 1]]);
            if !crate::checkpoint::half_bits_to_f32(bits).is_finite() {
                let kind = match dtype {
                    12 => "q4_k",
                    13 => "q5_k",
                    _ => "q6_k",
                };
                return Err(load_error(
                    path,
                    format!("tensor '{name}' {kind} non-finite scale in block {index}"),
                ));
            }
        }
    }
    Ok(ProjectionWeight::KQuant {
        dtype,
        bytes,
        inner: input,
        cols: output,
    })
}

/// `[in, out]` row-major projection: GGUF `ne = [in, out]` is `out`-major.
///
/// Q8_0 and K-quant tensors keep packed file-layout bytes (`[output, input]`,
/// contiguous along input) for the direct GPU kernel when their block
/// alignment accepts; other supported dtypes and misaligned packed shapes
/// dequantize to f32 in
/// reference row-major `[input, output]` layout. Unsupported Q8_0 shapes are
/// counted in `stats`.
fn matrix(
    path: &Path,
    map: &GgufMap,
    name: &str,
    input: usize,
    output: usize,
    stats: &mut Qwen35LoadStats,
) -> Result<ProjectionWeight, LlmError> {
    let entry = tensor(path, map, name)?;
    expect_shape(path, entry, &[input, output])?;
    if let Some((values_per_block, _)) = packed_block(entry.dtype) {
        if input.is_multiple_of(values_per_block) {
            if packed_enabled(path, name, entry.dtype)? {
                return if entry.dtype == 8 {
                    read_packed_q8_0(path, map, name, input, output)
                } else {
                    read_packed_kquant(path, map, name, input, output, entry.dtype)
                };
            }
        } else {
            match entry.dtype {
                8 => stats.q8_0_projection_fallbacks += 1,
                _ => stats.kquant_projection_fallbacks += 1,
            }
        }
    }
    let file = values(path, map, name, &[input, output])?;
    let mut out = vec![0.0; file.len()];
    for row in 0..output {
        for column in 0..input {
            out[column * output + row] = file[row * input + column];
        }
    }
    Ok(ProjectionWeight::F32(out))
}

fn uint(map: &GgufMap, path: &Path, field: &str) -> Result<usize, LlmError> {
    optional_uint(map, path, field)?.ok_or_else(|| missing(path, field))
}

fn optional_uint(map: &GgufMap, path: &Path, field: &str) -> Result<Option<usize>, LlmError> {
    map.arch_u64(field)
        .map_err(|error| load_error(path, error))?
        .map(|value| {
            usize::try_from(value).map_err(|_| load_error(path, format!("'{field}' exceeds usize")))
        })
        .transpose()
}

fn missing(path: &Path, field: &str) -> LlmError {
    load_error(path, format!("metadata '{ARCHITECTURE}.{field}' missing"))
}

fn float(map: &GgufMap, path: &Path, field: &str) -> Result<f32, LlmError> {
    let key = format!("{ARCHITECTURE}.{field}");
    match map.get_metadata(&key) {
        Some(GgufValue::Float32(value)) => Ok(*value),
        Some(GgufValue::Float64(value)) => Ok(*value as f32),
        Some(_) => Err(load_error(
            path,
            format!("metadata '{key}': expected float"),
        )),
        None => Err(load_error(path, format!("metadata '{key}' missing"))),
    }
}

/// `tokenizer.ggml.tokens`: vocabulary pieces in ID order.
pub const TOKENS_KEY: &str = "tokenizer.ggml.tokens";
/// `tokenizer.ggml.merges`: merge rows in rank order.
pub const MERGES_KEY: &str = "tokenizer.ggml.merges";
/// `tokenizer.ggml.token_type`: `llama_token_type` per ID.
pub const TOKEN_TYPE_KEY: &str = "tokenizer.ggml.token_type";

/// Special-token IDs llama.cpp reads from architecture-independent keys.
const SPECIAL_KEYS: [(&str, &str); 3] = [
    ("eos", "tokenizer.ggml.eos_token_id"),
    ("bos", "tokenizer.ggml.bos_token_id"),
    ("unk", "tokenizer.ggml.unknown_token_id"),
];

/// Read the tokenizer: the GGUF's own `tokenizer.ggml.*` arrays when present,
/// otherwise the self-contained bundle keys.
pub fn read_tokenizer(map: &GgufMap, path: &Path) -> Result<Qwen35Tokenizer, LlmError> {
    match string_array(path, map, TOKENS_KEY)? {
        Some(tokens) => read_tokenizer_arrays(path, map, tokens),
        None => read_tokenizer_bundle(map),
    }
}

fn metadata_error(key: &str, detail: impl std::fmt::Display) -> LlmError {
    LlmError::Load(format!("ash-llm: metadata '{key}' {detail}"))
}

fn text_metadata<'a>(map: &'a GgufMap, key: &str) -> Result<Option<&'a str>, LlmError> {
    match map.get_metadata(key) {
        None => Ok(None),
        Some(GgufValue::String(value)) => Ok(Some(value.as_str())),
        Some(_) => Err(metadata_error(key, "must be a string")),
    }
}

fn string_array(path: &Path, map: &GgufMap, key: &str) -> Result<Option<Vec<String>>, LlmError> {
    match map.get_metadata(key) {
        None => return Ok(None),
        Some(GgufValue::Array { .. }) => {}
        Some(_) => return Err(metadata_error(key, "must be an array")),
    }
    map.read_array(path, key)
        .map_err(|error| load_error(path, error))?
        .map(|values| {
            values
                .into_iter()
                .map(|value| match value {
                    GgufValue::String(text) => Ok(text),
                    _ => Err(metadata_error(key, "must hold strings")),
                })
                .collect()
        })
        .transpose()
}

fn token_types(path: &Path, map: &GgufMap) -> Result<Vec<TokenType>, LlmError> {
    match map.get_metadata(TOKEN_TYPE_KEY) {
        None => return Ok(Vec::new()),
        Some(GgufValue::Array { .. }) => {}
        Some(_) => return Err(metadata_error(TOKEN_TYPE_KEY, "must be an array")),
    }
    let Some(values) = map
        .read_array(path, TOKEN_TYPE_KEY)
        .map_err(|error| load_error(path, error))?
    else {
        return Ok(Vec::new());
    };
    values
        .into_iter()
        .map(|value| match value {
            GgufValue::Int32(kind) => TokenType::from_gguf(kind).ok_or_else(|| {
                metadata_error(
                    TOKEN_TYPE_KEY,
                    format!("holds {kind}, not a llama_token_type"),
                )
            }),
            _ => Err(metadata_error(TOKEN_TYPE_KEY, "must hold int32 values")),
        })
        .collect()
}

fn read_tokenizer_arrays(
    path: &Path,
    map: &GgufMap,
    tokens: Vec<String>,
) -> Result<Qwen35Tokenizer, LlmError> {
    const MODEL_KEY: &str = "tokenizer.ggml.model";
    const PRE_KEY: &str = "tokenizer.ggml.pre";
    let model = text_metadata(map, MODEL_KEY)?.unwrap_or_default();
    if model != "gpt2" {
        return Err(metadata_error(
            MODEL_KEY,
            format!("'{model}' is not 'gpt2'"),
        ));
    }
    let pre = text_metadata(map, PRE_KEY)?.unwrap_or_default();
    // The GPT-2 byte-BPE pre-tokenizer is shared across Qwen and Muse Glimmer;
    // the id is only architecture-named.
    if pre != ARCHITECTURE && pre != "qwen4" && pre != "llama4" {
        return Err(metadata_error(
            PRE_KEY,
            format!("'{pre}' is not '{ARCHITECTURE}', 'qwen4' or 'llama4'"),
        ));
    }
    let llama4 = pre == "llama4";
    let merges = string_array(path, map, MERGES_KEY)?
        .ok_or_else(|| metadata_error(MERGES_KEY, "missing"))?;
    let mut specials = Vec::new();
    for (name, key) in SPECIAL_KEYS {
        if let Some(GgufValue::Uint32(id)) = map.get_metadata(key) {
            specials.push(SpecialTokenMeta {
                name: name.to_owned(),
                id: *id,
            });
        }
    }
    if let Some(GgufValue::Uint32(id)) = map.get_metadata("tokenizer.ggml.eot_token_id") {
        specials.push(SpecialTokenMeta {
            name: "eot".to_owned(),
            id: *id,
        });
    }
    // Real Qwen/Muse GGUFs carry structural controls as plain vocab tokens;
    // register them by exact token text so chat templates can render them.
    let controls: &[&str] = if llama4 {
        &["im_start", "im_end", "start", "message", "eom"]
    } else {
        &["im_start", "im_end"]
    };
    for name in controls {
        let text = format!("<|{name}|>");
        let Some(position) = tokens.iter().position(|token| token == &text) else {
            continue;
        };
        let id = u32::try_from(position)
            .map_err(|_| metadata_error(TOKENS_KEY, "vocab id exceeds u32"))?;
        if specials
            .iter()
            .any(|meta| meta.name == *name && meta.id == id)
        {
            continue;
        }
        specials.push(SpecialTokenMeta {
            name: (*name).to_owned(),
            id,
        });
    }
    let asset = BpeAsset {
        tokens,
        merges,
        token_types: token_types(path, map)?,
    };
    let metadata = TokenizerMetadata {
        specials,
        pre_tokenizer: Some(if llama4 {
            PreTokenizer::Llama4
        } else {
            PreTokenizer::Qwen35
        }),
        ..TokenizerMetadata::default()
    };
    let tokenizer = if llama4 {
        Tokenizer::muse_glimmer_bpe(asset, metadata)
    } else {
        Tokenizer::qwen35_bpe(asset, metadata)
    }
    .map_err(|error| LlmError::Load(format!("ash-llm: {error}")))?;
    let eos = tokenizer
        .special_id("eos")
        .ok_or_else(|| metadata_error("tokenizer.ggml.eos_token_id", "missing"))?;
    let mut eos_ids = vec![eos];
    for extra in ["im_end", "eot"] {
        if let Some(id) = tokenizer.special_id(extra)
            && !eos_ids.contains(&id)
        {
            eos_ids.push(id);
        }
    }
    Ok(Qwen35Tokenizer {
        tokenizer,
        eos: eos_ids,
    })
}

/// Read a self-contained bundle's tokenizer from its two metadata keys.
fn read_tokenizer_bundle(map: &GgufMap) -> Result<Qwen35Tokenizer, LlmError> {
    let string = |key: &str| -> Result<&str, LlmError> {
        match map.get_metadata(key) {
            Some(GgufValue::String(value)) => Ok(value),
            Some(_) => Err(LlmError::Load(format!(
                "ash-llm: metadata '{key}' must be a string"
            ))),
            None => Err(LlmError::Load(format!(
                "ash-llm: no tokenizer in this GGUF: it carries neither '{TOKENS_KEY}' nor a \
             self-contained bundle ('{key}' missing); a bundle must carry \
             '{TOKENIZER_ASSET_KEY}' and '{TOKENIZER_METADATA_KEY}'"
            ))),
        }
    };
    let asset = UnigramAsset::from_json(string(TOKENIZER_ASSET_KEY)?)
        .map_err(|error| LlmError::Load(format!("ash-llm: {error}")))?;
    let metadata = TokenizerMetadata::from_json(string(TOKENIZER_METADATA_KEY)?)
        .map_err(|error| LlmError::Load(format!("ash-llm: {error}")))?;
    let tokenizer = Tokenizer::qwen35(asset, metadata)
        .map_err(|error| LlmError::Load(format!("ash-llm: {error}")))?;
    let eos = tokenizer.special_id("eos").ok_or_else(|| {
        LlmError::Load("ash-llm: tokenizer metadata declares no 'eos'".to_owned())
    })?;
    Ok(Qwen35Tokenizer {
        tokenizer,
        eos: vec![eos],
    })
}

/// `[in, out]` projection under `blk.<index>.<role>`.
fn layer_matrix(
    path: &Path,
    map: &GgufMap,
    index: usize,
    role: &str,
    input: usize,
    output: usize,
    stats: &mut Qwen35LoadStats,
) -> Result<ProjectionWeight, LlmError> {
    matrix(
        path,
        map,
        &format!("blk.{index}.{role}"),
        input,
        output,
        stats,
    )
}

/// GDN output-gate (`z`) projection: reference `ssm_gate.weight` first,
/// then the llama.cpp GGUF name `attn_gate.weight` carried by real
/// `qwen35` GDN layers (`LLM_TENSOR_ATTN_GATE` in llama.cpp).
fn gdn_gate(
    path: &Path,
    map: &GgufMap,
    index: usize,
    hidden: usize,
    value_width: usize,
    stats: &mut Qwen35LoadStats,
) -> Result<ProjectionWeight, LlmError> {
    if map.get(&format!("blk.{index}.ssm_gate.weight")).is_some() {
        return layer_matrix(
            path,
            map,
            index,
            "ssm_gate.weight",
            hidden,
            value_width,
            stats,
        );
    }
    if map.get(&format!("blk.{index}.attn_gate.weight")).is_some() {
        return layer_matrix(
            path,
            map,
            index,
            "attn_gate.weight",
            hidden,
            value_width,
            stats,
        );
    }
    Err(load_error(
        path,
        format!(
            "tensor 'blk.{index}.ssm_gate.weight' missing (also tried 'blk.{index}.attn_gate.weight')"
        ),
    ))
}

/// GDN joint query/key/value projection for one layer.
///
/// Resolution order, fused first so existing bundles are unchanged:
/// reference `ssm_qkv.weight`, then llama.cpp's `attn_qkv.weight`
/// (`LLM_TENSOR_ATTN_QKV` on GDN layers — the name real converted
/// `qwen35` GGUFs carry), then split `ssm_q`/`ssm_k`/`ssm_v` parts
/// concatenated in file-major row order like [`fused_gate_up`].
fn gdn_qkv(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen35Geometry,
    stats: &mut Qwen35LoadStats,
) -> Result<ProjectionWeight, LlmError> {
    let hidden = geometry.hidden;
    let dims = GdnDims::from_geometry(geometry);
    dims.validate().map_err(|error| load_error(path, error))?;
    let key_width = dims.key_width().map_err(|error| load_error(path, error))?;
    let value_width = dims
        .value_width()
        .map_err(|error| load_error(path, error))?;
    let channels = gdn_channels(&dims).map_err(|error| load_error(path, error))?;
    if map.get(&format!("blk.{index}.ssm_qkv.weight")).is_some() {
        return layer_matrix(path, map, index, "ssm_qkv.weight", hidden, channels, stats);
    }
    if map.get(&format!("blk.{index}.attn_qkv.weight")).is_some() {
        return layer_matrix(path, map, index, "attn_qkv.weight", hidden, channels, stats);
    }
    let parts = ["ssm_q.weight", "ssm_k.weight", "ssm_v.weight"];
    let widths = [key_width, key_width, value_width];
    let names: Vec<String> = parts
        .iter()
        .map(|role| format!("blk.{index}.{role}"))
        .collect();
    if names.iter().any(|name| map.get(name).is_none()) {
        return Err(load_error(
            path,
            format!(
                "tensor 'blk.{index}.ssm_qkv.weight' missing (also tried 'blk.{index}.attn_qkv.weight' and split 'blk.{index}.ssm_q.weight'/'blk.{index}.ssm_k.weight'/'blk.{index}.ssm_v.weight')"
            ),
        ));
    }
    let mut dtype: Option<u32> = None;
    let mut packable = true;
    for (name, width) in names.iter().zip(widths) {
        let entry = tensor(path, map, name)?;
        expect_shape(path, entry, &[hidden, width])?;
        match dtype {
            None => dtype = Some(entry.dtype),
            Some(d) if d != entry.dtype => packable = false,
            _ => {}
        }
        match packed_block(entry.dtype) {
            Some((values, _)) if hidden.is_multiple_of(values) => {
                let enabled = packed_enabled(path, name, entry.dtype)?;
                packable = packable && enabled;
            }
            Some(_) => {
                packable = false;
                match entry.dtype {
                    8 => stats.q8_0_projection_fallbacks += 1,
                    _ => stats.kquant_projection_fallbacks += 1,
                }
            }
            None => packable = false,
        }
    }
    if packable {
        let dtype = dtype.expect("three parts");
        let mut bytes = Vec::new();
        for (name, width) in names.iter().zip(widths) {
            let part = if dtype == 8 {
                read_packed_q8_0(path, map, name, hidden, width)?
            } else {
                read_packed_kquant(path, map, name, hidden, width, dtype)?
            };
            match part {
                ProjectionWeight::Q8_0 { bytes: part, .. }
                | ProjectionWeight::KQuant { bytes: part, .. } => {
                    bytes.extend_from_slice(&part);
                }
                ProjectionWeight::F32(_) => {
                    return Err(load_error(path, "ssm_qkv packed read returned f32"));
                }
            }
        }
        return Ok(if dtype == 8 {
            ProjectionWeight::Q8_0 {
                bytes,
                inner: hidden,
                cols: channels,
            }
        } else {
            ProjectionWeight::KQuant {
                dtype,
                bytes,
                inner: hidden,
                cols: channels,
            }
        });
    }
    let offsets = [0, key_width, 2 * key_width];
    let mut fused = vec![0.0; hidden * channels];
    for ((part_index, name), width) in names.iter().enumerate().zip(widths) {
        let file = values(path, map, name, &[hidden, width])?;
        for row in 0..width {
            for column in 0..hidden {
                fused[column * channels + offsets[part_index] + row] = file[row * hidden + column];
            }
        }
    }
    Ok(ProjectionWeight::F32(fused))
}

/// One per-value-head step projection (`ssm_beta`/`ssm_alpha`): output
/// width is read from the tensor and must divide across value heads
/// (real checkpoints: one step per value head; synthetic bundles: a
/// whole hidden row per head, averaged by the decode span logic).
fn gdn_step(
    path: &Path,
    map: &GgufMap,
    index: usize,
    role: &str,
    hidden: usize,
    value_heads: usize,
    stats: &mut Qwen35LoadStats,
) -> Result<ProjectionWeight, LlmError> {
    let name = format!("blk.{index}.{role}");
    let entry = tensor(path, map, &name)?;
    if entry.shape.len() != 2
        || entry.shape[0] != hidden
        || entry.shape[1] == 0
        || !entry.shape[1].is_multiple_of(value_heads)
    {
        return Err(load_error(
            path,
            format!(
                "tensor '{name}' has shape {:?}, expected [{hidden}, multiple of {value_heads}]",
                entry.shape
            ),
        ));
    }
    matrix(path, map, &name, hidden, entry.shape[1], stats)
}

fn gdn_layer(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen35Geometry,
    stats: &mut Qwen35LoadStats,
) -> Result<Qwen35GdnWeights, LlmError> {
    let hidden = geometry.hidden;
    let dims = GdnDims::from_geometry(geometry);
    dims.validate().map_err(|error| load_error(path, error))?;
    let value_width = dims
        .value_width()
        .map_err(|error| load_error(path, error))?;
    let channels = gdn_channels(&dims).map_err(|error| load_error(path, error))?;
    let conv_bias = match map.get(&format!("blk.{index}.ssm_conv1d.bias")) {
        Some(_) => values(
            path,
            map,
            &format!("blk.{index}.ssm_conv1d.bias"),
            &[channels],
        )?,
        None => vec![0.0; channels],
    };
    let norm = match map.get(&format!("blk.{index}.ssm_norm.weight")) {
        Some(_) => values(
            path,
            map,
            &format!("blk.{index}.ssm_norm.weight"),
            &[dims.value_head_dim],
        )?,
        None => Vec::new(),
    };
    Ok(Qwen35GdnWeights {
        qkv: gdn_qkv(path, map, index, geometry, stats)?,
        conv: values(
            path,
            map,
            &format!("blk.{index}.ssm_conv1d.weight"),
            &[geometry.gdn_kernel, channels],
        )?,
        conv_bias,
        gate: gdn_gate(path, map, index, hidden, value_width, stats)?,
        beta: gdn_step(
            path,
            map,
            index,
            "ssm_beta.weight",
            hidden,
            dims.value_heads,
            stats,
        )?,
        alpha: gdn_step(
            path,
            map,
            index,
            "ssm_alpha.weight",
            hidden,
            dims.value_heads,
            stats,
        )?,
        a: values(
            path,
            map,
            &format!("blk.{index}.ssm_a"),
            &[dims.value_heads],
        )?,
        dt: values(
            path,
            map,
            &format!("blk.{index}.ssm_dt.bias"),
            &[dims.value_heads],
        )?,
        out: layer_matrix(
            path,
            map,
            index,
            "ssm_out.weight",
            value_width,
            hidden,
            stats,
        )?,
        norm,
    })
}

/// Split llama.cpp attention tensors fused into the reference roles:
/// `attn_q` carries query and gate interleaved per head (rows
/// `[q_h, gate_h]`), `attn_k`/`attn_v` follow as kv blocks.
fn split_attention(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen35Geometry,
    stats: &mut Qwen35LoadStats,
) -> Result<(ProjectionWeight, ProjectionWeight), LlmError> {
    let hidden = geometry.hidden;
    let (heads, head_dim) = (geometry.heads, geometry.head_dim);
    let q_width = geometry.q_width();
    let kv_dim = geometry.kv_width();
    let proj_width = q_width + 2 * kv_dim;
    let q_name = format!("blk.{index}.attn_q.weight");
    let k_name = format!("blk.{index}.attn_k.weight");
    let v_name = format!("blk.{index}.attn_v.weight");
    for (name, width) in [(&q_name, 2 * q_width), (&k_name, kv_dim), (&v_name, kv_dim)] {
        let entry = tensor(path, map, name)?;
        expect_shape(path, entry, &[hidden, width])?;
    }
    let dtypes: Vec<u32> = [&q_name, &k_name, &v_name]
        .iter()
        .map(|name| tensor(path, map, name).map(|entry| entry.dtype))
        .collect::<Result<_, _>>()?;
    let dtype = dtypes[0];
    let same_packed = dtypes.iter().all(|d| *d == dtype)
        && packed_block(dtype).is_some_and(|(values, _)| hidden.is_multiple_of(values))
        && packed_enabled(path, &q_name, dtype)?;
    if !same_packed {
        for entry_dtype in dtypes {
            if packed_block(entry_dtype).is_some_and(|(values, _)| !hidden.is_multiple_of(values)) {
                match entry_dtype {
                    8 => stats.q8_0_projection_fallbacks += 1,
                    _ => stats.kquant_projection_fallbacks += 1,
                }
            }
        }
    }
    if same_packed {
        let (values_per_block, block_bytes) = packed_block(dtype).expect("same_packed");
        let row_bytes = hidden / values_per_block * block_bytes;
        let chunk = head_dim * row_bytes;
        let packed = |name: &str, width: usize| -> Result<Vec<u8>, LlmError> {
            let weight = if dtype == 8 {
                read_packed_q8_0(path, map, name, hidden, width)?
            } else {
                read_packed_kquant(path, map, name, hidden, width, dtype)?
            };
            match weight {
                ProjectionWeight::Q8_0 { bytes, .. } | ProjectionWeight::KQuant { bytes, .. } => {
                    Ok(bytes)
                }
                ProjectionWeight::F32(_) => {
                    Err(load_error(path, "attn_qkv packed read returned f32"))
                }
            }
        };
        let q_bytes = packed(&q_name, 2 * q_width)?;
        let mut qkv_bytes = Vec::new();
        let mut gate_bytes = Vec::new();
        for head in 0..heads {
            let q_start = head * 2 * chunk;
            qkv_bytes.extend_from_slice(&q_bytes[q_start..q_start + chunk]);
            gate_bytes.extend_from_slice(&q_bytes[q_start + chunk..q_start + 2 * chunk]);
        }
        qkv_bytes.extend_from_slice(&packed(&k_name, kv_dim)?);
        qkv_bytes.extend_from_slice(&packed(&v_name, kv_dim)?);
        let wrap = |bytes: Vec<u8>, cols: usize| {
            if dtype == 8 {
                ProjectionWeight::Q8_0 {
                    bytes,
                    inner: hidden,
                    cols,
                }
            } else {
                ProjectionWeight::KQuant {
                    dtype,
                    bytes,
                    inner: hidden,
                    cols,
                }
            }
        };
        return Ok((wrap(qkv_bytes, proj_width), wrap(gate_bytes, q_width)));
    }
    let q_file = values(path, map, &q_name, &[hidden, 2 * q_width])?;
    let k_file = values(path, map, &k_name, &[hidden, kv_dim])?;
    let v_file = values(path, map, &v_name, &[hidden, kv_dim])?;
    let mut qkv = vec![0.0; hidden * proj_width];
    let mut gate = vec![0.0; hidden * q_width];
    for column in 0..hidden {
        for head in 0..heads {
            for offset in 0..head_dim {
                let out = head * head_dim + offset;
                qkv[column * proj_width + out] =
                    q_file[(head * 2 * head_dim + offset) * hidden + column];
                gate[column * q_width + out] =
                    q_file[((head * 2 + 1) * head_dim + offset) * hidden + column];
            }
        }
        for row in 0..kv_dim {
            qkv[column * proj_width + q_width + row] = k_file[row * hidden + column];
            qkv[column * proj_width + q_width + kv_dim + row] = v_file[row * hidden + column];
        }
    }
    Ok((ProjectionWeight::F32(qkv), ProjectionWeight::F32(gate)))
}

fn attention_layer(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen35Geometry,
    stats: &mut Qwen35LoadStats,
) -> Result<Qwen35AttentionWeights, LlmError> {
    let hidden = geometry.hidden;
    let q_width = geometry.q_width();
    let kv_dim = geometry.kv_width();
    let proj_width = q_width + 2 * kv_dim;
    let norm = |role: &str| {
        values(
            path,
            map,
            &format!("blk.{index}.{role}"),
            &[geometry.head_dim],
        )
    };
    let out = if map
        .get(&format!("blk.{index}.attn_output.weight"))
        .is_some()
    {
        layer_matrix(
            path,
            map,
            index,
            "attn_output.weight",
            q_width,
            hidden,
            stats,
        )?
    } else {
        layer_matrix(path, map, index, "attn_out.weight", q_width, hidden, stats)?
    };
    let (qkv, gate) = if map.get(&format!("blk.{index}.attn_qkv.weight")).is_some() {
        (
            layer_matrix(
                path,
                map,
                index,
                "attn_qkv.weight",
                hidden,
                proj_width,
                stats,
            )?,
            layer_matrix(path, map, index, "attn_gate.weight", hidden, q_width, stats)?,
        )
    } else {
        split_attention(path, map, index, geometry, stats)?
    };
    Ok(Qwen35AttentionWeights {
        qkv,
        gate,
        q_norm: norm("attn_q_norm.weight")?,
        k_norm: norm("attn_k_norm.weight")?,
        out,
    })
}

/// Fuse file-major `ffn_gate` and `ffn_up` into row-major `[hidden, 2 * ffn]`.
///
/// Packed (Q8_0/K-quant) sources with a block-aligned inner dimension stay
/// packed: the fused file layout `[2 * ffn, hidden]` is exactly the gate
/// blocks followed by the up blocks, so no f32 materialization happens.
/// Otherwise the sources are decoded to f32 for the fuse (fallback, not
/// packed); a packed source whose inner dimension is not a whole block is
/// counted in `stats`.
fn fused_gate_up(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen35Geometry,
    stats: &mut Qwen35LoadStats,
) -> Result<ProjectionWeight, LlmError> {
    let (hidden, ffn) = (geometry.hidden, geometry.ffn_width);
    let gate_name = format!("blk.{index}.ffn_gate.weight");
    let up_name = format!("blk.{index}.ffn_up.weight");
    if let Some(packed) = packed_gate_up(path, map, &gate_name, &up_name, hidden, ffn, stats)? {
        return Ok(packed);
    }

    let read = |role: &str| values(path, map, &format!("blk.{index}.{role}"), &[hidden, ffn]);
    let gate = read("ffn_gate.weight")?;
    let up = read("ffn_up.weight")?;
    let mut fused = vec![0.0; hidden * 2 * ffn];
    for row in 0..ffn {
        for column in 0..hidden {
            let base = column * 2 * ffn;
            fused[base + row] = gate[row * hidden + column];
            fused[base + ffn + row] = up[row * hidden + column];
        }
    }
    Ok(ProjectionWeight::F32(fused))
}

/// Read both FFN halves as packed (Q8_0/K-quant) when possible.
///
/// `None` when either half is not packed-able, the halves carry different
/// quant dtypes, or the inner dimension is not a whole block; a
/// block-misaligned packed half is counted in `stats`.
fn packed_gate_up(
    path: &Path,
    map: &GgufMap,
    gate_name: &str,
    up_name: &str,
    hidden: usize,
    ffn: usize,
    stats: &mut Qwen35LoadStats,
) -> Result<Option<ProjectionWeight>, LlmError> {
    let gate_entry = tensor(path, map, gate_name)?;
    expect_shape(path, gate_entry, &[hidden, ffn])?;
    let up_entry = tensor(path, map, up_name)?;
    expect_shape(path, up_entry, &[hidden, ffn])?;
    let dtype = gate_entry.dtype;
    if dtype != up_entry.dtype {
        return Ok(None);
    }
    let Some((values_per_block, _)) = packed_block(dtype) else {
        return Ok(None);
    };
    if !hidden.is_multiple_of(values_per_block) {
        match dtype {
            8 => stats.q8_0_projection_fallbacks += 2,
            _ => stats.kquant_projection_fallbacks += 2,
        }
        return Ok(None);
    }
    if !packed_enabled(path, gate_name, dtype)? {
        return Ok(None);
    }
    let read = |name: &str| -> Result<Vec<u8>, LlmError> {
        let weight = if dtype == 8 {
            read_packed_q8_0(path, map, name, hidden, ffn)?
        } else {
            read_packed_kquant(path, map, name, hidden, ffn, dtype)?
        };
        match weight {
            ProjectionWeight::Q8_0 { bytes, .. } | ProjectionWeight::KQuant { bytes, .. } => {
                Ok(bytes)
            }
            ProjectionWeight::F32(_) => Err(load_error(path, "ffn packed read returned f32")),
        }
    };
    let mut bytes = read(gate_name)?;
    bytes.extend_from_slice(&read(up_name)?);
    Ok(Some(if dtype == 8 {
        ProjectionWeight::Q8_0 {
            bytes,
            inner: hidden,
            cols: 2 * ffn,
        }
    } else {
        ProjectionWeight::KQuant {
            dtype,
            bytes,
            inner: hidden,
            cols: 2 * ffn,
        }
    }))
}

/// Load one dense Qwen3.5 reference GGUF.
///
/// # Errors
///
/// [`LlmError::Load`] names the overshoot when the weights exceed the
/// 24 GiB device budget ([`weights_bytes`], [`DEVICE_BUDGET_BYTES`]) and
/// the first missing/mistyped/misshapen metadata
/// field or tensor, any unsupported ggml dtype (the shared decoder admits
/// F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K), and an absent tokenizer bundle.
pub fn load(path: &Path) -> Result<(Qwen35Model, Qwen35Tokenizer), LlmError> {
    load_with_budget(path, DEVICE_BUDGET_BYTES)
}

/// Residency budget of a single 24 GiB device, counted in packed bytes
/// where weights stay packed (see [`weights_bytes`]).
pub const DEVICE_BUDGET_BYTES: u64 = 24 << 30;

/// [`load`] against an explicit f32 residency budget in bytes.
///
/// # Errors
///
/// As [`load`], plus [`LlmError::Load`] naming the overshoot when the
/// decoded f32 weights exceed `budget_bytes`.
pub fn load_with_budget(
    path: &Path,
    budget_bytes: u64,
) -> Result<(Qwen35Model, Qwen35Tokenizer), LlmError> {
    let map = GgufMap::read(path).map_err(|error| load_error(path, error))?;
    if map.architecture() != ARCHITECTURE {
        return Err(load_error(
            path,
            format!(
                "architecture '{}' is not '{ARCHITECTURE}'",
                map.architecture()
            ),
        ));
    }
    let hidden = uint(&map, path, "embedding_length")?;
    let head_dim = uint(&map, path, "attention.key_length")?;
    let geometry = Qwen35Geometry {
        hidden,
        heads: uint(&map, path, "attention.head_count")?,
        kv_heads: uint(&map, path, "attention.head_count_kv")?,
        head_dim,
        rotary_dim: optional_uint(&map, path, "rope.dimension_count")?.unwrap_or(head_dim),
        theta: float(&map, path, "rope.freq_base")?,
        eps: float(&map, path, "attention.layer_norm_rms_epsilon")?,
        gdn_kernel: uint(&map, path, "ssm.conv_kernel")?,
        gdn_key_heads: optional_uint(&map, path, "ssm.group_count")?.unwrap_or(0),
        gdn_value_heads: optional_uint(&map, path, "ssm.time_step_rank")?.unwrap_or(0),
        gdn_head_dim: optional_uint(&map, path, "ssm.state_size")?.unwrap_or(0),
        ffn_width: uint(&map, path, "feed_forward_length")?,
        max_tokens: uint(&map, path, "context_length")?.min(MAX_CONTEXT_TOKENS),
    };
    geometry
        .validate()
        .map_err(|error| load_error(path, error))?;

    let layers = uint(&map, path, "block_count")?;
    let interval = optional_uint(&map, path, "full_attention_interval")?.unwrap_or(layers);
    let vocab = tensor(path, &map, "token_embd.weight")?.shape[1];
    let mut stats = Qwen35LoadStats::default();
    let output_head = match map.get("output.weight") {
        // `output.weight` is `ne = [hidden, vocab]` (file-major token rows);
        // `project_logits` consumes `[hidden, vocab]`, hence the transpose.
        Some(_) => Some(matrix(
            path,
            &map,
            "output.weight",
            hidden,
            vocab,
            &mut stats,
        )?),
        None => None,
    };
    let mut blocks = Vec::with_capacity(layers);
    for index in 0..layers {
        let attention = interval > 0 && (index + 1).is_multiple_of(interval);
        let gain = |role: &str| values(path, &map, &format!("blk.{index}.{role}"), &[hidden]);
        blocks.push(Qwen35LayerWeights {
            pre_norm: gain("attn_norm.weight")?,
            ffn_norm: gain("post_attention_norm.weight")?,
            gdn: (!attention)
                .then(|| gdn_layer(path, &map, index, &geometry, &mut stats))
                .transpose()?,
            attention: attention
                .then(|| attention_layer(path, &map, index, &geometry, &mut stats))
                .transpose()?,
            gate_up: fused_gate_up(path, &map, index, &geometry, &mut stats)?,
            down: layer_matrix(
                path,
                &map,
                index,
                "ffn_down.weight",
                geometry.ffn_width,
                hidden,
                &mut stats,
            )?,
        });
    }
    let weights = Qwen35DenseWeights {
        embedding: values(path, &map, "token_embd.weight", &[hidden, vocab])?,
        layers: blocks,
        final_norm: values(path, &map, "output_norm.weight", &[hidden])?,
        output_head,
    };
    let model = Qwen35Model {
        geometry,
        weights,
        stats,
    };
    check_budget(path, &model, budget_bytes)?;
    Ok((model, read_tokenizer(&map, path)?))
}

/// Bytes the decoded weights occupy (f32 = 4/value, packed = payload bytes).
#[must_use]
pub fn weights_bytes(model: &Qwen35Model) -> u64 {
    fn tensor(values: &[f32]) -> u64 {
        u64::try_from(values.len()).expect("length fits u64") * 4
    }
    fn proj(values: &ProjectionWeight) -> u64 {
        match values {
            ProjectionWeight::F32(v) => u64::try_from(v.len()).expect("length fits u64") * 4,
            ProjectionWeight::Q8_0 { bytes, .. } | ProjectionWeight::KQuant { bytes, .. } => {
                u64::try_from(bytes.len()).expect("length fits u64")
            }
        }
    }
    let weights = &model.weights;
    let mut total = tensor(&weights.embedding)
        + tensor(&weights.final_norm)
        + weights.output_head.as_ref().map_or(0, proj);
    for layer in &weights.layers {
        total += tensor(&layer.pre_norm)
            + tensor(&layer.ffn_norm)
            + proj(&layer.gate_up)
            + proj(&layer.down);
        if let Some(gdn) = &layer.gdn {
            total += proj(&gdn.qkv)
                + tensor(&gdn.conv)
                + tensor(&gdn.conv_bias)
                + proj(&gdn.gate)
                + proj(&gdn.beta)
                + proj(&gdn.alpha)
                + tensor(&gdn.a)
                + tensor(&gdn.dt)
                + proj(&gdn.out)
                + tensor(&gdn.norm);
        }
        if let Some(attention) = &layer.attention {
            total += proj(&attention.qkv)
                + proj(&attention.gate)
                + tensor(&attention.q_norm)
                + tensor(&attention.k_norm)
                + proj(&attention.out);
        }
    }
    total
}

fn gib(bytes: u64) -> f64 {
    f64::from(u32::try_from(bytes >> 20).unwrap_or(u32::MAX)) / 1024.0
}

fn check_budget(path: &Path, model: &Qwen35Model, budget_bytes: u64) -> Result<(), LlmError> {
    let need = weights_bytes(model);
    if need <= budget_bytes {
        return Ok(());
    }
    Err(load_error(
        path,
        format!(
            "weights exceed device budget: need ≈{:.1} GiB, have {:.1} GiB; requires \
             quantized GPU matmul",
            gib(need),
            gib(budget_bytes)
        ),
    ))
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    fn model() -> Qwen35Model {
        Qwen35Model {
            geometry: Qwen35Geometry {
                hidden: 2,
                heads: 1,
                kv_heads: 1,
                head_dim: 2,
                rotary_dim: 2,
                theta: 10_000.0,
                eps: 1.0e-6,
                gdn_kernel: 4,
                gdn_key_heads: 0,
                gdn_value_heads: 0,
                gdn_head_dim: 0,
                ffn_width: 4,
                max_tokens: 8,
            },
            weights: Qwen35DenseWeights {
                embedding: vec![0.0; 8],
                layers: Vec::new(),
                final_norm: vec![0.0; 2],
                output_head: None,
            },
            stats: Qwen35LoadStats::default(),
        }
    }

    #[test]
    fn weights_bytes_counts_four_bytes_per_value() {
        assert_eq!(weights_bytes(&model()), 40);
        assert_eq!(DEVICE_BUDGET_BYTES, 24 * (1 << 30));
    }

    #[test]
    fn q8_0_projection_falls_back_only_for_unsupported_inner_dim() {
        use crate::checkpoint::GgufMap;
        use crate::checkpoint::fixture::{Scratch, kv_str, tensor, write_gguf};

        assert_eq!(q8_0_packed_shape(64), Ok(()));
        assert_eq!(
            q8_0_packed_shape(48),
            Err(Q8FallbackReason::InnerDimNotMultipleOf32)
        );

        // 48 * 2 = 96 elements = 3 whole Q8_0 blocks, but rows are not 32-aligned.
        let unsupported = Scratch::new("q8-unsupported");
        write_gguf(
            &unsupported.path,
            &[kv_str("general.architecture", ARCHITECTURE)],
            &[tensor("w.weight", &[48, 2], 8, vec![0; 3 * 34])],
        );
        let map = GgufMap::read(&unsupported.path).expect("gguf map");
        let mut stats = Qwen35LoadStats::default();
        let weight = matrix(&unsupported.path, &map, "w.weight", 48, 2, &mut stats)
            .expect("f32 fallback loads");
        assert!(matches!(weight, ProjectionWeight::F32(values) if values.len() == 96));
        assert_eq!(stats.q8_0_projection_fallbacks, 1);

        let supported = Scratch::new("q8-supported");
        write_gguf(
            &supported.path,
            &[kv_str("general.architecture", ARCHITECTURE)],
            &[tensor("w.weight", &[64, 2], 8, vec![0; 4 * 34])],
        );
        let map = GgufMap::read(&supported.path).expect("gguf map");
        let weight =
            matrix(&supported.path, &map, "w.weight", 64, 2, &mut stats).expect("packed loads");
        assert!(matches!(
            weight,
            ProjectionWeight::Q8_0 {
                inner: 64,
                cols: 2,
                ..
            }
        ));
        assert_eq!(stats.q8_0_projection_fallbacks, 1);
    }

    #[test]
    fn oversized_weights_fail_with_one_named_error() {
        let path = Path::new("m.gguf");
        assert!(check_budget(path, &model(), 40).is_ok());
        match check_budget(path, &model(), 39) {
            Err(LlmError::Load(text)) => assert_eq!(
                text,
                "ash-llm m.gguf: weights exceed device budget: need ≈0.0 GiB, have 0.0 GiB; \
                 requires quantized GPU matmul"
            ),
            other => panic!("expected a named load error, got {other:?}"),
        }
    }

    #[test]
    fn fused_gate_up_stays_packed_for_q8_0_halves() {
        use crate::checkpoint::GgufMap;
        use crate::checkpoint::fixture::{Scratch, kv_str, tensor, write_gguf};

        let geometry = Qwen35Geometry {
            hidden: 64,
            ffn_width: 2,
            ..model().geometry
        };
        let gate = vec![1u8; 4 * 34];
        let up = vec![2u8; 4 * 34];
        let scratch = Scratch::new("q8-gate-up");
        write_gguf(
            &scratch.path,
            &[kv_str("general.architecture", ARCHITECTURE)],
            &[
                tensor("blk.0.ffn_gate.weight", &[64, 2], 8, gate.clone()),
                tensor("blk.0.ffn_up.weight", &[64, 2], 8, up.clone()),
            ],
        );
        let map = GgufMap::read(&scratch.path).expect("gguf map");
        let mut stats = Qwen35LoadStats::default();
        let weight =
            fused_gate_up(&scratch.path, &map, 0, &geometry, &mut stats).expect("packed fuse");
        match weight {
            ProjectionWeight::Q8_0 { bytes, inner, cols } => {
                assert_eq!((inner, cols), (64, 4));
                let mut expected = gate;
                expected.extend_from_slice(&up);
                assert_eq!(
                    bytes, expected,
                    "fused file layout is gate rows then up rows"
                );
            }
            ProjectionWeight::F32(_) | ProjectionWeight::KQuant { .. } => {
                panic!("expected packed q8_0")
            }
        }
        assert_eq!(stats.q8_0_projection_fallbacks, 0);
    }

    #[test]
    fn fused_gate_up_falls_back_for_unaligned_q8_0_inner() {
        use crate::checkpoint::GgufMap;
        use crate::checkpoint::fixture::{Scratch, kv_str, tensor, write_gguf};

        let geometry = Qwen35Geometry {
            hidden: 48,
            ffn_width: 2,
            ..model().geometry
        };
        let scratch = Scratch::new("q8-gate-up-unaligned");
        write_gguf(
            &scratch.path,
            &[kv_str("general.architecture", ARCHITECTURE)],
            &[
                tensor("blk.0.ffn_gate.weight", &[48, 2], 8, vec![0; 3 * 34]),
                tensor("blk.0.ffn_up.weight", &[48, 2], 8, vec![0; 3 * 34]),
            ],
        );
        let map = GgufMap::read(&scratch.path).expect("gguf map");
        let mut stats = Qwen35LoadStats::default();
        let weight =
            fused_gate_up(&scratch.path, &map, 0, &geometry, &mut stats).expect("f32 fallback");
        assert!(matches!(weight, ProjectionWeight::F32(values) if values.len() == 192));
        assert_eq!(stats.q8_0_projection_fallbacks, 2);
    }

    #[test]
    fn gdn_layer_accepts_llama_names_and_split_qkv_parts() {
        use crate::checkpoint::GgufMap;
        use crate::checkpoint::fixture::{Scratch, Tensor, kv_str, tensor, write_gguf};

        fn f32s(values: &[f32]) -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        }
        fn f32_weight(weight: &ProjectionWeight) -> Vec<f32> {
            match weight {
                ProjectionWeight::F32(values) => values.clone(),
                ProjectionWeight::Q8_0 { .. } | ProjectionWeight::KQuant { .. } => {
                    panic!("expected f32 weight")
                }
            }
        }
        fn load_gdn(path: &Path, geometry: &Qwen35Geometry) -> Result<Qwen35GdnWeights, LlmError> {
            let map = GgufMap::read(path).expect("gguf map");
            let mut stats = Qwen35LoadStats::default();
            gdn_layer(path, &map, 0, geometry, &mut stats)
        }

        let geometry = Qwen35Geometry {
            hidden: 2,
            ..model().geometry
        };
        let base = || -> Vec<Tensor> {
            vec![
                tensor("blk.0.ssm_conv1d.weight", &[4, 6], 0, vec![0; 96]),
                tensor("blk.0.ssm_beta.weight", &[2, 2], 0, f32s(&[0.0; 4])),
                tensor("blk.0.ssm_alpha.weight", &[2, 2], 0, f32s(&[0.0; 4])),
                tensor("blk.0.ssm_a", &[1], 0, f32s(&[1.0])),
                tensor("blk.0.ssm_dt.bias", &[1], 0, f32s(&[0.0])),
                tensor("blk.0.ssm_out.weight", &[2, 2], 0, f32s(&[0.0; 4])),
            ]
        };
        let fused_values: Vec<f32> = (1..=12u8).map(f32::from).collect();
        let gate_values = [1.0_f32, 2.0, 3.0, 4.0];
        let write = |scratch: &Scratch, tensors: Vec<Tensor>| {
            write_gguf(
                &scratch.path,
                &[kv_str("general.architecture", ARCHITECTURE)],
                &tensors,
            );
        };

        let fused = Scratch::new("gdn-qkv-fused");
        let mut tensors = base();
        tensors.push(tensor(
            "blk.0.ssm_qkv.weight",
            &[2, 6],
            0,
            f32s(&fused_values),
        ));
        tensors.push(tensor(
            "blk.0.ssm_gate.weight",
            &[2, 2],
            0,
            f32s(&gate_values),
        ));
        write(&fused, tensors);
        let fused_weights = load_gdn(&fused.path, &geometry).expect("fused loads");

        let split = Scratch::new("gdn-qkv-split");
        let mut tensors = base();
        for (role, rows) in [
            ("ssm_q.weight", &fused_values[0..4]),
            ("ssm_k.weight", &fused_values[4..8]),
            ("ssm_v.weight", &fused_values[8..12]),
        ] {
            tensors.push(tensor(&format!("blk.0.{role}"), &[2, 2], 0, f32s(rows)));
        }
        tensors.push(tensor(
            "blk.0.ssm_gate.weight",
            &[2, 2],
            0,
            f32s(&gate_values),
        ));
        write(&split, tensors);
        let split_weights = load_gdn(&split.path, &geometry).expect("split loads");
        assert_eq!(
            f32_weight(&split_weights.qkv),
            f32_weight(&fused_weights.qkv)
        );

        let alias = Scratch::new("gdn-qkv-alias");
        let mut tensors = base();
        tensors.push(tensor(
            "blk.0.attn_qkv.weight",
            &[2, 6],
            0,
            f32s(&fused_values),
        ));
        tensors.push(tensor(
            "blk.0.attn_gate.weight",
            &[2, 2],
            0,
            f32s(&gate_values),
        ));
        write(&alias, tensors);
        let alias_weights = load_gdn(&alias.path, &geometry).expect("alias loads");
        assert_eq!(
            f32_weight(&alias_weights.qkv),
            f32_weight(&fused_weights.qkv)
        );
        assert_eq!(
            f32_weight(&alias_weights.gate),
            f32_weight(&fused_weights.gate)
        );

        let missing = Scratch::new("gdn-qkv-missing");
        write(&missing, base());
        match load_gdn(&missing.path, &geometry) {
            Err(LlmError::Load(text)) => {
                assert!(text.contains("blk.0.ssm_qkv.weight"), "{text}");
                assert!(text.contains("blk.0.attn_qkv.weight"), "{text}");
                assert!(text.contains("ssm_q.weight"), "{text}");
            }
            other => panic!("expected named load error, got {other:?}"),
        }
    }

    #[test]
    fn gdn_layer_loads_real_shape_llama_tensors() {
        use crate::checkpoint::GgufMap;
        use crate::checkpoint::fixture::{Scratch, kv_str, tensor, write_gguf};
        use crate::llm::qwen35::{DecoderOps, gdn_prefill_device_dims, validate_gdn_weights};

        fn pattern(len: usize) -> Vec<u8> {
            (0..len)
                .map(|index| f32::from((index % 7) as u8) * 0.01)
                .flat_map(f32::to_le_bytes)
                .collect()
        }
        // Real proportions, shrunk: key heads 2x2, value heads 4x2,
        // channels 16, gate/beta/alpha/out per llama.cpp qwen35 shapes.
        let geometry = Qwen35Geometry {
            hidden: 6,
            heads: 2,
            kv_heads: 1,
            head_dim: 3,
            rotary_dim: 2,
            theta: 10_000.0,
            eps: 1e-5,
            gdn_kernel: 3,
            gdn_key_heads: 2,
            gdn_value_heads: 4,
            gdn_head_dim: 2,
            ffn_width: 8,
            max_tokens: 8,
        };
        let scratch = Scratch::new("gdn-real-shape");
        write_gguf(
            &scratch.path,
            &[kv_str("general.architecture", ARCHITECTURE)],
            &[
                tensor("blk.0.attn_qkv.weight", &[6, 16], 0, pattern(6 * 16)),
                tensor("blk.0.ssm_conv1d.weight", &[3, 16], 0, pattern(3 * 16)),
                tensor("blk.0.attn_gate.weight", &[6, 8], 0, pattern(6 * 8)),
                tensor("blk.0.ssm_beta.weight", &[6, 4], 0, pattern(6 * 4)),
                tensor("blk.0.ssm_alpha.weight", &[6, 4], 0, pattern(6 * 4)),
                tensor("blk.0.ssm_a", &[4], 0, pattern(4)),
                tensor("blk.0.ssm_dt.bias", &[4], 0, pattern(4)),
                tensor("blk.0.ssm_norm.weight", &[2], 0, pattern(2)),
                tensor("blk.0.ssm_out.weight", &[8, 6], 0, pattern(8 * 6)),
            ],
        );
        let map = GgufMap::read(&scratch.path).expect("gguf map");
        let mut stats = Qwen35LoadStats::default();
        let weights =
            gdn_layer(&scratch.path, &map, 0, &geometry, &mut stats).expect("real-shape loads");
        assert_eq!(weights.norm.len(), 2);
        let dims = GdnDims::from_geometry(&geometry);
        validate_gdn_weights(&geometry, &dims, &weights).expect("weights validate");
        let x: Vec<f32> = (0..12).map(|index| f32::from(index as u8) * 0.01).collect();
        let (out, _state) = gdn_prefill_device_dims(
            &x,
            &[true, true],
            &geometry,
            &weights,
            dims,
            &DecoderOps::cpu(),
        )
        .expect("prefill runs");
        assert_eq!(out.len(), 12);
        assert!(out.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn attention_layer_split_tensors_match_fused() {
        use crate::checkpoint::GgufMap;
        use crate::checkpoint::fixture::{Scratch, kv_str, tensor, write_gguf};

        fn f32s(values: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(values.len() * 4);
            for value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out
        }
        fn f32_weight(weight: &ProjectionWeight) -> Vec<f32> {
            match weight {
                ProjectionWeight::F32(values) => values.clone(),
                ProjectionWeight::Q8_0 { .. } | ProjectionWeight::KQuant { .. } => {
                    panic!("expected f32 weight")
                }
            }
        }
        let geometry = Qwen35Geometry {
            hidden: 4,
            heads: 2,
            kv_heads: 1,
            head_dim: 2,
            rotary_dim: 2,
            theta: 10_000.0,
            eps: 1e-5,
            gdn_kernel: 3,
            gdn_key_heads: 0,
            gdn_value_heads: 0,
            gdn_head_dim: 0,
            ffn_width: 8,
            max_tokens: 8,
        };
        let fused_qkv: Vec<f32> = (1..=32u8).map(f32::from).collect();
        let gate: Vec<f32> = (101..=116u8).map(f32::from).collect();
        let out_values: Vec<f32> = (201..=216u8).map(f32::from).collect();
        let norms = || {
            vec![
                tensor("blk.0.attn_q_norm.weight", &[2], 0, f32s(&[1.0, 1.0])),
                tensor("blk.0.attn_k_norm.weight", &[2], 0, f32s(&[1.0, 1.0])),
            ]
        };
        let write = |scratch: &Scratch, tensors: Vec<crate::checkpoint::fixture::Tensor>| {
            write_gguf(
                &scratch.path,
                &[kv_str("general.architecture", ARCHITECTURE)],
                &tensors,
            );
        };
        let load_attention = |path: &Path| {
            let map = GgufMap::read(path).expect("gguf map");
            let mut stats = Qwen35LoadStats::default();
            attention_layer(path, &map, 0, &geometry, &mut stats).expect("attention loads")
        };

        let fused = Scratch::new("attn-fused");
        let mut tensors = norms();
        tensors.push(tensor(
            "blk.0.attn_qkv.weight",
            &[4, 8],
            0,
            f32s(&fused_qkv),
        ));
        tensors.push(tensor("blk.0.attn_gate.weight", &[4, 4], 0, f32s(&gate)));
        tensors.push(tensor(
            "blk.0.attn_out.weight",
            &[4, 4],
            0,
            f32s(&out_values),
        ));
        write(&fused, tensors);
        let fused_weights = load_attention(&fused.path);

        let split_q: Vec<f32> = [
            &fused_qkv[0..8],
            &gate[0..8],
            &fused_qkv[8..16],
            &gate[8..16],
        ]
        .concat();
        let split = Scratch::new("attn-split");
        let mut tensors = norms();
        tensors.push(tensor("blk.0.attn_q.weight", &[4, 8], 0, f32s(&split_q)));
        tensors.push(tensor(
            "blk.0.attn_k.weight",
            &[4, 2],
            0,
            f32s(&fused_qkv[16..24]),
        ));
        tensors.push(tensor(
            "blk.0.attn_v.weight",
            &[4, 2],
            0,
            f32s(&fused_qkv[24..32]),
        ));
        tensors.push(tensor(
            "blk.0.attn_output.weight",
            &[4, 4],
            0,
            f32s(&out_values),
        ));
        write(&split, tensors);
        let split_weights = load_attention(&split.path);
        assert_eq!(
            f32_weight(&split_weights.qkv),
            f32_weight(&fused_weights.qkv)
        );
        assert_eq!(
            f32_weight(&split_weights.gate),
            f32_weight(&fused_weights.gate)
        );
        assert_eq!(
            f32_weight(&split_weights.out),
            f32_weight(&fused_weights.out)
        );
    }

    #[cfg(feature = "shader-q6k")]
    /// Q6_K blocks with scale 1.0 and patterned nibbles/scales: every byte
    /// class is exercised, non-finite scales are easy to inject.
    fn q6k_bytes(blocks: usize, seed: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(blocks * 210);
        for block in 0..blocks {
            let base = seed.wrapping_add(u8::try_from(block).expect("small"));
            for i in 0..128u32 {
                out.push(
                    u8::try_from((i.wrapping_mul(7).wrapping_add(u32::from(base))) % 256)
                        .expect("u8"),
                );
            }
            for i in 0..64u32 {
                out.push(
                    u8::try_from((i.wrapping_mul(37).wrapping_add(u32::from(base))) % 256)
                        .expect("u8"),
                );
            }
            for i in 0..16u32 {
                out.push(u8::try_from(i % 5 + 1).expect("u8"));
            }
            out.extend_from_slice(&0x3C00u16.to_le_bytes());
        }
        out
    }

    fn transpose_file(file: &[f32], input: usize, output: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; file.len()];
        for row in 0..output {
            for column in 0..input {
                out[column * output + row] = file[row * input + column];
            }
        }
        out
    }

    #[cfg(feature = "shader-q6k")]
    #[test]
    fn kquant_matrix_and_gate_up_stay_packed_match_f32_decode() {
        use crate::checkpoint::GgufMap;
        use crate::checkpoint::fixture::{Scratch, kv_str, tensor, write_gguf};

        let scratch = Scratch::new("kquant-matrix");
        let bytes = q6k_bytes(3, 1);
        write_gguf(
            &scratch.path,
            &[kv_str("general.architecture", ARCHITECTURE)],
            &[tensor("w.weight", &[256, 3], 14, bytes.clone())],
        );
        let map = GgufMap::read(&scratch.path).expect("gguf map");
        let mut stats = Qwen35LoadStats::default();
        let weight = matrix(&scratch.path, &map, "w.weight", 256, 3, &mut stats)
            .expect("packed k-quant loads");
        match &weight {
            ProjectionWeight::KQuant {
                dtype,
                bytes: got,
                inner,
                cols,
            } => {
                assert_eq!((*dtype, *inner, *cols), (14, 256, 3));
                assert_eq!(*got, bytes);
            }
            other => panic!("expected packed q6_k, got {other:?}"),
        }
        let file = values(&scratch.path, &map, "w.weight", &[256, 3]).expect("f32 decode");
        assert_eq!(
            weight.as_f32_reference().as_ref(),
            transpose_file(&file, 256, 3).as_slice(),
            "packed CPU reference equals the f32 decode path"
        );
        assert_eq!(stats.kquant_projection_fallbacks, 0);

        let bad = Scratch::new("kquant-bad-scale");
        let mut bad_bytes = q6k_bytes(1, 7);
        bad_bytes[208] = 0xFF;
        bad_bytes[209] = 0x7F;
        write_gguf(
            &bad.path,
            &[kv_str("general.architecture", ARCHITECTURE)],
            &[tensor("w.weight", &[256, 1], 14, bad_bytes)],
        );
        let map = GgufMap::read(&bad.path).expect("gguf map");
        let error = matrix(&bad.path, &map, "w.weight", 256, 1, &mut stats)
            .expect_err("non-finite scale rejected");
        assert!(
            error.to_string().contains("q6_k non-finite scale"),
            "{error}"
        );

        let geometry = Qwen35Geometry {
            hidden: 256,
            ffn_width: 2,
            ..model().geometry
        };
        let gate = q6k_bytes(2, 3);
        let up = q6k_bytes(2, 40);
        let fused_scratch = Scratch::new("kquant-gate-up");
        write_gguf(
            &fused_scratch.path,
            &[kv_str("general.architecture", ARCHITECTURE)],
            &[
                tensor("blk.0.ffn_gate.weight", &[256, 2], 14, gate.clone()),
                tensor("blk.0.ffn_up.weight", &[256, 2], 14, up.clone()),
            ],
        );
        let map = GgufMap::read(&fused_scratch.path).expect("gguf map");
        let fused = fused_gate_up(&fused_scratch.path, &map, 0, &geometry, &mut stats)
            .expect("packed fuse");
        match &fused {
            ProjectionWeight::KQuant {
                dtype,
                bytes: got,
                inner,
                cols,
            } => {
                assert_eq!((*dtype, *inner, *cols), (14, 256, 4));
                let mut expected = gate;
                expected.extend_from_slice(&up);
                assert_eq!(*got, expected, "fused layout is gate blocks then up blocks");
            }
            other => panic!("expected packed q6_k fuse, got {other:?}"),
        }
        let gate_file = values(
            &fused_scratch.path,
            &map,
            "blk.0.ffn_gate.weight",
            &[256, 2],
        )
        .expect("gate decode");
        let up_file =
            values(&fused_scratch.path, &map, "blk.0.ffn_up.weight", &[256, 2]).expect("up decode");
        let mut file = gate_file;
        file.extend_from_slice(&up_file);
        assert_eq!(
            fused.as_f32_reference().as_ref(),
            transpose_file(&file, 256, 4).as_slice()
        );
    }

    #[test]
    fn real_shape_kquant_geometry_fits_device_budget() {
        // Heretic Qwen3.5-9B Q4_K_M shapes (verified via the GGUF reader):
        // hidden 4096, ffn 12288, 32 layers (24 GDN + 8 attention), vocab
        // 248320. Per-layer dtypes: GDN qkv/gate/out Q4_K, ffn_down Q6_K;
        // attention split q/k/v is mixed-dtype (Q4_K/Q4_K/Q5_K) so qkv+gate
        // fuse to f32, attn_output Q4_K, ffn_down Q4_K; embedding stays f32;
        // untied output head Q6_K.
        fn packed(dtype: u32, elems: u64) -> u64 {
            let (values, bytes) = crate::checkpoint::row_block(dtype).expect("k-quant dtype");
            elems / u64::try_from(values).expect("fits") * u64::try_from(bytes).expect("fits")
        }
        let (hidden, ffn, vocab) = (4096u64, 12_288u64, 248_320u64);
        let gdn_packed = packed(12, hidden * 8192)
            + packed(12, hidden * 4096)
            + 2 * packed(12, hidden * 32)
            + packed(12, hidden * 4096)
            + packed(12, hidden * 2 * ffn)
            + packed(14, ffn * hidden)
            + 4 * 8192 * 4;
        let gdn_f32 = (hidden * 8192
            + hidden * 4096
            + 2 * hidden * 32
            + hidden * 4096
            + hidden * 2 * ffn
            + ffn * hidden
            + 4 * 8192)
            * 4;
        let attn_packed = (hidden * 6144 + hidden * 4096) * 4
            + packed(12, hidden * 4096)
            + packed(12, hidden * 2 * ffn)
            + packed(12, ffn * hidden);
        let attn_f32 =
            (hidden * 6144 + hidden * 4096 + hidden * 4096 + hidden * 2 * ffn + ffn * hidden) * 4;
        let packed_total =
            24 * gdn_packed + 8 * attn_packed + vocab * hidden * 4 + packed(14, hidden * vocab);
        let f32_total = 24 * gdn_f32 + 8 * attn_f32 + 2 * vocab * hidden * 4;
        assert!(
            f32_total > 33 << 30,
            "pre-fix f32 materialization is the reported ~33.4 GiB: {f32_total}"
        );
        assert!(
            packed_total < DEVICE_BUDGET_BYTES,
            "packed residency fits the 24 GiB device budget: {packed_total}"
        );
        assert!(packed_total < 12 << 30, "packed total {packed_total}");
    }

    #[test]
    fn gguf_chatml_specials_register_and_render() {
        use crate::checkpoint::GgufMap;
        use crate::checkpoint::fixture::{
            Scratch, kv_str, kv_str_array, kv_u32, tensor, write_gguf,
        };
        use crate::tokenizer::{ChatMessage, ChatRole};

        // GPT-2 byte alphabet: newline is U+010A.
        let tokens: Vec<&str> = vec![
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "u",
            "s",
            "e",
            "r",
            "\u{010A}",
            "h",
            "i",
            "l",
            "o",
            "a",
            "t",
            "n",
            "y",
            "m",
        ];
        let scratch = Scratch::new("chatml-specials");
        write_gguf(
            &scratch.path,
            &[
                kv_str("general.architecture", ARCHITECTURE),
                kv_str("tokenizer.ggml.model", "gpt2"),
                kv_str("tokenizer.ggml.pre", "qwen35"),
                kv_str_array(TOKENS_KEY, &tokens),
                kv_str_array(MERGES_KEY, &[]),
                kv_u32("tokenizer.ggml.eos_token_id", 0),
            ],
            &[tensor("token_embd.weight", &[1], 0, vec![0; 4])],
        );
        let map = GgufMap::read(&scratch.path).expect("gguf map");
        let loaded = read_tokenizer(&map, &scratch.path).expect("chatml tokenizer loads");
        assert_eq!(loaded.tokenizer.special_id("im_start"), Some(1));
        assert_eq!(loaded.tokenizer.special_id("im_end"), Some(2));
        assert_eq!(loaded.eos, vec![0, 2], "im_end stops generation");
        let messages = [ChatMessage {
            role: ChatRole::User,
            content: "hi".to_owned(),
        }];
        let encoded = loaded
            .tokenizer
            .apply_chat_template(&messages, 4096)
            .expect("chatml renders");
        let enc = |text: &str| {
            loaded
                .tokenizer
                .encode(text, 4096)
                .expect("encode part")
                .ids
        };
        let mut expected = vec![1];
        expected.extend(enc("user\n"));
        expected.extend(enc("hi"));
        expected.push(2);
        expected.extend(enc("\n"));
        expected.push(1);
        expected.extend(enc("assistant\n"));
        assert_eq!(encoded.ids, expected);
    }

    #[test]
    fn gguf_chatml_eos_same_id_as_im_end_loads() {
        use crate::checkpoint::GgufMap;
        use crate::checkpoint::fixture::{
            Scratch, kv_str, kv_str_array, kv_u32, tensor, write_gguf,
        };

        // Real Qwen GGUFs: eos_token_id points at <|im_end|> itself.
        let tokens: Vec<&str> = vec!["<|endoftext|>", "<|im_start|>", "<|im_end|>", "u"];
        let scratch = Scratch::new("chatml-eos-alias");
        write_gguf(
            &scratch.path,
            &[
                kv_str("general.architecture", ARCHITECTURE),
                kv_str("tokenizer.ggml.model", "gpt2"),
                kv_str("tokenizer.ggml.pre", "qwen35"),
                kv_str_array(TOKENS_KEY, &tokens),
                kv_str_array(MERGES_KEY, &[]),
                kv_u32("tokenizer.ggml.eos_token_id", 2),
            ],
            &[tensor("token_embd.weight", &[1], 0, vec![0; 4])],
        );
        let map = GgufMap::read(&scratch.path).expect("gguf map");
        let loaded = read_tokenizer(&map, &scratch.path).expect("eos/im_end alias loads");
        assert_eq!(loaded.tokenizer.special_id("eos"), Some(2));
        assert_eq!(loaded.tokenizer.special_id("im_end"), Some(2));
        assert_eq!(loaded.eos, vec![2]);
    }
    #[test]
    fn quant_mode_selects_packed_kernel() {
        use PackedChoice::{Packed, Reference};
        use PackedUnavailable::{ShaderDisabled, UnsupportedDtype};

        // auto: packed only when the dtype has a kernel and its shader is in.
        assert_eq!(select_packed(8, QuantMode::Auto, true), Ok(Packed));
        assert_eq!(select_packed(14, QuantMode::Auto, true), Ok(Packed));
        assert_eq!(select_packed(14, QuantMode::Auto, false), Ok(Reference));
        assert_eq!(select_packed(1, QuantMode::Auto, true), Ok(Reference));
        // off: always the reference layout, even when packed is possible.
        assert_eq!(select_packed(8, QuantMode::Off, true), Ok(Reference));
        // force: never a silent decode.
        assert_eq!(select_packed(8, QuantMode::Force, true), Ok(Packed));
        assert_eq!(
            select_packed(14, QuantMode::Force, false),
            Err(ShaderDisabled)
        );
        assert_eq!(
            select_packed(1, QuantMode::Force, false),
            Err(UnsupportedDtype)
        );
    }

    #[test]
    fn quant_mode_parses_env_values() {
        for (text, mode) in [
            ("auto", QuantMode::Auto),
            ("force", QuantMode::Force),
            ("OFF", QuantMode::Off),
            (" force ", QuantMode::Force),
        ] {
            assert_eq!(QuantMode::parse(text), Some(mode));
        }
        assert_eq!(QuantMode::parse("fast"), None);
    }
}
