//! Ash loader and dense 52-layer inference for `muse-glimmer` (Muse Glimmer 1.5).
//!
//! Tensor roles, norms, RoPE placement, attention gating and logit head follow
//! `vendor/llama-cpp-sys-4-0.12.0/llama.cpp/src/models/muse-glimmer.cpp` and the
//! captured real header (`INTAKE-step0-headers-2026-12-25.md:18,37-39`):
//! initial unweighted RMSNorm, per-layer pre-norm GQA with QK-norm, interleaved
//! (`LLAMA_ROPE_TYPE_NORM`) RoPE on SWA-4 layers only, sigmoid attention gate
//! from the pre-attention hidden state, post-norms with `eps = 1e-8`, SwiGLU
//! dense FFN, final RMSNorm, `logit_scale` multiplier and tanh softcapping.
//!
//! Real checkpoints are streamed one layer at a time through the shared GGUF
//! quant decoders (`IQ4_XS`, `Q5_K`, `Q6_K`, F32, ...); every dense projection,
//! RMSNorm and SwiGLU dispatches on the bound [`VulkanDevice`]. No tensor
//! layout is invented and there is no CPU fallback for a failed Vulkan dispatch.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)] // ponytail: validated header casts and short tensor-math names

use crate::checkpoint::{
    GgufMap, GgufTensor, GgufValue, decode_gguf_row, decode_gguf_tensor, row_block,
};
use crate::compute::f32_from_bytes;
use crate::decoder_ops_gpu::{RmsNorm, SwiGlu};
use crate::device::VulkanDevice;
use crate::llm::qwen35::loader::{Qwen35Tokenizer, read_tokenizer};
use crate::llm::state::check_cancel;
use crate::matmul::{MatMul, PreparedMatMul};
use honkbox_llm_worker::{LlmError, RequestCancel};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Vendor spelling in real GGUFs (`general.architecture`).
pub const ARCHITECTURE: &str = "muse-glimmer";
/// Canonical family id in the registry.
pub const CANONICAL_ARCHITECTURE: &str = "muse_glimmer";
/// Layer count of Muse Glimmer 1.5 30B, enforced by name.
pub const REQUIRED_LAYERS: usize = 52;
/// Working-set cap for the linear KV state.
pub const MAX_CONTEXT_TOKENS: usize = 1 << 18;
/// Largest header `context_length` admitted (real 1.5 30B header is 1M).
const MAX_HEADER_CONTEXT_TOKENS: usize = 1 << 20;
/// Post-attention and post-FFN norm epsilon (distinct from `rms_eps`).
const POST_NORM_EPS: f32 = 1e-8;

/// Validated geometry of one Muse Glimmer checkpoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuseGlimmerGeometry {
    /// Number of transformer layers (always 52).
    pub layers: usize,
    /// Maximum context in tokens.
    pub context: usize,
    /// Hidden width (`muse-glimmer.embedding_length`).
    pub hidden: usize,
    /// Dense FFN width (`muse-glimmer.feed_forward_length`).
    pub ffn: usize,
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv_heads: usize,
    /// Per-head key/value width (key and value lengths are equal).
    pub head_dim: usize,
    /// Pre-attention / pre-FFN / final RMSNorm epsilon.
    pub rms_eps: f32,
    /// RoPE base frequency for SWA layers.
    pub rope_freq_base: f32,
    /// Final logit tanh softcapping threshold.
    pub final_logit_softcapping: f32,
    /// Multiplier applied before softcapping.
    pub logit_scale: f32,
    /// Sliding window for SWA layers.
    pub sliding_window: usize,
    /// Vocabulary size (from `token_embd.weight`).
    pub vocab: usize,
    /// Per-layer SWA flags from `attention.sliding_window_pattern`.
    pub swa_pattern: [bool; REQUIRED_LAYERS],
}

const fn real_swa_pattern() -> [bool; REQUIRED_LAYERS] {
    let mut pattern = [false; REQUIRED_LAYERS];
    let mut i = 0;
    while i < REQUIRED_LAYERS {
        pattern[i] = i % 4 != 3;
        i += 1;
    }
    pattern
}

/// Exact geometry captured from the real 1.5 30B header; pinned by tests.
pub const REAL_GEOMETRY: MuseGlimmerGeometry = MuseGlimmerGeometry {
    layers: REQUIRED_LAYERS,
    context: 1_048_576,
    hidden: 6656,
    ffn: 19_968,
    heads: 32,
    kv_heads: 2,
    head_dim: 128,
    rms_eps: 1e-5,
    rope_freq_base: 500_000.0,
    final_logit_softcapping: 20.0,
    logit_scale: 0.196_116_14,
    sliding_window: 2048,
    vocab: 202_048,
    swa_pattern: real_swa_pattern(),
};

impl MuseGlimmerGeometry {
    /// Query projection width (`heads * head_dim`).
    #[must_use]
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Key/value projection width (`kv_heads * head_dim`).
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// True when this geometry matches the captured 1.5 30B header.
    #[must_use]
    pub fn is_real_header(&self) -> bool {
        *self == REAL_GEOMETRY
    }
}

/// One loaded Muse Glimmer checkpoint with quantized weights resident on the
/// bound Vulkan device, never expanded to f32 on the host.
pub struct MuseGlimmerModel {
    /// Validated geometry.
    pub geometry: MuseGlimmerGeometry,
    path: PathBuf,
    map: GgufMap,
    ones: Vec<f32>,
    output_norm: Vec<f32>,
    /// Q6_K (or f32) `[vocab, hidden]` lm head resident on device.
    output_head: PreparedMatMul,
    layers: Vec<LayerWeights>,
}

impl std::fmt::Debug for MuseGlimmerModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuseGlimmerModel")
            .field("geometry", &self.geometry)
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    attn_post_norm: Vec<f32>,
    q: PreparedMatMul,
    k: PreparedMatMul,
    v: PreparedMatMul,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate: PreparedMatMul,
    wo: PreparedMatMul,
    ffn_norm: Vec<f32>,
    ffn_post_norm: Vec<f32>,
    ffn_gate: PreparedMatMul,
    ffn_up: PreparedMatMul,
    ffn_down: PreparedMatMul,
}

fn load_error(path: &Path, detail: impl std::fmt::Display) -> LlmError {
    LlmError::Load(format!("ash-llm {}: {detail}", path.display()))
}

fn tensor<'a>(path: &Path, map: &'a GgufMap, name: &str) -> Result<&'a GgufTensor, LlmError> {
    map.get(name)
        .ok_or_else(|| load_error(path, format!("muse-glimmer tensor '{name}' missing")))
}

fn expect_shape(path: &Path, entry: &GgufTensor, shape: &[usize]) -> Result<(), LlmError> {
    // Real Muse GGUFs store 1-D/2-D tensors with rank-4 `[n, m, 1, 1]` ne.
    let meaningful = entry
        .shape
        .iter()
        .rposition(|&dim| dim != 1)
        .map_or(0, |last| last + 1);
    if entry.shape[..meaningful] == *shape {
        Ok(())
    } else {
        Err(load_error(
            path,
            format!(
                "muse-glimmer tensor '{}' has shape {:?}, expected {shape:?}",
                entry.name, entry.shape
            ),
        ))
    }
}

fn check_dtype(path: &Path, entry: &GgufTensor) -> Result<(), LlmError> {
    if row_block(entry.dtype).is_some() {
        Ok(())
    } else {
        Err(load_error(
            path,
            format!(
                "muse-glimmer tensor '{}' has unsupported ggml dtype {}",
                entry.name, entry.dtype
            ),
        ))
    }
}

fn vector(path: &Path, map: &GgufMap, name: &str, len: usize) -> Result<Vec<f32>, LlmError> {
    let entry = tensor(path, map, name)?;
    check_dtype(path, entry)?;
    expect_shape(path, entry, &[len])?;
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read failed: {error}")))?;
    decode_gguf_tensor(&bytes, entry)
        .map_err(|error| load_error(path, format!("tensor '{name}' decode failed: {error}")))
}

/// Upload a GGUF projection in its file layout `[cols, inner]` to a resident
/// quantized GPU buffer; f32 fixtures are transposed into `[inner, cols]` for
/// the f32 matmul kernel. No f32 materialization for `IQ4_XS`, `Q5_K` or `Q6_K`.
fn packed_matrix(
    device: &Arc<VulkanDevice>,
    path: &Path,
    map: &GgufMap,
    name: &str,
    input: usize,
    output: usize,
) -> Result<PreparedMatMul, LlmError> {
    let entry = tensor(path, map, name)?;
    check_dtype(path, entry)?;
    expect_shape(path, entry, &[input, output])?;
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read failed: {error}")))?;
    let device = Arc::clone(device);
    let err = |detail: String| load_error(path, format!("tensor '{name}' {detail}"));
    let prepared = match entry.dtype {
        23 => PreparedMatMul::resident_iq4_xs(device, &bytes, input, output)
            .map_err(|error| err(format!("IQ4_XS resident upload failed: {error}")))?,
        13 => PreparedMatMul::resident_q5k(device, &bytes, input, output)
            .map_err(|error| err(format!("Q5_K resident upload failed: {error}")))?,
        14 => PreparedMatMul::resident_q6k(device, &bytes, input, output)
            .map_err(|error| err(format!("Q6_K resident upload failed: {error}")))?,
        0 => {
            let values = f32_from_bytes(&bytes);
            let mut transposed = vec![0.0; input * output];
            for i in 0..input {
                for c in 0..output {
                    transposed[i * output + c] = values[c * input + i];
                }
            }
            PreparedMatMul::resident(device, &transposed, input, output)
                .map_err(|error| err(format!("f32 resident upload failed: {error}")))?
        }
        other => {
            return Err(err(format!(
                "dtype {other} has no GPU-resident Muse projection kernel"
            )));
        }
    };
    Ok(prepared)
}

fn metadata_prefix(map: &GgufMap) -> Result<&'static str, LlmError> {
    if map.get_metadata("muse-glimmer.block_count").is_some() {
        Ok(ARCHITECTURE)
    } else if map.get_metadata("muse_glimmer.block_count").is_some() {
        Ok(CANONICAL_ARCHITECTURE)
    } else {
        Err(LlmError::Load(format!(
            "ash-llm: muse-glimmer header lacks '{ARCHITECTURE}.block_count' and '{CANONICAL_ARCHITECTURE}.block_count'"
        )))
    }
}

fn arch_u64(map: &GgufMap, path: &Path, prefix: &str, field: &str) -> Result<usize, LlmError> {
    let key = format!("{prefix}.{field}");
    let value = match map.get_metadata(&key) {
        Some(GgufValue::Uint32(value)) => u64::from(*value),
        Some(GgufValue::Uint64(value)) => *value,
        Some(GgufValue::Int64(value)) if *value >= 0 => *value as u64,
        Some(GgufValue::Int32(value)) if *value >= 0 => *value as u64,
        Some(_) => {
            return Err(load_error(
                path,
                format!("metadata '{key}' must be unsigned"),
            ));
        }
        None => return Err(load_error(path, format!("metadata '{key}' missing"))),
    };
    usize::try_from(value).map_err(|_| load_error(path, format!("metadata '{key}' exceeds usize")))
}

fn arch_f32(map: &GgufMap, path: &Path, prefix: &str, field: &str) -> Result<f32, LlmError> {
    let key = format!("{prefix}.{field}");
    match map.get_metadata(&key) {
        Some(GgufValue::Float32(value)) => Ok(*value),
        Some(GgufValue::Float64(value)) => Ok(*value as f32),
        Some(_) => Err(load_error(path, format!("metadata '{key}' must be float"))),
        None => Err(load_error(path, format!("metadata '{key}' missing"))),
    }
}

fn read_geometry(map: &GgufMap, path: &Path) -> Result<MuseGlimmerGeometry, LlmError> {
    let prefix = metadata_prefix(map)?;
    let layers = arch_u64(map, path, prefix, "block_count")?;
    if layers != REQUIRED_LAYERS {
        return Err(load_error(
            path,
            format!(
                "muse-glimmer '{prefix}.block_count' = {layers}, expected {REQUIRED_LAYERS} (Muse Glimmer 1.5 30B)"
            ),
        ));
    }
    let context = arch_u64(map, path, prefix, "context_length")?;
    if context == 0 || context > MAX_HEADER_CONTEXT_TOKENS {
        return Err(load_error(
            path,
            format!(
                "muse-glimmer '{prefix}.context_length' = {context}, expected 1..={MAX_HEADER_CONTEXT_TOKENS}"
            ),
        ));
    }
    let hidden = arch_u64(map, path, prefix, "embedding_length")?;
    let ffn = arch_u64(map, path, prefix, "feed_forward_length")?;
    let heads = arch_u64(map, path, prefix, "attention.head_count")?;
    let kv_heads = arch_u64(map, path, prefix, "attention.head_count_kv")?;
    let key_length = arch_u64(map, path, prefix, "attention.key_length")?;
    let value_length = arch_u64(map, path, prefix, "attention.value_length")?;
    let rms_eps = arch_f32(map, path, prefix, "attention.layer_norm_rms_epsilon")?;
    let rope_freq_base = arch_f32(map, path, prefix, "rope.freq_base")?;
    let final_logit_softcapping = arch_f32(map, path, prefix, "final_logit_softcapping")?;
    let logit_scale = arch_f32(map, path, prefix, "logit_scale")?;
    let sliding_window = arch_u64(map, path, prefix, "attention.sliding_window")?;
    if hidden == 0 || ffn == 0 || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
        return Err(load_error(
            path,
            "muse-glimmer geometry: hidden/ffn/heads must be positive and heads divisible by head_count_kv",
        ));
    }
    if key_length != value_length || key_length == 0 || !key_length.is_multiple_of(2) {
        return Err(load_error(
            path,
            format!(
                "muse-glimmer geometry: key_length={key_length} and value_length={value_length} must be equal, positive and even"
            ),
        ));
    }
    if rms_eps <= 0.0
        || rope_freq_base <= 0.0
        || final_logit_softcapping <= 0.0
        || logit_scale <= 0.0
        || sliding_window == 0
    {
        return Err(load_error(
            path,
            "muse-glimmer geometry: eps, freq_base, softcapping, logit_scale and sliding_window must be positive",
        ));
    }
    let pattern_key = format!("{prefix}.attention.sliding_window_pattern");
    let Some(entries) = map
        .read_array(path, &pattern_key)
        .map_err(|error| load_error(path, error))?
    else {
        return Err(load_error(
            path,
            format!("metadata '{pattern_key}' missing"),
        ));
    };
    if entries.len() != REQUIRED_LAYERS {
        return Err(load_error(
            path,
            format!(
                "muse-glimmer '{pattern_key}' has {} entries, expected {REQUIRED_LAYERS}",
                entries.len()
            ),
        ));
    }
    let mut swa_pattern = [false; REQUIRED_LAYERS];
    for (index, entry) in entries.iter().enumerate() {
        swa_pattern[index] = match entry {
            GgufValue::Uint8(0)
            | GgufValue::Int8(0)
            | GgufValue::Uint16(0)
            | GgufValue::Int16(0)
            | GgufValue::Uint32(0)
            | GgufValue::Int32(0)
            | GgufValue::Uint64(0)
            | GgufValue::Int64(0)
            | GgufValue::Bool(false) => false,
            GgufValue::Uint8(1)
            | GgufValue::Int8(1)
            | GgufValue::Uint16(1)
            | GgufValue::Int16(1)
            | GgufValue::Uint32(1)
            | GgufValue::Int32(1)
            | GgufValue::Uint64(1)
            | GgufValue::Int64(1)
            | GgufValue::Bool(true) => true,
            _ => {
                return Err(load_error(
                    path,
                    format!("muse-glimmer '{pattern_key}' entry {index} is not 0 or 1: {entry:?}"),
                ));
            }
        };
    }
    let embd = tensor(path, map, "token_embd.weight")?;
    let meaningful = embd
        .shape
        .iter()
        .rposition(|&dim| dim != 1)
        .map_or(0, |last| last + 1);
    let vocab = embd
        .shape
        .get(1..meaningful)
        .and_then(|dims| dims.first().copied())
        .ok_or_else(|| {
            load_error(
                path,
                "muse-glimmer 'token_embd.weight' lacks [hidden, vocab] dimensions",
            )
        })?;
    Ok(MuseGlimmerGeometry {
        layers,
        context,
        hidden,
        ffn,
        heads,
        kv_heads,
        head_dim: key_length,
        rms_eps,
        rope_freq_base,
        final_logit_softcapping,
        logit_scale,
        sliding_window,
        vocab,
        swa_pattern,
    })
}

fn validate_shapes(
    path: &Path,
    map: &GgufMap,
    geometry: &MuseGlimmerGeometry,
) -> Result<(), LlmError> {
    let g = geometry;
    let h = g.hidden;
    let q_w = g.q_width();
    let kv_w = g.kv_width();
    let ffn = g.ffn;
    let hd = g.head_dim;
    vector(path, map, "output_norm.weight", h)?;
    expect_shape(path, tensor(path, map, "token_embd.weight")?, &[h, g.vocab])?;
    expect_shape(path, tensor(path, map, "output.weight")?, &[h, g.vocab])?;
    for i in 0..g.layers {
        let p = |role: &str| format!("blk.{i}.{role}");
        vector(path, map, &p("attn_norm.weight"), h)?;
        vector(path, map, &p("post_attention_norm.weight"), h)?;
        vector(path, map, &p("attn_q_norm.weight"), hd)?;
        vector(path, map, &p("attn_k_norm.weight"), hd)?;
        vector(path, map, &p("ffn_norm.weight"), h)?;
        vector(path, map, &p("post_ffw_norm.weight"), h)?;
        expect_shape(path, tensor(path, map, &p("attn_q.weight"))?, &[h, q_w])?;
        expect_shape(path, tensor(path, map, &p("attn_k.weight"))?, &[h, kv_w])?;
        expect_shape(path, tensor(path, map, &p("attn_v.weight"))?, &[h, kv_w])?;
        expect_shape(path, tensor(path, map, &p("attn_gate.weight"))?, &[h, q_w])?;
        expect_shape(
            path,
            tensor(path, map, &p("attn_output.weight"))?,
            &[q_w, h],
        )?;
        expect_shape(path, tensor(path, map, &p("ffn_gate.weight"))?, &[h, ffn])?;
        expect_shape(path, tensor(path, map, &p("ffn_up.weight"))?, &[h, ffn])?;
        expect_shape(path, tensor(path, map, &p("ffn_down.weight"))?, &[ffn, h])?;
    }
    Ok(())
}

/// Load a Muse Glimmer GGUF and its GPT-2 byte-BPE tokenizer.
///
/// # Errors
///
/// [`LlmError::Load`] for a non-52-layer header, wrong geometry/tensor shape,
/// unsupported quant dtype, missing tokenizer or a read/decode failure.
pub fn load(
    path: &Path,
    device: &Arc<VulkanDevice>,
) -> Result<(MuseGlimmerModel, Qwen35Tokenizer), LlmError> {
    let map = GgufMap::read(path)
        .map_err(|error| LlmError::Load(format!("ash-llm {}: {error}", path.display())))?;
    let geometry = read_geometry(&map, path)?;
    validate_shapes(path, &map, &geometry)?;
    let output_norm = vector(path, &map, "output_norm.weight", geometry.hidden)?;
    let tokenizer = read_tokenizer(&map, path)?;
    if tokenizer.tokenizer.profile() != crate::tokenizer::TokenizerProfile::MuseGlimmer {
        return Err(load_error(
            path,
            "tokenizer.ggml.pre must be 'llama4' for muse-glimmer",
        ));
    }
    let matmul = MatMul::new(Arc::clone(device))
        .map_err(|error| load_error(path, format!("matmul init failed: {error}")))?;
    let output_head = packed_matrix(
        device,
        path,
        &map,
        "output.weight",
        geometry.hidden,
        geometry.vocab,
    )?;
    let g = &geometry;
    let mut layers = Vec::with_capacity(g.layers);
    for il in 0..g.layers {
        let p = |role: &str| format!("blk.{il}.{role}");
        layers.push(LayerWeights {
            attn_norm: vector(path, &map, &p("attn_norm.weight"), g.hidden)?,
            attn_post_norm: vector(path, &map, &p("post_attention_norm.weight"), g.hidden)?,
            q: packed_matrix(
                device,
                path,
                &map,
                &p("attn_q.weight"),
                g.hidden,
                g.q_width(),
            )?,
            k: packed_matrix(
                device,
                path,
                &map,
                &p("attn_k.weight"),
                g.hidden,
                g.kv_width(),
            )?,
            v: packed_matrix(
                device,
                path,
                &map,
                &p("attn_v.weight"),
                g.hidden,
                g.kv_width(),
            )?,
            q_norm: vector(path, &map, &p("attn_q_norm.weight"), g.head_dim)?,
            k_norm: vector(path, &map, &p("attn_k_norm.weight"), g.head_dim)?,
            gate: packed_matrix(
                device,
                path,
                &map,
                &p("attn_gate.weight"),
                g.hidden,
                g.q_width(),
            )?,
            wo: packed_matrix(
                device,
                path,
                &map,
                &p("attn_output.weight"),
                g.q_width(),
                g.hidden,
            )?,
            ffn_norm: vector(path, &map, &p("ffn_norm.weight"), g.hidden)?,
            ffn_post_norm: vector(path, &map, &p("post_ffw_norm.weight"), g.hidden)?,
            ffn_gate: packed_matrix(device, path, &map, &p("ffn_gate.weight"), g.hidden, g.ffn)?,
            ffn_up: packed_matrix(device, path, &map, &p("ffn_up.weight"), g.hidden, g.ffn)?,
            ffn_down: packed_matrix(device, path, &map, &p("ffn_down.weight"), g.ffn, g.hidden)?,
        });
    }
    drop(matmul);
    Ok((
        MuseGlimmerModel {
            geometry,
            path: path.to_path_buf(),
            map,
            ones: vec![1.0; geometry.hidden],
            output_norm,
            output_head,
            layers,
        },
        tokenizer,
    ))
}

impl MuseGlimmerModel {
    fn layer(&self, index: usize) -> &LayerWeights {
        &self.layers[index]
    }

    /// Decode exactly one row of `token_embd.weight` without loading the table.
    fn embedding_row(&self, token: u32) -> Result<Vec<f32>, LlmError> {
        let entry = tensor(&self.path, &self.map, "token_embd.weight")?;
        let index =
            usize::try_from(token).map_err(|_| load_error(&self.path, "token id exceeds usize"))?;
        if index >= self.geometry.vocab {
            return Err(load_error(
                &self.path,
                format!(
                    "token id {token} outside vocabulary {}",
                    self.geometry.vocab
                ),
            ));
        }
        let (values_per_block, bytes_per_block) = row_block(entry.dtype)
            .ok_or_else(|| load_error(&self.path, "token_embd.weight unsupported dtype"))?;
        if !self.geometry.hidden.is_multiple_of(values_per_block) {
            return Err(load_error(
                &self.path,
                "token_embd.weight hidden width is not a whole number of quant blocks",
            ));
        }
        let row_values = self.geometry.hidden;
        let row_bytes = row_values / values_per_block * bytes_per_block;
        let start = self.map.data_start()
            + u64::try_from(entry.offset + index * row_bytes)
                .map_err(|_| load_error(&self.path, "tensor offset exceeds u64"))?;
        let mut file = File::open(&self.path)
            .map_err(|error| load_error(&self.path, format!("open failed: {error}")))?;
        file.seek(SeekFrom::Start(start))
            .map_err(|error| load_error(&self.path, format!("seek failed: {error}")))?;
        let mut bytes = vec![0_u8; row_bytes];
        file.read_exact(&mut bytes)
            .map_err(|error| load_error(&self.path, format!("read failed: {error}")))?;
        let mut out = vec![0.0_f32; row_values];
        decode_gguf_row(entry.dtype, &bytes, &mut out).map_err(|error| {
            load_error(
                &self.path,
                format!("token_embd row {index} decode failed: {error}"),
            )
        })?;
        Ok(out)
    }
}

/// One layer's causal KV cache, pruned to `window` tokens for SWA layers.
#[derive(Debug, Clone)]
struct LayerKv {
    /// Token-major `[tokens, kv_heads, head_dim]`.
    k: Vec<f32>,
    /// Token-major `[tokens, kv_heads, head_dim]`.
    v: Vec<f32>,
    window: Option<usize>,
}

/// Request-local Muse Glimmer decode state (exact clone for prefix reuse).
#[derive(Debug, Clone)]
pub struct MuseGlimmerState {
    len: usize,
    layers: Vec<LayerKv>,
}

impl MuseGlimmerState {
    /// Empty state positioned at token 0.
    #[must_use]
    pub fn new(geometry: &MuseGlimmerGeometry) -> Self {
        Self {
            len: 0,
            layers: geometry
                .swa_pattern
                .iter()
                .map(|&swa| LayerKv {
                    k: Vec::new(),
                    v: Vec::new(),
                    window: swa.then_some(geometry.sliding_window),
                })
                .collect(),
        }
    }

    /// Number of tokens already decoded into this state.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been decoded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Exact KV payload bytes held by this state.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| (layer.k.len() + layer.v.len()) * std::mem::size_of::<f32>())
            .sum()
    }
}

/// Device-bound primitives for one Muse Glimmer session.
pub struct MuseGlimmerOps<'a> {
    /// Resident quantized projection kernel (all projections dispatch here).
    pub matmul: &'a MatMul,
    /// Device RMSNorm/QK-norm pipeline.
    pub rms_norm: &'a RmsNorm,
    /// Device SwiGLU pipeline.
    pub swiglu: &'a SwiGlu,
}

fn project(
    ops: &MuseGlimmerOps<'_>,
    input: &[f32],
    rhs: &PreparedMatMul,
) -> Result<Vec<f32>, LlmError> {
    ops.matmul
        .run_prepared(rhs, input, 1)
        .map_err(|error| LlmError::Decode(error.to_string()))
}

fn norm(
    ops: &MuseGlimmerOps<'_>,
    input: &[f32],
    gain: &[f32],
    eps: f32,
) -> Result<Vec<f32>, LlmError> {
    let cols = input.len();
    ops.rms_norm
        .run(input, 1, cols, gain, eps)
        .map_err(|error| LlmError::Decode(error.to_string()))
}

fn qk_norm(
    ops: &MuseGlimmerOps<'_>,
    input: &[f32],
    heads: usize,
    head_dim: usize,
    gain: &[f32],
    eps: f32,
) -> Result<Vec<f32>, LlmError> {
    ops.rms_norm
        .qk_norm(input, 1, heads, head_dim, gain, eps)
        .map_err(|error| LlmError::Decode(error.to_string()))
}

/// Interleaved-pair RoPE (`LLAMA_ROPE_TYPE_NORM`) over `[heads, head_dim]`.
fn rope_interleaved(values: &mut [f32], heads: usize, head_dim: usize, position: u64, theta: f32) {
    let half = head_dim / 2;
    for j in 0..half {
        let exponent = f64::from(2 * (j as u32)) / f64::from(head_dim as u32);
        let freq = 1.0 / f64::from(theta).powf(exponent);
        let angle = position as f64 * freq;
        let (cos, sin) = (angle.cos() as f32, angle.sin() as f32);
        for head in 0..heads {
            let at = head * head_dim + 2 * j;
            let (x, y) = (values[at], values[at + 1]);
            values[at] = x * cos - y * sin;
            values[at + 1] = x * sin + y * cos;
        }
    }
}

/// Grouped-query causal attention over one layer's cached K/V.
fn attend(q: &[f32], layer: &LayerKv, geometry: &MuseGlimmerGeometry) -> Vec<f32> {
    let g = geometry;
    let tokens = layer.k.len() / g.kv_width();
    let group = g.heads / g.kv_heads;
    let scale = 1.0 / (g.head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; g.q_width()];
    for head in 0..g.heads {
        let kv_head = head / group;
        let mut scores = vec![0.0_f32; tokens];
        let mut max_score = f32::NEG_INFINITY;
        for (token, score) in scores.iter_mut().enumerate() {
            let kv_at = token * g.kv_width() + kv_head * g.head_dim;
            let mut dot = 0.0_f32;
            for j in 0..g.head_dim {
                dot += q[head * g.head_dim + j] * layer.k[kv_at + j];
            }
            *score = dot * scale;
            max_score = max_score.max(*score);
        }
        let mut denom = 0.0_f32;
        for score in &mut scores {
            *score = (*score - max_score).exp();
            denom += *score;
        }
        for (token, weight) in scores.iter().enumerate() {
            let kv_at = token * g.kv_width() + kv_head * g.head_dim;
            let share = weight / denom;
            for j in 0..g.head_dim {
                out[head * g.head_dim + j] += share * layer.v[kv_at + j];
            }
        }
    }
    out
}

/// Decode `tokens` into `state` and return the final token's logits.
///
/// Every dense projection, norm and SwiGLU runs on the bound Vulkan device; a
/// dispatch error is returned by name with no CPU fallback.
///
/// # Errors
///
/// [`LlmError::Cancelled`] on cancellation, [`LlmError::Load`] on a GGUF read
/// or decode failure, [`LlmError::Decode`] on a Vulkan dispatch failure.
pub fn decode_tokens(
    model: &MuseGlimmerModel,
    ops: &MuseGlimmerOps<'_>,
    state: &mut MuseGlimmerState,
    tokens: &[u32],
    cancel: &RequestCancel,
) -> Result<Vec<f32>, LlmError> {
    let g = &model.geometry;
    let mut logits = Vec::new();
    for &token in tokens {
        check_cancel(cancel)?;
        let position = state.len as u64;
        let mut cur = norm(ops, &model.embedding_row(token)?, &model.ones, g.rms_eps)?;
        for il in 0..g.layers {
            let w = model.layer(il);
            let attn_inp = norm(ops, &cur, &w.attn_norm, g.rms_eps)?;
            let mut q = project(ops, &attn_inp, &w.q)?;
            let mut k = project(ops, &attn_inp, &w.k)?;
            let v = project(ops, &attn_inp, &w.v)?;
            q = qk_norm(ops, &q, g.heads, g.head_dim, &w.q_norm, g.rms_eps)?;
            k = qk_norm(ops, &k, g.kv_heads, g.head_dim, &w.k_norm, g.rms_eps)?;
            if g.swa_pattern[il] {
                rope_interleaved(&mut q, g.heads, g.head_dim, position, g.rope_freq_base);
                rope_interleaved(&mut k, g.kv_heads, g.head_dim, position, g.rope_freq_base);
            }
            let layer_kv = &mut state.layers[il];
            layer_kv.k.extend_from_slice(&k);
            layer_kv.v.extend_from_slice(&v);
            if let Some(window) = layer_kv.window
                && layer_kv.k.len() > window * g.kv_width()
            {
                let keep = window * g.kv_width();
                layer_kv.k.drain(..layer_kv.k.len() - keep);
                layer_kv.v.drain(..layer_kv.v.len() - keep);
            }
            let mut attn_out = attend(&q, layer_kv, g);
            let gate = project(ops, &attn_inp, &w.gate)?;
            for (value, &g_value) in attn_out.iter_mut().zip(&gate) {
                *value *= 1.0 / (1.0 + (-g_value).exp());
            }
            let o = project(ops, &attn_out, &w.wo)?;
            let o = norm(ops, &o, &w.attn_post_norm, POST_NORM_EPS)?;
            let ffn_inp: Vec<f32> = o.iter().zip(&cur).map(|(&a, &b)| a + b).collect();
            let ffn_normed = norm(ops, &ffn_inp, &w.ffn_norm, g.rms_eps)?;
            let gate = project(ops, &ffn_normed, &w.ffn_gate)?;
            let up = project(ops, &ffn_normed, &w.ffn_up)?;
            let activated = ops
                .swiglu
                .run(&gate, &up)
                .map_err(|error| LlmError::Decode(error.to_string()))?;
            let down = project(ops, &activated, &w.ffn_down)?;
            let down = norm(ops, &down, &w.ffn_post_norm, POST_NORM_EPS)?;
            cur = down.iter().zip(&ffn_inp).map(|(&a, &b)| a + b).collect();
        }
        let normalized = norm(ops, &cur, &model.output_norm, g.rms_eps)?;
        logits = project(ops, &normalized, &model.output_head)?;
        let cap = g.final_logit_softcapping;
        for value in &mut logits {
            *value = cap * (*value * g.logit_scale / cap).tanh();
        }
        state.len += 1;
    }
    Ok(logits)
}

#[cfg(test)]
mod tests;
