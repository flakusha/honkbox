//! Ash loader for `nemochonk` with explicit CPU / GPU / Hybrid placement.
//!
//! Dense matrices are decoded with [`decode_gguf_tensor`] and uploaded as
//! [`PreparedMatMul`] when resident. Token embeddings and latent MoE experts
//! stay `SparseRows` on the host: reading one token or one expert decodes only
//! the rows requested, so the 512-expert tables are never materialized to f32.
//! A GPU or Hybrid placement never silently falls back to CPU: if the bound
//! Vulkan device is CPU-only, load fails by name.

// GGUF byte offsets/sizes are bounded by the admitted file; d/v/r/k/h mirror upstream.
#![allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
use super::admit::{self, FfnRole, Geometry};
use crate::checkpoint::{
    GgufMap, GgufValue, SparseRows, decode_gguf_row, decode_gguf_tensor, row_block,
};
use crate::device::{DeviceType, VulkanDevice};
use crate::llm::qwen35::loader::{MERGES_KEY, TOKEN_TYPE_KEY, TOKENS_KEY};
use crate::matmul::{MatMul, PreparedMatMul};
use crate::tokenizer::{
    BpeAsset, PreTokenizer, SpecialTokenMeta, TokenType, Tokenizer, TokenizerMetadata,
};
use honkbox_llm_worker::{ChatMessage, LlmError, Role};
use std::path::Path;
use std::sync::Arc;

/// Maximum resident KV tokens per session (header declares 1_048_576).
pub const MAX_KV_TOKENS: usize = admit::MAX_CONTEXT_TOKENS;
/// Environment override for the default placement (default: `gpu`, all dense
/// weights resident; experts always host-sparse).
pub const PLACEMENT_ENV: &str = "HONKBOX_ASH_NEMOCHONK_PLACEMENT";
const BOS: &str = "<s>";
const EOS: &str = "</s>";
const SYSTEM_OPEN: &str = "[SYSTEM_PROMPT]";
const SYSTEM_CLOSE: &str = "[/SYSTEM_PROMPT]";
const SETTINGS: &str = "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]";
const INST_OPEN: &str = "[INST]";
const INST_CLOSE: &str = "[/INST]";

fn load_error(path: &Path, detail: impl std::fmt::Display) -> LlmError {
    LlmError::Load(format!("ash-llm {}: {detail}", path.display()))
}

fn vk_error(path: &Path, detail: impl std::fmt::Display) -> LlmError {
    LlmError::Load(format!(
        "ash-llm {}: Vulkan error: {detail}",
        path.display()
    ))
}

/// Explicit weight placement; no implicit fallback is performed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// All dense weights host-staged in f32, computed on the CPU Vulkan device.
    Cpu,
    /// Every dense weight uploaded to the bound Vulkan device; experts stay
    /// host-sparse.
    Gpu,
    /// First `gpu_dense_layers` logical layers plus global weights on device;
    /// the rest host-staged. Experts stay host-sparse in all modes.
    Hybrid { gpu_dense_layers: usize },
}

impl Placement {
    /// Parse the explicit placement env value (`cpu`, `gpu`, `hybrid:N`).
    pub fn parse(value: &str) -> Result<Self, LlmError> {
        match value.trim() {
            "" | "gpu" => Ok(Self::Gpu),
            "cpu" => Ok(Self::Cpu),
            other => {
                let Some(rest) = other.strip_prefix("hybrid:") else {
                    return Err(LlmError::Load(format!(
                        "ash-llm nemochonk: unknown {PLACEMENT_ENV}='{value}' (expected cpu, gpu, hybrid:N)"
                    )));
                };
                let layers: usize = rest.parse().map_err(|_| {
                    LlmError::Load(format!(
                        "ash-llm nemochonk: invalid {PLACEMENT_ENV}='{value}' (hybrid:N needs a layer count)"
                    ))
                })?;
                Ok(Self::Hybrid {
                    gpu_dense_layers: layers,
                })
            }
        }
    }

    /// Read [`PLACEMENT_ENV`] (default `Gpu`).
    pub fn from_env() -> Result<Self, LlmError> {
        match std::env::var(PLACEMENT_ENV) {
            Ok(value) => Self::parse(&value),
            Err(_) => Ok(Self::Gpu),
        }
    }

    fn keeps_on_device(self, layer: Option<usize>) -> bool {
        match self {
            Self::Cpu => false,
            Self::Gpu => true,
            Self::Hybrid { gpu_dense_layers } => layer.is_none_or(|index| index < gpu_dense_layers),
        }
    }
}

/// One dense f32 weight, optionally resident on the Vulkan device.
pub struct DenseWeight {
    inner: usize,
    cols: usize,
    values: Vec<f32>,
    prepared: Option<PreparedMatMul>,
}

impl std::fmt::Debug for DenseWeight {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DenseWeight")
            .field("inner", &self.inner)
            .field("cols", &self.cols)
            .field("device_resident", &self.prepared.is_some())
            .field("bytes", &(self.values.len() * 4))
            .finish_non_exhaustive()
    }
}

impl DenseWeight {
    /// Compute `lhs` (`rows x inner`) times this weight (`inner x cols`).
    pub fn run(&self, matmul: &MatMul, lhs: &[f32], rows: usize) -> Result<Vec<f32>, LlmError> {
        if let Some(prepared) = &self.prepared {
            return matmul
                .run_prepared(prepared, lhs, rows)
                .map_err(|error| LlmError::Load(format!("ash-llm nemochonk matmul: {error}")));
        }
        matmul
            .run(lhs, &self.values, rows, self.inner, self.cols)
            .map_err(|error| LlmError::Load(format!("ash-llm nemochonk matmul: {error}")))
    }

    #[cfg(test)]
    pub(crate) fn from_f32(values: Vec<f32>, inner: usize, cols: usize) -> Self {
        Self {
            inner,
            cols,
            values,
            prepared: None,
        }
    }

    fn host_bytes(&self) -> usize {
        self.values.len() * 4
    }

    fn device_bytes(&self) -> usize {
        if self.prepared.is_some() {
            self.host_bytes()
        } else {
            0
        }
    }
}

fn read_weight(
    path: &Path,
    map: &GgufMap,
    name: &str,
    shape: &[usize],
    device: &Arc<VulkanDevice>,
    resident: bool,
) -> Result<DenseWeight, LlmError> {
    let tensor = admit::tensor(map, path, name)?;
    let expected = [shape[0], shape[1], 1, 1];
    if tensor.shape != expected {
        return Err(load_error(
            path,
            format!(
                "tensor '{name}' shape {:?} is not {expected:?}",
                tensor.shape
            ),
        ));
    }
    let (inner, cols) = (shape[0], shape[1]);
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read: {error}")))?;
    let values = decode_gguf_tensor(&bytes, tensor)
        .map_err(|error| load_error(path, format!("tensor '{name}' decode: {error}")))?;
    let prepared = if resident {
        Some(
            PreparedMatMul::resident(Arc::clone(device), &values, inner, cols)
                .map_err(|error| vk_error(path, format!("prepare '{name}': {error}")))?,
        )
    } else {
        None
    };
    Ok(DenseWeight {
        inner,
        cols,
        values,
        prepared,
    })
}

fn read_vec(path: &Path, map: &GgufMap, name: &str, shape: &[usize]) -> Result<Vec<f32>, LlmError> {
    let tensor = admit::tensor(map, path, name)?;
    let expected = [shape[0], *shape.get(1).unwrap_or(&1), 1, 1];
    if tensor.shape != expected {
        return Err(load_error(
            path,
            format!(
                "tensor '{name}' shape {:?} is not {expected:?}",
                tensor.shape
            ),
        ));
    }
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read: {error}")))?;
    decode_gguf_tensor(&bytes, tensor)
        .map_err(|error| load_error(path, format!("tensor '{name}' decode: {error}")))
}

fn sparse_matrix(
    path: &Path,
    map: &GgufMap,
    name: &str,
    inner: usize,
) -> Result<(SparseRows, u32), LlmError> {
    let tensor = admit::tensor(map, path, name)?;
    let Some((vals, bytes)) = row_block(tensor.dtype) else {
        return Err(load_error(
            path,
            format!("tensor '{name}' dtype {} has no row decoder", tensor.dtype),
        ));
    };
    if !inner.is_multiple_of(vals) {
        return Err(load_error(
            path,
            format!("tensor '{name}' row width {inner} not aligned to {vals}"),
        ));
    }
    let row_bytes = ((inner / vals) * bytes) as u64;
    let rows = SparseRows::open(path, map, name, row_bytes)
        .map_err(|error| load_error(path, format!("open '{name}': {error}")))?;
    Ok((rows, tensor.dtype))
}

fn read_token_embedding(
    sparse: &SparseRows,
    dtype: u32,
    hidden: usize,
    token: usize,
) -> Result<Vec<f32>, LlmError> {
    let (vals, _) = row_block(dtype).ok_or_else(|| {
        LlmError::Load(format!(
            "ash-llm nemochonk: embedding dtype {dtype} has no row decoder"
        ))
    })?;
    let row_bytes = sparse.row_bytes() as usize;
    let mut staging = vec![0_u8; row_bytes];
    sparse
        .read_range(token as u64 * row_bytes as u64, &mut staging)
        .map_err(|error| {
            LlmError::Load(format!(
                "ash-llm nemochonk: token embedding {token}: {error}"
            ))
        })?;
    let mut row = vec![0.0; hidden];
    decode_gguf_row(dtype, &staging, &mut row).map_err(|error| {
        LlmError::Load(format!(
            "ash-llm nemochonk: token embedding {token} decode ({row_bytes} bytes/row, {vals} vals/block): {error}"
        ))
    })?;
    Ok(row)
}

/// Host-sparse latent expert pair `ffn_up_exps` / `ffn_down_exps`.
#[derive(Debug)]
pub struct ExpertPair {
    up: SparseRows,
    down: SparseRows,
    up_dtype: u32,
    down_dtype: u32,
    latent: usize,
    ffn: usize,
    experts: usize,
}

impl ExpertPair {
    fn open(path: &Path, map: &GgufMap, layer: usize, g: &Geometry) -> Result<Self, LlmError> {
        let up_name = format!("blk.{layer}.ffn_up_exps.weight");
        let down_name = format!("blk.{layer}.ffn_down_exps.weight");
        let (up, up_dtype) = sparse_matrix(path, map, &up_name, g.moe_latent)?;
        let (down, down_dtype) = sparse_matrix(path, map, &down_name, g.expert_ffn)?;
        Ok(Self {
            up,
            down,
            up_dtype,
            down_dtype,
            latent: g.moe_latent,
            ffn: g.expert_ffn,
            experts: g.n_expert,
        })
    }

    /// Decode one expert into `[latent, ffn]` up and `[ffn, latent]` down rhs
    /// matrices (ggml `[inner, cols]` layout).
    pub fn read(&self, expert: usize) -> Result<(Vec<f32>, Vec<f32>), LlmError> {
        if expert >= self.experts {
            return Err(LlmError::Load(format!(
                "ash-llm nemochonk: expert {expert} out of range (0..{})",
                self.experts
            )));
        }
        let up_row_bytes = self.up.row_bytes() as usize;
        let down_row_bytes = self.down.row_bytes() as usize;
        let mut up_staging = vec![0_u8; self.ffn * up_row_bytes];
        let mut down_staging = vec![0_u8; self.latent * down_row_bytes];
        self.up
            .read_range(
                expert as u64 * self.ffn as u64 * up_row_bytes as u64,
                &mut up_staging,
            )
            .map_err(|error| {
                LlmError::Load(format!("ash-llm nemochonk up expert {expert}: {error}"))
            })?;
        self.down
            .read_range(
                expert as u64 * self.latent as u64 * down_row_bytes as u64,
                &mut down_staging,
            )
            .map_err(|error| {
                LlmError::Load(format!("ash-llm nemochonk down expert {expert}: {error}"))
            })?;

        let mut up = vec![0.0; self.latent * self.ffn];
        let mut up_row = vec![0.0; self.latent];
        for (col, chunk) in up_staging.chunks_exact(up_row_bytes).enumerate() {
            decode_gguf_row(self.up_dtype, chunk, &mut up_row).map_err(|error| {
                LlmError::Load(format!("ash-llm nemochonk up expert {expert} row: {error}"))
            })?;
            for (row, &value) in up_row.iter().enumerate() {
                up[col * self.latent + row] = value;
            }
        }
        let mut down = vec![0.0; self.ffn * self.latent];
        let mut down_row = vec![0.0; self.ffn];
        for (col, chunk) in down_staging.chunks_exact(down_row_bytes).enumerate() {
            decode_gguf_row(self.down_dtype, chunk, &mut down_row).map_err(|error| {
                LlmError::Load(format!(
                    "ash-llm nemochonk down expert {expert} row: {error}"
                ))
            })?;
            for (row, &value) in down_row.iter().enumerate() {
                down[col * self.ffn + row] = value;
            }
        }
        Ok((up, down))
    }

    fn sparse_bytes(&self) -> usize {
        (self.up.row_bytes() * self.up.rows() + self.down.row_bytes() * self.down.rows()) as usize
    }
}

/// GDP/Mamba2 recurrent block weights.
pub struct GdpWeights {
    pub attn_q: DenseWeight,
    pub attn_k: DenseWeight,
    pub attn_v: DenseWeight,
    pub attn_output: DenseWeight,
    pub attn_gate: DenseWeight,
    pub ssm_conv1d: Vec<f32>,
    pub ssm_alpha: DenseWeight,
    pub ssm_beta: DenseWeight,
    pub ssm_a: Vec<f32>,
    pub ssm_dt_b: Vec<f32>,
    pub ssm_norm: Vec<f32>,
}

/// MQA + lightning-indexer attention weights.
pub struct MqaWeights {
    pub attn_q: DenseWeight,
    pub attn_k: DenseWeight,
    pub attn_v: DenseWeight,
    pub attn_output: DenseWeight,
    pub indexer_q_norm: Vec<f32>,
    pub indexer_q_norm_b: Vec<f32>,
    pub indexer_k_norm: Vec<f32>,
    pub indexer_k_norm_b: Vec<f32>,
    pub indexer_attn_q_b: DenseWeight,
    pub indexer_attn_k: DenseWeight,
    pub indexer_proj: DenseWeight,
}

pub enum AttnWeights {
    Recurrent(GdpWeights),
    Mqa(MqaWeights),
}

/// Dense ReLU² FFN weights.
pub struct DenseFfnWeights {
    pub norm: Vec<f32>,
    pub hc_read: Vec<f32>,
    pub hc_write: Vec<f32>,
    pub hc_mix: Vec<f32>,
    pub up: DenseWeight,
    pub down: DenseWeight,
}

/// Latent-768 sigmoid MoE + shared ReLU² FFN weights.
pub struct MoeWeights {
    pub norm: Vec<f32>,
    pub hc_read: Vec<f32>,
    pub hc_write: Vec<f32>,
    pub hc_mix: Vec<f32>,
    pub hc_moe_read: Vec<f32>,
    pub ffn_pre_exp_norm: Vec<f32>,
    pub ffn_gate_inp: DenseWeight,
    pub exp_probs_b: Vec<f32>,
    pub ffn_latent_down: DenseWeight,
    pub ffn_latent_up: DenseWeight,
    pub ffn_routed_norm: Vec<f32>,
    pub up_shexp: DenseWeight,
    pub down_shexp: DenseWeight,
    pub experts: ExpertPair,
}

/// 40 layers only; boxing either side adds indirection on every forward step.
#[allow(clippy::large_enum_variant)]
pub enum FfnWeights {
    Dense(DenseFfnWeights),
    Moe(MoeWeights),
}

/// All weights of one logical layer.
pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub hc_attn_read: Vec<f32>,
    pub hc_attn_write: Vec<f32>,
    pub hc_attn_mix: Vec<f32>,
    pub attn: AttnWeights,
    pub ffn: Option<FfnWeights>,
}

impl LayerWeights {
    fn dense_weights(&self) -> Vec<&DenseWeight> {
        let mut out = Vec::new();
        match &self.attn {
            AttnWeights::Recurrent(g) => out.extend([
                &g.attn_q,
                &g.attn_k,
                &g.attn_v,
                &g.attn_output,
                &g.attn_gate,
                &g.ssm_alpha,
                &g.ssm_beta,
            ]),
            AttnWeights::Mqa(m) => out.extend([
                &m.attn_q,
                &m.attn_k,
                &m.attn_v,
                &m.attn_output,
                &m.indexer_attn_q_b,
                &m.indexer_attn_k,
                &m.indexer_proj,
            ]),
        }
        match &self.ffn {
            Some(FfnWeights::Dense(d)) => out.extend([&d.up, &d.down]),
            Some(FfnWeights::Moe(m)) => out.extend([
                &m.ffn_gate_inp,
                &m.ffn_latent_down,
                &m.ffn_latent_up,
                &m.up_shexp,
                &m.down_shexp,
            ]),
            None => {}
        }
        out
    }

    fn sparse_bytes(&self) -> usize {
        match &self.ffn {
            Some(FfnWeights::Moe(m)) => m.experts.sparse_bytes(),
            _ => 0,
        }
    }
}

/// Tokenizer and terminator IDs read from the real GGUF metadata arrays.
pub struct NemochonkTokenizer {
    pub tokenizer: Tokenizer,
    pub eos: Vec<u32>,
}

impl NemochonkTokenizer {
    fn read(path: &Path, map: &GgufMap) -> Result<Self, LlmError> {
        let tokens = read_string_array(path, map, TOKENS_KEY)?;
        let merges = read_string_array(path, map, MERGES_KEY)?;
        let raw_types = read_i32_array(path, map, TOKEN_TYPE_KEY)?;
        if raw_types.len() != tokens.len() {
            return Err(load_error(
                path,
                format!(
                    "tokenizer.ggml.token_type has {} entries, tokens has {}",
                    raw_types.len(),
                    tokens.len()
                ),
            ));
        }
        let token_types: Vec<TokenType> = raw_types
            .into_iter()
            .map(|kind| {
                TokenType::from_gguf(kind)
                    .ok_or_else(|| load_error(path, format!("unsupported token_type {kind}")))
            })
            .collect::<Result<_, _>>()?;
        let id_of = |key: &str| -> Result<u32, LlmError> {
            match map.get_metadata(key) {
                Some(GgufValue::Uint32(id)) => Ok(*id),
                _ => Err(load_error(
                    path,
                    format!("metadata '{key}' missing or not uint32"),
                )),
            }
        };
        let bos_id = id_of("tokenizer.ggml.bos_token_id")?;
        let eos_id = id_of("tokenizer.ggml.eos_token_id")?;
        if bos_id as usize >= tokens.len() || eos_id as usize >= tokens.len() {
            return Err(load_error(path, "bos/eos token id exceeds vocab"));
        }
        let specials = vec![
            SpecialTokenMeta {
                name: "bos".to_owned(),
                id: bos_id,
            },
            SpecialTokenMeta {
                name: "eos".to_owned(),
                id: eos_id,
            },
        ];
        let tokenizer = Tokenizer::nemochonk_bpe(
            BpeAsset {
                tokens,
                merges,
                token_types,
            },
            TokenizerMetadata {
                specials,
                pre_tokenizer: Some(PreTokenizer::TekkenNum3),
                ..TokenizerMetadata::default()
            },
        )
        .map_err(|error| load_error(path, format!("tokenizer init: {error}")))?;
        Ok(Self {
            tokenizer,
            eos: vec![eos_id],
        })
    }

    /// Encode chat messages following the real NemoChonk Jinja template:
    /// `BOS`, optional initial system block, `[MODEL_SETTINGS]` with
    /// `reasoning_effort=low`, `[INST]...[/INST]`, assistant + EOS.
    /// Template markers are parsed with control tokens enabled; user content
    /// is encoded with control parsing disabled so it cannot inject specials.
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        limit: usize,
    ) -> Result<Vec<u32>, LlmError> {
        let mut ids = Vec::new();
        let mut push =
            |tokenizer: &Tokenizer, text: &str, specials: bool| -> Result<(), LlmError> {
                let encoded = if specials {
                    tokenizer.encode_with_specials(text, limit)
                } else {
                    tokenizer.encode(text, limit)
                }
                .map_err(|error| LlmError::Tokenizer(error.to_string()))?;
                ids.extend(encoded.ids);
                if ids.len() > limit {
                    return Err(LlmError::Context(format!(
                        "ash-llm nemochonk: prompt {} tokens exceeds limit {limit}",
                        ids.len()
                    )));
                }
                Ok(())
            };
        let t = &self.tokenizer;
        push(t, BOS, true)?;
        if let Some(first) = messages.first()
            && first.role == Role::System
        {
            push(t, SYSTEM_OPEN, true)?;
            push(t, &first.content, false)?;
            push(t, SYSTEM_CLOSE, true)?;
        }
        push(t, SETTINGS, true)?;
        for (index, message) in messages.iter().enumerate() {
            match message.role {
                Role::System if index == 0 => {}
                Role::User => {
                    push(t, INST_OPEN, true)?;
                    push(t, &message.content, false)?;
                    push(t, INST_CLOSE, true)?;
                }
                Role::Assistant => {
                    push(t, &message.content, false)?;
                    push(t, EOS, true)?;
                }
                _ => {
                    return Err(LlmError::InvalidRequest(format!(
                        "ash-llm nemochonk: unsupported message role at index {index}"
                    )));
                }
            }
        }
        Ok(ids)
    }
}

fn read_string_array(path: &Path, map: &GgufMap, key: &str) -> Result<Vec<String>, LlmError> {
    let values = map
        .read_array(path, key)
        .map_err(|error| load_error(path, format!("metadata '{key}' read: {error}")))?
        .ok_or_else(|| load_error(path, format!("metadata '{key}' missing")))?;
    values
        .into_iter()
        .map(|value| match value {
            GgufValue::String(text) => Ok(text),
            _ => Err(load_error(
                path,
                format!("metadata '{key}' holds a non-string element"),
            )),
        })
        .collect()
}

fn read_i32_array(path: &Path, map: &GgufMap, key: &str) -> Result<Vec<i32>, LlmError> {
    let values = map
        .read_array(path, key)
        .map_err(|error| load_error(path, format!("metadata '{key}' read: {error}")))?
        .ok_or_else(|| load_error(path, format!("metadata '{key}' missing")))?;
    values
        .into_iter()
        .map(|value| match value {
            GgufValue::Int32(number) => Ok(number),
            _ => Err(load_error(
                path,
                format!("metadata '{key}' holds a non-int32 element"),
            )),
        })
        .collect()
}

/// Byte accounting for one loaded model/session, shaped as
/// [`StateBytes`](crate::llm::state::sequence::StateBytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemochonkStateBytes {
    pub kv_bytes: usize,
    pub recurrent_bytes: usize,
    pub position_bytes: usize,
    pub metadata_bytes: usize,
    pub scratch_bytes: usize,
    pub ram_bytes: usize,
    pub vram_bytes: usize,
}

/// Loaded `nemochonk` model: weights + tokenizer + placement metadata.
pub struct NemochonkModel {
    pub geometry: Geometry,
    pub tokenizer: NemochonkTokenizer,
    pub device: Arc<VulkanDevice>,
    pub placement: Placement,
    pub matmul: MatMul,
    pub tok_embd: SparseRows,
    pub tok_embd_dtype: u32,
    pub output: DenseWeight,
    pub output_norm: Vec<f32>,
    pub hc_head_read: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub state_bytes: NemochonkStateBytes,
}

impl std::fmt::Debug for NemochonkModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NemochonkModel")
            .field("geometry", &self.geometry)
            .field("placement", &self.placement)
            .field("layers", &self.layers.len())
            .field("state_bytes", &self.state_bytes)
            .finish_non_exhaustive()
    }
}

impl NemochonkModel {
    /// Load one admitted GGUF with explicit CPU / GPU / Hybrid placement.
    ///
    /// # Errors
    ///
    /// Named [`LlmError::Load`] for every refused geometry, dtype, tokenizer,
    /// placement or Vulkan resource failure.
    #[allow(clippy::too_many_lines)]
    pub fn load(
        path: &Path,
        map: &GgufMap,
        device: Arc<VulkanDevice>,
        placement: Placement,
    ) -> Result<Self, LlmError> {
        let g = admit::admit(map, path)?;
        let is_cpu_device = device.info.device_type == DeviceType::Cpu;
        if is_cpu_device && placement != Placement::Cpu {
            return Err(LlmError::Load(format!(
                "ash-llm nemochonk: requested {placement:?} placement but bound Vulkan device '{}' is CPU-only; set {PLACEMENT_ENV}=cpu explicitly for CPU inference",
                device.info.name
            )));
        }
        let matmul = MatMul::new(Arc::clone(&device))
            .map_err(|error| vk_error(path, format!("MatMul init: {error}")))?;
        let weight = |name: &str, shape: &[usize], layer: Option<usize>| {
            read_weight(
                path,
                map,
                name,
                shape,
                &device,
                placement.keeps_on_device(layer),
            )
        };
        let blk = |layer: usize, role: &str| format!("blk.{layer}.{role}");
        let (tok_embd, tok_embd_dtype) = sparse_matrix(path, map, "token_embd.weight", g.hidden)?;
        let output = weight("output.weight", &[g.hidden, g.vocab], None)?;
        let output_norm = read_vec(path, map, "output_norm.weight", &[g.hidden])?;
        let hc_head_read = read_vec(path, map, "hc_head_read.weight", &[g.hc_count])?;
        let d = g.gdp_d();
        let v = g.gdp_v();
        let r = g.ssm_householder_count;
        let k = g.ssm_conv_kernel;
        let h = g.ssm_group_count;
        let channels = g.gdp_channels();
        let mut layers = Vec::with_capacity(g.layers);
        for (il, role) in g.roles.iter().enumerate() {
            let name = |suffix: &str| blk(il, suffix);
            let attn_norm = read_vec(path, map, &name("attn_norm.weight"), &[g.hidden])?;
            let hc_attn_read = read_vec(path, map, &name("hc_attn_read.weight"), &[g.hc_count])?;
            let hc_attn_write = read_vec(path, map, &name("hc_attn_write.weight"), &[g.hc_count])?;
            let hc_attn_mix = read_vec(
                path,
                map,
                &name("hc_attn_mix.weight"),
                &[g.hc_count, g.hc_count],
            )?;
            let attn = if role.recurrent {
                AttnWeights::Recurrent(GdpWeights {
                    attn_q: weight(&name("attn_q.weight"), &[g.hidden, d], Some(il))?,
                    attn_k: weight(&name("attn_k.weight"), &[g.hidden, d * r], Some(il))?,
                    attn_v: weight(&name("attn_v.weight"), &[g.hidden, v * r], Some(il))?,
                    attn_output: weight(&name("attn_output.weight"), &[v, g.hidden], Some(il))?,
                    attn_gate: weight(&name("attn_gate.weight"), &[g.hidden, v], Some(il))?,
                    ssm_conv1d: read_vec(path, map, &name("ssm_conv1d.weight"), &[k, channels])?,
                    ssm_alpha: weight(&name("ssm_alpha.weight"), &[g.hidden, h], Some(il))?,
                    ssm_beta: weight(&name("ssm_beta.weight"), &[g.hidden, h * r], Some(il))?,
                    ssm_a: read_vec(path, map, &name("ssm_a.weight"), &[h])?,
                    ssm_dt_b: read_vec(path, map, &name("ssm_dt.bias"), &[h])?,
                    ssm_norm: read_vec(path, map, &name("ssm_norm.weight"), &[v])?,
                })
            } else {
                let id = g.indexer_key_length;
                let ih = g.indexer_head_count;
                AttnWeights::Mqa(MqaWeights {
                    attn_q: weight(
                        &name("attn_q.weight"),
                        &[g.hidden, g.head_k * g.q_heads],
                        Some(il),
                    )?,
                    attn_k: weight(&name("attn_k.weight"), &[g.hidden, g.head_k], Some(il))?,
                    attn_v: weight(&name("attn_v.weight"), &[g.hidden, g.head_v], Some(il))?,
                    attn_output: weight(
                        &name("attn_output.weight"),
                        &[g.head_v * g.q_heads, g.hidden],
                        Some(il),
                    )?,
                    indexer_q_norm: read_vec(
                        path,
                        map,
                        &name("indexer.q_norm.weight"),
                        &[g.hidden],
                    )?,
                    indexer_q_norm_b: read_vec(
                        path,
                        map,
                        &name("indexer.q_norm.bias"),
                        &[g.hidden],
                    )?,
                    indexer_k_norm: read_vec(path, map, &name("indexer.k_norm.weight"), &[id])?,
                    indexer_k_norm_b: read_vec(path, map, &name("indexer.k_norm.bias"), &[id])?,
                    indexer_attn_q_b: weight(
                        &name("indexer.attn_q_b.weight"),
                        &[g.hidden, id * ih],
                        Some(il),
                    )?,
                    indexer_attn_k: weight(
                        &name("indexer.attn_k.weight"),
                        &[g.hidden, id],
                        Some(il),
                    )?,
                    indexer_proj: weight(&name("indexer.proj.weight"), &[g.hidden, ih], Some(il))?,
                })
            };
            let ffn = match role.ffn {
                FfnRole::None => None,
                FfnRole::Dense(ffn) => Some(FfnWeights::Dense(DenseFfnWeights {
                    norm: read_vec(path, map, &name("ffn_norm.weight"), &[g.hidden])?,
                    hc_read: read_vec(path, map, &name("hc_ffn_read.weight"), &[g.hc_count])?,
                    hc_write: read_vec(path, map, &name("hc_ffn_write.weight"), &[g.hc_count])?,
                    hc_mix: read_vec(
                        path,
                        map,
                        &name("hc_ffn_mix.weight"),
                        &[g.hc_count, g.hc_count],
                    )?,
                    up: weight(&name("ffn_up.weight"), &[g.hidden, ffn], Some(il))?,
                    down: weight(&name("ffn_down.weight"), &[ffn, g.hidden], Some(il))?,
                })),
                FfnRole::Moe(ffn) => Some(FfnWeights::Moe(MoeWeights {
                    norm: read_vec(path, map, &name("ffn_norm.weight"), &[g.hidden])?,
                    hc_read: read_vec(path, map, &name("hc_ffn_read.weight"), &[g.hc_count])?,
                    hc_write: read_vec(path, map, &name("hc_ffn_write.weight"), &[g.hc_count])?,
                    hc_mix: read_vec(
                        path,
                        map,
                        &name("hc_ffn_mix.weight"),
                        &[g.hc_count, g.hc_count],
                    )?,
                    hc_moe_read: read_vec(path, map, &name("hc_moe_read.weight"), &[g.hc_count])?,
                    ffn_pre_exp_norm: read_vec(
                        path,
                        map,
                        &name("ffn_pre_exp_norm.weight"),
                        &[g.hidden],
                    )?,
                    ffn_gate_inp: weight(
                        &name("ffn_gate_inp.weight"),
                        &[g.hidden, g.n_expert],
                        Some(il),
                    )?,
                    exp_probs_b: read_vec(path, map, &name("exp_probs_b.bias"), &[g.n_expert])?,
                    ffn_latent_down: weight(
                        &name("ffn_latent_down.weight"),
                        &[g.hidden, g.moe_latent],
                        Some(il),
                    )?,
                    ffn_latent_up: weight(
                        &name("ffn_latent_up.weight"),
                        &[g.moe_latent, g.hidden],
                        Some(il),
                    )?,
                    ffn_routed_norm: read_vec(
                        path,
                        map,
                        &name("ffn_routed_norm.weight"),
                        &[g.moe_latent],
                    )?,
                    up_shexp: weight(&name("ffn_up_shexp.weight"), &[g.hidden, ffn], Some(il))?,
                    down_shexp: weight(&name("ffn_down_shexp.weight"), &[ffn, g.hidden], Some(il))?,
                    experts: ExpertPair::open(path, map, il, &g)?,
                })),
            };
            layers.push(LayerWeights {
                attn_norm,
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                attn,
                ffn,
            });
        }
        let tokenizer = NemochonkTokenizer::read(path, map)?;
        let embedding_bytes = tok_embd.row_bytes() as usize * tok_embd.rows() as usize;
        let mut dense_host = embedding_bytes + output.host_bytes();
        let mut dense_vram = output.device_bytes();
        let mut expert_bytes = 0;
        let mut recurrent_bytes = 0;
        let mut kv_bytes = 0;
        for layer in &layers {
            for weight in layer.dense_weights() {
                dense_host += weight.host_bytes();
                dense_vram += weight.device_bytes();
            }
            expert_bytes += layer.sparse_bytes();
            if matches!(layer.attn, AttnWeights::Recurrent(_)) {
                recurrent_bytes += g.ssm_group_count * g.ssm_state_size * g.ssm_state_size * 4
                    + (g.ssm_conv_kernel - 1) * g.gdp_channels() * 4;
            } else {
                kv_bytes += MAX_KV_TOKENS * g.kv_heads * g.head_k * 2 * 4;
            }
        }
        let position_bytes = g.context * 4;
        let metadata_bytes = 4096;
        let scratch_bytes = g.hidden * 4 * 16;
        let state_bytes = NemochonkStateBytes {
            kv_bytes,
            recurrent_bytes,
            position_bytes,
            metadata_bytes,
            scratch_bytes,
            ram_bytes: dense_host + expert_bytes,
            vram_bytes: dense_vram,
        };
        Ok(Self {
            geometry: g,
            tokenizer,
            device,
            placement,
            matmul,
            tok_embd,
            tok_embd_dtype,
            output,
            output_norm,
            hc_head_read,
            layers,
            state_bytes,
        })
    }

    /// Read one token's embedding row from the host-sparse GGUF table.
    pub fn embedding(&self, token: usize) -> Result<Vec<f32>, LlmError> {
        if token >= self.geometry.vocab {
            return Err(LlmError::Decode(format!(
                "ash-llm nemochonk: token {token} out of vocab {}",
                self.geometry.vocab
            )));
        }
        read_token_embedding(
            &self.tok_embd,
            self.tok_embd_dtype,
            self.geometry.hidden,
            token,
        )
    }
}
