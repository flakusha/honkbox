//! Ash loader for `inkling2_loop` (real `Inkling-2-Mini`) with explicit
//! CPU / GPU / Hybrid weight placement.
//!
//! Geometry, tokenizer tags, mixed dtypes and the 48-visit loop schedule come
//! from [`super::admit`] and [`crate::inkling2`]. Dense weights use
//! [`MatMul`] / [`PreparedMatMul`]; expert weights stay sparse on the host via
//! [`SparseRows`] + [`decode_gguf_row`]. A GPU or Hybrid placement never
//! silently falls back to CPU: if the bound Vulkan device is CPU-only, load
//! fails by name.

use super::admit::{self, Geometry};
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

/// Maximum resident KV tokens per state slot (header declares 1_048_576).
pub const MAX_KV_TOKENS: usize = 2048;
/// Environment override for the default placement (default: `gpu`).
pub const PLACEMENT_ENV: &str = "HONKBOX_ASH_INKLING2_PLACEMENT";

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
    /// Every dense weight uploaded to the bound Vulkan device.
    Gpu,
    /// First `gpu_dense_layers` logical layers plus global weights on device;
    /// the rest host-staged. Experts stay host-sparse in all modes.
    Hybrid { gpu_dense_layers: usize },
}

impl Placement {
    /// Parse the explicit placement env value (`cpu`, `gpu`, `hybrid:N`).
    /// Absent or empty means `Gpu` (Vulkan requested).
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] naming an unrecognized value.
    pub fn parse(value: &str) -> Result<Self, LlmError> {
        match value.trim() {
            "" | "gpu" => Ok(Self::Gpu),
            "cpu" => Ok(Self::Cpu),
            other => {
                let Some(rest) = other.strip_prefix("hybrid:") else {
                    return Err(LlmError::Load(format!(
                        "ash-llm inkling2: unknown {PLACEMENT_ENV}='{value}' (expected cpu, gpu, hybrid:N)"
                    )));
                };
                let layers: usize = rest.parse().map_err(|_| {
                    LlmError::Load(format!(
                        "ash-llm inkling2: invalid {PLACEMENT_ENV}='{value}' (hybrid:N needs a layer count)"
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

/// One dense weight, either decoded f32 or GGUF `Q8_0` payload bytes.
#[derive(Debug, Clone)]
pub enum WeightSource {
    F32(Vec<f32>),
    Q8(Vec<u8>),
}

/// Dense matrix ready for [`MatMul::run_prepared`] when device-resident,
/// or host-staged for [`MatMul::run`].
pub struct ResidentWeight {
    inner: usize,
    cols: usize,
    source: WeightSource,
    prepared: Option<PreparedMatMul>,
}

impl std::fmt::Debug for ResidentWeight {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResidentWeight")
            .field("inner", &self.inner)
            .field("cols", &self.cols)
            .field("device_resident", &self.prepared.is_some())
            .field("bytes", &self.host_bytes())
            .finish_non_exhaustive()
    }
}

impl ResidentWeight {
    fn host_bytes(&self) -> usize {
        match &self.source {
            WeightSource::F32(values) => values.len() * 4,
            WeightSource::Q8(bytes) => bytes.len(),
        }
    }

    fn device_bytes(&self) -> usize {
        if self.prepared.is_some() {
            self.host_bytes()
        } else {
            0
        }
    }

    /// Original dense source (decoded f32 or packed `Q8_0`).
    #[must_use]
    pub fn source(&self) -> &WeightSource {
        &self.source
    }

    /// Compute `lhs` (`rows x inner`) times this weight (`inner x cols`).
    pub fn run(&self, matmul: &MatMul, lhs: &[f32], rows: usize) -> Result<Vec<f32>, LlmError> {
        if let Some(prepared) = &self.prepared {
            return matmul
                .run_prepared(prepared, lhs, rows)
                .map_err(|error| LlmError::Load(format!("ash-llm inkling2 matmul: {error}")));
        }
        match &self.source {
            WeightSource::F32(rhs) => matmul
                .run(lhs, rhs, rows, self.inner, self.cols)
                .map_err(|error| LlmError::Load(format!("ash-llm inkling2 matmul: {error}"))),
            WeightSource::Q8(_) => Err(LlmError::Load(
                "ash-llm inkling2: Q8_0 weight cannot be run on host without decoded f32".into(),
            )),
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
    cpu_placement: bool,
) -> Result<ResidentWeight, LlmError> {
    let tensor = map
        .get(name)
        .ok_or_else(|| load_error(path, format!("tensor '{name}' missing")))?;
    if tensor.shape != shape {
        return Err(load_error(
            path,
            format!("tensor '{name}' shape {:?} is not {shape:?}", tensor.shape),
        ));
    }
    let (inner, cols) = (shape[0], shape[1]);
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read: {error}")))?;
    let keep_q8 = !cpu_placement && tensor.dtype == 8;
    let source = if keep_q8 {
        WeightSource::Q8(bytes)
    } else {
        WeightSource::F32(
            decode_gguf_tensor(&bytes, tensor)
                .map_err(|error| load_error(path, format!("tensor '{name}' decode: {error}")))?,
        )
    };
    let prepared = if resident {
        Some(
            match &source {
                WeightSource::F32(values) => {
                    PreparedMatMul::resident(Arc::clone(device), values, inner, cols)
                }
                WeightSource::Q8(payload) => {
                    PreparedMatMul::resident_q8_0(Arc::clone(device), payload, inner, cols)
                }
            }
            .map_err(|error| vk_error(path, format!("prepare '{name}': {error}")))?,
        )
    } else {
        None
    };
    Ok(ResidentWeight {
        inner,
        cols,
        source,
        prepared,
    })
}

/// Per-layer host-sparse NVFP4 / Q8_0 / F32 expert pair.
#[derive(Debug)]
pub struct ExpertPair {
    gate_up: SparseRows,
    down: SparseRows,
    gate_up_dtype: u32,
    down_dtype: u32,
    hidden: usize,
    ffn: usize,
    experts: usize,
}

impl ExpertPair {
    fn open(
        path: &Path,
        map: &GgufMap,
        layer: usize,
        geometry: &Geometry,
    ) -> Result<Self, LlmError> {
        let blk = |role: &str| format!("blk.{layer}.{role}");
        let gate_up_name = blk("ffn_gate_up_exps.weight");
        let down_name = blk("ffn_down_exps.weight");
        let gate_up_tensor = map
            .get(&gate_up_name)
            .ok_or_else(|| load_error(path, format!("tensor '{gate_up_name}' missing")))?;
        let down_tensor = map
            .get(&down_name)
            .ok_or_else(|| load_error(path, format!("tensor '{down_name}' missing")))?;
        let (gu_vals, gu_bytes) = row_block(gate_up_tensor.dtype).ok_or_else(|| {
            load_error(
                path,
                format!(
                    "tensor '{gate_up_name}' dtype {} has no row decoder",
                    gate_up_tensor.dtype
                ),
            )
        })?;
        let (d_vals, d_bytes) = row_block(down_tensor.dtype).ok_or_else(|| {
            load_error(
                path,
                format!(
                    "tensor '{down_name}' dtype {} has no row decoder",
                    down_tensor.dtype
                ),
            )
        })?;
        let hidden = geometry.hidden;
        let ffn = geometry.expert_ffn;
        if !hidden.is_multiple_of(gu_vals)
            || !ffn.is_multiple_of(gu_vals)
            || !ffn.is_multiple_of(d_vals)
        {
            return Err(load_error(
                path,
                format!("blk.{layer} expert rows are not aligned to NVFP4/quant blocks"),
            ));
        }
        let gate_up = SparseRows::open(
            path,
            map,
            &gate_up_name,
            ((hidden / gu_vals) * gu_bytes) as u64,
        )
        .map_err(|error| load_error(path, format!("open '{gate_up_name}': {error}")))?;
        let down = SparseRows::open(path, map, &down_name, ((ffn / d_vals) * d_bytes) as u64)
            .map_err(|error| load_error(path, format!("open '{down_name}': {error}")))?;
        Ok(Self {
            gate_up,
            down,
            gate_up_dtype: gate_up_tensor.dtype,
            down_dtype: down_tensor.dtype,
            hidden,
            ffn,
            experts: geometry.experts,
        })
    }

    /// Read one expert's weights as `[hidden, 2*ffn]` (gate_up, transposed)
    /// and `[ffn, hidden]` (down) row-major f32 for [`MatMul`].
    pub fn read(&self, expert: usize) -> Result<(Vec<f32>, Vec<f32>), LlmError> {
        if expert >= self.experts {
            return Err(LlmError::Load(format!(
                "ash-llm inkling2: expert {expert} out of range (0..{})",
                self.experts
            )));
        }
        let (gu_vals, gu_bytes) = row_block(self.gate_up_dtype).ok_or_else(|| {
            LlmError::Load(format!(
                "ash-llm inkling2: gate_up dtype {} has no row decoder",
                self.gate_up_dtype
            ))
        })?;
        let (d_vals, d_bytes) = row_block(self.down_dtype).ok_or_else(|| {
            LlmError::Load(format!(
                "ash-llm inkling2: down dtype {} has no row decoder",
                self.down_dtype
            ))
        })?;
        let gu_rows = 2 * self.ffn;
        let d_rows = self.hidden;
        let gu_row_bytes = (self.hidden / gu_vals) * gu_bytes;
        let d_row_bytes = (self.ffn / d_vals) * d_bytes;
        let mut staging = vec![0_u8; gu_rows * gu_row_bytes + d_rows * d_row_bytes];
        self.gate_up
            .read_range(
                expert as u64 * gu_rows as u64,
                &mut staging[..gu_rows * gu_row_bytes],
            )
            .map_err(|error| {
                LlmError::Load(format!("ash-llm inkling2 gate_up expert {expert}: {error}"))
            })?;
        self.down
            .read_range(
                expert as u64 * d_rows as u64,
                &mut staging[gu_rows * gu_row_bytes..],
            )
            .map_err(|error| {
                LlmError::Load(format!("ash-llm inkling2 down expert {expert}: {error}"))
            })?;

        let mut gate_up = vec![0.0; self.hidden * gu_rows];
        let mut row = vec![0.0; self.hidden];
        for (index, chunk) in staging[..gu_rows * gu_row_bytes]
            .chunks_exact(gu_row_bytes)
            .enumerate()
        {
            decode_gguf_row(self.gate_up_dtype, chunk, &mut row).map_err(|error| {
                LlmError::Load(format!("ash-llm inkling2 gate_up row: {error}"))
            })?;
            for (column, &value) in row.iter().enumerate() {
                gate_up[column * gu_rows + index] = value;
            }
        }
        // GGUF stores down as [ffn (cols), hidden (rows), experts]; matmul needs [ffn, hidden].
        let mut down = vec![0.0; self.ffn * self.hidden];
        let mut down_row = vec![0.0; self.ffn];
        for (index, chunk) in staging[gu_rows * gu_row_bytes..]
            .chunks_exact(d_row_bytes)
            .enumerate()
        {
            decode_gguf_row(self.down_dtype, chunk, &mut down_row)
                .map_err(|error| LlmError::Load(format!("ash-llm inkling2 down row: {error}")))?;
            for (column, &value) in down_row.iter().enumerate() {
                down[column * self.hidden + index] = value;
            }
        }
        Ok((gate_up, down))
    }
}

/// Loop controller weights for one core layer (four controllers: q, k, v, ffn).
pub struct LoopControls {
    pub down: [ResidentWeight; 4],
    pub forget: [ResidentWeight; 4],
    pub gain: [ResidentWeight; 4],
}

/// Dense + sparse weights of one logical layer.
pub struct LayerWeights {
    pub attn_q: ResidentWeight,
    pub attn_k: ResidentWeight,
    pub attn_v: ResidentWeight,
    pub attn_gate: ResidentWeight,
    pub attn_output: ResidentWeight,
    pub attn_sink_proj: ResidentWeight,
    pub attn_q_clip: Vec<f32>,
    pub attn_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate_inp: ResidentWeight,
    pub exp_probs_b: Vec<f32>,
    pub experts: ExpertPair,
    pub controls: Option<LoopControls>,
}

/// Global (non-layer) weights.
pub struct GlobalWeights {
    pub token_embd: ResidentWeight,
    pub output: ResidentWeight,
    pub output_norm: Vec<f32>,
    pub token_embd_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
}

fn read_vec(path: &Path, map: &GgufMap, name: &str, shape: &[usize]) -> Result<Vec<f32>, LlmError> {
    let tensor = map
        .get(name)
        .ok_or_else(|| load_error(path, format!("tensor '{name}' missing")))?;
    if tensor.shape != shape {
        return Err(load_error(
            path,
            format!("tensor '{name}' shape {:?} is not {shape:?}", tensor.shape),
        ));
    }
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read: {error}")))?;
    decode_gguf_tensor(&bytes, tensor)
        .map_err(|error| load_error(path, format!("tensor '{name}' decode: {error}")))
}

/// Loaded `inkling2_loop` model: weights + tokenizer + placement metadata.
pub struct Inkling2Model {
    pub geometry: Geometry,
    pub tokenizer: Inkling2Tokenizer,
    pub eos: Vec<u32>,
    pub placement: Placement,
    device: Arc<VulkanDevice>,
    matmul: MatMul,
    globals: GlobalWeights,
    layers: Vec<LayerWeights>,
}

impl std::fmt::Debug for Inkling2Model {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Inkling2Model")
            .field("geometry", &self.geometry)
            .field("placement", &self.placement)
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

impl Inkling2Model {
    /// Load one GGUF using [`admit::admit_mini`] for real Mini names and
    /// [`admit::admit`] for synthetic tiny-geometry bundles.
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
        let geometry = if admit::metadata_str(map, "general.name") == Some(admit::MINI_NAME) {
            admit::admit_mini(map, path)?
        } else {
            admit::admit(map, path)?
        };
        let is_cpu_device = device.info.device_type == DeviceType::Cpu;
        if is_cpu_device && placement != Placement::Cpu {
            return Err(LlmError::Load(format!(
                "ash-llm inkling2: requested {placement:?} placement but bound Vulkan device '{}' is CPU-only; set {PLACEMENT_ENV}=cpu explicitly for CPU inference",
                device.info.name
            )));
        }
        let cpu_placement = placement == Placement::Cpu;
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
                cpu_placement,
            )
        };
        let g = geometry;
        let globals = GlobalWeights {
            token_embd: weight("token_embd.weight", &[g.hidden, g.vocab], None)?,
            output: weight("output.weight", &[g.hidden, g.vocab], None)?,
            output_norm: read_vec(path, map, "output_norm.weight", &[g.hidden])?,
            token_embd_norm: read_vec(path, map, "token_embd_norm.weight", &[g.hidden])?,
            output_res_query: read_vec(path, map, "output_res_query.weight", &[g.hidden])?,
        };
        let mut layers = Vec::with_capacity(g.layers);
        for layer in 0..g.layers {
            let blk = |role: &str| format!("blk.{layer}.{role}");
            let attn_norm = map
                .get(&blk("attn_norm.weight"))
                .map(|_| read_vec(path, map, &blk("attn_norm.weight"), &[g.hidden]))
                .transpose()?;
            let controls = if (g.loop_start..g.loop_end).contains(&layer) {
                let mut down = Vec::with_capacity(4);
                let mut forget = Vec::with_capacity(4);
                let mut gain = Vec::with_capacity(4);
                for ctrl in ["q", "k", "v", "ffn"] {
                    down.push(weight(
                        &blk(&format!("loop_{ctrl}_ctrl_down.weight")),
                        &[2 * g.hidden, g.gate_rank],
                        Some(layer),
                    )?);
                    forget.push(weight(
                        &blk(&format!("loop_{ctrl}_ctrl_forget.weight")),
                        &[g.gate_rank, g.hidden],
                        Some(layer),
                    )?);
                    gain.push(weight(
                        &blk(&format!("loop_{ctrl}_ctrl_gain.weight")),
                        &[g.gate_rank, g.hidden],
                        Some(layer),
                    )?);
                }
                Some(LoopControls {
                    down: down.try_into().unwrap_or_else(|_| unreachable!()),
                    forget: forget.try_into().unwrap_or_else(|_| unreachable!()),
                    gain: gain.try_into().unwrap_or_else(|_| unreachable!()),
                })
            } else {
                None
            };
            layers.push(LayerWeights {
                attn_q: weight(&blk("attn_q.weight"), &[g.hidden, g.q_dim()], Some(layer))?,
                attn_k: weight(&blk("attn_k.weight"), &[g.hidden, g.kv_dim()], Some(layer))?,
                attn_v: weight(&blk("attn_v.weight"), &[g.hidden, g.kv_dim()], Some(layer))?,
                attn_gate: weight(
                    &blk("attn_gate.weight"),
                    &[g.hidden, g.q_dim()],
                    Some(layer),
                )?,
                attn_output: weight(
                    &blk("attn_output.weight"),
                    &[g.q_dim(), g.hidden],
                    Some(layer),
                )?,
                attn_sink_proj: weight(
                    &blk("attn_sink_proj.weight"),
                    &[g.hidden, g.q_heads],
                    Some(layer),
                )?,
                attn_q_clip: read_vec(
                    path,
                    map,
                    &blk("attn_q_clip.weight"),
                    &[g.head_dim, g.q_heads],
                )?,
                attn_norm,
                ffn_norm: read_vec(path, map, &blk("ffn_norm.weight"), &[g.hidden])?,
                ffn_gate_inp: weight(
                    &blk("ffn_gate_inp.weight"),
                    &[g.hidden, g.experts],
                    Some(layer),
                )?,
                exp_probs_b: read_vec(path, map, &blk("exp_probs_b.bias"), &[g.experts])?,
                experts: ExpertPair::open(path, map, layer, &g)?,
                controls,
            });
        }
        let tokenizer = Inkling2Tokenizer::read(path, map)?;
        let eos = tokenizer.eos.clone();
        Ok(Self {
            geometry: g,
            tokenizer,
            eos,
            placement,
            device,
            matmul,
            globals,
            layers,
        })
    }

    /// Bound Vulkan device (CPU Lavapipe or hardware GPU).
    #[must_use]
    pub fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    /// Shared [`MatMul`] dispatcher.
    #[must_use]
    pub fn matmul(&self) -> &MatMul {
        &self.matmul
    }

    /// Global weights.
    #[must_use]
    pub fn globals(&self) -> &GlobalWeights {
        &self.globals
    }

    /// Per-logical-layer weights.
    #[must_use]
    pub fn layers(&self) -> &[LayerWeights] {
        &self.layers
    }

    fn weight_bytes(&self) -> (usize, usize) {
        let all = std::iter::once(&self.globals.token_embd)
            .chain(std::iter::once(&self.globals.output))
            .chain(self.layers.iter().flat_map(|layer| {
                [
                    &layer.attn_q,
                    &layer.attn_k,
                    &layer.attn_v,
                    &layer.attn_gate,
                    &layer.attn_output,
                    &layer.attn_sink_proj,
                    &layer.ffn_gate_inp,
                ]
                .into_iter()
                .chain(
                    layer
                        .controls
                        .iter()
                        .flat_map(|ctrl| ctrl.down.iter().chain(&ctrl.forget).chain(&ctrl.gain)),
                )
            }));
        all.fold((0, 0), |(host, device), weight| {
            (host + weight.host_bytes(), device + weight.device_bytes())
        })
    }
}

/// Byte accounting for one loaded model/session, shaped as [`StateBytes`](crate::llm::state::sequence::StateBytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inkling2StateBytes {
    pub kv_bytes: usize,
    pub recurrent_bytes: usize,
    pub position_bytes: usize,
    pub metadata_bytes: usize,
    pub scratch_bytes: usize,
    pub ram_bytes: usize,
    pub vram_bytes: usize,
}

/// Resident KV tokens for one 48-visit slot (global vs sliding window).
#[must_use]
pub fn visit_kv_tokens(geometry: &Geometry, global: bool) -> usize {
    if global {
        geometry.context.min(MAX_KV_TOKENS)
    } else {
        (geometry.sliding_window + geometry.shortconv_l_cache + geometry.attn_res_block_size)
            .min(geometry.context)
            .min(MAX_KV_TOKENS)
    }
}

impl Inkling2Model {
    /// Exact byte budget of the 48-visit loop state plus staged/resident weights.
    pub fn state_bytes(&self) -> Result<Inkling2StateBytes, LlmError> {
        let schedule = self.geometry.schedule()?;
        let g = self.geometry;
        let kv_bytes: usize = schedule
            .visits
            .iter()
            .map(|visit| visit_kv_tokens(&g, visit.global) * g.kv_dim() * 2 * 4)
            .sum();
        let recurrent_bytes = schedule.visits.len() * g.hidden * 4 * 4;
        let position_bytes = schedule.visits.len() * 4;
        let metadata_bytes = schedule.visits.len() * 16;
        let scratch_bytes = (2 * g.q_dim() + 4 * g.hidden + g.experts_used * g.expert_ffn) * 4;
        let (host_weight_bytes, device_weight_bytes) = self.weight_bytes();
        let state_bytes =
            kv_bytes + recurrent_bytes + position_bytes + metadata_bytes + scratch_bytes;
        Ok(Inkling2StateBytes {
            kv_bytes,
            recurrent_bytes,
            position_bytes,
            metadata_bytes,
            scratch_bytes,
            ram_bytes: state_bytes + host_weight_bytes,
            vram_bytes: device_weight_bytes,
        })
    }
}

/// GPT2 BPE tokenizer with Inkling2 control tokens, read entirely from GGUF KV.
#[derive(Debug, Clone)]
pub struct Inkling2Tokenizer {
    pub tokenizer: Tokenizer,
    pub eos: Vec<u32>,
}

/// Exact plain-text subset of the real `tokenizer.chat_template`:
/// `<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>`
/// emitted before the first non-system message, then each message rendered as
/// `<|message_{role}|><|content_text|>{content}<|end_message|>`.
/// Tool calls, media parts and `reasoning_content` are refused by name.
const THINKING_EFFORT_PREFIX: &str =
    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";

impl Inkling2Tokenizer {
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
        let eos_id = match map.get_metadata("tokenizer.ggml.eos_token_id") {
            Some(GgufValue::Uint32(id)) => *id,
            _ => {
                return Err(load_error(
                    path,
                    "tokenizer.ggml.eos_token_id missing or not uint32",
                ));
            }
        };
        if eos_id as usize >= tokens.len() {
            return Err(load_error(
                path,
                format!("tokenizer.ggml.eos_token_id {eos_id} exceeds vocab"),
            ));
        }
        // ByteBpe::encode_typed parses GGUF control tokens by token_type;
        // only the generation terminator needs a named special.
        let specials = vec![SpecialTokenMeta {
            id: eos_id,
            name: "eos".to_owned(),
        }];
        let tokenizer = Tokenizer::qwen35_bpe(
            BpeAsset {
                tokens,
                merges,
                token_types,
            },
            TokenizerMetadata {
                specials,
                pre_tokenizer: Some(PreTokenizer::Qwen35),
                ..TokenizerMetadata::default()
            },
        )
        .map_err(|error| load_error(path, format!("tokenizer init: {error}")))?;
        Ok(Self {
            tokenizer,
            eos: vec![eos_id],
        })
    }

    /// Render plain-text chat messages using the real Inkling2 control tokens.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] when a role is unsupported or the rendered prompt
    /// exceeds `limit_bytes`.
    pub fn render(&self, messages: &[ChatMessage], limit_bytes: usize) -> Result<String, LlmError> {
        let mut prompt = String::new();
        let mut effort_emitted = false;
        for message in messages {
            if !effort_emitted && message.role != Role::System {
                prompt.push_str(THINKING_EFFORT_PREFIX);
                effort_emitted = true;
            }
            let marker = match message.role {
                Role::System => "<|message_system|>",
                Role::User => "<|message_user|>",
                Role::Assistant => "<|message_model|>",
                Role::Tool => "<|message_tool|>",
            };
            prompt.push_str(marker);
            prompt.push_str("<|content_text|>");
            prompt.push_str(&message.content);
            prompt.push_str("<|end_message|>");
        }
        if !effort_emitted {
            prompt.push_str(THINKING_EFFORT_PREFIX);
        }
        if prompt.len() > limit_bytes {
            return Err(LlmError::Context(format!(
                "ash-llm inkling2: prompt {} bytes exceeds limit {limit_bytes}",
                prompt.len()
            )));
        }
        Ok(prompt)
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
