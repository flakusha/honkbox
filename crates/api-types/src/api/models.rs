//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Model modality as discovered on disk (`GET /v1/models` entries). Mirrors
/// the registry's on-disk kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ModelKind {
    /// Language-model weights (LLM root).
    Llm,
    /// Stable-Diffusion checkpoint / diffusion-model weights.
    Sd,
    /// `ControlNet` conditioning weights (`controlnet` category).
    ControlNet,
    /// `LoRA` adapter.
    Lora,
    /// Embedding / textual-inversion weights.
    Embedding,
    /// Standalone VAE weights.
    Vae,
    /// Speech-to-text weights (STT root).
    Stt,
    /// Text-to-speech weights (TTS root).
    Tts,
    /// OCR weights (OCR root).
    Ocr,
    /// Text-encoder weights (registry `text-encoder`).
    #[serde(rename = "text-encoder")]
    TextEncoder,
    /// Tiny autoencoder (registry `tae`).
    #[serde(rename = "tae")]
    Tae,
    /// GGUF vision projector (registry `vision-projector`).
    #[serde(rename = "vision-projector")]
    VisionProjector,
    /// Draft / speculative-decoding weights (registry `speculative-decoder`).
    #[serde(rename = "speculative-decoder")]
    SpeculativeDecoder,
    /// ESRGAN-style upscaler (registry `upscaler`).
    #[serde(rename = "upscaler")]
    Upscaler,
    /// `LoRA` adapter for `ControlNet` (registry `control-lora`).
    #[serde(rename = "control-lora")]
    ControlLora,
    /// IP-Adapter conditioning weights (registry `ip-adapter`).
    #[serde(rename = "ip-adapter")]
    IpAdapter,
    /// Probed but unrecognized (registry `unknown`).
    #[serde(rename = "unknown")]
    Unknown,
}

/// GGUF header summary (`GET /v1/models` entry `metadata`).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct GgufMetadata {
    /// GGUF spec version.
    pub version: u32,
    /// Tensor count declared in the header.
    pub tensor_count: u64,
    /// `general.name` KV string, when present.
    pub name: Option<String>,
    /// `general.architecture` KV string, when present.
    pub architecture: Option<String>,
    /// Training context length (`<arch>.context_length` KV), when present.
    pub context_length: Option<u64>,
}

/// Safetensors header summary (`GET /v1/models` entry `metadata`).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct SafetensorsMetadata {
    /// Tensor entries in the JSON header (`__metadata__` excluded).
    pub tensor_count: u64,
    /// Unique dtype names, sorted (`F32`, `F16`, `BF16`, …).
    pub dtypes: Vec<String>,
    /// Base-model tag from the safetensors header (`sd15`/`sdxl`/`sd3` when
    /// recognized, raw text otherwise); `null` when the header has none.
    pub base_model: Option<String>,
}

/// Known canonical base-model tags. Unknown tags degrade to a warning, never
/// a silent pass; known mismatches are rejected before GPU work.
pub fn is_known_base_model(tag: &str) -> bool {
    matches!(tag, "sd15" | "sdxl" | "sd3")
}

/// Optional on-disk header metadata, tagged by container format.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
#[serde(tag = "format", rename_all = "snake_case")]
pub enum ModelMetadata {
    /// `.gguf`: llama.cpp container header.
    Gguf(GgufMetadata),
    /// `.safetensors`: `HuggingFace` container header.
    Safetensors(SafetensorsMetadata),
}

/// Feature flags for one model (`GET /v1/models` entry `capabilities`).
///
/// Defaults derive from the entry's `kind` (see [`ModelCapabilities::for_kind`]);
/// an operator `[[models.entry]]` capabilities declaration overrides
/// individual flags. Emitted as a nested object for OpenAI/llama-swap-style
/// consumers — loop-lore reads the same values off the entry root as flat
/// fields, which are emitted alongside (`tool_calling`, `modalities`, …).
// The five-bool shape is the wire contract (llama-swap's nested capabilities
// map); a state machine would change what clients parse, not improve it.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ModelCapabilities {
    /// Chat-template conversation turns (an LLM pipeline can serve it).
    pub chat: bool,
    /// Raw completion; mirrors `chat` (honkbox loads whole turns either way).
    pub completion: bool,
    /// OpenAI-style tool/function calling.
    pub tool_calling: bool,
    /// Vision (`image` content parts).
    pub vision: bool,
    /// Embedding vectors (e.g. an operator-declared embedding GGUF).
    pub embeddings: bool,
}

impl ModelCapabilities {
    /// Inferred defaults for `kind`: LLM entries chat/completion-capable;
    /// on-disk `embedding` weights embedding-capable; everything else
    /// featureless until declared.
    #[must_use]
    pub fn for_kind(kind: ModelKind) -> Self {
        let (chat, embeddings) = match kind {
            ModelKind::Llm => (true, false),
            ModelKind::Embedding => (false, true),
            _ => (false, false),
        };
        Self {
            chat,
            completion: chat,
            tool_calling: false,
            vision: false,
            embeddings,
        }
    }
}

/// Input/output modality sets for one catalog entry. Additive to the legacy
/// flat `modalities` list so existing loop-lore consumers keep working.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ModelModalities {
    /// Accepted input content kinds (`text`, `image`, `audio`).
    pub input: Vec<String>,
    /// Produced output content kinds (`text`, `image`, `audio`).
    pub output: Vec<String>,
}

impl ModelModalities {
    /// Honest empty set for projections that do not derive modalities from
    /// an on-disk catalog entry (curated manifest rows and test fixtures).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            input: Vec::new(),
            output: Vec::new(),
        }
    }
}

/// One discovered model in the catalog (`GET /v1/models`).
///
/// `id` is the operator default name when one is configured for the file —
/// the entry's `advertise_as` marker, else its first alias — or the registry
/// slug; requests accept `id`, the raw `slug`, and every name in `aliases`.
/// The loop-lore flat fields (`owned_by`, `context_length`, `max_output`,
/// `thinking`, `tool_calling`, `modalities`) mirror the nested
/// `capabilities` object so both consumer shapes work.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct ModelCatalogEntry {
    /// Operator alias when configured, else the registry slug.
    pub id: String,
    /// Registry slug (`llm:…` / `comfy:…`), always present regardless of `id`.
    pub slug: String,
    /// Every operator-declared request name for this entry, in declaration
    /// order (`[[models.entry]] aliases`). `id` is the explicit
    /// `advertise_as` default when the entry declares one, else the first
    /// alias; every name here resolves to this entry alongside `slug`.
    /// Absent for entries with no operator-declared names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// Modality (capability overrides may reclassify a root, e.g. an
    /// operator-declared embedding GGUF under an LLM root).
    pub kind: ModelKind,
    /// Ownership label; local files are always `"local"`.
    pub owned_by: String,
    /// Training context length from GGUF metadata; `null` when unprobed.
    pub context_length: Option<u64>,
    /// Generation cap; `null` (honkbox has no per-model output ceiling).
    pub max_output: Option<u64>,
    /// Reasoning/thinking support (no honkbox model declares it today).
    pub thinking: bool,
    /// OpenAI-style tool calling; `capabilities.tool_calling` mirrored flat.
    pub tool_calling: bool,
    /// Content modalities (`["text"]`, plus `"vision"` when declared).
    pub modalities: Vec<String>,
    /// Input/output modality sets derived from the on-disk kind and
    /// capabilities; unknown kinds degrade to empty lists.
    pub modality: ModelModalities,
    /// Feature flags (also mirrored into the flat fields above).
    pub capabilities: ModelCapabilities,
    /// Directory category (`checkpoints`, `loras`, LLM parent dir, or `root`).
    pub category: String,
    /// Absolute path to the weight file.
    pub path: String,
    /// File size in bytes.
    pub bytes: u64,
    /// Header-derived metadata (GGUF/safetensors); absent when the file has
    /// no probeable header or the header is invalid.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<ModelMetadata>,
    /// Per-part components for a grouped split-GGUF set
    /// (`*-00001-of-000NN.gguf`); absent for single-file models.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<ModelComponent>,
}

impl ModelCatalogEntry {
    /// Whether a request `model` value names this entry: the served `id`, the
    /// registry `slug`, or any declared name in `aliases`. One predicate for
    /// every resolution site — an unknown name matches nothing, so there is
    /// no implicit fallback to another entry.
    #[must_use]
    pub fn matches_name(&self, name: &str) -> bool {
        self.id == name || self.slug == name || self.aliases.iter().any(|alias| alias == name)
    }
}

/// One part of a grouped multi-file model (`TASK-split-gguf-group-merge`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ModelComponent {
    /// Absolute path to this part on disk.
    pub path: String,
    /// Registry slug of this individual part.
    pub slug: String,
    /// Size of this part in bytes.
    pub bytes: u64,
    /// 1-based part index (`1..=part_total`).
    pub part_index: u32,
    /// Total number of parts in the split set.
    pub part_total: u32,
}

/// Model catalog: OpenAI-style list envelope (`GET /v1/models`).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct ModelCatalog {
    /// Always `"list"` (OpenAI-compatible envelope).
    pub object: String,
    /// Discovered models, sorted by id.
    pub data: Vec<ModelCatalogEntry>,
}

/// Explicit unload result (`POST /v1/models/{{slug}}/unload`,
/// `POST /api/models/unload/{{model}}`). `reason` is `"explicit"` when a
/// resident entry was evicted, `"not_loaded"` for an idempotent no-op (a
/// 200, never a 404 - the caller treats any 200 as an unconditional
/// continue-case).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct UnloadResult {
    /// `true` when a resident entry was evicted.
    pub unloaded: bool,
    /// The owning registry slug the request resolved to.
    pub slug: String,
    /// `"explicit"` or `"not_loaded"`.
    pub reason: String,
}

/// Explicit model deletion result (`DELETE /v1/models/{slug}`). Deletion
/// is **permanent**: the weight file(s) are removed from disk and the
/// catalog entry is dropped; recovery means downloading again.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ModelDeleteResult {
    /// Always `true` on the 200 path.
    pub deleted: bool,
    /// Registry slug the request resolved to.
    pub slug: String,
    /// On-disk paths that were removed.
    pub removed: Vec<String>,
}

/// Bulk unload result (`POST /api/models/unload`): every non-pinned
/// resident was evicted; pinned residents are skipped, never refused here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct UnloadAllResult {
    /// Number of resident entries evicted.
    pub unloaded: u32,
    /// Always `"explicit"`.
    pub reason: String,
}
