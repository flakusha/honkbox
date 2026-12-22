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

/// How much of a weight file's header could be read (mirrors the registry
/// probe state).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProbeState {
    /// Header read completely.
    Ok,
    /// Header partly read: what was captured is kept.
    Partial,
    /// No usable header: unreadable, bad magic, or truncated prologue.
    Failed,
    /// Container this build does not probe (e.g. `.onnx`, `.bin`).
    UnsupportedContainer,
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
    /// `general.architecture` KV string, when present (verbatim).
    pub architecture: Option<String>,
    /// Training context length (`<arch>.context_length` KV), when present.
    pub context_length: Option<u64>,
    /// `general.file_type` raw quant number, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_type: Option<u64>,
    /// Nominal quant label transcribed from `file_type`; `null` when the
    /// number is unassigned or unknown. A label, never loadability proof.
    pub quant_label: Option<String>,
    /// `general.quantization_version`, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization_version: Option<u32>,
    /// `general.type` (e.g. `lora-adapter`), when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub general_type: Option<String>,
    /// Canonical lowercase family id; `null` = unknown honestly.
    pub family_id: Option<String>,
    /// How much of the header was read.
    pub probe_state: ProbeState,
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
    /// Canonical family id derived from the base-model tag, when recognized.
    pub family_id: Option<String>,
    /// Dominant tensor dtype (label only: safetensors has no GGUF quant).
    pub quant_label: Option<String>,
    /// How much of the header was read.
    pub probe_state: ProbeState,
}

/// Explicit probe outcome for a file whose header could not be read (or whose
/// container this build does not probe): the entry stays listed with an
/// honest state instead of a bare `null` metadata object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct UnreadableMetadata {
    /// Attempted container: `gguf`, `safetensors`, or `other`.
    pub container: String,
    /// `failed` or `unsupported_container`.
    pub probe_state: ProbeState,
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
    /// Header unreadable or container unsupported; explicit state.
    Unreadable(UnreadableMetadata),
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
    /// Offline identity and license provenance (`TASK-model-provenance-contract`);
    /// absent for local-only files the probe never verdicted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<ModelProvenance>,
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

/// Identity verdict vocabulary for `ModelProvenance::identity_status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelIdentityStatus {
    /// Local evidence (header, curated row, HF path) agrees on identity.
    Identified,
    /// Evidence conflicts, or an adapter's base model is unknown.
    Ambiguous,
    /// No usable local evidence; identity is not claimed.
    Unknown,
}

/// Evidence-strength vocabulary for `ModelProvenance::confidence`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelConfidence {
    /// Header + path + digest (or exact curated row) agreement.
    High,
    /// Exact header only, or header + path without a digest.
    Medium,
    /// Path shape only — corroboration, never proof.
    Low,
    /// No evidence to weigh.
    Unknown,
}

/// Component/base edge vocabulary (`TASK-model-provenance-contract`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelProvenanceRelation {
    /// Declared base model the checkpoint derives from.
    DerivedFrom,
    /// Required helper weight inside a composite pipeline.
    ComponentOf,
    /// Vision projector feeding a base checkpoint.
    ProjectorFor,
    /// Adapter (`LoRA`/IP-Adapter/Control-`LoRA`) applied to a base.
    AdapterFor,
}

/// One component/base edge attached to a provenance record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ModelProvenanceComponent {
    /// Registry slug of the child artifact.
    pub slug: String,
    /// Pipeline role (`text_encoder`, `vae`, `tokenizer`, ...).
    pub role: String,
    /// Edge from this entry to the child artifact.
    pub relation: ModelProvenanceRelation,
    /// Whether the composite cannot serve without it.
    pub required: bool,
    /// Child revision, when the evidence supplies one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Verified child digest, when one exists locally.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Child's own license binding, when curated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
}

/// Structured policy verdict vocabulary (`allowed` | `refused` | `unknown`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelProvenancePolicyResult {
    /// The declaration satisfies the recorded terms.
    Allowed,
    /// The declaration violates a recorded restriction.
    Refused,
    /// A required declaration (revenue band, authorization, territory) is
    /// missing — fails closed for policy-sensitive serving and bundling.
    Unknown,
}

/// Persisted serving-policy evaluation for one entry: the license registry
/// facts plus the operator's structured declaration, judged by the same
/// gate the serving routes use.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ModelProvenancePolicy {
    /// Version of the gate implementation that produced the verdict.
    pub gate_version: String,
    /// Version of the curated license registry the record came from.
    pub registry_version: u32,
    /// `SHA-256` over the canonical license-record projection evaluated.
    pub evaluated_hash: String,
    /// Operator-declared jurisdiction, when one is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub territory: Option<String>,
    /// Whether the deployment serves commercial traffic.
    pub commercial_posture: String,
    /// Operator-declared annual revenue band, when one is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revenue_band: Option<String>,
    /// Operator-declared authorization, when one is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization: Option<String>,
    /// The structured verdict.
    pub result: ModelProvenancePolicyResult,
    /// Stable reason for the verdict; `None` when `allowed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Curated license identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Human-readable terms `URL` from the curated record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_url: Option<String>,
    /// `SHA-256` of the exact license-document bytes, only when those bytes
    /// are locally curated; never fetched, so always `null` today.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_sha256: Option<String>,
}

/// Additive per-entry provenance projection (`GET /v1/models`): the offline
/// registry verdict plus locally curated license facts. `canonical_hash`
/// covers everything except the volatile `probed_at`/`download_id`.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct ModelProvenance {
    /// Version of the persisted provenance record shape.
    pub schema_version: u32,
    /// Version of the header/path probe logic.
    pub probe_version: u32,
    /// Probe time (unix seconds); excluded from the canonical projection.
    pub probed_at: u64,
    /// `true` when the verdict is served from cache while the file is
    /// offline-absent; a fresh scan never serves a stale verdict.
    pub stale: bool,
    /// Probed file size in bytes.
    pub file_size: u64,
    /// Verified digest, only when actually verified or locally supplied by
    /// trusted metadata; never derived from a name or header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_sha256: Option<String>,
    /// Source provider (`hf`, `user_supplied`, ...).
    pub provider: String,
    /// Redacted source `URL` (userinfo/query credentials stripped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    /// Upstream repository id, when the path shape reveals one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo_id: Option<String>,
    /// Upstream revision, when the path shape reveals one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// File path within the upstream revision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    /// Download record id, when the file came from a managed download;
    /// excluded from the canonical projection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_id: Option<String>,
    /// Name declared by the file header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_name: Option<String>,
    /// Architecture declared by the file header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    /// Raw base-model tag from the header (a family hint, never identity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
    /// Identity verdict.
    pub identity_status: ModelIdentityStatus,
    /// Evidence strength.
    pub confidence: ModelConfidence,
    /// Stable machine-readable reason for the verdict.
    pub reason_code: String,
    /// Sorted evidence tokens supporting the verdict.
    pub evidence_sources: Vec<String>,
    /// Component/base edges with their license bindings.
    pub components: Vec<ModelProvenanceComponent>,
    /// Structured policy evaluation, when a curated record applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<ModelProvenancePolicy>,
    /// `SHA-256` over the canonical projection: the verdict, immutable
    /// evidence, component digests, schema/probe/gate versions and policy
    /// result — excluding `probed_at` and `download_id`.
    pub canonical_hash: String,
}

/// Operator request for `POST /v1/catalog/provenance/refresh` (manual,
/// bounded remote metadata refresh by verified local hash). `slugs` selects
/// specific registry slugs; omit it (or pass `null`) to consider every
/// catalog entry. `missing_only` (default `true`) restricts lookups to
/// entries whose identity is not yet established.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ProvenanceRefreshRequest {
    /// Registry slugs to refresh; `None` means all catalog entries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slugs: Option<Vec<String>>,
    /// Only look up entries whose provenance is not yet identified.
    #[serde(default = "default_true")]
    pub missing_only: bool,
}

/// `Default` backing for [`ProvenanceRefreshRequest::missing_only`].
#[must_use]
fn default_true() -> bool {
    true
}

/// Per-slug outcome of one provenance refresh batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceRefreshOutcome {
    /// A `found` lookup filled previously-unknown identity fields.
    Updated,
    /// The lookup resolved to the identity the local evidence already
    /// established; nothing was written.
    SameKnownArtifact,
    /// The lookup contradicted established local evidence; the local verdict
    /// is kept and nothing was written.
    LocalConflictKept,
    /// Definitive `not_found`; the prior verdict is kept.
    NoMatch,
    /// The provider rate-limited the lookup; the prior verdict is kept.
    RateLimited,
    /// The provider or transport was unavailable; the prior verdict is kept.
    Unavailable,
    /// Multiple remote candidates matched; nothing was written.
    Ambiguous,
    /// No verified SHA-256 digest on the record; no lookup was performed.
    SkippedNoDigest,
    /// The record's digest is not a valid SHA-256 hex string.
    SkippedInvalidDigest,
    /// `missing_only` scope: identity already established; untouched.
    SkippedIdentified,
    /// The digest was already resolved for another slug in this batch.
    SkippedKnown,
    /// The requested slug does not exist in the registry cache.
    UnknownSlug,
}

/// One slug's row in a [`ProvenanceRefreshReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ProvenanceRefreshSlugResult {
    /// Registry slug the row describes.
    pub slug: String,
    /// What happened to this slug in the batch.
    pub outcome: ProvenanceRefreshOutcome,
}

/// Structured report for `POST /v1/catalog/provenance/refresh`. The refresh
/// is manual and bounded: there is no background crawl, and a batch aborts
/// after consecutive rate-limit/unavailable answers (rows after the abort
/// point are absent from `results`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ProvenanceRefreshReport {
    /// One row per considered slug, in registry order.
    pub results: Vec<ProvenanceRefreshSlugResult>,
    /// Number of provider lookups actually performed.
    pub looked_up: u32,
    /// `true` when the consecutive-failure threshold aborted the batch.
    pub aborted_after_consecutive_failures: bool,
}

/// Export method for `POST /v1/shared-library/export`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "kebab-case")]
pub enum SharedLibraryExportMethod {
    /// Filesystem symlink into the shared library root.
    Symlink,
    /// Same-device hard link to the source file.
    Hardlink,
    /// Staged, digest-verified copy with a no-overwrite commit.
    VerifiedCopy,
    /// JSON path reference for consumers that cannot use links.
    ConfigPointer,
}

/// Registry root kind for a shared-library export destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum SharedLibraryRoot {
    /// Language-model root.
    Llm,
    /// `ComfyUI` root.
    Comfy,
    /// Speech-to-text root.
    Stt,
    /// Text-to-speech root.
    Tts,
    /// OCR root.
    Ocr,
}

/// Destination conflict action reported by the export planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "kebab-case")]
pub enum SharedLibraryConflictAction {
    /// Create a new destination.
    Create,
    /// Same digest already present; skip the write.
    Skip,
    /// Different digest or dangling link; refuse the write.
    Refuse,
}

/// Request body for `POST /v1/shared-library/export`. `dry_run` is
/// mandatory: `true` reports the plan and writes nothing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedLibraryExportRequest {
    /// Library slug (`<root>:<relative/path>`), validated for traversal.
    pub slug: String,
    /// Registry root the slug is routed under.
    pub root: SharedLibraryRoot,
    /// Absolute source file path; the source is never moved or modified.
    pub source_path: String,
    /// Export method to plan or execute.
    pub method: SharedLibraryExportMethod,
    /// Mandatory dry-run flag; no write happens when `true`.
    pub dry_run: bool,
}

/// Export plan/result for `POST /v1/shared-library/export`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct SharedLibraryExportResult {
    /// Slug the plan targets.
    pub slug: String,
    /// Echo of the request's mandatory dry-run flag.
    pub dry_run: bool,
    /// Export method that was planned or executed.
    pub method: SharedLibraryExportMethod,
    /// Canonical source path (only read; never moved).
    pub source_path: String,
    /// SHA-256 of the source bytes.
    pub source_digest: String,
    /// Source byte length.
    pub source_bytes: u64,
    /// Destination path under the honkbox library root.
    pub destination: String,
    /// What execution will do or did at the destination.
    pub conflict_action: SharedLibraryConflictAction,
    /// `true` when the destination is a reported dangling link.
    pub dangling: bool,
    /// `true` only when execution created the destination.
    pub wrote: bool,
    /// Ownership sidecar path written beside the destination.
    pub sidecar_path: String,
}
