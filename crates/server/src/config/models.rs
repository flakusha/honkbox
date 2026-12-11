//! Split out of the parent module.

#[allow(clippy::wildcard_imports)] // config facade: submodules share the parent imports
use super::*;

/// Model roots handed to `honkbox_registry::scan_roots`: the `[models]`
/// base roots plus any `[discovery]` extras, merged in that order.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// LLM roots (HuggingFace-cache layout); every entry is scanned.
    pub llm_dirs: Vec<PathBuf>,
    /// `ComfyUI` base folders; every entry is scanned.
    pub comfyui_dirs: Vec<PathBuf>,
    /// Speech-to-text weight directories; every entry is scanned.
    pub stt_dirs: Vec<PathBuf>,
    /// Text-to-speech weight directories; every entry is scanned.
    pub tts_dirs: Vec<PathBuf>,
    /// OCR weight directories (ocrs `.rten`/`.onnx`); every entry is scanned.
    pub ocr_dirs: Vec<PathBuf>,
    /// `[jobs]` GC settings (startup garbage collection of job bundles).
    pub jobs: JobsConfig,
    /// `[swap]` LLM load-on-demand + idle-eviction settings.
    pub swap: SwapConfig,
    /// `[models] vram_budget_bytes` (env `HONKBOX_VRAM_BUDGET`): the
    /// user-declared VRAM ceiling driving the curated catalog's advisory
    /// fit pills. `None` → pills omitted (advice only, never enforced).
    pub vram_budget_bytes: Option<u64>,
    /// Operator model bindings (`[[models.entry]]`, REQ-2): aliases +
    /// capability overrides bound to scan hits by `routes::bind_entries`.
    pub entries: Vec<ModelEntryConfig>,
    /// The per-slug LLM cache controls (`[[models.entry]] cache`), keyed by
    /// the entry's registry slug. Empty = the backend defaults.
    pub cache: BTreeMap<String, CacheConfig>,
}

/// One operator model binding (`[[models.entry]]`): targets a scan hit by
/// exact `slug` or by `match` on the weight file's name, optionally naming
/// `aliases`, marking one of them (or the slug) as the explicit
/// `advertise_as` default, and overriding `capabilities`. See the module
/// docs for the full contract (operator-declared only; conflicts are startup
/// errors).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEntryConfig {
    /// Exact registry slug this entry binds to (`slug = "llm:…"`). Mutually
    /// exclusive with `match`; exactly one must be present.
    pub slug: Option<String>,
    /// Weight file **name** to bind (`match = "Model-Q8_0.gguf"`): stable
    /// across HF snapshot re-downloads whose slug embeds a content sha.
    /// Matching is by exact name (the path's final component).
    pub file_match: Option<String>,
    /// Operator-declared request names for this entry, in declaration
    /// order. All resolve on chat/transcribe/synthesize.
    pub aliases: Vec<String>,
    /// Explicit default marker: the name served as `id` by `GET /v1/models`
    /// and the default resolution target. Must be one of `aliases` or this
    /// entry's `slug`. `None` keeps the pre-marker behavior (first alias).
    pub advertise_as: Option<String>,
    /// Capability overrides (`Option<bool>` per flag; absent keys keep the
    /// kind-inferred default).
    pub capabilities: ModelCapabilitiesOverride,
}

impl ModelEntryConfig {
    /// What the entry targets, for error messages naming both sides of a
    /// conflict.
    pub(crate) fn descriptor(&self) -> String {
        self.slug.as_ref().map_or_else(
            || format!("match = {:?}", self.file_match.as_deref().unwrap_or("")),
            |slug| format!("slug = {slug:?}"),
        )
    }

    /// Every advertised request name this entry declares (`aliases` plus the
    /// explicit default when it is not one of them).
    pub(crate) fn declared_names(&self) -> impl Iterator<Item = &str> {
        self.aliases
            .iter()
            .map(String::as_str)
            .chain(self.advertise_as.as_deref())
    }
}

/// Per-slug LLM cache controls (`[[models.entry]] cache`).
///
/// The knobs bound the attention (KV) cache of the loaded pipeline: the
/// context size IS the cache size, the element type halves it, and
/// `offload = false` keeps it in RAM instead of the VRAM. Absent keys keep
/// the backend default, so an entry that declares no cache block behaves
/// exactly as before.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheConfig {
    /// The KV cache's context size in tokens (`n_ctx`).
    pub n_ctx: Option<u32>,
    /// The KV cache's element type (`kv_quant`).
    pub kv_quant: Option<KvQuantConfig>,
    /// Whether the KV cache is offloaded to the GPU (`offload`); `false`
    /// keeps the cache in RAM.
    pub offload: Option<bool>,
    /// GPU layers to offload at load (`n_gpu_layers`); absent = backend
    /// default (all layers). `0` requests CPU placement without the
    /// split-none fallback wiring: at llama.cpp 74e7f44 that still
    /// pays one failed Vulkan attempt before the loud CPU fallback.
    /// The knob targets the post-upstream-fix smoke matrix.
    pub n_gpu_layers: Option<u32>,
}

/// The element type an LLM's KV cache is stored in (config spelling).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvQuantConfig {
    /// 16-bit floats (the backend default).
    F16,
    /// 8-bit quantized: half the cache bytes.
    Q8_0,
    /// 4-bit quantized (block scale): about a third of the cache bytes.
    Q4_0,
    /// 16-bit brain floats (same bytes as `f16`, different range).
    Bf16,
    /// 4-bit non-linear i-quant (same footprint as `q4_0`).
    #[serde(rename = "iq4_nl")]
    Iq4Nl,
}

/// Per-flag capability overrides (`[[models.entry]] capabilities`).
/// `None` keeps the kind-inferred default for that flag; declaring
/// `chat = false` together with `embeddings = true` additionally
/// reclassifies the emitted `kind` as `embedding` (discoverability for
/// embedding GGUFs under LLM roots).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelCapabilitiesOverride {
    /// Chat-template conversation turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat: Option<bool>,
    /// Embedding vectors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embeddings: Option<bool>,
    /// OpenAI-style tool calling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calling: Option<bool>,
    /// Vision content parts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<bool>,
}

impl ModelCapabilitiesOverride {
    /// Whether the declaration reclassifies the entry as an embedding model
    /// (explicit `chat = false` + `embeddings = true`).
    #[must_use]
    pub fn reclassifies_embedding(self) -> bool {
        self.chat == Some(false) && self.embeddings == Some(true)
    }

    /// JSON encoding for the registry-cache override column (declared keys
    /// only); `{}` when nothing is declared.
    #[must_use]
    pub fn cache_json(self) -> String {
        serde_json::to_string(&self).unwrap_or_else(|_| "{}".to_owned())
    }

    /// Decode [`Self::cache_json`] output; invalid JSON decodes empty
    /// (the cache is advisory and the next scan rewrites it).
    #[must_use]
    pub fn from_cache_json(json: &str) -> Self {
        serde_json::from_str(json).unwrap_or_default()
    }
}

/// Default `[server] queue_wait_secs` (REQ-6 Option A): how long THE ONE
/// admission-queue waiter may wait for the GPU slot before the 429. `0`
/// disables queueing (immediate 429, the pre-REQ-6 behavior).
pub const DEFAULT_QUEUE_WAIT_SECS: u64 = 10;

/// Upper bound for `[server] queue_wait_secs`: the admission waiter adds the
/// bound to an `Instant` (which panics on overflow for `u64::MAX` seconds),
/// and a day already exceeds any real queue wait, so both config stages clamp
/// to this value.
pub const MAX_QUEUE_WAIT: Duration = Duration::from_hours(24);
/// Default `[swap]` idle TTL: 10 minutes (llama-swap defaults to never
/// unload; a bounded default is the safer choice for a single-GPU studio).
pub const DEFAULT_SWAP_TTL_SECS: u64 = 600;
/// Default `[swap]` warm capacity: one resident LLM (matches the
/// single-GPU residency slot; loading another slug swaps, not coexists).
pub const DEFAULT_SWAP_MAX_LOADED: usize = 1;
/// Default `[artifacts] max_artifact_bytes` (TASK-binary-artifact-api): the
/// bounded total size of ONE stored binary artifact. Generous for real
/// media (a 1 GiB `LoRA` bundle, an hour of WAV), still a hard wall against
/// unbounded disk growth; operators tighten or raise it via config/env.
pub const DEFAULT_ARTIFACT_MAX_BYTES: u64 = 1024 * 1024 * 1024;

/// Default declared jurisdiction: when enforcement is enabled, an undeclared
/// territory fails the license gate closed (TASK-model-license-registry).
pub const DEFAULT_LICENSE_TERRITORY: &str = "unknown";

/// Resolved `[licenses]` knobs. Enforcement is opt-in: the service provider
/// enables curated refusals; by default license data is informational only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub enforce: bool,
    pub territory: String,
    pub commercial: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enforce: false,
            territory: DEFAULT_LICENSE_TERRITORY.to_owned(),
            commercial: true,
        }
    }
}

static LICENSE_CONFIG: OnceLock<Config> = OnceLock::new();

/// Effective knobs for request-time license gates. Defaults until
/// [`install_licenses`] publishes the resolved config at startup.
pub(crate) fn licenses() -> &'static Config {
    LICENSE_CONFIG.get_or_init(Config::default)
}

/// Publish the resolved `[licenses]` knobs (first call wins, like
/// `runtime_config::configure`).
pub(crate) fn install_licenses(config: Config) {
    let _ = LICENSE_CONFIG.set(config);
}

/// Resolve `[licenses]` file keys + env overrides. Pure (env as args) so
/// tests stay thread-safe; invalid boolean env values warn and keep the
/// previous stage, matching the GC/swap knobs.
pub(crate) fn resolve_licenses(
    file_territory: Option<&str>,
    file_commercial: Option<bool>,
    file_enforce: Option<bool>,
    territory_env: Option<&str>,
    commercial_env: Option<&str>,
    enforce_env: Option<&str>,
    warnings: &mut Vec<String>,
) -> Config {
    let mut territory = file_territory
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(DEFAULT_LICENSE_TERRITORY)
        .to_owned();
    if let Some(value) = territory_env.map(str::trim).filter(|v| !v.is_empty()) {
        value.clone_into(&mut territory);
    }
    let mut commercial = file_commercial.unwrap_or(true);
    if let Some(value) = commercial_env {
        match value.trim().parse::<bool>() {
            Ok(parsed) => commercial = parsed,
            Err(_) => warnings.push(format!(
                "invalid HONKBOX_LICENSES_COMMERCIAL {value:?}; keeping {commercial}"
            )),
        }
    }
    let mut enforce = file_enforce.unwrap_or(false);
    if let Some(value) = enforce_env {
        match value.trim().parse::<bool>() {
            Ok(parsed) => enforce = parsed,
            Err(_) => warnings.push(format!(
                "invalid HONKBOX_LICENSES_ENFORCE {value:?}; keeping {enforce}"
            )),
        }
    }
    Config {
        enforce,
        territory,
        commercial,
    }
}
