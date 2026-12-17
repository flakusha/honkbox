use std::collections::BTreeMap;

use super::apps::FileApps;
use super::auth::FileScope;
use super::entries::FileModelEntry;
use super::mesh;

/// Accepted top-level tables; every one is optional (each field carries
/// `#[serde(default)]`, so an absent table keeps its defaults):
/// `[core]`, `[models]`, `[server]`/`[auth]` (REQ-7), `[ledger]`,
/// `[safety]`, `[python]`, `[discovery]` (ignored), `[jobs]`, `[swap]`,
/// `[artifacts]` (TASK-binary-artifact-api), `[mesh]`
/// (TASK-mesh-client-spike), `[apps]` (TASK-external-tool-registry),
/// `[tools]`, `[licenses]`, `[llm]` (TASK-llm-moe-cache-exposure),
/// `[vision]`, `[downloads]`.
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileConfig {
    /// `[server]` keys (REQ-7 auth mode); absent table keeps the default.
    #[serde(default)]
    pub(super) server: FileServer,
    /// `[ledger]` keys (TASK-resource-ledger-bounded-queue); absent table
    /// keeps the default (one GPU slot, unmanaged budgets, depth-1 queues).
    #[serde(default)]
    pub(super) ledger: FileLedger,
    /// `[auth]` keys (REQ-7 key env-var NAME); absent table keeps the default.
    #[serde(default)]
    pub(super) auth: FileAuth,
    /// `[safety]` keys (NSFW gate); absent table keeps defaults.
    #[serde(default)]
    pub(super) safety: FileSafety,
    /// `[python]` keys (sidecar); absent table keeps defaults.
    #[serde(default)]
    pub(super) python: FilePython,
    #[serde(default)]
    pub(super) core: FileCore,
    #[serde(default)]
    pub(super) models: FileModels,
    #[serde(default)]
    pub(super) discovery: FileDiscovery,
    #[serde(default)]
    pub(super) jobs: FileJobs,
    #[serde(default)]
    pub(super) swap: FileSwap,
    /// `[artifacts]` keys (TASK-binary-artifact-api); absent table keeps
    /// the default (1 GiB total artifact cap).
    #[serde(default)]
    pub(super) artifacts: FileArtifacts,
    /// `[mesh]` keys (TASK-mesh-client-spike); absent table keeps the
    /// default (mesh off, no upstreams).
    #[serde(default)]
    pub(super) mesh: mesh::FileMesh,
    /// `[tools]` keys (TASK-external-tool-registry); absent table uses PATH
    /// / the loopback `ComfyUI` default, no attached `llama-server` endpoint
    /// and a 5 s probe timeout.
    #[serde(default)]
    pub(super) apps: FileApps,
    #[serde(default)]
    pub(super) tools: FileTools,
    /// `[licenses]` keys; absent table keeps the defaults
    /// (`false` / `unknown` / `true`).
    #[serde(default)]
    pub(super) licenses: FileLicenses,
    /// `[llm]` keys (TASK-llm-moe-cache-exposure); absent table keeps the
    /// defaults (upstream llama.cpp behavior).
    #[serde(default)]
    pub(super) llm: super::llm::FileLlm,
    /// `[vision]` keys (opt-in remote image URLs); absent table keeps the
    /// default (`data:`-only, no fetching).
    #[serde(default)]
    pub(super) vision: FileVision,
    /// `[downloads]` keys (provider token env-var names); absent table keeps
    /// defaults (no default token env configured).
    #[serde(default)]
    pub(super) downloads: FileDownloads,
}

/// `[vision]` keys; each missing key keeps its default (fetching off,
/// empty allowlist).
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileVision {
    #[serde(default)]
    pub(super) remote_image_urls: Option<bool>,
    #[serde(default)]
    pub(super) remote_image_allowlist: Option<Vec<String>>,
}

/// `[licenses]` keys: `enforce` (opt into curated refusals), `territory`
/// (declared jurisdiction) and `commercial` (false opts a research pipeline
/// out of the NC refusal when `enforce` is on).
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileLicenses {
    pub(super) enforce: Option<bool>,
    pub(super) territory: Option<String>,
    pub(super) commercial: Option<bool>,
}

/// `[core]` keys: `data_dir` (the one data-dir knob's file stage).
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileCore {
    pub(super) data_dir: Option<String>,
}

/// `[server]` keys: `auth` (`none` or `bearer`, REQ-7; parsed by
/// `AuthMode::parse` in the file stage - invalid values are config errors)
/// and `queue_wait_secs` (REQ-6 Option A admission-queue bound, seconds;
/// resolved by `server_settings`).
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileServer {
    pub(super) auth: Option<String>,
    pub(super) queue_wait_secs: Option<u64>,
}

/// `[ledger]` keys (TASK-resource-ledger-bounded-queue): scalar capacities
/// and queue knobs plus the file-only per-kind maps. Each missing key keeps
/// its default (see `LedgerSettings`).
#[derive(Debug, Default, Clone, serde::Deserialize)]
pub(super) struct FileLedger {
    /// Shared GPU slots (default 1).
    #[serde(default)]
    pub(super) gpu_slots: Option<u32>,
    /// Total VRAM budget in bytes; `0`/absent = unmanaged.
    #[serde(default)]
    pub(super) vram_budget_bytes: Option<u64>,
    /// Total RAM budget in bytes; `0`/absent = unmanaged.
    #[serde(default)]
    pub(super) ram_budget_bytes: Option<u64>,
    /// CPU thread budget; `0`/absent = unmanaged.
    #[serde(default)]
    pub(super) cpu_threads: Option<u64>,
    /// OOM near-miss pressure margin in bytes.
    #[serde(default)]
    pub(super) oom_headroom_bytes: Option<u64>,
    /// Queue length per kind (clamped to >= 1; default 1).
    #[serde(default)]
    pub(super) queue_cap: Option<usize>,
    /// Per-kind queue-cap overrides (`[ledger.queue_caps]`, file-only;
    /// labels are the fixed kind vocabulary, unknown labels are errors).
    #[serde(default)]
    pub(super) queue_caps: Option<BTreeMap<String, usize>>,
    /// Per-kind VRAM demand estimates in bytes (`[ledger.vram_demand]`,
    /// file-only; absent = the kind claims no VRAM).
    #[serde(default)]
    pub(super) vram_demand: Option<BTreeMap<String, u64>>,
}

/// `[auth]` keys: the bearer key env-var NAME (REQ-7), the signed-URL secret
/// env-var NAME + TTL, and `[[auth.scopes]]` entries. Only NAMES live here;
/// VALUES are read per request and never logged or dumped.
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileAuth {
    pub(super) api_key_env: Option<String>,
    #[serde(default)]
    pub(super) signed_url_secret_env: Option<String>,
    #[serde(default)]
    pub(super) signed_url_ttl_secs: Option<u64>,
    #[serde(default)]
    pub(super) scopes: Vec<FileScope>,
    #[serde(default)]
    pub(super) jwt_secret_env: Option<String>,
    #[serde(default)]
    pub(super) jwt_jwks_url: Option<String>,
    #[serde(default)]
    pub(super) jwt_issuer: Option<String>,
    #[serde(default)]
    pub(super) jwt_audience: Option<String>,
    #[serde(default)]
    pub(super) jwt_clock_skew_secs: Option<u64>,
}

/// `[safety]` table as written.
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileSafety {
    #[serde(default)]
    pub(super) nsfw: FileNsfw,
}

/// `[safety.nsfw]` keys; each missing key keeps its default.
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileNsfw {
    #[serde(default)]
    pub(super) enabled: Option<bool>,
    #[serde(default)]
    pub(super) policy: Option<String>,
    #[serde(default)]
    pub(super) model_version: Option<String>,
    #[serde(default)]
    pub(super) threshold: Option<f64>,
    #[serde(default)]
    pub(super) classifier_bin: Option<String>,
}

/// `[python]` keys; each missing key keeps its default (`venv` derives from
/// the final data dir in `load`).
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FilePython {
    #[serde(default)]
    pub(super) enabled: Option<bool>,
    #[serde(default)]
    pub(super) venv: Option<String>,
    #[serde(default)]
    pub(super) timeout_secs: Option<u64>,
    #[serde(default)]
    pub(super) model_allowlist: Option<Vec<String>>,
}

/// `[models]` keys; each missing key keeps its default.
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileModels {
    #[serde(default)]
    pub(super) llm_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub(super) comfyui_dir: Option<String>,
    #[serde(default)]
    pub(super) comfyui_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub(super) stt_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub(super) tts_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub(super) ocr_dirs: Option<Vec<String>>,
    /// Optional VRAM budget (bytes) for the curated catalog's fit pills.
    #[serde(default)]
    pub(super) vram_budget_bytes: Option<u64>,
    /// Operator model bindings (`[[models.entry]]`, REQ-2).
    #[serde(default)]
    pub(super) entry: Vec<FileModelEntry>,
}

/// Optional `[discovery]` extras APPENDED to the `[models]` roots (P0 of the
/// llama-swap parity plan); mirrors `[models]` with a plural `comfyui_dirs`
/// so extra `ComfyUI` trees can be added without replacing the base one.
/// Audio parity: `stt_dirs` / `tts_dirs` work exactly like the `[models]`
/// keys; `ocr_dirs` likewise for OCR weights. The research doc's `roots = [{kind, path}]` table plus `cache`/
/// `rescan_seconds` still land with the P1 adapter work; unknown
/// `[discovery]` keys are ignored.
#[derive(Debug, Default, serde::Deserialize)]
#[allow(clippy::struct_field_names)]
pub(super) struct FileDiscovery {
    #[serde(default)]
    pub(super) llm_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub(super) ocr_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub(super) comfyui_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub(super) stt_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub(super) tts_dirs: Option<Vec<String>>,
}

/// `[jobs]` GC keys: `gc_ttl` (seconds) and `gc_max_bytes` (bytes); each
/// missing key keeps its default.
#[derive(Debug, Default, Clone, Copy, serde::Deserialize)]
pub(super) struct FileJobs {
    #[serde(default)]
    pub(super) gc_ttl: Option<u64>,
    #[serde(default)]
    pub(super) gc_max_bytes: Option<u64>,
}

/// `[swap]` keys: `enabled`, `llm_ttl_secs` (seconds), `llm_max_loaded`
/// (count), `max_ttl_secs` (seconds), `pin` (slug list),
/// `max_resident_bytes` (bytes), `prefix_layout_diagnostics` (bool); each
/// missing key keeps its default.
#[derive(Debug, Default, Clone, serde::Deserialize)]
pub(super) struct FileSwap {
    #[serde(default)]
    pub(super) enabled: Option<bool>,
    #[serde(default)]
    pub(super) llm_ttl_secs: Option<u64>,
    #[serde(default)]
    pub(super) llm_max_loaded: Option<usize>,
    #[serde(default)]
    pub(super) max_ttl_secs: Option<u64>,
    #[serde(default)]
    pub(super) pin: Option<Vec<String>>,
    #[serde(default)]
    pub(super) max_resident_bytes: Option<u64>,
    #[serde(default)]
    pub(super) prefix_layout_diagnostics: Option<bool>,
}

/// `[artifacts]` keys (TASK-binary-artifact-api): `max_artifact_bytes` —
/// the total size cap for ONE stored binary artifact; a missing or invalid
/// key keeps `DEFAULT_ARTIFACT_MAX_BYTES`.
#[derive(Debug, Default, Clone, Copy, serde::Deserialize)]
pub(super) struct FileArtifacts {
    #[serde(default)]
    pub(super) max_artifact_bytes: Option<u64>,
}

/// `[tools]` keys: explicit engine locations + probe timeout.
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileTools {
    pub(super) blender_path: Option<String>,
    pub(super) openscad_path: Option<String>,
    pub(super) materialmaker_path: Option<String>,
    pub(super) sbsrender_path: Option<String>,
    pub(super) comfyui_url: Option<String>,
    pub(super) llama_server_url: Option<String>,
    pub(super) tesseract_path: Option<String>,
    pub(super) imagemagick_path: Option<String>,
    pub(super) tessdata_dir: Option<String>,
    pub(super) timeout_secs: Option<u64>,
}

/// `[downloads]` keys: default env-var NAMES (not secret values) used when a
/// download request omits `token_env`.
#[derive(Debug, Default, Clone, serde::Deserialize)]
#[allow(clippy::struct_field_names)] // every field is a `<provider>_token_env` name
pub(super) struct FileDownloads {
    /// Env-var NAME holding the Hugging Face bearer token for `hf` downloads.
    #[serde(default)]
    pub(super) hf_token_env: Option<String>,
    /// Env-var NAME holding the Civitai API token for direct Civitai downloads.
    #[serde(default)]
    pub(super) civitai_token_env: Option<String>,
    /// Env-var NAME holding the GitHub token for `github_release` downloads.
    #[serde(default)]
    pub(super) github_token_env: Option<String>,
    /// Env-var NAME holding the `ModelScope` token for `model_scope` downloads.
    #[serde(default)]
    pub(super) modelscope_token_env: Option<String>,
    /// Env-var NAME holding the `Zenodo` token for `zenodo` downloads.
    #[serde(default)]
    pub(super) zenodo_token_env: Option<String>,
}
