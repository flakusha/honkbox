//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Serialize, TS, ToSchema};

/// One operator-declared managed CLI app's live state (`GET /v1/apps`).
/// Every field is derived from config plus the manager's observed process
/// state; no path or binary from an HTTP request can appear here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ManagedApp {
    /// Stable app id (`llama_server` / `comfyui`).
    pub id: String,
    /// `stopped`, `starting`, `ready`, `failed` or `stopping`.
    pub state: String,
    /// Launch mode: `path`, `installation` or `script`.
    pub launch: String,
    /// Ledger kind the held lease reserves: `llm` or `comfy`.
    pub resource_kind: String,
    /// Loopback URL or `unix:` socket path while the app can serve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// Version proved by the start-time `--version` probe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Capped failure reason (including a stderr tail), absent when healthy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Persistent prompt-cache outcome of the latest start (llama-server only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache: Option<LlamaCacheStatus>,
}

/// Feature-detected managed llama-server prompt cache
/// (`TASK-managed-llama-server-persistent-cache`). Labels only: no path,
/// prompt, key, or model identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct LlamaCacheStatus {
    /// `"configured"` (allowlisted flag passed, private bounded directory)
    /// or `"unsupported"` (named no-op, unchanged launch).
    pub state: String,
    /// The allowlisted engine flag passed, when configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flag: Option<String>,
    /// Named no-op reason, when unsupported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Declared managed apps and their live state (`GET /v1/apps`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ManagedAppList {
    /// All declared apps, including disabled ones (reported as `stopped`).
    pub apps: Vec<ManagedApp>,
}

/// Honest `ComfyUI` reachability (`GET /comfyui/status`). `true` requires a
/// live probe: a ready managed process, or a verified detached upstream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ComfyUiStatus {
    /// Whether a live probe proved the typed `/comfyui` surface can serve now.
    /// A detached upstream is reported `false` (unverified) even when the
    /// startup external-tools row says it was reachable once.
    pub available: bool,
    /// Managed state (`stopped`/`starting`/`ready`/`failed`/`stopping`),
    /// `detached` for a verified detached upstream, or `detached-unverified`
    /// when only the cached startup probe exists.
    pub state: String,
    /// Truth source: `managed` (health probe at start) or `external-tools`
    /// (the startup registry probe).
    pub source: String,
    /// Version from the same probe that produced `available`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Capabilities proved by that probe (never a hand-written claim).
    pub capabilities: Vec<String>,
    /// Always `true`: the upstream is validated loopback-only at config load.
    pub loopback_only: bool,
}

/// Typed queue summary read from `ComfyUI`'s internal `/queue` (`GET
/// /comfyui/queue`). No node graph is ever returned.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ComfyUiQueue {
    /// Number of currently executing prompts.
    pub running: usize,
    /// Number of queued prompts.
    pub pending: usize,
}

/// One typed output artifact from a `ComfyUI` history record. Its fields are
/// the validated query parameters accepted by `GET /comfyui/view`, so a client
/// can fetch bytes without inventing an upstream path. No raw node graph is
/// ever returned.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ComfyUiArtifact {
    /// Upstream node id that produced the artifact.
    pub node: String,
    /// Single safe filename accepted by `/comfyui/view`.
    pub filename: String,
    /// Safe subfolder component; empty means the default output directory.
    #[serde(default)]
    pub subfolder: String,
    /// Output category: `output`, `input` or `temp` (`type` on the wire view).
    pub kind: String,
}

/// Progress extracted from `ComfyUI`'s internal history response. No raw
/// workflow JSON crosses the bearer boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ComfyUiProgress {
    /// Last executing node, when the history record names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    /// Completed step count, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed: Option<usize>,
    /// Total step count, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<usize>,
}

/// Typed history summary for a prompt id (`GET /comfyui/history/{id}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ComfyUiHistory {
    /// The validated prompt id from the path.
    pub prompt_id: String,
    /// `queued`, `running`, `completed`, `success` or `error` (from history).
    pub status: String,
    /// Typed artifact refs that `/comfyui/view` can fetch. Empty when the
    /// upstream record has no recognized image/gif output.
    pub outputs: Vec<ComfyUiArtifact>,
    /// Best-effort progress from history status messages, absent when the
    /// upstream record carries none (normal for a finished prompt).
    pub progress: ComfyUiProgress,
}
