//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Serialize, TS, ToSchema};

/// One resident entry of the swap manager (`GET /v1/memory`, `GET
/// /running`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ResidentModel {
    /// Owning registry slug.
    pub slug: String,
    /// Served alias when the operator bound one, else absent (the raw slug
    /// is always a valid request id).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,
    /// Catalog kind string (currently always `"llm"` - the swap manager's
    /// only modality).
    pub kind: String,
    /// Load time, Unix seconds.
    pub loaded_at: u64,
    /// Idle-window end, Unix seconds; `null` for pinned entries (they have
    /// no TTL budget).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<u64>,
    /// `[swap].pin` member (never auto-evicts; explicit unload refuses).
    pub pinned: bool,
    /// Best-effort: another holder than the manager owns the pipeline `Arc`
    /// right now (an in-flight request).
    pub in_use: bool,
    /// Effective idle-window budget in seconds; absent for pinned entries.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl_secs: Option<u64>,
    /// Last `keep_alive` override for this entry, echoed canonically.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_keep_alive: Option<String>,
    /// Estimated resident weight size in bytes, taken from the registry
    /// scan's `bytes` for the slug (REQ-12). An **estimate** (on-disk
    /// weight file size), never a measurement; absent when the catalog no
    /// longer holds the slug (e.g. a re-scan removed it while resident).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
}

/// Configured warm-pipeline capacity (`GET /v1/memory`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct MemoryCapacity {
    /// LRU warm-set capacity (`[swap] llm_max_loaded`).
    pub llm_max_loaded: u32,
    /// Default idle window seconds (`[swap] llm_ttl_secs`).
    pub llm_ttl_secs: u64,
}

/// GPU slot readout (`GET /v1/memory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct MemoryGpu {
    /// Another job currently holds the single inference slot.
    pub slot_busy: bool,
}

/// One resident prefix's verified identity and explicit K/V layout
/// (`GET /v1/memory`). Read-only: the readout never mutates the cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct PrefixLayoutDiagnostic {
    /// Verified identity key — never a bare slug or alias.
    pub key: String,
    /// Canonical registry slug the resident is booked under.
    pub slug: String,
    /// Cached prefix length in tokens.
    pub prefix_tokens: u32,
    /// Cached layer count.
    pub layers: u32,
    /// Per-layer K/V width.
    pub kv_dim: u32,
    /// K/V element type (`"f16"` or `"q8_0"`).
    pub quant: String,
    /// Bytes of K/V per token implied by the layout.
    pub bytes_per_token: u64,
}

/// Residency readout (`GET /v1/memory`): exactly the models the swap
/// manager considers resident, plus configured capacity and GPU state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct MemoryInfo {
    /// Resident entries, sorted by slug.
    pub resident: Vec<ResidentModel>,
    /// Configured warm-set capacity.
    pub capacity: MemoryCapacity,
    /// GPU slot state.
    pub gpu: MemoryGpu,
    /// Sum of the resident entries' estimated bytes (REQ-12); an
    /// **estimate** (registry on-disk weight sizes), never a measurement.
    /// Absent when no resident entry has a known estimate (or the swap
    /// manager is off).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_reserved: Option<u64>,
    /// Resident prefixes with verified identities and explicit K/V layouts.
    pub prefix_layouts: Vec<PrefixLayoutDiagnostic>,
}

/// One llama-swap-compat running entry (`GET /running`). The envelope key
/// `running` and this entry's `model` key are load-bearing: loop-lore's
/// `readRunningModels` reads only `running[].model` and classifies any
/// other envelope as malformed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct RunningModel {
    /// Owning registry slug (llama-swap reports its model id here).
    pub model: String,
    /// Always `"running"` (llama-swap's healthy state string).
    pub state: String,
    /// Remaining idle-window seconds; `null` for pinned entries.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl_secs: Option<u64>,
    /// `[swap].pin` member.
    pub pinned: bool,
}

/// llama-swap-compatible warm-set envelope (`GET /running`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct RunningList {
    /// Resident entries.
    pub running: Vec<RunningModel>,
}
