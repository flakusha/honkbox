//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Serialize, TS, ToSchema};

/// How the per-entry byte figures were produced: the estimator, the
/// estimator clamped by a budget, or a post-load measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DemandSource {
    /// Pure estimator output, pre-load.
    Estimated,
    /// Estimator output reduced by a budget clamp.
    Clamped,
    /// Post-load observation (no harness measures this today).
    Measured,
}

/// Why an entry last transitioned. Only `Explicit` has a producer today
/// (the unload routes' `"explicit"` reason); the rest are reserved for
/// the byte-cap trim, the KV-only drop, and the evict-on-conflict paths,
/// which must surface this same vocabulary when they land.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvictionReason {
    /// Idle TTL expiry.
    Expired,
    /// LRU capacity trim.
    Lru,
    /// Byte-cap trim (reserved: no byte cap is enforced today).
    BytesPressure,
    /// KV/prefix dropped while weights stay hot (reserved: no KV drop
    /// path exists yet).
    KvOnly,
    /// Explicit operator/API-triggered unload.
    Explicit,
    /// Load replaced by an incompatible entry (reserved: the embed
    /// evict-on-conflict path).
    Conflict,
}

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
    /// Catalog kind string: `"llm"` for chat residents and `"embed"` for
    /// embed-cache residents.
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
    /// Estimated weights bytes: the demand read of the same registry
    /// figure as `bytes`. `null` means unknown; `0` keeps its existing
    /// unmanaged meaning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights_bytes: Option<u64>,
    /// Projector (mmproj) bytes as recorded at load (sibling-mmproj file
    /// size); `null` when absent or unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projector_bytes: Option<u64>,
    /// Recorded KV reservation bytes (the seeded prefix layout's implied
    /// footprint, dropped by the byte cap's KV-only step); `null` when the
    /// entry holds no recorded K/V.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_bytes: Option<u64>,
    /// Conservative scratch/headroom component; always `null` today —
    /// scratch gates admission, it is not a resident property.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scratch_bytes: Option<u64>,
    /// Host-RAM component; always `null` today (no offload accounting).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_bytes: Option<u64>,
    /// Server-computed sum of the present components; clients never
    /// re-sum (future components fold in without breaking them).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_bytes: Option<u64>,
    /// `false` until a measurement harness exists; estimates are labeled
    /// by `demand_source`, never by this flag alone.
    pub measured: bool,
    /// How the figures were produced; `null` when no demand data exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub demand_source: Option<DemandSource>,
    /// Last eviction transition inside the current residency span (today
    /// only the byte cap's KV-only drop keeps the entry resident);
    /// `null` while no transition happened. Entries that leave the map
    /// (explicit / LRU / expired / conflict) are no longer listed at all.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eviction_reason: Option<EvictionReason>,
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

/// VRAM budget readout (`MemoryInfo::budget`); `null` when unmanaged (no
/// swap manager). Reports headroom, never sets policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct MemoryBudget {
    /// Configured VRAM budget bytes; `null` when no budget is configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_budget_bytes: Option<u64>,
    /// Sum of resident `total_bytes` (estimates; see `measured` flags).
    pub vram_committed_bytes: u64,
    /// Budget minus committed (saturating); `null` without a budget.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_headroom_bytes: Option<u64>,
    /// Ledger pressure counter, newly surfaced: admissions that landed
    /// within the OOM headroom of a managed budget.
    pub oom_near_misses: u64,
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
    /// VRAM budget readout; `null` when unmanaged (no swap manager).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<MemoryBudget>,
    /// Live voice-turn holds (additive): the STT + LLM + TTS demand each
    /// admitted realtime voice turn keeps between utterances. Empty when no
    /// voice turn is admitted.
    #[serde(default)]
    pub voice_holds: Vec<VoiceHold>,
}

/// One live voice-turn hold (`GET /v1/memory` `voice_holds`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct VoiceHold {
    /// Hold registry id.
    pub id: u64,
    /// Held admission kinds, in admission order (e.g. `["rag", "llm", "rag"]`).
    pub kinds: Vec<String>,
    /// Summed byte estimates held (VRAM + RAM); `0` when unmanaged.
    pub bytes: u64,
    /// Idle window the hold survives without activity, in seconds.
    pub idle_hold_secs: u64,
    /// Seconds since the turn was admitted.
    pub held_secs: u64,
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
    /// Estimated weights bytes (registry on-disk size); `null` unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights_bytes: Option<u64>,
    /// Projector bytes as recorded at load; `null` when absent or unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projector_bytes: Option<u64>,
    /// Recorded KV reservation; `null` when the entry holds no recorded
    /// K/V.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_bytes: Option<u64>,
    /// Scratch/headroom component; always `null` today.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scratch_bytes: Option<u64>,
    /// Host-RAM component; always `null` today.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_bytes: Option<u64>,
    /// Server-computed sum of the present components.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_bytes: Option<u64>,
    /// `false` until a measurement harness exists.
    pub measured: bool,
    /// How the figures were produced; `null` when no demand data exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub demand_source: Option<DemandSource>,
    /// Last eviction transition; `null` while resident.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eviction_reason: Option<EvictionReason>,
}

/// llama-swap-compatible warm-set envelope (`GET /running`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct RunningList {
    /// Resident entries.
    pub running: Vec<RunningModel>,
}
