//! Minimal Prometheus text exposition (`GET /metrics`, feature-survey NEW-9).
//!
//! Hand-rolled on purpose: `AtomicU64` statics in the hot path (no mutex, no
//! per-request allocation), pre-declared histogram buckets, and a
//! vLLM-vocabulary subset — `honkbox_requests_total{route,code}`,
//! `honkbox_request_duration_seconds`,
//! `honkbox_gpu_slot_busy_rejections_total`, `honkbox_build_info{version}`.
//!
//! Swap/residency events are labeled by **kind, not slug**
//! (NEW-items §4): the label set is closed by `api-types::ModelKind` (17
//! kinds), so every kind-labeled grid is fixed at compile time and series
//! counts stay bounded no matter how large the catalog grows —
//! `honkbox_model_loads_total{kind,reason}` and
//! `honkbox_model_unloads_total{kind,reason}` are 17 × 3 = 51 series each,
//! `honkbox_swap_evictions_total{kind,reason}` is 17 x 6 = 102 (the
//! closed `api-types::EvictionReason` vocabulary), and
//! `honkbox_model_load_duration_seconds{kind}` re-uses the existing 11
//! buckets (17 × 13 lines with `count`/`sum`). The cache counters follow the
//! same rule: `honkbox_cache_hits_total{kind}` and
//! `honkbox_cache_misses_total{kind}` are 17 series each. Unpopulated kinds
//! render `0`;
//! the swap manager serves `llm` today, other kinds light up when per-kind
//! swap actors land. Request metrics stay slug-free by design (the safe
//! label is `kind`: 100 models × route × code would multiply `requests_total`
//! into the thousands).
//!
//! Ledger pressure gauges (`honkbox_ledger_{gpu_slots,vram_bytes,
//! ram_bytes,cpu_threads}`) are rendered straight from one
//! `honkbox_residency` snapshot: labels are `kind` (the closed 10-kind
//! vocabulary plus `all`) and `reason` (`committed` = sum of admission
//! ESTIMATES held by live leases — never a device measurement; `capacity`
//! = the configured budget, omitted while a budget is unmanaged), so each
//! family is at most 12 series and no user data can reach a label.

use std::fmt::Write as _;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use honkbox_api_types::ModelKind;
use honkbox_residency::{Capacities, Committed, ResourceSnapshot};

/// Known route labels (bounded cardinality); parameterized control routes
/// collapse to their template, everything else counts under `"other"` so
/// arbitrary fallback paths cannot explode the series set.
const ROUTES: [&str; 101] = [
    "/health",
    "/api/version",
    "/v1/openapi.json",
    "/v1/models",
    "/v1/models/refresh",
    "/v1/models/import",
    "/v1/models/{slug}/unload",
    "/v1/shared-library/export",
    "/v1/memory",
    "/v1/chat",
    "/v1/chat/stream",
    "/v1/chat/completions",
    "/v1/transcribe",
    "/v1/synthesize",
    "/running",
    "/api/models/unload",
    "/api/models/unload/{model}",
    "/metrics",
    "/v1/apps",
    "/v1/apps/{id}",
    "/v1/apps/{id}/start",
    "/v1/apps/{id}/stop",
    "/comfyui/status",
    "/comfyui/queue",
    "/comfyui/history/{id}",
    "/comfyui/view",
    "/v1/presets",
    "/v1/presets/{id}",
    "/v1/status/warnings",
    "/v1/jobs/blender",
    "/v1/capabilities",
    "/v1/catalog",
    "/v1/external-tools",
    "/v1/external-tools/{id}",
    "/v1/external-tools/reload",
    "/v1/downloads",
    "/v1/downloads/{id}",
    "/v1/downloads/verify",
    "/v1/artifacts",
    "/v1/artifacts/{id}/bytes",
    "/v1/queue",
    "/v1/jobs/{id}/bundle.zip",
    "/v1/jobs/{id}/content/{name}",
    "/v1/jobs/records",
    "/v1/jobs/records/{id}",
    "/v1/jobs/{id}/replay",
    // models_runtime
    "/v1/models/fit",
    "/v1/models/{slug}",
    "/v1/models/{slug}/fit",
    "/v1/catalog/provenance/refresh",
    "/v1/model-catalog/search",
    "/v1/model-catalog/{source}/{**id}",
    "/v1/mesh/reroute",
    "/mesh/v1/models",
    // generation
    "/v1/rerank",
    "/v1/rerank/",
    "/v1/embeddings",
    "/v1/tokenize",
    "/v1/rag/ingest",
    "/v1/rag/query",
    "/v1/rag/eval",
    "/v1/rag/indexes/{id}",
    "/v1/image-ops",
    "/v1/images/caption",
    "/v1/commands",
    "/v1/commands/plan",
    "/v1/images/generations",
    "/v1/jobs/comfyui",
    "/v1/jobs/openscad",
    "/v1/jobs/video-frames",
    "/v1/scene-specs/plan",
    "/v1/texture-postprocess",
    "/v1/shader-validate",
    "/v1/recognize",
    // specials
    "/v1/jobs",
    "/v1/jobs/{id}",
    "/v1/jobs/{id}/cancel",
    "/v1/events",
    "/v1/chat/websocket",
    "/v1/systemone",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/audio/diarize",
    "/v1/images/edits",
    // tools_audio
    "/v1/fizgig/train",
    "/v1/fizgig/jobs/{id}",
    "/v1/fizgig/jobs/{id}/cancel",
    "/v1/asset-packs/fetch",
    "/v1/audio/speech",
    "/v1/audio/voices",
    "/v1/jobs/location-panorama",
    "/v1/ocr/ingest",
    // blocks
    "/v1/blocks",
    "/v1/scenarios",
    "/v1/blocks/{id}",
    "/v1/blocks/{id}/{version}",
    "/v1/scenarios/{id}/{version}",
    // health_downloads
    "/v1/content-urls",
    // apps_ui
    "/comfyui/start",
    // docs
    "/v1/docs",
    "/v1/docs/{**path}",
];

/// Route labels whose response body outlives the handler (R5-5): SSE,
/// streaming, and WebSocket mounts where the Salvo hoop unwinds at
/// time-to-first-byte, so a measured duration would only be TTFB. These
/// routes are counted in `honkbox_requests_total` but deliberately
/// excluded from the `honkbox_request_duration_seconds` histogram — a
/// 20-minute SSE feed must not be recorded as a sub-10 ms request. Must
/// stay a subset of [`ROUTES`]; the unit tests guard that.
pub(crate) const STREAM_ROUTE_LABELS: [&str; 4] = [
    "/v1/events",
    "/v1/chat/stream",
    "/v1/chat/websocket",
    "/v1/mesh/reroute",
];

/// Status codes tracked verbatim; any other code counts under `"other"`.
const CODES: [&str; 11] = [
    "200", "400", "401", "403", "404", "409", "413", "415", "429", "500", "503",
];

/// Histogram bucket edges in nanoseconds (Prometheus-client defaults).
const BUCKET_EDGES_NS: [u64; 11] = [
    5_000_000,
    10_000_000,
    25_000_000,
    50_000_000,
    100_000_000,
    250_000_000,
    500_000_000,
    1_000_000_000,
    2_500_000_000,
    5_000_000_000,
    10_000_000_000,
];

/// Bucket `le` labels, matching `BUCKET_EDGES_NS` one for one.
const BUCKET_LES: [&str; 11] = [
    "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1.0", "2.5", "5.0", "10.0",
];

/// Known routes + the `"other"` catch-all row.
const ROUTE_SLOTS: usize = ROUTES.len() + 1;
/// Known codes + the `"other"` catch-all column.
const CODE_SLOTS: usize = CODES.len() + 1;
/// Pre-declared histogram buckets.
const BUCKETS: usize = BUCKET_EDGES_NS.len();

/// Kind labels, matching `api-types::ModelKind` serde names one for one
/// (`KIND_LABELS[kind_slot(k)]`). The closed 17-kind enum is the cardinality
/// bound; the grids below never grow with the catalog. New kinds append
/// after `ocr` so existing slot indices (and shipped dashboards) never
/// shift.
const KIND_LABELS: [&str; 17] = [
    "llm",
    "sd",
    "controlnet",
    "lora",
    "embedding",
    "vae",
    "stt",
    "tts",
    "ocr",
    "text-encoder",
    "tae",
    "vision-projector",
    "speculative-decoder",
    "upscaler",
    "control-lora",
    "ip-adapter",
    "unknown",
];
/// Job-kind labels for `honkbox_jobs_total`, one per closed `JobKind`
/// (`crates/server/src/jobs_registry.rs`). The vocabulary is fixed at
/// compile time, so the series count never grows with the traffic and no
/// user data (ids, paths, prompts) can reach the label.
const JOB_KIND_LABELS: [&str; 14] = [
    "chat",
    "embeddings",
    "images",
    "transcribe",
    "synthesize",
    "translations",
    "image_ops",
    "blender",
    "openscad",
    "ocr",
    "comfy_workflow",
    "command",
    "video",
    "location_panorama",
];

/// Load reasons (`request` = load-on-demand, `preload` = startup seed,
/// `manual` = reserved for a future explicit load endpoint).
const LOAD_REASONS: [&str; 3] = ["request", "preload", "manual"];
/// Unload reasons (`ttl` = idle expiry, `evict` = LRU capacity swap-out,
/// `explicit` = reserved for a future unload endpoint).
const UNLOAD_REASONS: [&str; 3] = ["ttl", "explicit", "evict"];
/// Swap-eviction transition reasons (`reason` label of
/// `honkbox_swap_evictions_total`): the closed
/// `api-types::EvictionReason` serde names, one for one. Bounded by the
/// enum — the grid never grows with the catalog.
const EVICTION_REASONS: [&str; 6] = [
    "expired",
    "lru",
    "bytes_pressure",
    "kv_only",
    "explicit",
    "conflict",
];

/// Prefix-layout diagnostic outcomes (`outcome` label of
/// `honkbox_prefix_layout_total`; TASK-llm-prefix-layout-diagnostics).
/// Four fixed labels: no prompt text, hash, or cache key reaches a label.
const PREFIX_OUTCOMES: [&str; 4] = ["hit", "miss", "identity_incomplete", "excluded_attached"];

/// Outcome of one rendered-prefix layout observation.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PrefixOutcome {
    /// A cached prefix was matched.
    Hit,
    /// No cached prefix matched.
    Miss,
    /// The verified identity was missing (a diagnostic miss).
    IdentityIncomplete,
    /// The backend has no local token/prefix instrumentation.
    ExcludedAttached,
}

const KIND_SLOTS: usize = KIND_LABELS.len();
const LOAD_REASON_SLOTS: usize = LOAD_REASONS.len();
const UNLOAD_REASON_SLOTS: usize = UNLOAD_REASONS.len();
const EVICTION_REASON_SLOTS: usize = EVICTION_REASONS.len();
const PREFIX_OUTCOME_SLOTS: usize = PREFIX_OUTCOMES.len();

/// GC removal reasons (`reason` label of the two GC counters below).
const GC_REASONS: [&str; 4] = ["expired", "size_cap", "part_sweep", "temp_sweep"];
const GC_REASON_SLOTS: usize = GC_REASONS.len();

/// Managed llama-server disk-cache seam outcomes. Fixed labels: no model,
/// prompt, key or path ever reaches a metric. These count honkbox decisions,
/// NOT engine-reported prompt-cache hit rates.
const MANAGED_CACHE_RESULTS: [&str; 4] = ["enabled", "restart_restore", "unsupported", "error"];
const MANAGED_CACHE_SLOTS: usize = MANAGED_CACHE_RESULTS.len();

/// Outcome of one managed llama-server disk-cache launch decision.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ManagedCacheResult {
    /// Verified flag passed, private cache directory freshly provisioned.
    Enabled,
    /// Verified flag passed, an existing generation directory was reused.
    RestartRestore,
    /// No verified support (or version probe): no cache flag was passed.
    Unsupported,
    /// Data dir or directory setup failed: no cache flag was passed.
    Error,
}

static MANAGED_DISK_CACHE: LazyLock<[AtomicU64; MANAGED_CACHE_SLOTS]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; MANAGED_CACHE_SLOTS]);

/// Why a job artifact was reclaimed by startup GC.
#[derive(Debug, Clone, Copy)]
pub(crate) enum GcReason {
    /// Job dir past its retention TTL.
    Expired,
    /// Oldest-first job dir evicted to satisfy the byte cap.
    SizeCap,
    /// Crash-leftover `*.part` file.
    PartSweep,
    /// Stale scratch PNG in a honkbox tmp `sd-*` bucket.
    TempSweep,
}

fn gc_reason_slot(reason: GcReason) -> usize {
    match reason {
        GcReason::Expired => 0,
        GcReason::SizeCap => 1,
        GcReason::PartSweep => 2,
        GcReason::TempSweep => 3,
    }
}

/// Why a model was loaded (emitted at the swap manager's load-commit).
#[derive(Debug, Clone, Copy)]
pub(crate) enum LoadReason {
    /// A request asked for an uncached slug.
    Request,
    /// Startup pre-warm seed (llama-swap `preload` analog).
    Preload,
    /// Reserved: an explicit operator/API-triggered load.
    #[allow(dead_code)] // reserved slot in the bounded exposition set
    Manual,
}

/// Why a model was unloaded (emitted at every swap-manager removal site).
#[derive(Debug, Clone, Copy)]
pub(crate) enum UnloadReason {
    /// Idle TTL expired (reaper sweep or pre-load trim).
    Ttl,
    /// An explicit operator/API-triggered unload (`POST /v1/models/{slug}/unload`).
    Explicit,
    /// LRU capacity trim made room for an incoming load.
    Evict,
}

fn kind_slot(kind: ModelKind) -> usize {
    match kind {
        ModelKind::Llm => 0,
        ModelKind::Sd => 1,
        ModelKind::ControlNet => 2,
        ModelKind::Lora => 3,
        ModelKind::Embedding => 4,
        ModelKind::Vae => 5,
        ModelKind::Stt => 6,
        ModelKind::Tts => 7,
        ModelKind::Ocr => 8,
        ModelKind::TextEncoder => 9,
        ModelKind::Tae => 10,
        ModelKind::VisionProjector => 11,
        ModelKind::SpeculativeDecoder => 12,
        ModelKind::Upscaler => 13,
        ModelKind::ControlLora => 14,
        ModelKind::IpAdapter => 15,
        ModelKind::Unknown => 16,
    }
}

fn load_reason_slot(reason: LoadReason) -> usize {
    match reason {
        LoadReason::Request => 0,
        LoadReason::Preload => 1,
        LoadReason::Manual => 2,
    }
}

fn eviction_reason_slot(reason: honkbox_api_types::EvictionReason) -> usize {
    match reason {
        honkbox_api_types::EvictionReason::Expired => 0,
        honkbox_api_types::EvictionReason::Lru => 1,
        honkbox_api_types::EvictionReason::BytesPressure => 2,
        honkbox_api_types::EvictionReason::KvOnly => 3,
        honkbox_api_types::EvictionReason::Explicit => 4,
        honkbox_api_types::EvictionReason::Conflict => 5,
    }
}

fn unload_reason_slot(reason: UnloadReason) -> usize {
    match reason {
        UnloadReason::Ttl => 0,
        UnloadReason::Explicit => 1,
        UnloadReason::Evict => 2,
    }
}

/// One route row of `requests_total` cells.
type CodeCells = [AtomicU64; CODE_SLOTS];

/// `requests_total` cells: `[route][code]`, zero-initialized at first use.
static REQUESTS: LazyLock<[CodeCells; ROUTE_SLOTS]> =
    LazyLock::new(|| [const { [const { AtomicU64::new(0) }; CODE_SLOTS] }; ROUTE_SLOTS]);

/// `jobs_total` cells: one per job kind.
static JOBS: LazyLock<[AtomicU64; JOB_KIND_LABELS.len()]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; JOB_KIND_LABELS.len()]);

/// Hand-rolled cumulative histogram over `BUCKET_EDGES_NS`.
struct Histogram {
    /// Observations total (equals the `+Inf` bucket).
    count: AtomicU64,
    /// Observed nanoseconds total.
    sum_ns: AtomicU64,
    /// Per-bucket cumulative counts (`le` edges, `+Inf` = `count`).
    buckets: [AtomicU64; BUCKETS],
}

impl Histogram {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            sum_ns: AtomicU64::new(0),
            buckets: [const { AtomicU64::new(0) }; BUCKETS],
        }
    }

    /// One observation: count + sum + every bucket at or above the value.
    fn observe(&self, nanos: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_ns.fetch_add(nanos, Ordering::Relaxed);
        for (slot, edge) in BUCKET_EDGES_NS.iter().enumerate() {
            if nanos <= *edge {
                self.buckets[slot].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Global request-duration histogram (no labels; route breakdown lives on
/// `requests_total` only, to keep the series set small).
static REQUEST_DURATION: LazyLock<Histogram> = LazyLock::new(|| Histogram {
    count: AtomicU64::new(0),
    sum_ns: AtomicU64::new(0),
    buckets: [const { AtomicU64::new(0) }; BUCKETS],
});

/// Test-only serializer for the process-wide metric grids: a test that
/// mutates or reads the shared statics holds this for its whole window so
/// a concurrent routed request (the middleware `record_request`) cannot
/// land between a before/after pair of `exposition()` reads. Async tests
/// lock with `.lock().await`, sync tests with `.blocking_lock()`; never
/// hold it while awaiting a helper that takes it again.
#[cfg(test)]
pub(crate) static METRICS_GRID_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Why a 429 GPU-slot rejection happened (`reason` label of
/// `honkbox_gpu_slot_busy_rejections_total`). `no_wait` = the admission
/// queue is disabled (or the fast path lost); `queue_full` / `queue_timeout`
/// are the REQ-6 Option A admission-queue rejections (see `admission`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum BusyReason {
    /// Rejected immediately - no queue configured (queue off; REQ-6
    /// Option B behavior).
    NoWait,
    /// The admission queue already had its one waiter.
    QueueFull,
    /// The admission wait exceeded its `[server] queue_wait_secs` bound.
    QueueTimeout,
}

/// Busy rejection reason labels (bounded exposition set).
const BUSY_REASONS: [&str; 3] = ["no_wait", "queue_full", "queue_timeout"];

const BUSY_REASON_SLOTS: usize = BUSY_REASONS.len();

/// 429 GPU-slot rejections (residency `Busy`), per reason.
static GPU_SLOT_BUSY_REJECTIONS: LazyLock<[AtomicU64; BUSY_REASON_SLOTS]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; BUSY_REASON_SLOTS]);

/// `loads_total` cells: `[kind][load reason]`, zero-initialized at first use.
static MODEL_LOADS: LazyLock<[[AtomicU64; LOAD_REASON_SLOTS]; KIND_SLOTS]> =
    LazyLock::new(|| [const { [const { AtomicU64::new(0) }; LOAD_REASON_SLOTS] }; KIND_SLOTS]);

/// `unloads_total` cells: `[kind][unload reason]`.
static MODEL_UNLOADS: LazyLock<[[AtomicU64; UNLOAD_REASON_SLOTS]; KIND_SLOTS]> =
    LazyLock::new(|| [const { [const { AtomicU64::new(0) }; UNLOAD_REASON_SLOTS] }; KIND_SLOTS]);

/// `swap_evictions_total` cells: `[kind][eviction reason]` (the closed
/// `EvictionReason` vocabulary — LRU swap-outs, byte-pressure trims,
/// KV-only drops, explicit unloads, conflicts, TTL expiries).
static SWAP_EVICTIONS: LazyLock<[[AtomicU64; EVICTION_REASON_SLOTS]; KIND_SLOTS]> =
    LazyLock::new(|| [const { [const { AtomicU64::new(0) }; EVICTION_REASON_SLOTS] }; KIND_SLOTS]);

/// Prefix-layout diagnostic observations by outcome (`[outcome]`).
static PREFIX_LAYOUT: LazyLock<[AtomicU64; PREFIX_OUTCOME_SLOTS]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; PREFIX_OUTCOME_SLOTS]);

/// `cache_hits_total` cells: `[kind]` (a request served from a resident
/// pipeline - nothing was loaded).
static CACHE_HITS: LazyLock<[AtomicU64; KIND_SLOTS]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; KIND_SLOTS]);

/// `cache_misses_total` cells: `[kind]` (no pipeline was resident, so one
/// was loaded).
static CACHE_MISSES: LazyLock<[AtomicU64; KIND_SLOTS]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; KIND_SLOTS]);

/// Reclaimed bytes by GC reason.
static GC_RECLAIMED_BYTES: LazyLock<[AtomicU64; GC_REASON_SLOTS]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; GC_REASON_SLOTS]);
/// Removed entries by GC reason.
static GC_ENTRIES: LazyLock<[AtomicU64; GC_REASON_SLOTS]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; GC_REASON_SLOTS]);

/// Per-kind pipeline-construction duration histograms (the same 11 buckets
/// as the global request duration).
static LOAD_DURATION: LazyLock<[Histogram; KIND_SLOTS]> =
    LazyLock::new(|| [const { Histogram::new() }; KIND_SLOTS]);

/// True when `path` is `prefix` followed by exactly one non-empty
/// segment (no further slashes).
fn has_single_id(path: &str, prefix: &str) -> bool {
    path.strip_prefix(prefix)
        .is_some_and(|rest| !rest.is_empty() && !rest.contains('/'))
}

/// Request route label for a raw URI path: the path itself for known
/// routes, the template for parameterized routes, and `"other"` for
/// anything else (fallback hits, escapes, probes). Dynamic ids and file
/// names never reach a label.
pub(crate) fn route_label(path: &str) -> &'static str {
    ROUTES
        .iter()
        .find(|route| **route == path)
        .copied()
        .or_else(|| template_route(path))
        .or_else(|| dynamic_route(path))
        .unwrap_or("other")
}

/// Template route for a parameterized path: the registered template of the
/// matched shape, `None` when the path matches no dynamic route.
fn template_route(path: &str) -> Option<&'static str> {
    if path.starts_with("/v1/models/") && path.ends_with("/unload") {
        Some("/v1/models/{slug}/unload")
    } else if path.starts_with("/api/models/unload/") {
        Some("/api/models/unload/{model}")
    } else if path.starts_with("/v1/apps/") && path.ends_with("/start") {
        Some("/v1/apps/{id}/start")
    } else if path.starts_with("/v1/apps/") && path.ends_with("/stop") {
        Some("/v1/apps/{id}/stop")
    } else if has_single_id(path, "/v1/apps/") {
        Some("/v1/apps/{id}")
    } else if path.starts_with("/comfyui/history/") {
        Some("/comfyui/history/{id}")
    } else if has_single_id(path, "/v1/presets/") {
        Some("/v1/presets/{id}")
    } else if has_single_id(path, "/v1/external-tools/") {
        Some("/v1/external-tools/{id}")
    } else if has_single_id(path, "/v1/downloads/") {
        Some("/v1/downloads/{id}")
    } else if has_single_id(path, "/v1/jobs/records/") {
        Some("/v1/jobs/records/{id}")
    } else if path
        .strip_prefix("/v1/artifacts/")
        .and_then(|rest| rest.strip_suffix("/bytes"))
        .is_some_and(|id| !id.is_empty() && !id.contains('/'))
    {
        Some("/v1/artifacts/{id}/bytes")
    } else if path
        .strip_prefix("/v1/jobs/")
        .and_then(|rest| rest.strip_suffix("/bundle.zip"))
        .is_some_and(|id| !id.is_empty() && !id.contains('/'))
    {
        Some("/v1/jobs/{id}/bundle.zip")
    } else if path
        .strip_prefix("/v1/jobs/")
        .and_then(|rest| rest.strip_suffix("/replay"))
        .is_some_and(|id| !id.is_empty() && !id.contains('/'))
    {
        Some("/v1/jobs/{id}/replay")
    } else if path
        .strip_prefix("/v1/jobs/")
        .and_then(|rest| rest.split_once("/content/"))
        .is_some_and(|(id, name)| {
            !id.is_empty() && !id.contains('/') && !name.is_empty() && !name.contains('/')
        })
    {
        Some("/v1/jobs/{id}/content/{name}")
    } else if path.starts_with("/v1/docs/") {
        Some("/v1/docs/{**path}")
    } else {
        None
    }
}

/// Template route for the remaining dynamic shapes: models, jobs, fizgig
/// jobs, blocks, scenarios, rag indexes and the model catalog.
fn dynamic_route(path: &str) -> Option<&'static str> {
    if path.starts_with("/v1/models/") && path.ends_with("/fit") {
        Some("/v1/models/{slug}/fit")
    } else if has_single_id(path, "/v1/models/") {
        Some("/v1/models/{slug}")
    } else if path
        .strip_prefix("/v1/jobs/")
        .and_then(|rest| rest.strip_suffix("/cancel"))
        .is_some_and(|id| !id.is_empty() && !id.contains('/'))
    {
        Some("/v1/jobs/{id}/cancel")
    } else if has_single_id(path, "/v1/jobs/") {
        Some("/v1/jobs/{id}")
    } else if path
        .strip_prefix("/v1/fizgig/jobs/")
        .and_then(|rest| rest.strip_suffix("/cancel"))
        .is_some_and(|id| !id.is_empty() && !id.contains('/'))
    {
        Some("/v1/fizgig/jobs/{id}/cancel")
    } else if has_single_id(path, "/v1/fizgig/jobs/") {
        Some("/v1/fizgig/jobs/{id}")
    } else if path
        .strip_prefix("/v1/blocks/")
        .and_then(|rest| rest.split_once('/'))
        .is_some_and(|(id, version)| {
            !id.is_empty() && !version.is_empty() && !version.contains('/')
        })
    {
        Some("/v1/blocks/{id}/{version}")
    } else if has_single_id(path, "/v1/blocks/") {
        Some("/v1/blocks/{id}")
    } else if path
        .strip_prefix("/v1/scenarios/")
        .and_then(|rest| rest.split_once('/'))
        .is_some_and(|(id, version)| {
            !id.is_empty() && !version.is_empty() && !version.contains('/')
        })
    {
        Some("/v1/scenarios/{id}/{version}")
    } else if has_single_id(path, "/v1/rag/indexes/") {
        Some("/v1/rag/indexes/{id}")
    } else if path
        .strip_prefix("/v1/model-catalog/")
        .and_then(|rest| rest.split_once('/'))
        .is_some_and(|(source, id)| !source.is_empty() && !source.contains('/') && !id.is_empty())
    {
        Some("/v1/model-catalog/{source}/{**id}")
    } else {
        None
    }
}

fn route_slot(route: &str) -> usize {
    ROUTES
        .iter()
        .position(|known| *known == route)
        .unwrap_or(ROUTES.len())
}

fn code_slot(code: u16) -> usize {
    CODES
        .iter()
        .position(|label| label.parse::<u16>().is_ok_and(|known| known == code))
        .unwrap_or(CODES.len())
}

/// Count one request: route/code counter + one duration observation. A
/// handful of relaxed atomic adds; no allocation, no lock.
pub(crate) fn record_request(route: &'static str, code: u16, elapsed: Duration) {
    REQUESTS[route_slot(route)][code_slot(code)].fetch_add(1, Ordering::Relaxed);
    let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    REQUEST_DURATION.observe(nanos);
}

/// Count one request on a streaming route ([`STREAM_ROUTE_LABELS`]):
/// route/code counter only, NO duration observation. The Salvo hoop
/// unwinds at time-to-first-byte on these mounts, so the measured elapsed
/// time would be TTFB, not response time — the sample would mislead any
/// latency alerting on the stream families, so it is skipped by design.
/// Same counter cells as [`record_request`]; no allocation, no lock.
pub(crate) fn record_request_count(route: &'static str, code: u16) {
    REQUESTS[route_slot(route)][code_slot(code)].fetch_add(1, Ordering::Relaxed);
}

/// Count one 429 GPU-slot-busy rejection (call at the rejection site).
pub(crate) fn note_gpu_slot_busy(reason: BusyReason) {
    GPU_SLOT_BUSY_REJECTIONS[busy_reason_slot(reason)].fetch_add(1, Ordering::Relaxed);
}

fn busy_reason_slot(reason: BusyReason) -> usize {
    match reason {
        BusyReason::NoWait => 0,
        BusyReason::QueueFull => 1,
        BusyReason::QueueTimeout => 2,
    }
}

/// Count one model load-commit (call at the swap manager's load commit).
pub(crate) fn note_model_load(kind: ModelKind, reason: LoadReason) {
    MODEL_LOADS[kind_slot(kind)][load_reason_slot(reason)].fetch_add(1, Ordering::Relaxed);
}

/// Count one model unload (call at every swap-manager removal site).
pub(crate) fn note_model_unload(kind: ModelKind, reason: UnloadReason) {
    MODEL_UNLOADS[kind_slot(kind)][unload_reason_slot(reason)].fetch_add(1, Ordering::Relaxed);
}

/// Count one swap eviction/drop transition by reason (call at every
/// removal site and at each KV-only drop; the reason label is the closed
/// `EvictionReason` vocabulary).
pub(crate) fn note_swap_eviction(kind: ModelKind, reason: honkbox_api_types::EvictionReason) {
    SWAP_EVICTIONS[kind_slot(kind)][eviction_reason_slot(reason)].fetch_add(1, Ordering::Relaxed);
}

/// Count one rendered-prefix layout observation (call at the diagnostic
/// capture; the `outcome` label is one of four fixed values).
pub(crate) fn note_prefix_layout(outcome: PrefixOutcome) {
    let slot = match outcome {
        PrefixOutcome::Hit => 0,
        PrefixOutcome::Miss => 1,
        PrefixOutcome::IdentityIncomplete => 2,
        PrefixOutcome::ExcludedAttached => 3,
    };
    PREFIX_LAYOUT[slot].fetch_add(1, Ordering::Relaxed);
}

/// Count one admitted job of the given kind. The label is the closed
/// `JobKind` vocabulary; an unknown label is ignored, so the series set
/// stays bounded whatever the caller passes.
pub(crate) fn note_job_started(label: &str) {
    if let Some(slot) = JOB_KIND_LABELS.iter().position(|known| *known == label) {
        JOBS[slot].fetch_add(1, Ordering::Relaxed);
    }
}

/// Count one cache hit (call when a request is served from a resident
/// pipeline).
pub(crate) fn note_cache_hit(kind: ModelKind) {
    CACHE_HITS[kind_slot(kind)].fetch_add(1, Ordering::Relaxed);
}

/// Count one cache miss (call when a pipeline had to be loaded).
pub(crate) fn note_cache_miss(kind: ModelKind) {
    CACHE_MISSES[kind_slot(kind)].fetch_add(1, Ordering::Relaxed);
}

/// Count one successful GC removal and the bytes it reclaimed.
pub(crate) fn note_gc_reclaim(reason: GcReason, bytes: u64) {
    let slot = gc_reason_slot(reason);
    GC_ENTRIES[slot].fetch_add(1, Ordering::Relaxed);
    GC_RECLAIMED_BYTES[slot].fetch_add(bytes, Ordering::Relaxed);
}

/// Count one managed disk-cache launch decision (`result` label is closed).
pub(crate) fn note_managed_disk_cache(result: ManagedCacheResult) {
    let slot = match result {
        ManagedCacheResult::Enabled => 0,
        ManagedCacheResult::RestartRestore => 1,
        ManagedCacheResult::Unsupported => 2,
        ManagedCacheResult::Error => 3,
    };
    MANAGED_DISK_CACHE[slot].fetch_add(1, Ordering::Relaxed);
}

/// Observe one pipeline-construction duration (call around the swap
/// manager's blocking load).
pub(crate) fn note_model_load_duration(kind: ModelKind, elapsed: Duration) {
    let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    LOAD_DURATION[kind_slot(kind)].observe(nanos);
}

/// Audio routes sharing the `Llm` residency slot
/// (TASK-audio-residency-contention-policy): the `route` labels of the
/// `honkbox_audio_admission_wait_seconds` histogram below. Bounded by the
/// six contending routes — no user data can reach a label.
pub(crate) const AUDIO_WAIT_ROUTES: [&str; 6] = [
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/audio/diarize",
    "/v1/audio/speech",
    "/v1/transcribe",
    "/v1/synthesize",
];

/// Per-audio-route admission-wait histograms: time from the start of
/// `admission::acquire` to the `llm`-slot lease grant, in the same 11
/// buckets as the request duration. One slot per [`AUDIO_WAIT_ROUTES`]
/// label.
static AUDIO_ADMISSION_WAIT: LazyLock<[Histogram; AUDIO_WAIT_ROUTES.len()]> =
    LazyLock::new(|| [const { Histogram::new() }; AUDIO_WAIT_ROUTES.len()]);

/// Observe one audio admission wait (call right after
/// `admission::acquire` resolves; `route` is one of the
/// [`AUDIO_WAIT_ROUTES`] labels, and an unknown label is ignored so the
/// series set stays bounded whatever the caller passes).
pub(crate) fn note_audio_admission_wait(route: &str, elapsed: Duration) {
    let Some(slot) = AUDIO_WAIT_ROUTES.iter().position(|known| *known == route) else {
        return;
    };
    let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    AUDIO_ADMISSION_WAIT[slot].observe(nanos);
}

/// Render the audio admission-wait histogram: one route-labeled row set
/// per contending audio route (bounded: six fixed labels).
fn push_audio_wait_family(out: &mut String) {
    push_family(
        out,
        "honkbox_audio_admission_wait_seconds",
        "Audio-route time from admission start to the shared `llm`-slot lease grant, by route.",
        "histogram",
    );
    for (route, hist) in AUDIO_WAIT_ROUTES.iter().zip(AUDIO_ADMISSION_WAIT.iter()) {
        let count = hist.count.load(Ordering::Relaxed);
        for (le, bucket) in BUCKET_LES.iter().zip(hist.buckets.iter()) {
            let _ = writeln!(
                out,
                "honkbox_audio_admission_wait_seconds_bucket{{route=\"{route}\",le=\"{le}\"}} {}",
                bucket.load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(
            out,
            "honkbox_audio_admission_wait_seconds_bucket{{route=\"{route}\",le=\"+Inf\"}} {count}"
        );
        let sum_ns = hist.sum_ns.load(Ordering::Relaxed);
        // Integer math only (the repo avoids float casts): 9 fractional digits.
        let _ = writeln!(
            out,
            "honkbox_audio_admission_wait_seconds_sum{{route=\"{route}\"}} {}.{:09}",
            sum_ns / 1_000_000_000,
            sum_ns % 1_000_000_000
        );
        let _ = writeln!(
            out,
            "honkbox_audio_admission_wait_seconds_count{{route=\"{route}\"}} {count}"
        );
    }
}

/// Render the cache counters: the hits and the misses, each labeled by
/// kind (a bounded grid: one series per kind).
fn push_cache_families(out: &mut String) {
    push_family(
        out,
        "honkbox_cache_hits_total",
        "Requests served from a resident pipeline, by kind.",
        "counter",
    );
    for (kind, cell) in KIND_LABELS.iter().zip(CACHE_HITS.iter()) {
        let _ = writeln!(
            out,
            "honkbox_cache_hits_total{{kind=\"{kind}\"}} {}",
            cell.load(Ordering::Relaxed)
        );
    }

    push_family(
        out,
        "honkbox_cache_misses_total",
        "Pipelines loaded because none was resident, by kind.",
        "counter",
    );
    for (kind, cell) in KIND_LABELS.iter().zip(CACHE_MISSES.iter()) {
        let _ = writeln!(
            out,
            "honkbox_cache_misses_total{{kind=\"{kind}\"}} {}",
            cell.load(Ordering::Relaxed)
        );
    }
}

/// Render managed disk-cache seam outcomes (bounded: four fixed labels).
fn push_managed_cache_family(out: &mut String) {
    push_family(
        out,
        "honkbox_managed_disk_cache_total",
        "Managed llama-server disk-cache launch outcomes; seam decisions, not engine hit rates.",
        "counter",
    );
    for (result, cell) in MANAGED_CACHE_RESULTS.iter().zip(MANAGED_DISK_CACHE.iter()) {
        let _ = writeln!(
            out,
            "honkbox_managed_disk_cache_total{{result=\"{result}\"}} {}",
            cell.load(Ordering::Relaxed)
        );
    }
}

/// Render the swap/residency families: the kind-labeled grids (bounded by
/// `KIND_SLOTS`, see the module docs) plus the per-kind load-duration
/// histogram. Split out of [`exposition`] to keep both functions readable.
fn push_swap_families(out: &mut String) {
    push_family(
        out,
        "honkbox_model_loads_total",
        "Swap-manager model load commits by kind and reason.",
        "counter",
    );
    let kinds = KIND_LABELS.iter().copied();
    let reasons = LOAD_REASONS.iter().copied();
    for (kind, row) in kinds.zip(MODEL_LOADS.iter()) {
        for (reason, cell) in reasons.clone().zip(row.iter()) {
            let _ = writeln!(
                out,
                "honkbox_model_loads_total{{kind=\"{kind}\",reason=\"{reason}\"}} {}",
                cell.load(Ordering::Relaxed)
            );
        }
    }

    push_family(
        out,
        "honkbox_model_unloads_total",
        "Swap-manager model removals by kind and reason.",
        "counter",
    );
    let kinds = KIND_LABELS.iter().copied();
    let reasons = UNLOAD_REASONS.iter().copied();
    for (kind, row) in kinds.zip(MODEL_UNLOADS.iter()) {
        for (reason, cell) in reasons.clone().zip(row.iter()) {
            let _ = writeln!(
                out,
                "honkbox_model_unloads_total{{kind=\"{kind}\",reason=\"{reason}\"}} {}",
                cell.load(Ordering::Relaxed)
            );
        }
    }

    push_family(
        out,
        "honkbox_swap_evictions_total",
        "Swap evictions and KV-only drops by kind and transition reason.",
        "counter",
    );
    for (kind, row) in KIND_LABELS.iter().zip(SWAP_EVICTIONS.iter()) {
        for (reason, cell) in EVICTION_REASONS.iter().zip(row.iter()) {
            let _ = writeln!(
                out,
                "honkbox_swap_evictions_total{{kind=\"{kind}\",reason=\"{reason}\"}} {}",
                cell.load(Ordering::Relaxed)
            );
        }
    }

    push_family(
        out,
        "honkbox_prefix_layout_total",
        "Rendered-prefix layout diagnostic observations by outcome.",
        "counter",
    );
    for (outcome, cell) in PREFIX_OUTCOMES.iter().zip(PREFIX_LAYOUT.iter()) {
        let _ = writeln!(
            out,
            "honkbox_prefix_layout_total{{outcome=\"{outcome}\"}} {}",
            cell.load(Ordering::Relaxed)
        );
    }

    push_cache_families(out);

    push_family(
        out,
        "honkbox_model_load_duration_seconds",
        "Swap-manager pipeline construction duration in seconds, by kind.",
        "histogram",
    );
    for (kind, hist) in KIND_LABELS.iter().zip(LOAD_DURATION.iter()) {
        let count = hist.count.load(Ordering::Relaxed);
        for (le, bucket) in BUCKET_LES.iter().zip(hist.buckets.iter()) {
            let _ = writeln!(
                out,
                "honkbox_model_load_duration_seconds_bucket{{kind=\"{kind}\",le=\"{le}\"}} {}",
                bucket.load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(
            out,
            "honkbox_model_load_duration_seconds_bucket{{kind=\"{kind}\",le=\"+Inf\"}} {count}"
        );
        let sum_ns = hist.sum_ns.load(Ordering::Relaxed);
        // Integer math only (the repo avoids float casts): 9 fractional digits.
        let _ = writeln!(
            out,
            "honkbox_model_load_duration_seconds_sum{{kind=\"{kind}\"}} {}.{:09}",
            sum_ns / 1_000_000_000,
            sum_ns % 1_000_000_000
        );
        let _ = writeln!(
            out,
            "honkbox_model_load_duration_seconds_count{{kind=\"{kind}\"}} {count}"
        );
    }
}

/// Render the GC counters: one fixed reason label per bounded slot.
fn push_gc_families(out: &mut String) {
    push_family(
        out,
        "honkbox_gc_reclaimed_bytes_total",
        "Bytes reclaimed by startup garbage collection, by reason.",
        "counter",
    );
    for (reason, cell) in GC_REASONS.iter().zip(GC_RECLAIMED_BYTES.iter()) {
        let _ = writeln!(
            out,
            "honkbox_gc_reclaimed_bytes_total{{reason=\"{reason}\"}} {}",
            cell.load(Ordering::Relaxed)
        );
    }

    push_family(
        out,
        "honkbox_gc_entries_total",
        "Entries removed by startup garbage collection, by reason.",
        "counter",
    );
    for (reason, cell) in GC_REASONS.iter().zip(GC_ENTRIES.iter()) {
        let _ = writeln!(
            out,
            "honkbox_gc_entries_total{{reason=\"{reason}\"}} {}",
            cell.load(Ordering::Relaxed)
        );
    }
}

/// `reason` label: demand committed to live leases (sum of estimates).
const LEDGER_REASON_COMMITTED: &str = "committed";
/// `reason` label: the configured budget (omitted while unmanaged).
const LEDGER_REASON_CAPACITY: &str = "capacity";
/// `kind` label for the aggregate series.
const LEDGER_KIND_ALL: &str = "all";

/// Render the ledger resource gauges from one snapshot: four gauge
/// families, each `kind="all"` + one series per kind with
/// `reason="committed"`, plus `kind="all",reason="capacity"` when the
/// budget is managed. Committed values are sums of admission estimates,
/// not measurements.
fn push_ledger_resources(out: &mut String, snapshot: &ResourceSnapshot) {
    #[allow(clippy::type_complexity)] // fixed 4-family table; a named type adds indirection
    let families: [(
        &str,
        &str,
        fn(&Committed) -> u64,
        fn(Capacities) -> Option<u64>,
    ); 4] = [
        (
            "honkbox_ledger_gpu_slots",
            "GPU slots committed to live leases by kind (admission estimates, not a device \
             measurement); reason=capacity is the configured slot count.",
            |committed| u64::from(committed.gpu_slots),
            |capacities| Some(u64::from(capacities.gpu_slots)),
        ),
        (
            "honkbox_ledger_vram_bytes",
            "Estimated VRAM bytes committed to live leases by kind (sum of admission \
             estimates, NOT a device measurement); reason=capacity is the configured budget.",
            |committed| committed.vram_bytes,
            |capacities| (capacities.vram_bytes > 0).then_some(capacities.vram_bytes),
        ),
        (
            "honkbox_ledger_ram_bytes",
            "Estimated RAM bytes committed to live leases by kind (sum of admission \
             estimates, NOT a device measurement); reason=capacity is the configured budget.",
            |committed| committed.ram_bytes,
            |capacities| (capacities.ram_bytes > 0).then_some(capacities.ram_bytes),
        ),
        (
            "honkbox_ledger_cpu_threads",
            "CPU threads committed to live leases by kind (admission estimates, not a device \
             measurement); reason=capacity is the configured budget.",
            |committed| u64::from(committed.cpu_threads),
            |capacities| (capacities.cpu_threads > 0).then_some(capacities.cpu_threads),
        ),
    ];
    for (name, help, committed, capacity) in families {
        push_family(out, name, help, "gauge");
        let _ = writeln!(
            out,
            "{name}{{kind=\"{LEDGER_KIND_ALL}\",reason=\"{LEDGER_REASON_COMMITTED}\"}} {}",
            committed(&snapshot.committed)
        );
        for (kind, row) in &snapshot.per_kind {
            let _ = writeln!(
                out,
                "{name}{{kind=\"{}\",reason=\"{LEDGER_REASON_COMMITTED}\"}} {}",
                kind.label(),
                committed(&row.committed)
            );
        }
        if let Some(capacity) = capacity(snapshot.capacities) {
            let _ = writeln!(
                out,
                "{name}{{kind=\"{LEDGER_KIND_ALL}\",reason=\"{LEDGER_REASON_CAPACITY}\"}} {capacity}"
            );
        }
    }
}

/// Render the Prometheus text exposition (version 0.0.4) for every series.
pub(crate) fn exposition() -> String {
    let mut out = String::new();

    push_family(&mut out, "honkbox_build_info", "Build metadata.", "gauge");
    let _ = writeln!(
        out,
        "honkbox_build_info{{version=\"{}\"}} 1",
        env!("CARGO_PKG_VERSION")
    );

    push_family(
        &mut out,
        "honkbox_requests_total",
        "HTTP requests by route and status code.",
        "counter",
    );
    let routes = ROUTES.iter().copied().chain(["other"]);
    let codes = CODES.iter().copied().chain(["other"]);
    for (route, row) in routes.zip(REQUESTS.iter()) {
        for (code, cell) in codes.clone().zip(row.iter()) {
            let _ = writeln!(
                out,
                "honkbox_requests_total{{route=\"{route}\",code=\"{code}\"}} {}",
                cell.load(Ordering::Relaxed)
            );
        }
    }

    push_family(
        &mut out,
        "honkbox_gpu_slot_busy_rejections_total",
        "Requests rejected with 429 because the GPU slot was busy, by reason (queue reasons reserved).",
        "counter",
    );
    for (reason, cell) in BUSY_REASONS
        .iter()
        .copied()
        .zip(GPU_SLOT_BUSY_REJECTIONS.iter())
    {
        let _ = writeln!(
            out,
            "honkbox_gpu_slot_busy_rejections_total{{reason=\"{reason}\"}} {}",
            cell.load(Ordering::Relaxed)
        );
    }

    push_family(
        &mut out,
        "honkbox_request_duration_seconds",
        "Request duration in seconds.",
        "histogram",
    );
    let hist = &*REQUEST_DURATION;
    let count = hist.count.load(Ordering::Relaxed);
    for (le, bucket) in BUCKET_LES.iter().zip(hist.buckets.iter()) {
        let _ = writeln!(
            out,
            "honkbox_request_duration_seconds_bucket{{le=\"{le}\"}} {}",
            bucket.load(Ordering::Relaxed)
        );
    }
    let _ = writeln!(
        out,
        "honkbox_request_duration_seconds_bucket{{le=\"+Inf\"}} {count}"
    );
    let sum_ns = hist.sum_ns.load(Ordering::Relaxed);
    // Integer math only (the repo avoids float casts): 9 fractional digits.
    let _ = writeln!(
        out,
        "honkbox_request_duration_seconds_sum {}.{:09}",
        sum_ns / 1_000_000_000,
        sum_ns % 1_000_000_000
    );
    let _ = writeln!(out, "honkbox_request_duration_seconds_count {count}");

    push_family(
        &mut out,
        "honkbox_jobs_total",
        "Admitted jobs by kind (closed vocabulary; no user data).",
        "counter",
    );
    for (kind, cell) in JOB_KIND_LABELS.iter().zip(JOBS.iter()) {
        let _ = writeln!(
            out,
            "honkbox_jobs_total{{kind=\"{kind}\"}} {}",
            cell.load(Ordering::Relaxed)
        );
    }

    push_gc_families(&mut out);
    push_swap_families(&mut out);
    push_managed_cache_family(&mut out);
    push_audio_wait_family(&mut out);
    push_ledger_resources(&mut out, &honkbox_residency::global().resource_snapshot());
    out
}

/// HELP + TYPE header lines for one metric family.
fn push_family(out: &mut String, name: &str, help: &str, kind: &str) {
    let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n");
}

#[cfg(test)]
#[path = "metrics/tests.rs"]
mod tests;
