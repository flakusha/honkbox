//! LLM swap manager (P1 of the llama-swap parity plan): load-on-demand +
//! idle-TTL/LRU eviction for chat pipelines.
//!
//! Pipelines load in-process behind `Arc<dyn LlmPipeline>`, so the
//! llama-swap process/proxy machinery collapses to a cache map: an entry is
//! the loaded pipeline plus its idle bookkeeping. Semantics ported from
//! llama-swap §1.4 (`.tmp/research/ReviewedLlamaSwap-Parity.md`):
//!
//! - **Load-on-demand**: a request for uncached slug S constructs S via the
//!   [`LlmLoader`] seam and caches it; cached slugs reuse the pipeline. A
//!   second request never re-constructs.
//! - **TTL**: idle time since the entry's last use; a request resets the
//!   timer. A per-request `ttl_seconds` (NEW-8, clamped to `max_ttl` at the
//!   route) raises *that residency's* budget: the effective window is
//!   `max(remaining, own)`, re-capped at `max_ttl`. Windows never shrink on
//!   a touch, so `ttl_seconds = 0` (Ollama use-then-unload semantics) only
//!   bites once the previously granted budget is spent — the anti-thrash
//!   shield that keeps mixed-TTL traffic from reload-per-request ping-pong
//!   (parity §6.3). Eviction is lazy, so `ttl = 0` frees at the next sweep,
//!   never mid-request.
//! - **Pin** (`pinned` slugs from `[swap].pin`): never auto-evict (TTL or
//!   LRU) and ignore per-request `ttl_seconds` entirely — pin outranks
//!   client advice. Pinning past `llm_max_loaded` accepts the co-residency.
//! - **LRU beyond `llm_max_loaded`**: enforced *before* a slow load, not
//!   after — the previous resident is dropped first, so the GPU is never
//!   double-committed mid-swap (parity §6.2). `llm_max_loaded = 1` (the
//!   default) is classic swap: the incoming model replaces all residents.
//! - **Eviction trigger**: lazy (before loads) plus a periodic reaper
//!   (`SwapManager::spawn_reaper`, started by `serve`) for pure idle
//!   expiry; sweep granularity bounds how soon an expired entry actually
//!   frees.
//! - **Explicit unload** (REQ-5): [`SwapManager::evict_by_slug`] removes one
//!   resident on API request (`POST /v1/models/{slug}/unload` and the
//!   llama-swap-compat `/api/models/unload` forms); pinned residents are
//!   refused ([`EvictOutcome::Pinned`] → 409 at the route); non-resident ids
//!   are an idempotent no-op. [`SwapManager::residency`] is the readout
//!   behind `GET /v1/memory` / `GET /running`.
//!
//! Metrics: load commits, removals, capacity evictions, and load durations
//! are emitted through [`crate::metrics`] with kind `llm` (the manager's
//! only modality — [`catalog_llm_loader`] refuses every other kind).
//!
//! Arc lifetime (in-flight safety): eviction removes the entry from the map,
//! dropping only the cache's `Arc`. Every in-flight request holds its own
//! clone, so the pipeline stays alive until the last holder drops —
//! llama-swap's `trackedServe` drain, for free (parity §1.2). `LlamaCppLlm`
//! owns its `llama-cpp-4` model handles, so the final drop returns the
//! model's memory to the allocator.
//!
//! Concurrency: constructions serialize on an async load gate; the cache is
//! re-checked after acquiring (double-checked load), so racing requests for
//! the same slug load once. A load reserves the GPU slot through its concrete
//! [`LlmLoadPlan`] before any model file is read and holds the lease across
//! the load, so cold loads and in-flight inference serialize (operator choice
//! 2026-11-29); a busy slot is a 429 and a never-fitting plan is a 503.
//!
//! Scope: LLM only. SD/audio stay startup-loaded — their pipeline
//! constructors differ (diffusion-rs/whisper/kokoro assemblies) and each
//! needs its own eviction cost model; tight scope per the P1 ticket.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

use honkbox_api_types::{EvictionReason, KeepAlive, ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_llm_worker::{
    EmbedPipeline, KvQuant, LlamaCppEmbed, LlamaCppLlm, LlmLoadPlan, LlmOptions, LlmPipeline,
    kv_cache_bytes_per_token,
};
use honkbox_residency::AcquireError;
use tokio::sync::Mutex as AsyncMutex;

use crate::config::{CacheConfig, KvQuantConfig};
use crate::metrics::{
    LoadReason, UnloadReason, note_cache_hit, note_cache_miss, note_model_load,
    note_model_load_duration, note_model_unload,
};
use crate::swap::inference_identity::{
    ArtifactRole, IdentityTask, InferenceIdentity, TokenizerSource,
};

// Registered here (not at the crate root) so every `#[path]` test harness
// that includes swap.rs compiles the identity contract too.
/// The manager's only modality: [`catalog_llm_loader`] refuses every other
/// catalog kind, so all swap-metric observations carry this kind. Per-kind
/// swap actors for sd/stt/tts (P2) will pass their own kinds.
const SWAP_KIND: ModelKind = ModelKind::Llm;

/// Slug → pipeline constructor seam. Production: catalog-backed llama.cpp
/// load ([`catalog_llm_loader`]); tests: counting stubs. Called on the
/// blocking pool — may take seconds-to-minutes for real weights.
pub type LlmLoader =
    Arc<dyn Fn(&str, Option<KvQuant>) -> Result<Arc<dyn LlmPipeline>, SwapError> + Send + Sync>;

/// Tunables mirroring the `[swap]` config section (`config::SwapConfig`).
#[derive(Clone)]
pub struct SwapSettings {
    /// Idle time before an entry is evictable; the default applied when a
    /// request carries no `ttl_seconds` advice.
    pub llm_ttl: Duration,
    /// Warm-pipeline capacity; LRU evicts beyond it. `1` = classic swap.
    pub llm_max_loaded: usize,
    /// Ceiling on any per-entry residency window: per-request `ttl_seconds`
    /// advice is capped here (the route clamps first; this re-caps
    /// defensively). Also caps a configured `llm_ttl` above it.
    pub max_ttl: Duration,
    /// Slugs that never auto-evict and ignore per-request `ttl_seconds`
    /// entirely (pin outranks client advice).
    pub pinned: HashSet<String>,
    /// Opt-in resident-bytes ceiling (`max_resident_bytes`): when `Some`,
    /// the trim evicts expired entries first, then LRU, then drops K/V
    /// before evicting further weights. `None` (the default) keeps the
    /// `llm_max_loaded` count-cap semantics unchanged.
    pub max_resident_bytes: Option<u64>,
    /// Opt-in rendered-prefix layout diagnostics
    /// (`prefix_layout_diagnostics`): observation only - admission,
    /// generation, response bytes and cache keys are never altered.
    pub prefix_layout_diagnostics: bool,
    /// Per-slug byte estimator recording [`ResidentBytes`] at load;
    /// `None` records [`ResidentBytes::unknown`].
    pub estimator: Option<bytes::ByteEstimator>,
}

impl fmt::Debug for SwapSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SwapSettings")
            .field("llm_ttl", &self.llm_ttl)
            .field("llm_max_loaded", &self.llm_max_loaded)
            .field("max_ttl", &self.max_ttl)
            .field("pinned", &self.pinned)
            .field("max_resident_bytes", &self.max_resident_bytes)
            .field("prefix_layout_diagnostics", &self.prefix_layout_diagnostics)
            .field("estimator", &self.estimator.is_some())
            .finish()
    }
}

/// Swap failures, mapped to HTTP by the routes (`UnknownSlug` → 400, the
/// same contract as `validate_model`; `Load` → 500, except the checksum-
/// mismatch refusal mapped to 409 via `SwapError::is_checksum_mismatch`;
/// `Busy` → 429; `OverBudget` → 503).
#[derive(Debug)]
pub enum SwapError {
    /// Slug absent from the catalog, or present but not LLM weights.
    UnknownSlug(String),
    /// Pipeline construction failed; the cache stays consistent (nothing
    /// inserted, other entries untouched).
    Load(String),
    /// Another job holds the GPU slot; retry later.
    #[allow(dead_code)] // 429 mapping wired in the server bin, not this harness
    Busy,
    /// The load plan can never fit the configured capacity, 503 upstream.
    #[allow(dead_code)] // 503 mapping wired in the server bin, not this harness
    OverBudget(String),
}

impl fmt::Display for SwapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSlug(msg) | Self::Load(msg) | Self::OverBudget(msg) => write!(f, "{msg}"),
            Self::Busy => write!(
                f,
                "gpu slot busy: another load or inference is running; retry later"
            ),
        }
    }
}

impl std::error::Error for SwapError {}

/// Marker carried by the checksum-mismatch refusal's [`SwapError::Load`]
/// message; route arms call [`SwapError::is_checksum_mismatch`] instead of
/// matching free-form error text.
pub(crate) const CHECKSUM_MISMATCH_MARKER: &str = "inference refused, bytes kept";

impl SwapError {
    /// Whether this failure is the checksum-mismatch refusal that routes map
    /// to 409 with the named code `checksum_mismatch` (other `Load` failures
    /// stay 500).
    #[allow(dead_code)] // unused in harnesses that include swap.rs without routes.rs (prefix_layout, prompt_kv)
    #[must_use]
    pub(crate) fn is_checksum_mismatch(&self) -> bool {
        matches!(self, Self::Load(message) if is_checksum_mismatch_message(message))
    }
}

/// Whether an error message carries the checksum-mismatch refusal marker.
/// Needed where the embed cache returns `SwapError::Load` as a plain string.
#[allow(dead_code)] // unused in harnesses that include swap.rs without routes.rs (prefix_layout, prompt_kv)
#[must_use]
pub(crate) fn is_checksum_mismatch_message(message: &str) -> bool {
    message.contains(CHECKSUM_MISMATCH_MARKER)
}

/// Explicit K/V layout of a reusable prefix. The [`LlmPipeline`] trait has
/// no shape introspection, so the caller supplies it; a resident records
/// the layout at seed time and reuse is gated on both identity and layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixLayout {
    /// Cached prefix length in tokens (bounded by the pipeline's `n_ctx`).
    pub prefix_tokens: u32,
    /// Transformer layers whose K and V tensors are cached.
    pub layers: u32,
    /// Per-layer K/V width (`n_embd` in the worker's KV sizing model).
    pub kv_dim: u32,
    /// Element type of the cached K/V tensors.
    pub quant: KvQuant,
}

impl PrefixLayout {
    /// Bytes of K/V per cached token, from the worker's sizing helper.
    #[must_use]
    pub fn bytes_per_token(self) -> u64 {
        kv_cache_bytes_per_token(self.kv_dim, self.layers, self.quant)
    }
}

/// Readout of one resident prefix: its verified identity, bookkeeping slug,
/// and explicit K/V layout (including the implied bytes per token).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixDiagnostic {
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
    /// K/V element type.
    pub quant: KvQuant,
    /// Bytes of K/V per token implied by the layout.
    pub bytes_per_token: u64,
}

/// Named rejection of a prefix reuse whose verified identity resolves but
/// whose requested K/V layout differs from the resident one. Nothing is
/// reused and no entry is touched on this path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixLayoutMismatch {
    /// Verified identity key both sides claimed.
    pub key: String,
    /// Layout the caller requested.
    pub requested: PrefixLayout,
    /// Layout recorded on the resident pipeline.
    pub resident: PrefixLayout,
}

impl fmt::Display for PrefixLayoutMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "prefix KV layout mismatch for identity {:?}: requested {:?}, resident {:?}",
            self.key, self.requested, self.resident
        )
    }
}

impl std::error::Error for PrefixLayoutMismatch {}

/// One cached pipeline with its idle bookkeeping.
struct Entry {
    /// The loaded pipeline; dropping the last clone frees the model.
    pipe: Arc<dyn LlmPipeline>,
    /// Last request touch (or load time); the TTL window start.
    last_use: Instant,
    /// Idle budget for this entry: the configured TTL, or the `ttl_seconds`
    /// advice of the most recent touch, `max`-ed with the remaining window
    /// and capped at `max_ttl`. Unused for pinned entries (they never
    /// TTL-evict).
    ttl: Duration,
    /// Load time in Unix seconds (the `/v1/memory` `loaded_at` readout;
    /// `Instant` has no epoch anchor).
    loaded_at: u64,
    /// Canonical echo of the last per-request `keep_alive` override.
    requested_keep_alive: Option<String>,
    /// Session pin from a `keep_alive: -1`/`null` request.
    request_pin: bool,
    /// Explicit K/V layout of a cached prefix; `None` for entries loaded
    /// without a declared prefix (plain [`SwapManager::get`] callers).
    #[allow(dead_code)] // prefix layout read by the prefix-layout harnesses
    prefix: Option<PrefixLayout>,
    slug: String,
    /// Per-entry byte estimate recorded at load (see [`bytes`]).
    bytes: ResidentBytes,
    /// Last transition of the CURRENT residency span (`KvOnly` when the
    /// byte cap dropped this entry's recorded K/V); `None` otherwise.
    last_eviction: Option<EvictionReason>,
}

/// LLM pipeline cache: load-on-demand, per-entry idle TTL, LRU capacity.
/// Entries are keyed by verified content identity (byte-identical files
/// with identical options are one resident pipeline); the slug is only the
/// human-facing alias bookkeeping keeps per entry.
pub struct SwapManager {
    settings: SwapSettings,
    loader: LlmLoader,
    /// Verified identity resolver — the map key comes from it, and every
    /// load is revalidated against the identity seen at lookup.
    identity: IdentityResolver,
    /// Identity key → entry; short critical sections only (std `Mutex`),
    /// never held across loads or awaits.
    entries: Mutex<HashMap<String, Entry>>,
    /// Bounded recent-eviction ring (see [`bytes::RECENT_EVICTIONS_CAP`]).
    recent: Mutex<VecDeque<bytes::EvictionEvent>>,
    /// Construction lock: held across the slow load so concurrent requests
    /// for uncached slugs serialize instead of racing. The owned guard moves
    /// into the blocking worker, so cancelling its awaiter cannot release the
    /// reservation while construction is still running.
    load_gate: Arc<AsyncMutex<()>>,
}

/// One resident entry of the [`SwapManager`] readout (`GET /v1/memory` /
/// `GET /running` data source).
#[derive(Debug, Clone)]
pub struct ResidentEntry {
    /// Owning registry slug.
    pub slug: String,
    /// Load time (Unix seconds) - captured at insert, not derived from
    /// `Instant` (which has no epoch anchor).
    #[allow(dead_code)] // readout field consumed by the server bin
    pub loaded_at: u64,
    /// Idle-window end (Unix seconds); `None` for pinned entries, which
    /// carry no TTL budget.
    pub expires_at: Option<u64>,
    /// `[swap].pin` member or session-pinned by a `keep_alive` request.
    pub pinned: bool,
    /// Effective idle-window budget in seconds; absent when pinned.
    pub ttl_secs: Option<u64>,
    /// Last per-request `keep_alive` override, echoed canonically.
    pub requested_keep_alive: Option<String>,
    /// Best-effort in-flight flag: `Arc::strong_count(&pipe) > 1` - some
    /// holder besides the manager owns the pipeline right now (an
    /// in-flight request's clone). Racy by nature (the count can change
    /// between read and response), but honest for a diagnostic readout:
    /// `false` never claims activity, `true` always reflects a real extra
    /// holder at snapshot time.
    #[allow(dead_code)] // readout field consumed by the server bin
    pub in_use: bool,
    /// Per-entry byte estimate recorded at load (estimates; see
    /// [`bytes::ResidentBytes`]).
    #[allow(dead_code)] // readout field consumed by the server bin
    pub bytes: ResidentBytes,
    /// Last transition of the current residency span; `None` while no
    /// transition happened (the readout keeps it absent otherwise).
    #[allow(dead_code)] // readout field consumed by the server bin
    pub last_eviction: Option<EvictionReason>,
}

/// Read-only lifetime probe for an evicted pipeline. A `Weak` handle never
/// keeps the model alive and never takes a residency lease: it only lets a
/// control route observe when the last in-flight `Arc` holder drops.
#[derive(Clone)]
#[allow(dead_code)] // drain probe consumed by the runtime route target
pub struct DrainProbe(Weak<dyn LlmPipeline>);

impl DrainProbe {
    /// `true` once no holder remains; `false` means an in-flight request
    /// still owns the pipeline and must never be force-killed.
    #[allow(dead_code)] // drain probe consumed by the runtime route target
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.strong_count() == 0
    }
}

/// Outcome of [`SwapManager::evict_by_slug`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictOutcome {
    /// A resident entry was removed (the in-flight `Arc` clones keep the
    /// pipeline alive until the last holder drops - no request is aborted).
    Evicted,
    /// The slug had no resident entry (idempotent no-op).
    NotLoaded,
    /// The slug is resident but `[swap].pin`-pinned: refusal is explicit,
    /// the route maps this to a 409.
    Pinned,
}

fn epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl SwapManager {
    /// Build an alias-keyed manager: the slug is trusted as the identity —
    /// no artifact is read or verified. For stub loaders in tests only;
    /// production uses [`SwapManager::with_identity`].
    #[allow(dead_code)] // alias-keyed form: tests only, never wired in the bin
    #[must_use]
    pub fn new(settings: SwapSettings, loader: LlmLoader) -> Self {
        Self::with_identity(settings, loader, stub_identity_resolver())
    }

    /// Pre-warm a cache entry with an already-built pipeline (the startup
    /// eager load / llama-swap `preload` analog): the verified identity
    /// answers instantly, and the TTL reaper may free it after the idle
    /// window. Insertion goes through [`Self::insert_resident`], so a
    /// stale generation of the same slug does not survive the seed.
    pub fn seed(&self, identity: &ResolvedIdentity, pipe: Arc<dyn LlmPipeline>) {
        self.seed_layout(identity, None, pipe);
    }

    /// Pre-warm a pipeline together with the explicit K/V layout of the
    /// prefix it holds. Reuse is gated on `identity.key` AND this exact
    /// layout — never on the request's bare slug or alias.
    #[allow(dead_code)] // prefix seeding is exercised by the prefix-layout harness
    pub fn seed_with_prefix(
        &self,
        identity: &ResolvedIdentity,
        layout: PrefixLayout,
        pipe: Arc<dyn LlmPipeline>,
    ) {
        self.seed_layout(identity, Some(layout), pipe);
    }

    fn seed_layout(
        &self,
        identity: &ResolvedIdentity,
        prefix: Option<PrefixLayout>,
        pipe: Arc<dyn LlmPipeline>,
    ) {
        let mut entries = self.lock_entries();
        if entries.contains_key(&identity.key) {
            return;
        }
        note_model_load(SWAP_KIND, LoadReason::Preload);
        let bytes = self.bytes_for(&identity.slug, prefix);
        self.insert_resident(
            identity,
            Entry {
                pipe,
                last_use: Instant::now(),
                ttl: self.settings.llm_ttl.min(self.settings.max_ttl),
                loaded_at: epoch_secs(),
                slug: identity.slug.clone(),
                prefix,
                requested_keep_alive: None,
                request_pin: false,
                bytes,
                last_eviction: None,
            },
            &mut entries,
        );
        self.enforce_byte_cap(&mut entries);
    }

    /// Pipeline for `slug`, loading it on demand. `ttl_seconds` (NEW-8)
    /// raises this residency's budget to `max(remaining, own)`, capped at
    /// `max_ttl`; `Some(0)` = use-then-unload, effective once the remaining
    /// budget is spent. Pinned slugs ignore the advice entirely.
    ///
    /// The request's identity is resolved before any lookup and
    /// re-validated after every load: a same-path replacement racing the
    /// load drops the fresh pipeline and retries once before failing by
    /// name — bytes A are never cached under identity B. `ttl_seconds`
    /// (NEW-8) raises this residency's budget to `max(remaining, own)`,
    /// capped at `max_ttl`; `Some(0)` = use-then-unload. Pinned slugs ignore
    /// the advice entirely. Insertion goes through [`Self::insert_resident`],
    /// so exactly one generation per slug stays resident: the new identity's
    /// entry evicts the slug's stale generation at insert time, not at
    /// TTL/LRU time.
    ///
    /// # Errors
    /// [`SwapError::UnknownSlug`] when the resolver rejects the slug (also
    /// returned immediately, before any load, for unverifiable identities);
    /// [`SwapError::Load`] when the identity cannot be resolved, the
    /// resolver/loader task fails, construction fails, or the weights
    /// changed on disk across both attempts (cache unchanged).
    #[cfg_attr(not(test), allow(dead_code))]
    pub async fn get(
        &self,
        slug: &str,
        ttl_seconds: Option<u64>,
        keep_alive: KeepAlive,
    ) -> Result<Arc<dyn LlmPipeline>, SwapError> {
        self.get_for(slug, ttl_seconds, keep_alive, None).await
    }

    /// [`Self::get`] with a per-request KV element-type override
    /// (`features.kv_cache_quant`; validated against the advertised list
    /// at the route). The override rides BOTH the identity key
    /// (`identity_options`) and the loader, so a resident built with a
    /// different KV type is NEVER silently reused — the manager keys one
    /// generation per (bytes, options) identity, and inserting a different
    /// KV type evicts the slug's other generation first (an explicit
    /// reload, never a cache confusion).
    pub async fn get_for(
        &self,
        slug: &str,
        ttl_seconds: Option<u64>,
        keep_alive: KeepAlive,
        kv_override: Option<KvQuant>,
    ) -> Result<Arc<dyn LlmPipeline>, SwapError> {
        let advice = advice_from(ttl_seconds, keep_alive);
        let requested = match &advice {
            KeepAlive::Default | KeepAlive::Pin => self.settings.llm_ttl,
            KeepAlive::Unload => Duration::ZERO,
            KeepAlive::Seconds(secs) => Duration::from_secs(*secs),
        };
        let mut identity = self.resolve(slug, kv_override).await?;
        if let Some(pipe) = self.touch(&identity, requested, &advice) {
            return Ok(pipe);
        }
        // Slow path: serialize constructions, then re-check — a racing
        // request may have loaded the slug while we waited on the gate,
        // and the wait can be long, so the identity is re-resolved under
        // the gate before the second touch.
        // The owned gate guard travels into the blocking worker with the
        // load and comes back in the returned tuple: if this request is
        // cancelled, the detached worker keeps the reservation until it
        // drops, so another load cannot overlap. Held as an `Option` so
        // the retry iteration can take it afresh (the guard is moved into
        // the closure each time).
        let mut gate = Some(Arc::clone(&self.load_gate).lock_owned().await);
        identity = self.resolve(slug, kv_override).await?;
        if let Some(pipe) = self.touch(&identity, requested, &advice) {
            drop(gate);
            return Ok(pipe);
        }
        let loader = Arc::clone(&self.loader);
        let owned_slug = slug.to_owned();
        let started = Instant::now();
        // At most two attempts: a mismatch between the lookup identity and
        // the identity re-resolved after the load means the weights were
        // replaced mid-load — drop the fresh pipeline and retry against
        // the new identity.
        for _ in 0..2 {
            let guard = gate.take().expect("load gate held across the loop");
            // The retry runs against the NEW identity, which may already be
            // resident (e.g. a file swapped back to content whose pipeline
            // is cached) — touch first, never load a second copy.
            if let Some(pipe) = self.touch(&identity, requested, &advice) {
                drop(guard);
                return Ok(pipe);
            }
            // The current bytes no longer match any older generation of
            // this slug. Release the manager reference before construction;
            // in-flight requests may still keep their cloned pipeline alive.
            {
                let mut entries = self.lock_entries();
                self.evict_stale_generations(&mut entries, &identity.slug, &identity.key);
            }
            // Make room *before* the load: drop idle-expired entries, then
            // LRU down to capacity - 1 so the incoming model never
            // double-commits the GPU with a resident it is replacing
            // (parity §6.2). In-flight requests keep their clones alive.
            self.trim_for_load();
            // Load and revalidate in the same blocking worker. The owned gate
            // guard travels with it and is returned only after both finish;
            // if this request is cancelled, the detached worker keeps the
            // reservation until it drops, so another load cannot overlap.
            let (pipe, now, guard) = {
                let loader = Arc::clone(&loader);
                let identity = Arc::clone(&self.identity);
                let owned_slug = owned_slug.clone();
                let guard = guard;
                tokio::task::spawn_blocking(move || -> Result<_, SwapError> {
                    let pipe = loader(&owned_slug, kv_override)?;
                    note_model_load(SWAP_KIND, LoadReason::Request);
                    note_model_load_duration(SWAP_KIND, started.elapsed());
                    note_cache_miss(SWAP_KIND);
                    let now = identity(&owned_slug, kv_override)?;
                    Ok((pipe, now, guard))
                })
                .await
                .map_err(|err| SwapError::Load(format!("model load task failed: {err}")))??
            };
            if now.key == identity.key {
                if !matches!(&advice, KeepAlive::Unload) {
                    let mut entries = self.lock_entries();
                    let bytes = self.bytes_for(&now.slug, None);
                    self.insert_resident(
                        &now,
                        Entry {
                            pipe: Arc::clone(&pipe),
                            last_use: Instant::now(),
                            ttl: requested.min(self.settings.max_ttl),
                            loaded_at: epoch_secs(),
                            slug: now.slug.clone(),
                            prefix: None,
                            requested_keep_alive: advice.clone().echo(),
                            request_pin: matches!(&advice, KeepAlive::Pin),
                            bytes,
                            last_eviction: None,
                        },
                        &mut entries,
                    );
                    self.enforce_byte_cap(&mut entries);
                }
                return Ok(pipe);
            }
            identity = now;
            gate = Some(guard);
        }
        Err(SwapError::Load(format!(
            "model {slug:?} changed on disk while loading; retry the request"
        )))
    }

    /// Bump last-use + window budget for a cached identity; `None` when
    /// absent. The effective window is `max(remaining, own)`, capped —
    /// advice never shortens a window another touch granted
    /// (`keep_alive: 0` cannot thrash an entry that still has budget left).
    /// Pinned slugs keep their configured window (they never TTL-evict
    /// anyway). A hit whose recorded slug differs from the identity's
    /// (byte-identical alias) re-points the entry at the alias being
    /// served and drops any other generation for that slug, so
    /// evict-by-slug, the readout, and the one-generation invariant agree.
    /// `keep_alive: 0` removes the cache handle after cloning the pipe:
    /// in-flight holders keep it alive until they finish.
    fn touch(
        &self,
        identity: &ResolvedIdentity,
        requested: Duration,
        advice: &KeepAlive,
    ) -> Option<Arc<dyn LlmPipeline>> {
        let mut entries = self.lock_entries();
        let config_pinned = self.settings.pinned.contains(&identity.slug);
        let hit = entries.get_mut(&identity.key).map(|entry| {
            let now = Instant::now();
            entry.requested_keep_alive = advice.clone().echo();
            if !config_pinned {
                match advice {
                    KeepAlive::Pin => entry.request_pin = true,
                    KeepAlive::Unload => {}
                    _ => {
                        let remaining =
                            entry.ttl.saturating_sub(now.duration_since(entry.last_use));
                        entry.ttl = remaining.max(requested).min(self.settings.max_ttl);
                    }
                }
            }
            entry.last_use = now;
            if entry.slug != identity.slug {
                entry.slug.clone_from(&identity.slug);
            }
            Arc::clone(&entry.pipe)
        });
        if hit.is_some() {
            self.evict_stale_generations(&mut entries, &identity.slug, &identity.key);
            note_cache_hit(SWAP_KIND);
            if matches!(advice, KeepAlive::Unload)
                && !config_pinned
                && !entries
                    .get(&identity.key)
                    .is_some_and(|entry| entry.request_pin)
            {
                entries.remove(&identity.key);
            }
        }
        hit
    }

    /// Reuse the resident pipeline's cached prefix when the verified
    /// `identity` and the explicit `layout` both match. `Ok(None)` is a
    /// miss — no entry under that key, or none holding a declared prefix;
    /// there is no bare-slug fallback. A resident with a different layout
    /// is rejected by name ([`PrefixLayoutMismatch`]) instead of replaying
    /// a partial K/V cache. A hit refreshes the entry's idle window.
    pub fn reuse_prefix(
        &self,
        identity: &ResolvedIdentity,
        layout: PrefixLayout,
    ) -> Result<Option<Arc<dyn LlmPipeline>>, PrefixLayoutMismatch> {
        let mut entries = self.lock_entries();
        let Some(entry) = entries.get_mut(&identity.key) else {
            return Ok(None);
        };
        let Some(resident) = entry.prefix else {
            return Ok(None);
        };
        if resident != layout {
            return Err(PrefixLayoutMismatch {
                key: identity.key.clone(),
                requested: layout,
                resident,
            });
        }
        entry.last_use = Instant::now();
        Ok(Some(Arc::clone(&entry.pipe)))
    }

    /// Diagnostic snapshot of every resident prefix, sorted by verified
    /// identity key so readouts stay deterministic.
    #[must_use]
    pub fn prefix_layout_diagnostics(&self) -> Vec<PrefixDiagnostic> {
        let entries = self.lock_entries();
        let mut out: Vec<PrefixDiagnostic> = entries
            .iter()
            .filter_map(|(key, entry)| {
                let layout = entry.prefix?;
                Some(PrefixDiagnostic {
                    key: key.clone(),
                    slug: entry.slug.clone(),
                    prefix_tokens: layout.prefix_tokens,
                    layers: layout.layers,
                    kv_dim: layout.kv_dim,
                    quant: layout.quant,
                    bytes_per_token: layout.bytes_per_token(),
                })
            })
            .collect();
        out.sort_by(|left, right| left.key.cmp(&right.key));
        out
    }

    /// Evict every non-pinned entry idle beyond its TTL budget. Called by
    /// the reaper; exposed for deterministic tests (they pass short TTLs and
    /// call this directly instead of sleeping on the reaper period).
    ///
    /// Returns the number of entries evicted.
    #[allow(dead_code)] // reaper entry point; wired by the server bin
    pub fn evict_idle(&self) -> usize {
        let now = Instant::now();
        let mut entries = self.lock_entries();
        let before = entries.len();
        let mut expired: Vec<String> = Vec::new();
        entries.retain(|_, entry| {
            if self.settings.pinned.contains(&entry.slug)
                || entry.request_pin
                || now.duration_since(entry.last_use) <= entry.ttl
            {
                return true;
            }
            expired.push(entry.slug.clone());
            note_model_unload(SWAP_KIND, UnloadReason::Ttl);
            false
        });
        for slug in &expired {
            self.note_eviction(slug, EvictionReason::Expired);
        }
        self.enforce_byte_cap(&mut entries);
        before - entries.len()
    }

    /// Evict one slug on explicit request (`POST /v1/models/{slug}/unload`):
    /// resident non-pinned entries are removed and counted as
    /// `UnloadReason::Explicit` (one unload per removed entry); pinned
    /// residents are refused ([`EvictOutcome::Pinned`] - the route answers
    /// 409); an absent slug is an idempotent [`EvictOutcome::NotLoaded`].
    /// In-flight requests keep their `Arc` clones - eviction only drops
    /// the cache's own handle, so running inference is never aborted
    /// (llama-swap `trackedServe` drain semantics, for free).
    pub fn evict_by_slug(&self, slug: &str, reason: UnloadReason) -> EvictOutcome {
        let mut entries = self.lock_entries();
        let mut matching = 0;
        let mut removed = 0;
        entries.retain(|_, entry| {
            if entry.slug != slug {
                return true;
            }
            matching += 1;
            if self.settings.pinned.contains(&entry.slug) || entry.request_pin {
                return true;
            }
            removed += 1;
            false
        });
        if removed > 0 {
            self.note_eviction(slug, EvictionReason::Explicit);
            for _ in 0..removed {
                note_model_unload(SWAP_KIND, reason);
            }
            EvictOutcome::Evicted
        } else if matching > 0 {
            EvictOutcome::Pinned
        } else {
            EvictOutcome::NotLoaded
        }
    }

    /// Evict every resident non-pinned entry (the llama-swap-compat
    /// `POST /api/models/unload` bulk form). Pinned residents are skipped,
    /// never refused. Returns the number of entries evicted.
    pub fn evict_all_unpinned(&self, reason: UnloadReason) -> usize {
        let mut entries = self.lock_entries();
        let before = entries.len();
        let mut evicted_slugs: Vec<String> = Vec::new();
        entries.retain(|_, entry| {
            if self.settings.pinned.contains(&entry.slug) || entry.request_pin {
                return true;
            }
            evicted_slugs.push(entry.slug.clone());
            false
        });
        let evicted = before - entries.len();
        for slug in &evicted_slugs {
            note_model_unload(SWAP_KIND, reason);
            self.note_eviction(slug, EvictionReason::Explicit);
        }
        evicted
    }

    /// Residency snapshot (`GET /v1/memory` / `GET /running`): exactly the
    /// entries the manager considers resident, under one short read lock.
    /// Sorted by `(slug, identity key)` for deterministic output.
    #[must_use]
    pub fn residency(&self) -> Vec<ResidentEntry> {
        let now_epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let now = Instant::now();
        let entries = self.lock_entries();
        let mut out: Vec<ResidentEntry> = entries
            .values()
            .map(|entry| {
                let pinned = self.settings.pinned.contains(&entry.slug) || entry.request_pin;
                let remaining = entry.ttl.saturating_sub(now.duration_since(entry.last_use));
                let expires_at = (!pinned).then_some(now_epoch + remaining.as_secs());
                ResidentEntry {
                    slug: entry.slug.clone(),
                    loaded_at: entry.loaded_at,
                    expires_at,
                    pinned,
                    ttl_secs: (!pinned).then_some(remaining.as_secs()),
                    requested_keep_alive: entry.requested_keep_alive.clone(),
                    in_use: Arc::strong_count(&entry.pipe) > 1,
                    bytes: entry.bytes,
                    last_eviction: entry.last_eviction,
                }
            })
            .collect();
        out.sort_by(|a, b| a.slug.cmp(&b.slug));
        out
    }

    /// Configured warm-set capacity (`GET /v1/memory`'s `capacity` block):
    /// `(llm_max_loaded, llm_ttl_secs)`.
    #[allow(dead_code)] // capacity readout consumed by the server bin
    #[must_use]
    pub fn capacity(&self) -> (usize, u64) {
        (
            self.settings.llm_max_loaded,
            self.settings.llm_ttl.as_secs(),
        )
    }

    /// Weak lifetime handle for the first resident pipeline served under
    /// `slug`, captured BEFORE eviction. `None` when the slug is not
    /// resident; no lease, no map mutation, and the pipeline stays alive
    /// for its in-flight holders.
    #[allow(dead_code)] // drain probe consumed by the runtime route target
    #[must_use]
    pub fn drain_probe(&self, slug: &str) -> Option<DrainProbe> {
        self.lock_entries()
            .values()
            .find(|entry| entry.slug == slug)
            .map(|entry| DrainProbe(Arc::downgrade(&entry.pipe)))
    }

    /// Probes for every evictable (non-pinned) resident, paired with its
    /// slug so a control route can also notice a queued admission reloading
    /// the same slug after eviction. Sorted by slug for determinism.
    #[allow(dead_code)] // drain probes consumed by the runtime route target
    #[must_use]
    pub fn drain_probes(&self) -> Vec<(String, DrainProbe)> {
        let entries = self.lock_entries();
        let mut out: Vec<(String, DrainProbe)> = entries
            .values()
            .filter(|entry| !self.settings.pinned.contains(&entry.slug) && !entry.request_pin)
            .map(|entry| (entry.slug.clone(), DrainProbe(Arc::downgrade(&entry.pipe))))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Pre-load capacity trim: TTL-expired entries go first, then LRU down
    /// to `llm_max_loaded - 1` (keeping room for the incoming load). Pinned
    /// entries never auto-evict. Called under the load gate with the target
    /// slug absent from the map.
    fn trim_for_load(&self) {
        let keep = self.settings.llm_max_loaded.saturating_sub(1);
        let now = Instant::now();
        let mut entries = self.lock_entries();
        entries.retain(|_, entry| {
            if self.settings.pinned.contains(&entry.slug)
                || entry.request_pin
                || now.duration_since(entry.last_use) <= entry.ttl
            {
                return true;
            }
            note_model_unload(SWAP_KIND, UnloadReason::Ttl);
            false
        });
        self.trim_lru(&mut entries, keep);
        self.enforce_byte_cap(&mut entries);
    }

    /// Drop the least-recently-used entries until at most `keep` remain.
    /// Pinned slugs never auto-evict (pin outranks capacity); every
    /// capacity swap-out counts an unload (`evict`) plus a
    /// `honkbox_swap_evictions_total{kind,reason="lru"}` observation.
    fn trim_lru(&self, entries: &mut HashMap<String, Entry>, keep: usize) {
        if entries.len() <= keep {
            return;
        }
        // Owned records: the eviction loop mutates the map the order was
        // built from.
        let mut order: Vec<(String, Instant)> = entries
            .iter()
            .map(|(key, entry)| (key.clone(), entry.last_use))
            .collect();
        order.sort_by_key(|entry| entry.1);
        let mut evicted: Vec<String> = Vec::new();
        for (key, _) in order {
            if entries.len() <= keep {
                break;
            }
            if self
                .settings
                .pinned
                .contains(entries.get(&key).map_or("", |entry| entry.slug.as_str()))
                || entries.get(&key).is_some_and(|entry| entry.request_pin)
            {
                continue;
            }
            let slug = entries
                .get(&key)
                .map_or(String::new(), |entry| entry.slug.clone());
            entries.remove(&key);
            note_model_unload(SWAP_KIND, UnloadReason::Evict);
            evicted.push(slug);
        }
        for slug in evicted {
            self.note_eviction(&slug, EvictionReason::Lru);
        }
    }

    /// Short-lock helper mapping poisoning back into a guard (a poisoned
    /// swap-cache mutex means a panic already tore through; failing loudly
    /// beats serving an inconsistent cache).
    fn lock_entries(&self) -> std::sync::MutexGuard<'_, HashMap<String, Entry>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Build an identity-keyed manager — the only constructor that
    /// verifies artifacts: every lookup and every post-load revalidation
    /// resolves a verified content identity through `identity`.
    #[must_use]
    pub fn with_identity(
        settings: SwapSettings,
        loader: LlmLoader,
        identity: IdentityResolver,
    ) -> Self {
        Self {
            settings,
            loader,
            identity,
            entries: Mutex::new(HashMap::new()),
            recent: Mutex::new(VecDeque::new()),
            load_gate: Arc::new(AsyncMutex::new(())),
        }
    }

    /// Resolve `slug` to a verified identity on the blocking pool.
    pub(crate) async fn resolve(
        &self,
        slug: &str,
        kv_override: Option<KvQuant>,
    ) -> Result<ResolvedIdentity, SwapError> {
        let identity = Arc::clone(&self.identity);
        let owned = slug.to_owned();
        tokio::task::spawn_blocking(move || identity(&owned, kv_override))
            .await
            .map_err(|err| SwapError::Load(format!("identity task failed: {err}")))?
    }

    /// Commit a freshly loaded/preloaded pipeline under `identity` — the
    /// ONLY insertion path, so the residency rule holds everywhere: one
    /// resident generation per slug. Every existing entry whose slug
    /// matches `identity.slug` but whose identity key differs is removed
    /// first (counted once per entry as [`UnloadReason::Evict`],
    /// irrespective of pinning — a re-pointed slug or replaced file makes
    /// the older identity unreachable, and its weights must not linger
    /// until TTL/LRU), then the new entry is inserted under
    /// `identity.key`. Callers hold the entries lock.
    fn insert_resident(
        &self,
        identity: &ResolvedIdentity,
        entry: Entry,
        entries: &mut HashMap<String, Entry>,
    ) {
        self.evict_stale_generations(entries, &identity.slug, &identity.key);
        entries.insert(identity.key.clone(), entry);
    }
}

impl SwapManager {
    /// Enforce one resident generation per public slug on both insert and
    /// identity-hit re-pointing. Pinning does not make an unreachable
    /// generation reachable, so stale identities are evicted regardless of
    /// pin status. Every removal is an incompatible-entry conflict
    /// replacement ([`EvictionReason::Conflict`]).
    fn evict_stale_generations(
        &self,
        entries: &mut HashMap<String, Entry>,
        slug: &str,
        keep_key: &str,
    ) {
        let stale: Vec<String> = entries
            .iter()
            .filter(|(key, existing)| existing.slug == slug && key.as_str() != keep_key)
            .map(|(key, _)| key.clone())
            .collect();
        for key in stale {
            entries.remove(&key);
            note_model_unload(SWAP_KIND, UnloadReason::Evict);
            self.note_eviction(slug, EvictionReason::Conflict);
        }
    }
}

/// Resolve `ttl_seconds` (legacy) and `keep_alive` (additive override):
/// an explicit `keep_alive` wins, otherwise the legacy numeric advice is
/// preserved as seconds. Absent means the configured/default window.
#[must_use]
pub fn advice_from(ttl_seconds: Option<u64>, keep_alive: KeepAlive) -> KeepAlive {
    if keep_alive.is_default() {
        ttl_seconds.map_or(KeepAlive::Default, KeepAlive::Seconds)
    } else {
        keep_alive
    }
}

/// Clamp an over-cap `keep_alive` duration to `[swap] max_ttl_secs` with a
/// warning (never a 400), preserving pin/unload/absent advice unchanged.
#[allow(dead_code)]
// used by the chat/embedding routes; standalone test harnesses compile swap.rs without the routes module
#[must_use]
pub fn clamp_keep_alive(max: Duration, advice: KeepAlive) -> KeepAlive {
    let KeepAlive::Seconds(secs) = advice else {
        return advice;
    };
    let cap = max.as_secs();
    if secs > cap {
        tracing::warn!(
            requested = secs,
            cap,
            "keep_alive above [swap] max_ttl_secs; clamping (never rejected)"
        );
        return KeepAlive::Seconds(cap);
    }
    KeepAlive::Seconds(secs)
}

/// Periodic idle sweep: evicts entries whose TTL expired between requests.
/// The period is half the TTL clamped to `[1s, 30s]` — short TTLs sweep
/// often enough to feel immediate, long TTLs never busy-loop. Eviction is
/// best-effort bookkeeping: a missed sweep only delays a free, never
/// corrupts state.
#[allow(dead_code)] // reaper started by the server bin
#[must_use]
pub fn spawn_reaper(manager: Arc<SwapManager>) -> tokio::task::JoinHandle<()> {
    let period =
        (manager.settings.llm_ttl / 2).clamp(Duration::from_secs(1), Duration::from_secs(30));
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(period);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            interval.tick().await;
            let evicted = manager.evict_idle();
            if evicted > 0 {
                tracing::debug!("swap: evicted {evicted} idle LLM pipeline(s)");
            }
            // The resource ledger's queue-TTL sweep rides the same heartbeat
            // (TASK-resource-ledger-bounded-queue): waiters that outlived
            // their bound are evicted even if their polling request went
            // away. Best-effort, like the idle evictions above.
            let swept = honkbox_residency::global().sweep_expired();
            if swept > 0 {
                tracing::debug!("ledger: swept {swept} expired queue ticket(s)");
            }
        }
    })
}

/// The worker options for a slug: the declared cache knobs, else the
/// backend defaults, plus the global VRAM ceiling the KV cache is clamped
/// to by the worker, the `[llm]` Moe expert-cache knobs, and the
/// `[llm.spec_decode]` speculative-decoding default (config-only; a
/// validated `features.spec_decoding` request caps the depth on top).
pub(crate) fn llm_options(
    cache: CacheConfig,
    vram_budget_bytes: Option<u64>,
    moe: honkbox_llm_worker::MoeCacheSettings,
    llm_kv_quant: Option<KvQuantConfig>,
    spec_decode: Option<honkbox_llm_worker::SpecDecodeSettings>,
    prefix_kv_reuse: bool,
) -> LlmOptions {
    let defaults = LlmOptions::default();
    LlmOptions {
        n_ctx: cache.n_ctx.unwrap_or(defaults.n_ctx),
        // Precedence (TASK-llm-inference-feature-gating): per-slug
        // cache.kv_quant > [llm] kv_cache_quant > backend default; a
        // validated request override is applied on top by
        // catalog_llm_inputs, never above the advertised list.
        kv_quant: cache
            .kv_quant
            .or(llm_kv_quant)
            .map_or(defaults.kv_quant, kv_quant_of),
        offload_kqv: cache.offload.unwrap_or(defaults.offload_kqv),
        n_gpu_layers: cache.n_gpu_layers.unwrap_or(defaults.n_gpu_layers),
        vram_budget_bytes,
        moe_cache: moe,
        prefix_kv: honkbox_llm_worker::PrefixKvConfig {
            enabled: prefix_kv_reuse,
            budget_bytes: vram_budget_bytes.unwrap_or(0),
        },
        spec_decode,
        ..defaults
    }
}

/// The worker-side spelling of a configured KV quantization.
fn kv_quant_of(config: KvQuantConfig) -> KvQuant {
    match config {
        KvQuantConfig::F16 => KvQuant::F16,
        KvQuantConfig::Q8_0 => KvQuant::Q8_0,
        KvQuantConfig::Q4_0 => KvQuant::Q4_0,
        KvQuantConfig::Bf16 => KvQuant::Bf16,
        KvQuantConfig::Iq4Nl => KvQuant::Iq4Nl,
    }
}

/// The per-slug LLM cache policy: the knobs the loader applies when it
/// builds a pipeline, plus the VRAM ceiling the KV cache is clamped to.
///
/// The policy is derived from the operator config (`[[models.entry]] cache`
/// per slug, `[models] vram_budget_bytes` as the global ceiling). An empty
/// policy = the backend defaults, so a deployment that configures nothing
/// behaves exactly as before.
#[derive(Debug, Clone, Default)]
pub struct CachePolicy {
    /// Per-slug knobs, keyed by the registry slug (`llm:…`).
    by_slug: BTreeMap<String, CacheConfig>,
    /// The VRAM ceiling for the KV cache (`[models] vram_budget_bytes`).
    vram_budget_bytes: Option<u64>,
    /// The `[llm]` `MoE` expert-cache knobs (global, not per-slug).
    moe: honkbox_llm_worker::MoeCacheSettings,
    /// The `[llm] kv_cache_quant` global default (global, not per-slug;
    /// a per-slug `cache.kv_quant` wins over it).
    llm_kv_quant: Option<KvQuantConfig>,
    /// The `[llm.spec_decode]` speculative-decoding default (global,
    /// config-only; a validated `features.spec_decoding` request caps the
    /// depth on top of the configured `n_draft_max`).
    spec_decode: Option<honkbox_llm_worker::SpecDecodeSettings>,
    /// The `[llm] prefix_kv_reuse` opt-in (global, config-only; the store
    /// itself lives on the loaded pipeline, bounded by the VRAM ceiling).
    prefix_kv_reuse: bool,
}

impl CachePolicy {
    /// The policy for a config: the per-slug knobs keyed by the registry
    /// slug, plus the global VRAM ceiling.
    #[must_use]
    pub fn new(by_slug: BTreeMap<String, CacheConfig>, vram_budget_bytes: Option<u64>) -> Self {
        Self {
            by_slug,
            vram_budget_bytes,
            moe: honkbox_llm_worker::MoeCacheSettings::default(),
            llm_kv_quant: None,
            spec_decode: None,
            prefix_kv_reuse: false,
        }
    }

    /// Attach the `[llm.spec_decode]` speculative-decoding default (global,
    /// config-only). Only main.rs attaches it; #[path] test harnesses do not.
    #[allow(dead_code)]
    #[must_use]
    pub fn with_spec_decode(
        mut self,
        spec: Option<honkbox_llm_worker::SpecDecodeSettings>,
    ) -> Self {
        self.spec_decode = spec;
        self
    }

    /// Attach the `[llm] prefix_kv_reuse` opt-in (global, config-only).
    /// Only main.rs attaches it; #[path] test harnesses do not.
    #[allow(dead_code)]
    #[must_use]
    pub fn with_prefix_kv_reuse(mut self, enabled: bool) -> Self {
        self.prefix_kv_reuse = enabled;
        self
    }

    /// Attach the `[llm]` Moe expert-cache knobs (global, config-only).
    #[allow(dead_code)]
    #[must_use]
    pub fn with_moe_cache(mut self, moe: honkbox_llm_worker::MoeCacheSettings) -> Self {
        self.moe = moe;
        self
    }

    /// Attach the `[llm] kv_cache_quant` global default (config-only; a
    /// per-slug `cache.kv_quant` wins, a validated request override wins
    /// over both). Only main.rs attaches it; #[path] test harnesses do not.
    #[allow(dead_code)]
    #[must_use]
    pub fn with_llm_kv_quant(mut self, quant: Option<KvQuantConfig>) -> Self {
        self.llm_kv_quant = quant;
        self
    }

    /// The knobs for a slug: the declared ones, or the empty default.
    fn for_slug(&self, slug: &str) -> CacheConfig {
        self.by_slug.get(slug).copied().unwrap_or_default()
    }

    /// The knobs for a model the operator addresses by id (an alias) or by
    /// slug: the catalog resolves the request to the registry slug the
    /// knobs are keyed by.
    ///
    /// Integration-test binaries that include this module without
    /// exercising it need the allow (same pattern as the stub loaders).
    #[allow(dead_code)]
    #[must_use]
    pub fn for_request(&self, catalog: &ModelCatalog, requested: &str) -> CacheConfig {
        catalog
            .data
            .iter()
            .find(|entry| entry.matches_name(requested))
            .and_then(|entry| self.by_slug.get(&entry.slug))
            .copied()
            .unwrap_or_default()
    }
}

/// Production loader: resolve a catalog slug to its on-disk path via the
/// current `/v1/models` snapshot (stays fresh across
/// `POST /v1/models/refresh`) and load it with `LlamaCppLlm` (plus the
/// sibling mmproj projector when one sits next to the weights — vision
/// chat). Non-LLM catalog entries (STT/TTS/SD weights) and unknown slugs
/// are [`SwapError::UnknownSlug`] — a 400 at the route.
#[allow(dead_code)] // production loader wired by the server bin
#[must_use]
pub fn catalog_llm_loader(
    catalog: Arc<RwLock<Arc<ModelCatalog>>>,
    policy: CachePolicy,
) -> LlmLoader {
    Arc::new(move |slug: &str, kv_override: Option<KvQuant>| {
        let (entry, opts) = catalog_llm_inputs(&catalog, &policy, slug, kv_override)?;
        let path = std::path::PathBuf::from(&entry.path);
        // Admit the concrete load BEFORE touching the model file; the lease
        // is held across the load and dropped on every return path.
        // Header-derived quant identity; absent/unknown stays unknown, never guessed.
        let quant = honkbox_registry::probe_quant_label(&path);
        let plan = LlmLoadPlan::new(path.clone(), opts.clone()).with_quant(quant);
        let lease = match plan.admit(honkbox_residency::global()) {
            Ok(lease) => lease,
            Err(AcquireError::Oversized { what }) => {
                return Err(SwapError::OverBudget(format!(
                    "resource demand for loading {slug:?} exceeds the configured capacity ({what}); \
                     no admission queue can ever grant it"
                )));
            }
            Err(AcquireError::Busy) => return Err(SwapError::Busy),
        };
        let loaded = match LlamaCppLlm::load(&path, &opts) {
            Ok(pipe) => Ok(Arc::new(pipe) as Arc<dyn LlmPipeline>),
            Err(err) => Err(SwapError::Load(format!(
                "loading {slug:?} from {} failed: {err}",
                path.display()
            ))),
        };
        drop(lease);
        loaded
    })
}

/// Refuse resolution when a model's checksum sidecar is marked mismatch
/// (a trusted declared digest disagreed with the bytes). Bytes are kept;
/// repair is never automatic. The refusal carries the existing named code
/// (`PUBLISHER_DIGEST_MISMATCH`).
#[must_use]
pub(crate) fn checksum_mismatch_refusal(entry: &ModelCatalogEntry) -> Option<SwapError> {
    if honkbox_registry::artifact_meta::checksum_state(Path::new(&entry.path))
        != honkbox_registry::artifact_meta::ChecksumState::Mismatch
    {
        return None;
    }
    Some(SwapError::Load(format!(
        "model checksum mismatch for {:?}: sha256 sidecar disagrees with bytes; {} (code: {})",
        entry.slug,
        CHECKSUM_MISMATCH_MARKER,
        honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH,
    )))
}

/// The one source of a catalog slug's concrete inputs: the current
/// snapshot's entry (matching the served alias `id` or the registry slug),
/// the per-slug cache knobs ([`CachePolicy::for_slug`]), and sibling
/// mmproj discovery — everything [`catalog_llm_loader`] loads AND
/// [`catalog_identity_resolver`] fingerprints, so the two can never drift.
/// Non-LLM catalog entries (STT/TTS/SD weights) and unknown slugs are
/// [`SwapError::UnknownSlug`] — a 400 at the route.
pub(crate) fn catalog_llm_inputs(
    catalog: &Arc<RwLock<Arc<ModelCatalog>>>,
    policy: &CachePolicy,
    slug: &str,
    kv_override: Option<KvQuant>,
) -> Result<(ModelCatalogEntry, LlmOptions), SwapError> {
    let snapshot = catalog
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    // Match the served `id` (operator default), the registry slug, or any
    // declared name: the chat routes resolve names to the owning slug before
    // calling the loader, and the raw slug keeps working either way.
    let entry = snapshot.data.iter().find(|entry| entry.matches_name(slug));
    let Some(entry) = entry else {
        return Err(SwapError::UnknownSlug(format!(
            "unknown model {slug:?}: not a catalog slug (see GET /v1/models)"
        )));
    };
    if let Some(err) = checksum_mismatch_refusal(entry) {
        return Err(err);
    }
    if entry.kind != ModelKind::Llm {
        return Err(SwapError::UnknownSlug(format!(
            "model {slug:?} is not LLM weights; the chat pipeline loads `llm:` slugs only"
        )));
    }
    let path = std::path::PathBuf::from(&entry.path);
    // The cache knobs for this slug (an entry that declares none keeps
    // the backend defaults). The VRAM ceiling is global - it is the
    // operator's declared ceiling for the whole box, not a per-slug one.
    let cache = policy.for_slug(&entry.slug);
    let mut opts = llm_options(
        cache,
        policy.vram_budget_bytes,
        policy.moe,
        policy.llm_kv_quant,
        policy.spec_decode.clone(),
        policy.prefix_kv_reuse,
    );
    // Per-request KV type override (`features.kv_cache_quant`): validated
    // against the advertised list at the route; here it only narrows the
    // configured default. It rides the identity key, so a resident built
    // with a different type is never reused.
    opts.kv_quant = kv_override.unwrap_or(opts.kv_quant);
    // Vision chat (REQ-8): a sibling mmproj projector upgrades the
    // pipeline to multimodal (same discovery + same `VISION_COMPILED`
    // flag the catalog's `capabilities.vision` derives from); none is
    // text-only.
    opts.mmproj_path = honkbox_llm_worker::VISION_COMPILED
        .then(|| honkbox_registry::sibling_mmproj(&path))
        .flatten();
    Ok((entry.clone(), opts))
}

/// Resolved verified identity for a request slug: the canonical cache key
/// plus the registry slug the resident bookkeeping (pins, TTL advice,
/// evict-by-slug, `/v1/memory` readout) keeps addressing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedIdentity {
    /// The verified identity key — 64 lowercase hex.
    pub key: String,
    /// The canonical registry slug (`llm:…`): the alias for pins, TTL
    /// advice, evict-by-slug and the readout — never part of `key`.
    pub slug: String,
}

/// Startup pre-warm inputs ([`crate::main`] eager load): the identity
/// resolver the manager is built with, plus the pre-load identity snapshot
/// an eagerly loaded model must still match before it may be seeded.
#[allow(dead_code)] // startup seed consumed by the server bin
pub struct StartupSeed {
    /// The verified-identity resolver guarding every lookup.
    pub resolver: IdentityResolver,
    /// The identity resolved BEFORE the eager load; seeding happens only
    /// when a re-resolution after the load still yields this key.
    pub startup_identity: Option<ResolvedIdentity>,
}
/// Identity resolution seam: alias-or-slug → verified identity.
/// Production: [`catalog_identity_resolver`] (digests verified through the
/// download sidecar seam); tests: [`stub_identity_resolver`]. Called on
/// the blocking pool — digesting may stream model files.
pub type IdentityResolver =
    Arc<dyn Fn(&str, Option<KvQuant>) -> Result<ResolvedIdentity, SwapError> + Send + Sync>;

/// Embeddings identity seam: a resolved catalog entry → verified identity.
/// Production: [`catalog_embed_identity_resolver`]; tests:
/// [`stub_embed_identity_resolver`]. Called on the blocking pool.
pub type EmbedIdentityResolver =
    Arc<dyn Fn(&ModelCatalogEntry) -> Result<ResolvedIdentity, String> + Send + Sync>;

/// The output-affecting load/runtime options that belong in an inference
/// identity record. `threads` is included because llama.cpp applies it to
/// both generation and batch contexts; CPU reduction/scheduling is not
/// guaranteed output-invariant across thread counts. `mmproj_path` is an
/// artifact, recorded under its own digest role instead.
#[must_use]
fn identity_options(opts: &LlmOptions) -> serde_json::Value {
    serde_json::json!({
        "n_ctx": opts.n_ctx,
        "kv_quant": opts.kv_quant.label(), // widened by TASK-llm-kv-type-widening
        "offload_kqv": opts.offload_kqv,
        "vram_budget_bytes": opts.vram_budget_bytes,
        "n_gpu_layers": opts.n_gpu_layers,
        "threads": opts.threads,
    })
}

/// Production chat identity resolver: resolves the slug through
/// [`catalog_llm_inputs`] (the same paths and options the loader uses),
/// then verifies a SHA-256 for the weights and — when a projector is in
/// play — the sibling mmproj through
/// [`crate::downloads::verified_artifact_sha256`]. Unknown and non-LLM
/// slugs pass through unchanged as [`SwapError::UnknownSlug`] (a 400 at
/// the route, same contract as the loader); digest and record failures
/// become [`SwapError::Load`] naming the slug — the request fails by
/// name, nothing is loaded or cached, and there is no slug-only fallback.
/// A per-resolver digest memo keyed by the file stamp keeps repeated
/// requests from re-streaming multi-GB weights when no sidecar can be
/// written (a read-only models dir).
pub fn catalog_identity_resolver(
    catalog: Arc<RwLock<Arc<ModelCatalog>>>,
    policy: CachePolicy,
) -> IdentityResolver {
    // Per-resolver digest memo: stamp-probed before each verification so
    // repeated requests never re-stream multi-GB weights when no sidecar
    // can be written (a read-only models dir). `verified_artifact_sha256`
    // itself refuses a file that changes mid-hash.
    let memo: Arc<
        std::sync::Mutex<HashMap<std::path::PathBuf, (crate::downloads::FileStamp, String)>>,
    > = Arc::new(std::sync::Mutex::new(HashMap::new()));
    Arc::new(move |slug: &str, kv_override: Option<KvQuant>| {
        let (entry, opts) = match catalog_llm_inputs(&catalog, &policy, slug, kv_override) {
            // The loader's 400 contract for unknown / non-LLM slugs is
            // preserved verbatim — only digest/record failures are `Load`.
            ok @ Ok(_) => ok?,
            Err(err @ SwapError::UnknownSlug(_)) => return Err(err),
            Err(err) => {
                return Err(SwapError::Load(format!(
                    "cannot verify identity of model {slug:?}: {err}"
                )));
            }
        };
        let verify = |path: &std::path::Path| {
            let stamp = crate::downloads::FileStamp::stamp_of(path).map_err(|err| {
                SwapError::Load(format!("cannot verify identity of model {slug:?}: {err}"))
            })?;
            if let Some((_, digest)) = memo
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(path)
                .filter(|(seen, _)| *seen == stamp)
            {
                return Ok(digest.clone());
            }
            let digest = crate::downloads::verified_artifact_sha256(path).map_err(|err| {
                SwapError::Load(format!("cannot verify identity of model {slug:?}: {err}"))
            })?;
            memo.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(path.to_path_buf(), (stamp, digest.clone()));
            Ok(digest)
        };
        let mut artifacts = vec![(ArtifactRole::Weights, verify(Path::new(&entry.path))?)];
        if let Some(mmproj) = &opts.mmproj_path {
            artifacts.push((ArtifactRole::Projector, verify(mmproj)?));
        }
        let identity = InferenceIdentity::new(
            IdentityTask::Chat,
            artifacts,
            TokenizerSource::Embedded,
            identity_options(&opts),
            honkbox_llm_worker::LLAMA_CPP_ENGINE_VERSION.to_owned(),
            env!("CARGO_PKG_VERSION").to_owned(),
        )
        .map_err(|err| {
            SwapError::Load(format!("cannot verify identity of model {slug:?}: {err}"))
        })?;
        Ok(ResolvedIdentity {
            key: identity.key(),
            slug: entry.slug.clone(),
        })
    })
}

/// Production embeddings identity resolver: a verified digest of the
/// entry's weights (the production embed loader runs with
/// [`LlmOptions::default`], so those are the recorded options). Every
/// failure maps to the loader's error-string contract naming the slug. A
/// per-resolver stamp-keyed digest memo prevents re-streaming unchanged
/// weights on every request.
#[must_use]
pub fn catalog_embed_identity_resolver() -> EmbedIdentityResolver {
    let memo: Arc<
        std::sync::Mutex<HashMap<std::path::PathBuf, (crate::downloads::FileStamp, String)>>,
    > = Arc::new(std::sync::Mutex::new(HashMap::new()));
    Arc::new(move |entry: &ModelCatalogEntry| {
        if let Some(err) = checksum_mismatch_refusal(entry) {
            return Err(err.to_string());
        }
        let digest = {
            let path = Path::new(&entry.path);
            let stamp = crate::downloads::FileStamp::stamp_of(path).map_err(|err| {
                format!("cannot verify identity of model {:?}: {err}", entry.slug)
            })?;
            let cached = memo
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(path)
                .filter(|(seen, _)| *seen == stamp)
                .cloned()
                .map(|(_, digest)| digest);
            if let Some(digest) = cached {
                digest
            } else {
                let digest = crate::downloads::verified_artifact_sha256(path).map_err(|err| {
                    format!("cannot verify identity of model {:?}: {err}", entry.slug)
                })?;
                memo.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(path.to_path_buf(), (stamp, digest.clone()));
                digest
            }
        };
        let identity = InferenceIdentity::new(
            IdentityTask::Embeddings,
            vec![(ArtifactRole::Weights, digest)],
            TokenizerSource::Embedded,
            identity_options(&LlmOptions::default()),
            honkbox_llm_worker::LLAMA_CPP_ENGINE_VERSION.to_owned(),
            env!("CARGO_PKG_VERSION").to_owned(),
        )
        .map_err(|err| format!("cannot verify identity of model {:?}: {err}", entry.slug))?;
        Ok(ResolvedIdentity {
            key: identity.key(),
            slug: entry.slug.clone(),
        })
    })
}

/// Test resolver: keys derive from the slug alone — no artifact is read or
/// verified; for stub loaders in tests only, production uses the catalog
/// resolver.
#[allow(dead_code)]
pub fn stub_identity_resolver() -> IdentityResolver {
    Arc::new(|slug: &str, _kv_override: Option<KvQuant>| {
        let identity = InferenceIdentity::new(
            IdentityTask::Chat,
            vec![(
                ArtifactRole::Weights,
                crate::jobs::determinism::sha256_hex(slug.as_bytes()),
            )],
            TokenizerSource::Embedded,
            serde_json::json!({}),
            "stub".to_owned(),
            "stub".to_owned(),
        )
        .map_err(|err| SwapError::Load(err.to_string()))?;
        Ok(ResolvedIdentity {
            key: identity.key(),
            slug: slug.to_owned(),
        })
    })
}

/// Test resolver (embeddings): keys derive from `entry.slug` alone — no
/// artifact is read or verified; for stub loaders in tests only,
/// production uses the catalog resolver.
#[allow(dead_code)]
pub fn stub_embed_identity_resolver() -> EmbedIdentityResolver {
    Arc::new(|entry: &ModelCatalogEntry| {
        let identity = InferenceIdentity::new(
            IdentityTask::Embeddings,
            vec![(
                ArtifactRole::Weights,
                crate::jobs::determinism::sha256_hex(entry.slug.as_bytes()),
            )],
            TokenizerSource::Embedded,
            serde_json::json!({}),
            "stub".to_owned(),
            "stub".to_owned(),
        )
        .map_err(|err| err.to_string())?;
        Ok(ResolvedIdentity {
            key: identity.key(),
            slug: entry.slug.clone(),
        })
    })
}
/// POST /v1/embeddings loader seam (REQ-4): a resolved catalog entry →
/// embedding pipeline. Production: [`catalog_embed_loader`] (llama.cpp from
/// the entry's on-disk path, capability-gated); tests: [`stub_embed_loader`]
/// (deterministic stub, entry ignored). Called on the blocking pool.
pub type EmbedLoader =
    Arc<dyn Fn(&ModelCatalogEntry) -> Result<Arc<dyn EmbedPipeline>, String> + Send + Sync>;

/// Production embeddings loader: llama.cpp embedding model from the entry's
/// path. Re-gates `capabilities.embeddings` (defense-in-depth: the route's
/// resolution already checked — a chat model handed here is refused, never
/// loaded for garbage token output). Integration-test binaries that include
/// this module without exercising it need the allow (same pattern as the
/// stub loaders).
#[allow(dead_code)] // bin wiring uses it; the `--test swap` harness does not
pub fn catalog_embed_loader() -> EmbedLoader {
    Arc::new(|entry: &ModelCatalogEntry| {
        if let Some(err) = checksum_mismatch_refusal(entry) {
            return Err(err.to_string());
        }
        if !entry.capabilities.embeddings {
            return Err(format!(
                "model {:?} is not embeddings-capable (capabilities.embeddings = false)",
                entry.id
            ));
        }
        let path = Path::new(&entry.path);
        // Admit the concrete load BEFORE touching the model file - the same
        // ordering as `catalog_llm_loader`; the lease is held across the
        // load and dropped on every return path.
        let opts = LlmOptions::default();
        let quant = honkbox_registry::probe_quant_label(path);
        let plan = LlmLoadPlan::new(path.to_path_buf(), opts.clone()).with_quant(quant);
        let lease = match plan.admit_as(
            honkbox_residency::global(),
            honkbox_residency::ResourceKind::Embed,
        ) {
            Ok(lease) => lease,
            Err(AcquireError::Oversized { what }) => {
                return Err(format!(
                    "resource demand for loading {:?} exceeds the configured capacity ({what}); no admission queue can ever grant it",
                    entry.slug
                ));
            }
            Err(AcquireError::Busy) => {
                return Err(
                    "gpu slot busy: another load or inference is running; retry later".to_owned(),
                );
            }
        };
        let loaded = LlamaCppEmbed::load(path, &opts)
            .map(|pipe| Arc::new(pipe) as Arc<dyn EmbedPipeline>)
            .map_err(|err| err.to_string());
        drop(lease);
        loaded
    })
}

/// Test loader: the deterministic `StubEmbed`, entry ignored. Unused in
/// the server binary itself (integration tests only), hence the allow —
/// same pattern as the reserved `UnloadReason` slots.
#[allow(dead_code)]
pub fn stub_embed_loader() -> EmbedLoader {
    Arc::new(|_| Ok(Arc::new(honkbox_llm_worker::StubEmbed)))
}

/// Test helper: an `AppConfig.embed` cache with the stub loader and a long
/// idle window (tests never exercise eviction; unit tests do it with short
/// TTLs directly).
#[allow(dead_code)]
pub fn stub_embed_cache() -> EmbedCache {
    EmbedCache::new(stub_embed_loader(), Duration::from_hours(24))
}

/// Cached-pipeline map entry: the pipeline, its idle-TTL window start and
/// budget, the slug it was loaded for (readout bookkeeping), and the last
/// per-request `keep_alive` echo. The identity key is the map key.
struct EmbedEntry {
    pipe: Arc<dyn EmbedPipeline>,
    last_use: Instant,
    ttl: Duration,
    /// Load time in Unix seconds (`Instant` has no epoch anchor) - the
    /// `/v1/memory` `loaded_at` readout.
    loaded_at: u64,
    /// The slug the pipeline was loaded for (the identity key is the map
    /// key); kept for readout/bookkeeping, never used as the key.
    slug: String,
    requested_keep_alive: Option<String>,
    pinned: bool,
    /// Registry-scan weight bytes recorded at load (an estimate, never a
    /// measurement) - the readout `weights_bytes` field.
    weights_bytes: u64,
}
/// Identity key → pipeline map behind the capacity-1 cache.
type EmbedEntries = HashMap<String, EmbedEntry>;

/// One resident entry of the [`EmbedCache`] readout (`GET /v1/memory`):
/// the seven embed fields the residency readout projects, plus the idle
/// window that readout needs for `expires_at`/`ttl_secs`.
/// Additive - the chat [`ResidentEntry`] shape is untouched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedResidentInfo {
    /// Owning registry slug.
    pub slug: String,
    /// Load time, Unix seconds.
    pub loaded_at: u64,
    /// Last touch, Unix seconds (the idle window starts here).
    pub last_use_secs: u64,
    /// Session pin from a `keep_alive: -1`/`null` request.
    pub pinned: bool,
    /// Best-effort in-flight flag: `Arc::strong_count(&pipe) > 1`.
    pub in_use: bool,
    /// Registry-scan weight bytes recorded at load - an estimate, never a
    /// measurement.
    pub weights_bytes: u64,
    /// `false` until a measurement harness exists.
    pub measured: bool,
    /// Idle window in seconds (same semantics as the chat readout `ttl_secs`);
    /// `None` for pinned entries.
    pub ttl_secs: Option<u64>,
}

/// POST /v1/embeddings pipeline cache (REQ-4): load-once per verified
/// identity, idle TTL reuse on hits, capacity 1 with evict-on-conflict.
///
/// Deliberately **not** the [`SwapManager`]: that type is
/// `LlmPipeline`-bound and chat-shaped (seeded swap decisions, pin lists,
/// `/v1/memory` residency). An embedding model never shares a warm set or
/// a lease with a chat model, so a small dedicated cache — keyed by the
/// verified inference identity (the slug is only the human-facing alias),
/// at most one resident embedding pipeline, evicted after the idle window
/// — is the honest minimal shape. `ttl` reuses `[swap] max_ttl` (the
/// operator's one residency knob) rather than inventing a new setting.
pub struct EmbedCache {
    loader: EmbedLoader,
    /// The verified identity resolver: cache keys are identity keys, and
    /// every load is re-validated against the identity seen at lookup so a
    /// same-path replacement racing the load cannot be cached under the
    /// old identity.
    identity: EmbedIdentityResolver,
    entries: Mutex<EmbedEntries>,
    ttl: Duration,
}

impl EmbedCache {
    /// Cache with `loader` and the idle-TTL reuse window. Alias-keyed via
    /// the stub identity resolver — the slug is trusted as the identity.
    /// Stub loaders / tests only: nothing on disk is verified, so a
    /// same-path replacement is invisible. Production uses
    /// [`EmbedCache::catalog`].
    pub fn new(loader: EmbedLoader, ttl: Duration) -> Self {
        Self::with_identity(loader, ttl, stub_embed_identity_resolver())
    }

    /// Production cache: the catalog-backed llama.cpp loader, the verified
    /// catalog identity resolver, and the `[swap]` `max_ttl` idle window
    /// (the operator's one residency knob).
    #[must_use]
    #[allow(dead_code)] // bin wiring uses it; the `--test swap` harness does not
    pub fn catalog(max_ttl: Duration) -> Self {
        Self::with_identity(
            catalog_embed_loader(),
            max_ttl,
            catalog_embed_identity_resolver(),
        )
    }

    /// The cached pipeline for `entry`'s verified identity, loading it on a
    /// miss (or an idle-expired hit) via the configured loader. Loading runs
    /// on the caller's thread — the route invokes this from `spawn_blocking`.
    /// The identity resolved at lookup is re-resolved after the load: a
    /// mismatch (the weights changed on disk mid-load) drops the fresh
    /// pipeline and retries once before failing by name — bytes A are never
    /// cached under identity B. Per-request `keep_alive` advice raises the
    /// idle window, pins or unloads the resident. A pinned resident is
    /// never evicted: when the single slot holds a pinned different-model
    /// pipeline, the request fails by name (unload the pinned model
    /// first) instead of silently dropping it. The entries lock is never
    /// held across the load: the residency readout and concurrent gets
    /// stay responsive while a model loads.
    ///
    /// # Errors
    ///
    /// The resolver's or loader's error string (identity verification,
    /// capability refusal, load failure, or a model that changed on disk
    /// across both attempts); the cache stays consistent — nothing is
    /// inserted on failure. Loading a different model while the slot is
    /// pinned fails with the pinned-resident refusal.
    #[allow(clippy::needless_pass_by_value)] // cache API takes owned advice; callers forward it
    pub fn get(
        &self,
        entry: &ModelCatalogEntry,
        keep_alive: KeepAlive,
    ) -> Result<Arc<dyn EmbedPipeline>, String> {
        let requested = match &keep_alive {
            KeepAlive::Default | KeepAlive::Pin => self.ttl,
            KeepAlive::Unload => Duration::ZERO,
            KeepAlive::Seconds(secs) => Duration::from_secs(*secs).min(self.ttl),
        };
        let mut first = (self.identity)(entry)?;
        {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cached) = entries.get_mut(&first.key) {
                let now = Instant::now();
                cached.requested_keep_alive = keep_alive.clone().echo();
                if !cached.pinned {
                    match &keep_alive {
                        KeepAlive::Pin => cached.pinned = true,
                        KeepAlive::Unload => {}
                        _ => {
                            let remaining = cached
                                .ttl
                                .saturating_sub(now.duration_since(cached.last_use));
                            cached.ttl = remaining.max(requested).min(self.ttl);
                        }
                    }
                }
                cached.last_use = now;
                if cached.slug != entry.slug {
                    cached.slug.clone_from(&entry.slug);
                }
                let pipe = Arc::clone(&cached.pipe);
                if matches!(&keep_alive, KeepAlive::Unload) && !cached.pinned {
                    entries.remove(&first.key);
                }
                return Ok(pipe);
            }
            // Capacity 1, pin outranks capacity (as everywhere in the
            // residency layer): a pinned different-model resident is never
            // the LRU victim — the request is refused by name instead.
            if let Some(resident) = entries.values().find(|candidate| candidate.pinned) {
                let pinned_slug = resident.slug.clone();
                drop(entries);
                return Err(format!(
                    "embedding model {pinned_slug:?} is resident and pinned; \
                     unload it before loading {:?}",
                    entry.slug
                ));
            }
            entries.clear();
        }
        // At most two load attempts: if the identity re-resolved after the
        // load no longer matches the one this request started with, the
        // weights were replaced mid-load — drop the fresh pipeline and
        // retry against the new identity. The lock is NOT held across the
        // load (see the doc comment above).
        for _ in 0..2 {
            let load_start = Instant::now();
            let pipe = (self.loader)(entry)?;
            crate::metrics::note_model_load(
                ModelKind::Embedding,
                crate::metrics::LoadReason::Request,
            );
            crate::metrics::note_model_load_duration(ModelKind::Embedding, load_start.elapsed());
            let now_identity = (self.identity)(entry)?;
            if now_identity.key == first.key {
                if !matches!(&keep_alive, KeepAlive::Unload) {
                    let mut entries = self
                        .entries
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    // A concurrent request may have pinned a different
                    // model while this one loaded: pin still outranks the
                    // incoming load.
                    if let Some(resident) = entries.values().find(|candidate| candidate.pinned) {
                        let pinned_slug = resident.slug.clone();
                        drop(entries);
                        return Err(format!(
                            "embedding model {pinned_slug:?} is resident and pinned; \
                             unload it before loading {:?}",
                            entry.slug
                        ));
                    }
                    entries.insert(
                        now_identity.key.clone(),
                        EmbedEntry {
                            pipe: Arc::clone(&pipe),
                            last_use: Instant::now(),
                            ttl: requested,
                            loaded_at: epoch_secs(),
                            slug: entry.slug.clone(),
                            requested_keep_alive: keep_alive.clone().echo(),
                            pinned: matches!(&keep_alive, KeepAlive::Pin),
                            weights_bytes: entry.bytes,
                        },
                    );
                }
                return Ok(pipe);
            }
            first = now_identity;
        }
        Err(format!(
            "model {:?} changed on disk while loading; retry the request",
            entry.slug
        ))
    }

    /// Read-only residency snapshot (`GET /v1/memory`): the entries this
    /// cache considers resident, under one short lock. Never mutates,
    /// never loads, never takes a GPU slot. Sorted by slug for
    /// deterministic output.
    #[must_use]
    pub fn residency(&self) -> Vec<EmbedResidentInfo> {
        let now_epoch = epoch_secs();
        let now = Instant::now();
        let entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out: Vec<EmbedResidentInfo> = entries
            .values()
            .map(|entry| {
                let elapsed = now.duration_since(entry.last_use);
                let remaining = entry.ttl.saturating_sub(elapsed);
                EmbedResidentInfo {
                    slug: entry.slug.clone(),
                    loaded_at: entry.loaded_at,
                    last_use_secs: now_epoch.saturating_sub(elapsed.as_secs()),
                    pinned: entry.pinned,
                    in_use: Arc::strong_count(&entry.pipe) > 1,
                    weights_bytes: entry.weights_bytes,
                    measured: false,
                    ttl_secs: (!entry.pinned).then_some(remaining.as_secs()),
                }
            })
            .collect();
        out.sort_by(|a, b| a.slug.cmp(&b.slug));
        out
    }

    /// Cache with `loader`, the idle window, and a verified identity
    /// resolver: entries are keyed by identity key and every load is
    /// re-validated before insertion.
    pub fn with_identity(
        loader: EmbedLoader,
        ttl: Duration,
        identity: EmbedIdentityResolver,
    ) -> Self {
        Self {
            loader,
            identity,
            entries: Mutex::new(HashMap::new()),
            ttl,
        }
    }
}

#[cfg(test)]
#[path = "swap/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "swap_tests_identity.rs"]
mod tests_identity;

#[path = "inference_identity.rs"]
pub mod inference_identity;

/// Per-entry byte awareness + the opt-in byte-cap trim
/// (TASK-swap-byte-awareness): [`bytes::ResidentBytes`], the bounded
/// recent-eviction ring, and `[swap] max_resident_bytes`.
#[path = "swap/bytes.rs"]
pub mod bytes;

/// Per-entry byte estimate recorded at load (TASK-swap-byte-awareness).
/// `weights_bytes` of `0` means "unknown estimate": the `/v1/memory`
/// readout falls back to the catalog snapshot, and the byte cap never
/// fights over an unknown. Scratch/headroom is NEVER stored per entry -
/// it gates admission, it is not a resident property.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResidentBytes {
    /// Estimated weights bytes (registry on-disk size); `0` = unknown.
    pub weights_bytes: u64,
    /// Estimated projector (mmproj) bytes; `None` when absent or unknown.
    pub projector_bytes: Option<u64>,
    /// Recorded K/V reservation bytes (the seeded prefix layout's implied
    /// footprint); `None` when the entry holds no recorded K/V.
    pub kv_bytes: Option<u64>,
    /// `false` until a harness measures a real load; estimates are labeled
    /// by `demand_source`, never by this flag alone.
    pub measured: bool,
}

impl ResidentBytes {
    /// The all-unknown estimate: nothing is known, nothing is claimed.
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            weights_bytes: 0,
            projector_bytes: None,
            kv_bytes: None,
            measured: false,
        }
    }

    /// Server-side sum of the present components
    /// (weights + projector + recorded K/V).
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.projector_bytes.unwrap_or(0))
            .saturating_add(self.kv_bytes.unwrap_or(0))
    }

    /// Drop the recorded K/V reservation while keeping the weights hot
    /// (the [`EvictionReason::KvOnly`] trim step).
    pub fn drop_kv(&mut self) {
        self.kv_bytes = None;
    }
}
