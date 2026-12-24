//! Capability/VRAM-aware resource ledger (TASK-resource-ledger-bounded-queue);
//! pure in-memory math, no backends, no HTTP, no async runtime.
//!
//! The ledger models a fixed set of capacities (GPU slots, VRAM bytes, RAM
//! bytes, CPU threads; a `0` budget leaves that dimension unmanaged) and a
//! fixed [`ResourceKind`] vocabulary (`sd`, `llm`, `ocr`, `embed`, `rag`,
//! `comfy`, `blender`, `3d`, `training`, `cpu`). Each kind carries a per-job [`Demand`] (GPU
//! slots + byte/thread estimates), a bounded admission-queue cap, and a
//! queue TTL. Reservation happens BEFORE model load / external process
//! start; a bounded per-kind queue absorbs bursts, `cancel` removes a queued
//! waiter before it can ever acquire, and the TTL expires waiters that
//! waited past their bound (counted as evictions).
//!
//! The RAII [`Lease`] API is preserved: dropping a lease (or an explicit
//! [`Lease::release`]) frees exactly the demand it committed — across
//! cancel, timeout, and engine-crash drop paths alike. The legacy
//! single-slot probe ([`Ledger::try_reserve`], [`Ledger::is_busy`], [`Busy`])
//! keeps its pre-ledger semantics (kind `sd`, one shared GPU slot) so the
//! server's `/v1/memory` readout and the CLI one-shots behave identically.
//!
//! Metrics are per-instance counters over the fixed kind grid (bounded
//! labels: kinds and three fixed rejection reasons — never user data),
//! rendered by [`Ledger::exposition`] as a Prometheus text fragment. The
//! server binary shares the thin [`global`] wrapper; tests always build
//! their own [`Ledger::new`] instance — never the global — so suites stay
//! order-independent.
//!
//! Init scope: a single in-process GPU pool (`try_reserve`/drop, NO fake GPU
//! math). Tier detection and measured VRAM sizes arrive later; workers never
//! touch this crate.
//!
//! One exception to the "no I/O" rule: [`tmp`] owns the machine-temp path
//! policy every crate shares — it is the only dependency-free crate all of
//! them can reach.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fmt::Write as _;
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

mod device;
mod memory_demand;
mod multi_lease;
mod replacement;
mod tmp;
pub use audio_contention::{
    AudioContentionPolicy, AudioWorkload, ContentionOutcome, ContentionWaiter,
    WorkloadContentionStats,
};
pub use replacement::{LeaseSubject, ReplacementDiagnostic, effective_other_vram};
pub use tmp::{bucket_dir, scratch_dir, tmp_root};

pub use device::{DeviceAffinity, DeviceDemand, DeviceId, DeviceSlot, DeviceSlotSnapshot};
pub use memory_demand::{DemandSource, MemoryDemand};
pub use multi_lease::{JointError, Member, MultiLease};

/// Process-wide ledger shared by every server route in this process. Tests
/// NEVER use this — build a [`Ledger::new`] instance per test instead (the
/// global carries cross-test state; per-test instances keep suites
/// order-independent).
static GLOBAL: LazyLock<Ledger> = LazyLock::new(Ledger::new);

/// The shared process-wide ledger (the server binary's singleton; a thin
/// wrapper over [`Ledger`] so tests and other binaries can stay isolated).
pub fn global() -> &'static Ledger {
    &GLOBAL
}

/// The closed admission-kind vocabulary. The label set is fixed at compile
/// time: every ledger metric grid is 10 kinds wide no matter how large the
/// model catalog grows, and no user-controlled string ever becomes a label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    /// Stable-diffusion image pipelines (`/v1/images/*`, the CLI `generate`).
    Sd,
    /// Chat/LLM pipelines (`/v1/chat*`, `/v1/chat/completions`).
    Llm,
    /// OCR pipelines (reserved; no route serves it yet).
    Ocr,
    /// Embedding pipelines (`/v1/embeddings`).
    Embed,
    /// RAG indexing jobs (reserved; CPU-only by default).
    Rag,
    /// `ComfyUI` renders (external process; reserved).
    Comfy,
    /// Blender jobs (external process; reserved).
    Blender,
    /// Generic 3D tooling (external process).
    ThreeD,
    /// Long LoRA/fine-tune jobs (external Python sidecar). Defers to any
    /// live work at admission; never blocks interactive or CPU-only kinds.
    Training,
    /// CPU-only stages (image ops, future OpenSCAD): no GPU slot by default.
    Cpu,
}

impl ResourceKind {
    /// Every kind, in the fixed label order used by [`Ledger::exposition`]
    /// and the per-kind settings arrays.
    pub const ALL: [ResourceKind; 10] = [
        ResourceKind::Sd,
        ResourceKind::Llm,
        ResourceKind::Ocr,
        ResourceKind::Embed,
        ResourceKind::Rag,
        ResourceKind::Comfy,
        ResourceKind::Blender,
        ResourceKind::ThreeD,
        ResourceKind::Training,
        ResourceKind::Cpu,
    ];

    /// The fixed metric/config label for this kind (never user data).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            ResourceKind::Sd => "sd",
            ResourceKind::Llm => "llm",
            ResourceKind::Ocr => "ocr",
            ResourceKind::Embed => "embed",
            ResourceKind::Rag => "rag",
            ResourceKind::Comfy => "comfy",
            ResourceKind::Blender => "blender",
            ResourceKind::ThreeD => "3d",
            ResourceKind::Training => "training",
            ResourceKind::Cpu => "cpu",
        }
    }

    /// Slot in the fixed 10-wide arrays (`ALL` order).
    const fn slot(self) -> usize {
        self as usize
    }

    /// Parse a config label back into a kind (the `[ledger]` per-kind
    /// tables).
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|kind| kind.label() == label)
    }
}

impl fmt::Display for ResourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// What one job of a kind consumes while its [`Lease`] is held. All values
/// are admission-time ESTIMATES: VRAM/RAM numbers bound concurrent
/// commitments against the configured budgets, they never measure anything.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Demand {
    /// Shared GPU slots held for the job's whole run.
    pub gpu_slots: u32,
    /// Estimated VRAM the job pins (0 = no VRAM claim).
    pub vram_bytes: u64,
    /// Estimated RAM the job pins (0 = no RAM claim).
    pub ram_bytes: u64,
    /// CPU worker threads the job occupies.
    pub cpu_threads: u32,
}

impl Demand {
    /// The default demand per kind. Every kind that holds the shared GPU
    /// slot in the server today (`sd`, `llm`, `embed` routes, plus the
    /// reserved GPU-bound kinds) reserves one slot — preserving the
    /// pre-ledger single-slot contention exactly; `rag` is CPU-only by
    /// default. VRAM/RAM stay unclaimed (0) until an operator configures
    /// budgets and per-kind estimates (`[ledger] vram_demand`), so the
    /// default changes nothing for a single-tenant dev flow.
    #[must_use]
    pub fn for_kind(kind: ResourceKind) -> Self {
        let gpu_slots = match kind {
            ResourceKind::Rag | ResourceKind::Cpu => 0,
            _ => 1,
        };
        Self {
            gpu_slots,
            ..Self::default()
        }
    }

    /// Attach a [`DeviceAffinity`] preference without breaking [`Demand`]'s
    /// plain struct-literal ergonomics.
    #[must_use]
    pub const fn with_affinity(self, affinity: DeviceAffinity) -> DeviceDemand {
        DeviceDemand::new(self, affinity)
    }
}

/// The box's resource ceilings. A `0` byte/thread budget leaves that
/// dimension unmanaged (no accounting, never a rejection); GPU slots are
/// always managed — they are the ledger's core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capacities {
    /// Shared GPU slots (default 1: the single-GPU studio shape).
    pub gpu_slots: u32,
    /// Total VRAM budget in bytes; 0 = unmanaged.
    pub vram_bytes: u64,
    /// Total RAM budget in bytes; 0 = unmanaged.
    pub ram_bytes: u64,
    /// CPU thread budget; 0 = unmanaged.
    pub cpu_threads: u64,
    /// Pressure margin for the OOM near-miss metric: an admission whose
    /// committed VRAM lands within this many bytes of the budget counts a
    /// near miss. 0 = the metric fires only at exact budget fill.
    pub oom_headroom_bytes: u64,
}

impl Default for Capacities {
    fn default() -> Self {
        Self {
            gpu_slots: 1,
            vram_bytes: 0,
            ram_bytes: 0,
            cpu_threads: 0,
            oom_headroom_bytes: 0,
        }
    }
}

impl Capacities {
    /// `true` when `demand` alone can never fit these capacities (a hard
    /// rejection — no queue wait can ever grant it; the server maps this to
    /// a 503 naming the binding dimension).
    /// `true` when `demand` can ever fit these capacities (the same rule
    /// admission uses to reject an oversized request).
    #[must_use]
    pub fn admits(&self, demand: Demand) -> bool {
        !self.oversized(demand)
    }

    fn oversized(&self, demand: Demand) -> bool {
        let Demand {
            gpu_slots,
            vram_bytes,
            ram_bytes,
            cpu_threads,
        } = demand;
        u64::from(gpu_slots) > u64::from(self.gpu_slots)
            || (self.vram_bytes > 0 && vram_bytes > self.vram_bytes)
            || (self.ram_bytes > 0 && ram_bytes > self.ram_bytes)
            || (self.cpu_threads > 0 && u64::from(cpu_threads) > self.cpu_threads)
    }

    /// `true` when `committed + demand` exceeds capacity right now (a
    /// transient rejection — the busy path; queueing or a later retry can
    /// grant it).
    fn exhausted(&self, committed: &Committed, demand: Demand) -> bool {
        let Demand {
            gpu_slots,
            vram_bytes,
            ram_bytes,
            cpu_threads,
        } = demand;
        u64::from(committed.gpu_slots.saturating_add(gpu_slots)) > u64::from(self.gpu_slots)
            || (self.vram_bytes > 0 && committed.vram_bytes + vram_bytes > self.vram_bytes)
            || (self.ram_bytes > 0 && committed.ram_bytes + ram_bytes > self.ram_bytes)
            || (self.cpu_threads > 0
                && u64::from(committed.cpu_threads.saturating_add(cpu_threads)) > self.cpu_threads)
    }
}

/// Currently committed (leased) demand totals. Every value is a sum of
/// admission-time ESTIMATES (`KindSettings::demand`), never a measurement.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Committed {
    /// Shared GPU slots held by live leases.
    pub gpu_slots: u32,
    /// Estimated VRAM pinned by live leases.
    pub vram_bytes: u64,
    /// Estimated RAM pinned by live leases.
    pub ram_bytes: u64,
    /// CPU worker threads occupied by live leases.
    pub cpu_threads: u32,
}

impl Committed {
    fn add(&mut self, demand: Demand) {
        self.gpu_slots += demand.gpu_slots;
        self.vram_bytes += demand.vram_bytes;
        self.ram_bytes += demand.ram_bytes;
        self.cpu_threads += demand.cpu_threads;
    }

    /// Remove one lease's demand (saturating: an underflow must never panic
    /// the ledger — it would corrupt admission for every later job).
    fn sub(&mut self, demand: Demand) {
        self.gpu_slots = self.gpu_slots.saturating_sub(demand.gpu_slots);
        self.vram_bytes = self.vram_bytes.saturating_sub(demand.vram_bytes);
        self.ram_bytes = self.ram_bytes.saturating_sub(demand.ram_bytes);
        self.cpu_threads = self.cpu_threads.saturating_sub(demand.cpu_threads);
    }
}

/// Per-kind admission settings (queue cap, TTL, per-job demand).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KindSettings {
    /// Bounded queue length for this kind (>= 1; the depth-1 default keeps
    /// the pre-ledger admission policy).
    pub queue_cap: usize,
    /// Queue TTL: a waiter un-admitted after this long is expired (evicted,
    /// counted in `honkbox_ledger_queue_evictions_total`) instead of waiting
    /// forever. `Duration::ZERO` = never expires (the ledger default; the
    /// server always installs its `[server] queue_wait_secs` bound here so
    /// the 429 message's "gave up waiting after Xs" and the actual eviction
    /// agree on one knob).
    pub ttl: Duration,
    /// The per-job resource demand (see [`Demand::for_kind`]).
    pub demand: Demand,
    /// Exclusive kinds defer to any live lease (one-way); once granted they
    /// do not block other kinds themselves. Used by long training jobs so
    /// interactive generation keeps priority and CPU-only routes keep working.
    pub exclusive: bool,
}

/// Whole-ledger configuration: capacities + the per-kind settings array.
/// Built once at serve startup (`Ledger::configure`) or per test.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerConfig {
    /// Resource ceilings.
    pub capacities: Capacities,
    /// Per-kind settings, indexed by [`ResourceKind::ALL`] order
    /// (sd, llm, ocr, embed, rag, comfy, blender, 3d, training, cpu).
    pub kinds: [KindSettings; 10],
}

impl Default for LedgerConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl LedgerConfig {
    /// Defaults: one GPU slot, unmanaged byte/thread budgets, queue cap 1
    /// per kind, no queue TTL, and the default per-kind demands — the exact
    /// pre-ledger admission shape.
    #[must_use]
    pub fn new() -> Self {
        Self {
            capacities: Capacities::default(),
            kinds: ResourceKind::ALL.map(|kind| KindSettings {
                queue_cap: 1,
                ttl: Duration::ZERO,
                demand: Demand::for_kind(kind),
                exclusive: kind == ResourceKind::Training,
            }),
        }
    }

    /// Settings for one kind.
    #[must_use]
    pub fn kind(&self, kind: ResourceKind) -> &KindSettings {
        &self.kinds[kind.slot()]
    }

    /// Mutable settings for one kind (config builders).
    pub fn kind_mut(&mut self, kind: ResourceKind) -> &mut KindSettings {
        &mut self.kinds[kind.slot()]
    }
}

/// Rejection while another job holds the last GPU slot (the legacy
/// single-slot error; unchanged wording so existing 429 bodies stay
/// byte-identical).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Busy;

impl fmt::Display for Busy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gpu slot busy: another job is running; retry later")
    }
}

impl std::error::Error for Busy {}

/// `try_acquire` rejection: the transient busy case queues upstream, the
/// oversized case can never fit (the server maps it to a 503).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireError {
    /// Capacity is committed to other jobs right now; retry or queue.
    Busy,
    /// The demand alone exceeds the configured capacity — no future free
    /// window can ever grant it. `what` names the binding dimension.
    Oversized {
        /// The binding capacity dimension ("gpu slots", "vram budget", …).
        what: &'static str,
    },
}

impl fmt::Display for AcquireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => Busy.fmt(f),
            Self::Oversized { what } => write!(
                f,
                "resource demand exceeds the configured ledger capacity ({what}); \
                 no queue can ever grant it"
            ),
        }
    }
}

impl std::error::Error for AcquireError {}

impl From<AcquireError> for Busy {
    fn from(_: AcquireError) -> Self {
        // The legacy probe keeps its exact old error regardless of the new
        // rejection taxonomy (default config never produces `Oversized` for
        // the `sd` one-slot demand anyway).
        Busy
    }
}

/// `enqueue` rejection: the bounded queue for the kind is full (the server
/// maps this to the 429 `queue_full` contract with the shared
/// `Retry-After`) or the demand is oversized (503).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnqueueError {
    /// The kind's bounded queue is at its cap. `retry_after` hints when the
    /// earliest queue slot frees (the configured TTL).
    QueueFull {
        /// When the earliest queue slot frees (the kind's queue TTL).
        retry_after: Duration,
    },
    /// Hard capacity rejection (see [`AcquireError::Oversized`]).
    Oversized {
        /// The binding capacity dimension ("gpu slots", "vram budget", …).
        what: &'static str,
    },
}

impl fmt::Display for EnqueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueueFull { .. } => write!(
                f,
                "gpu slot busy: another job is running and the admission queue is full; \
                 retry later"
            ),
            Self::Oversized { what } => AcquireError::Oversized { what }.fmt(f),
        }
    }
}

impl std::error::Error for EnqueueError {}

/// Release-before-mutate rejection (TASK-model-mutation-release-gate): a
/// model file replacement/deletion or backend swap was attempted while one
/// or more live leases cover that model. The mutation must fail closed
/// (the server maps this to a 409 `model_busy`), never evict a running job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelBusyError {
    /// The busy model slug (or bound alias).
    pub model_slug: String,
    /// How many live leases currently cover it.
    pub active_leases: usize,
}

impl ModelBusyError {
    /// The stable machine code (`"model_busy"`) the server surfaces in
    /// the `OpenAI` error envelope.
    #[must_use]
    pub fn code(&self) -> &'static str {
        "model_busy"
    }
}

impl fmt::Display for ModelBusyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "model {} is busy: {} active residency lease(s); release the lease before mutating it",
            self.model_slug, self.active_leases
        )
    }
}

impl std::error::Error for ModelBusyError {}

/// Proof of reservation; dropping (or [`Lease::release`]) frees exactly the
/// demand the reservation committed — on every path (normal end, cancel
/// mid-job, engine crash unwinding the handler).
#[derive(Debug)]
pub struct Lease<'a> {
    ledger: &'a Ledger,
    kind: ResourceKind,
    demand: Demand,
    device_id: Option<DeviceId>,
    device_name: Option<String>,
    exclusive: bool,
    since: Instant,
    /// Host tag + the VRAM bytes this lease committed to the ledger's
    /// per-host map (`None` when the lease carries no host tag; see
    /// [`crate::replacement`]). Released exactly once, on drop.
    host: Option<(String, u64)>,
    /// Model slug this lease is bound to ([`Lease::bind_model`]); the
    /// `model_leases` count is released exactly once, on drop.
    model: Option<String>,
}

impl Lease<'_> {
    /// The kind this lease runs under (read-only probe).
    #[must_use]
    pub fn kind(&self) -> ResourceKind {
        self.kind
    }

    /// Device id assigned to this lease (`Some` when `demand.gpu_slots > 0`,
    /// `None` for CPU-only leases).
    #[must_use]
    pub fn device_id(&self) -> Option<DeviceId> {
        self.device_id
    }

    /// Human/API device label assigned to this lease (e.g. `"gpu:0"`),
    /// `None` for CPU-only leases.
    #[must_use]
    pub fn device_name(&self) -> Option<&str> {
        self.device_name.as_deref()
    }

    /// Bind this lease to a model slug: while the lease is live,
    /// [`Ledger::ensure_model_unleased`] refuses mutations of that model
    /// (the release-before-mutate gate). The count is released exactly
    /// once, on drop, so a dropped lease can never keep the gate closed.
    /// Re-binding replaces the previous slug (the old count is undone).
    pub fn bind_model(&mut self, slug: impl Into<String>) {
        let slug = slug.into();
        let mut inner = lock(&self.ledger.inner);
        if let Some(previous) = &self.model {
            if *previous == slug {
                return;
            }
            let released = inner.model_leases.get_mut(previous).map_or(0, |count| {
                *count = count.saturating_sub(1);
                *count
            });
            if released == 0 {
                inner.model_leases.remove(previous);
            }
        }
        *inner.model_leases.entry(slug.clone()).or_insert(0) += 1;
        self.model = Some(slug);
    }

    /// The model slug this lease is bound to ([`Lease::bind_model`]),
    /// `None` when unbound.
    #[must_use]
    pub fn model_slug(&self) -> Option<&str> {
        self.model.as_deref()
    }

    /// Free the reservation NOW, consuming the lease (the explicit form of
    /// dropping it; the body is `Drop`, so consuming keeps double-release
    /// impossible by construction).
    pub fn release(self) {}
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.ledger.release_lease(
            self.kind,
            self.demand,
            self.device_id,
            self.exclusive,
            self.since,
            self.host.as_ref(),
            self.model.as_deref(),
        );
    }
}

/// Outcome of polling a queued [`Ticket`].
#[derive(Debug)]
pub enum PollOutcome<'a> {
    /// The ticket reached its queue head and capacity was free: a lease is
    /// granted and the ticket is consumed from the queue.
    Granted(Lease<'a>),
    /// Still queued (behind an earlier waiter of the same kind, or capacity
    /// busy).
    Waiting,
    /// The ticket waited past its TTL and was evicted (counted in
    /// `honkbox_ledger_queue_evictions_total`).
    Expired,
    /// The ticket was cancelled before admission (or is unknown) — it never
    /// acquired and never will.
    Cancelled,
}

/// A queued reservation request: a place in its kind's bounded queue.
/// Dropping the ticket cancels it — a dropped ticket can never later
/// acquire a lease, and an explicit [`Ticket::cancel`] removes it before
/// admission (a queued job cancelled before admission never acquires).
#[derive(Debug)]
pub struct Ticket<'a> {
    ledger: &'a Ledger,
    id: u64,
    kind: ResourceKind,
}

impl<'a> Ticket<'a> {
    /// The kind this ticket queued under.
    #[must_use]
    pub fn kind(&self) -> ResourceKind {
        self.kind
    }

    /// Check the ticket: granted / still waiting / expired / cancelled.
    /// Polling is non-blocking; its only side effects are the grant and
    /// expiry transitions themselves.
    pub fn poll(&self) -> PollOutcome<'a> {
        self.ledger.poll_ticket(self.id, self.kind)
    }

    /// Cancel the queued ticket (idempotent). Returns `true` when it was
    /// still queued and is now removed without ever acquiring; `false` once
    /// it was already admitted (a running job's cancel releases its LEASE —
    /// the ticket is inert), expired, or cancelled.
    pub fn cancel(&self) -> bool {
        self.ledger.cancel_ticket(self.id, self.kind)
    }

    /// `true` while the ticket sits in its kind's queue (never admitted).
    #[must_use]
    pub fn is_queued(&self) -> bool {
        self.ledger.ticket_queued(self.id, self.kind)
    }
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        self.ledger.cancel_ticket(self.id, self.kind);
    }
}

/// One queued waiter (ledger-side state; the ticket holds only the id, so
/// cancel/expiry have a single source of truth under the lock).
#[derive(Debug)]
struct Waiter {
    id: u64,
    enqueued_at: Instant,
    demand: Demand,
    affinity: DeviceAffinity,
}

/// Per-kind counters (fixed 10-wide grids; bounded labels only). Mutated
/// only under the ledger lock, so gauges always agree with the queue/lease
/// state any reader can observe.
#[derive(Debug, Default)]
struct Counters {
    admissions: [u64; 10],
    rejections_busy: [u64; 10],
    rejections_queue_full: [u64; 10],
    rejections_capacity: [u64; 10],
    evictions: [u64; 10],
    oom_near_misses: [u64; 10],
    queue_depth: [u64; 10],
    running: [u64; 10],
    wait_ns: [u64; 10],
    wait_count: [u64; 10],
    hold_ns: [u64; 10],
    hold_count: [u64; 10],
}

/// Read-only counter snapshot for one kind (test + readout surface).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KindStats {
    /// Leases granted (fast path + queue grants).
    pub admissions: u64,
    /// Transient busy rejections on the fast path.
    pub rejections_busy: u64,
    /// Bounded-queue-full rejections.
    pub rejections_queue_full: u64,
    /// Hard oversized (never-fits) rejections.
    pub rejections_capacity: u64,
    /// Queued waiters evicted past their TTL.
    pub evictions: u64,
    /// Admissions landing within the OOM headroom of the VRAM budget.
    pub oom_near_misses: u64,
    /// Currently queued waiters (gauge).
    pub queue_depth: u64,
    /// Currently held leases (gauge).
    pub running: u64,
    /// Total queue-wait time before admission.
    pub wait_total: Duration,
    /// Number of queue-wait observations.
    pub wait_count: u64,
    /// Total lease hold time.
    pub hold_total: Duration,
    /// Number of lease hold observations.
    pub hold_count: u64,
}

/// Ledger-internal state, all under one mutex (admission is a cold path:
/// one lock per reserve/release, never per generated token).
#[derive(Debug)]
struct Inner {
    config: LedgerConfig,
    committed: Committed,
    /// Per-kind FIFO queues (`ResourceKind::ALL` order).
    queues: [VecDeque<Waiter>; 10],
    next_ticket: u64,
    /// When the last lease of a kind was released (`idle_for` hook source).
    last_release: [Option<Instant>; 10],
    counters: Counters,
    /// Per-kind committed demand (`ResourceKind::ALL` order); always sums
    /// to `committed` because both are updated under the same lock.
    committed_by_kind: [Committed; 10],
    /// Per-device slot/VRAM occupancy (single default `gpu:0` unless an
    /// explicit multi-GPU inventory was injected).
    devices: Vec<device::DeviceState>,
    /// Per-host committed VRAM (`host_id` -> bytes). Only host-tagged
    /// leases (see [`crate::replacement`]) contribute; updated under the
    /// same lock as `committed`, so the two never disagree.
    committed_by_host: HashMap<String, u64>,
    /// Live lease count per bound model slug ([`Lease::bind_model`]);
    /// decremented on lease drop, so a released lease can never keep a
    /// mutation gate closed.
    model_leases: HashMap<String, usize>,
}

/// Read-only resource snapshot: the configured capacities, the committed
/// demand totals, and one committed row per kind — all read under one
/// lock, so the rows and the aggregate always agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceSnapshot {
    /// Configured ceilings (`0` byte/thread budget = unmanaged).
    pub capacities: Capacities,
    /// Sum of every live lease's admission estimate.
    pub committed: Committed,
    /// `(kind, row)` per kind in [`ResourceKind::ALL`] order.
    pub per_kind: [(ResourceKind, KindResourceSnapshot); 10],
}

/// Committed demand and admission state for one kind
/// ([`ResourceSnapshot::per_kind`] row).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KindResourceSnapshot {
    /// Sum of this kind's live leases' admission estimates.
    pub committed: Committed,
    /// Waiters currently queued for the kind.
    pub queue_depth: u64,
    /// Leases currently held for the kind.
    pub running: u64,
}
/// Snapshot of the ledger's admission-facing configuration (the values a
/// capability document needs to report: shared slots, the queue TTL, and
/// one row per kind's bounded queue length).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerAdmission {
    /// Shared GPU slots.
    pub gpu_slots: u32,
    /// Queue TTL installed per kind (`Duration::ZERO` = never expires).
    pub queue_ttl: Duration,
    /// `(kind, queue_cap)` per kind, in [`ResourceKind::ALL`] order.
    pub queue_caps: Vec<(ResourceKind, usize)>,
    /// Configured GPU device labels in inventory order (e.g. `["gpu:0"]`).
    pub devices: Vec<String>,
}

/// Capability/VRAM-aware resource ledger with per-kind bounded admission
/// queues. Share by reference (`global()` or a local instance).
#[derive(Debug)]
pub struct Ledger {
    inner: Mutex<Inner>,
}

/// Lock helper: poisoned mutexes must never wedge admission (a panic in one
/// request must not 503 every later request), so poisoning is healed.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Default for Ledger {
    fn default() -> Self {
        Self::new()
    }
}

impl Ledger {
    /// A ledger with the default configuration (one GPU slot, unmanaged
    /// byte/thread budgets, queue cap 1, no TTL — the pre-ledger shape).
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(LedgerConfig::new())
    }

    /// A ledger with an explicit configuration (tests, serve startup).
    #[must_use]
    pub fn with_config(config: LedgerConfig) -> Self {
        let devices = Self::default_devices(&config.capacities);
        Self {
            inner: Mutex::new(Inner {
                config,
                committed: Committed::default(),
                queues: [const { VecDeque::new() }; 10],
                next_ticket: 0,
                last_release: [const { None }; 10],
                counters: Counters::default(),
                committed_by_kind: std::array::from_fn(|_| Committed::default()),
                devices,
                committed_by_host: HashMap::new(),
                model_leases: HashMap::new(),
            }),
        }
    }

    /// A ledger initialized with an explicit GPU device inventory (multi-GPU
    /// admission and injected-inventory tests). An empty device list falls back
    /// to the default single-device inventory matching `config.capacities`.
    #[must_use]
    pub fn with_devices(mut config: LedgerConfig, devices: Vec<DeviceSlot>) -> Self {
        let states = if devices.is_empty() {
            Self::default_devices(&config.capacities)
        } else {
            config.capacities.gpu_slots = devices
                .iter()
                .fold(0u32, |acc, dev| acc.saturating_add(dev.gpu_slots));
            devices.into_iter().map(device::DeviceState::new).collect()
        };
        Self {
            inner: Mutex::new(Inner {
                config,
                committed: Committed::default(),
                queues: [const { VecDeque::new() }; 10],
                next_ticket: 0,
                last_release: [const { None }; 10],
                counters: Counters::default(),
                committed_by_kind: std::array::from_fn(|_| Committed::default()),
                committed_by_host: HashMap::new(),
                model_leases: HashMap::new(),
                devices: states,
            }),
        }
    }

    fn default_devices(caps: &Capacities) -> Vec<device::DeviceState> {
        vec![device::DeviceState::new(DeviceSlot::with_capacity(
            DeviceId::new(0),
            "gpu:0",
            caps.gpu_slots,
            caps.vram_bytes,
        ))]
    }

    /// Install a resolved configuration. Serve startup calls this once
    /// before the router accepts traffic; mid-traffic swaps are not
    /// supported (already-queued tickets keep their original bounds).
    ///
    /// Enforced contract: the capacity/kind knobs in `config` are always
    /// applied. The device inventory is rebuilt from the new capacities
    /// whenever NO lease is live — including replacing an
    /// explicitly installed multi-device inventory (re-install it with
    /// `configure_devices` afterwards if needed). With a live lease the
    /// rebuild is skipped — the existing inventory keeps its committed
    /// slot/VRAM/lease accounting (a warning names the skip). To get the
    /// inventory rebuilt, drop every lease and call `configure` again.
    pub fn configure(&self, config: LedgerConfig) {
        let mut inner = lock(&self.inner);
        let live = Self::live_leases(&inner.devices);
        if live > 0 {
            eprintln!(
                "warn: configure kept the existing device inventory because {live} lease(s) \
                 are live; capacity knobs applied, slot/VRAM accounting preserved (drop all \
                 leases and reconfigure to rebuild the inventory)"
            );
        } else {
            inner.devices = Self::default_devices(&config.capacities);
        }
        inner.config = config;
    }

    /// Install an explicit GPU device inventory (updates `capacities.gpu_slots`
    /// to match the sum of configured device slots).
    ///
    /// Enforced contract: with zero live leases the inventory is replaced
    /// and `capacities.gpu_slots` is updated to match. With a live lease
    /// the replacement is skipped entirely — the existing inventory, its
    /// committed slot/VRAM/lease accounting, and the current
    /// `capacities.gpu_slots` all stay as-is (a warning names the skip);
    /// the sum knob is NOT applied alone, because capacities derived from
    /// an inventory that was never installed would misreport occupancy.
    /// Drop every lease and call again to install the new inventory.
    pub fn configure_devices(&self, devices: Vec<DeviceSlot>) {
        let mut inner = lock(&self.inner);
        let live = Self::live_leases(&inner.devices);
        if live > 0 {
            eprintln!(
                "warn: configure_devices kept the existing device inventory because {live} \
                 lease(s) are live; capacities.gpu_slots left unchanged (drop all leases \
                 and reconfigure to install the new inventory)"
            );
            return;
        }
        if devices.is_empty() {
            inner.devices = Self::default_devices(&inner.config.capacities);
        } else {
            inner.config.capacities.gpu_slots = devices
                .iter()
                .fold(0u32, |acc, dev| acc.saturating_add(dev.gpu_slots));
            inner.devices = devices.into_iter().map(device::DeviceState::new).collect();
        }
    }

    /// Total live leases across the device inventory, read from the
    /// per-device ledger state under the caller's existing lock (no
    /// separate counter).
    fn live_leases(devices: &[device::DeviceState]) -> u32 {
        devices.iter().map(|dev| dev.running_leases).sum()
    }

    /// Read-only snapshot of every configured GPU device and its current occupancy.
    #[must_use]
    pub fn devices(&self) -> Vec<DeviceSlotSnapshot> {
        lock(&self.inner)
            .devices
            .iter()
            .map(device::DeviceState::snapshot)
            .collect()
    }

    // ------------------------------------------------------------------
    // Legacy single-slot API (preserved verbatim in behavior).
    // ------------------------------------------------------------------

    /// Reserve the GPU slot, or `Err(Busy)` while it is held. The legacy
    /// single-slot probe (kind `sd`, one shared slot): identical semantics
    /// to the pre-ledger ledger, so the CLI one-shots and the `/v1/memory`
    /// readout keep their exact behavior.
    pub fn try_reserve(&self) -> Result<Lease<'_>, Busy> {
        self.try_acquire(ResourceKind::Sd).map_err(Busy::from)
    }

    /// `true` while NO GPU slot is free (read-only probe for the
    /// `/v1/memory` readout; never reserves). With the default one-slot
    /// capacity this is exactly the old single-slot busy flag.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        let inner = lock(&self.inner);
        u64::from(inner.committed.gpu_slots) >= u64::from(inner.config.capacities.gpu_slots)
    }

    // ------------------------------------------------------------------
    // Per-kind admission.
    // ------------------------------------------------------------------

    /// Reserve capacity for `kind` immediately (the admission fast path) or
    /// reject: [`AcquireError::Busy`] when other jobs hold the capacity
    /// right now (the caller may retry or enqueue),
    /// [`AcquireError::Oversized`] when the demand can never fit (a 503
    /// upstream — queueing cannot help).
    ///
    /// This bypasses the per-kind queues by design: an idle capacity is
    /// never delayed behind queue machinery, and a fresh fast-path arrival
    /// CAN win against a queued waiter's wake-up (best-effort ordering, as
    /// documented since REQ-6).
    pub fn try_acquire(&self, kind: ResourceKind) -> Result<Lease<'_>, AcquireError> {
        let demand = lock(&self.inner).config.kinds[kind.slot()].demand;
        self.try_acquire_with_demand(kind, demand)
    }

    /// Fast path with a caller-supplied demand (a load plan's measured
    /// estimate instead of the kind's static configuration).
    pub fn try_acquire_with_demand(
        &self,
        kind: ResourceKind,
        demand: Demand,
    ) -> Result<Lease<'_>, AcquireError> {
        self.try_acquire_on(kind, DeviceDemand::from(demand))
    }

    /// Device-aware fast path: honors [`DeviceAffinity`] across the ledger's
    /// configured device inventory and never assigns two mutually exclusive
    /// GPU jobs to the same device.
    pub fn try_acquire_on(
        &self,
        kind: ResourceKind,
        request: DeviceDemand,
    ) -> Result<Lease<'_>, AcquireError> {
        let mut inner = lock(&self.inner);
        self.try_acquire_locked(&mut inner, kind, request, None)
    }

    /// The fast path under an already-held lock, shared with
    /// [`Self::try_acquire_for_model`] so acquire-then-bind is one atomic
    /// step (no window where a grant is live but unbound). `bind_model`
    /// binds the granted lease to that slug before the lock is released.
    fn try_acquire_locked<'a>(
        &'a self,
        inner: &mut Inner,
        kind: ResourceKind,
        request: DeviceDemand,
        bind_model: Option<&str>,
    ) -> Result<Lease<'a>, AcquireError> {
        if let Some(what) = Self::oversized_request(inner, request) {
            inner.counters.rejections_capacity[kind.slot()] += 1;
            return Err(AcquireError::Oversized { what });
        }
        if Self::exclusive_conflict(inner, kind) {
            inner.counters.rejections_busy[kind.slot()] += 1;
            return Err(AcquireError::Busy);
        }
        if inner
            .config
            .capacities
            .exhausted(&inner.committed, request.demand)
        {
            inner.counters.rejections_busy[kind.slot()] += 1;
            return Err(AcquireError::Busy);
        }
        let Ok(picked) = Self::pick_device(inner, kind, request) else {
            inner.counters.rejections_busy[kind.slot()] += 1;
            return Err(AcquireError::Busy);
        };
        let mut lease = Self::grant(self, &mut *inner, kind, request.demand, picked);
        if let Some(slug) = bind_model {
            *inner.model_leases.entry(slug.to_owned()).or_insert(0) += 1;
            lease.model = Some(slug.to_owned());
        }
        Ok(lease)
    }

    /// Join the bounded admission queue for `kind`: `Ok(Ticket)` to poll
    /// for a grant, [`EnqueueError::QueueFull`] when the kind's queue is at
    /// its configured cap (the caller rejects with 429 + the shared
    /// `Retry-After`), [`EnqueueError::Oversized`] when the demand can
    /// never fit (503). The ticket's TTL is the kind's configured `ttl`.
    pub fn enqueue(&self, kind: ResourceKind) -> Result<Ticket<'_>, EnqueueError> {
        let demand = lock(&self.inner).config.kinds[kind.slot()].demand;
        self.enqueue_with_demand(kind, demand)
    }

    /// Queue with a caller-supplied demand; the waiter carries it through to
    /// the grant so a queued load plan is not downgraded to the static demand.
    pub fn enqueue_with_demand(
        &self,
        kind: ResourceKind,
        demand: Demand,
    ) -> Result<Ticket<'_>, EnqueueError> {
        self.enqueue_on(kind, DeviceDemand::from(demand))
    }

    /// Queue with a caller-supplied demand and [`DeviceAffinity`]; the waiter
    /// carries both through to the grant.
    pub fn enqueue_on(
        &self,
        kind: ResourceKind,
        request: DeviceDemand,
    ) -> Result<Ticket<'_>, EnqueueError> {
        let mut inner = lock(&self.inner);
        if let Some(what) = Self::oversized_request(&inner, request) {
            inner.counters.rejections_capacity[kind.slot()] += 1;
            return Err(EnqueueError::Oversized { what });
        }
        let queue_cap = inner.config.kinds[kind.slot()].queue_cap;
        let retry_after = inner.config.kinds[kind.slot()].ttl;
        if inner.queues[kind.slot()].len() >= queue_cap {
            inner.counters.rejections_queue_full[kind.slot()] += 1;
            return Err(EnqueueError::QueueFull { retry_after });
        }
        inner.next_ticket += 1;
        let id = inner.next_ticket;
        inner.queues[kind.slot()].push_back(Waiter {
            id,
            enqueued_at: Instant::now(),
            demand: request.demand,
            affinity: request.affinity,
        });
        inner.counters.queue_depth[kind.slot()] =
            u64::try_from(inner.queues[kind.slot()].len()).unwrap_or(u64::MAX);
        Ok(Ticket {
            ledger: self,
            id,
            kind,
        })
    }

    /// Check whether `request` can ever fit global capacities and the targeted
    /// device affinity.
    fn oversized_request(inner: &Inner, request: DeviceDemand) -> Option<&'static str> {
        let demand = request.demand;
        if inner.config.capacities.oversized(demand) {
            return Some(Self::oversized_what(&inner.config, demand));
        }
        if demand.gpu_slots == 0 {
            return None;
        }
        match request.affinity {
            DeviceAffinity::Only(target) => {
                let Some(dev) = inner.devices.iter().find(|d| d.slot.id == target) else {
                    return Some("device affinity");
                };
                if !dev.fits_capacity(demand) {
                    return Some(
                        if u64::from(demand.gpu_slots) > u64::from(dev.slot.gpu_slots) {
                            "gpu slots"
                        } else {
                            "vram budget"
                        },
                    );
                }
            }
            DeviceAffinity::Any | DeviceAffinity::Prefer(_) => {
                if !inner.devices.iter().any(|d| d.fits_capacity(demand)) {
                    return Some("gpu slots");
                }
            }
        }
        None
    }

    /// Pick one device index from `inner.devices` matching `request.affinity`
    /// that can admit `request.demand` right now. Returns `Ok(None)` for
    /// CPU-only requests (`gpu_slots == 0`), `Ok(Some(idx))` when a GPU device
    /// is selected, or `Err(())` when matching devices are transiently busy.
    fn pick_device(
        inner: &Inner,
        kind: ResourceKind,
        request: DeviceDemand,
    ) -> Result<Option<usize>, ()> {
        if request.demand.gpu_slots == 0 {
            return Ok(None);
        }
        let exclusive = inner.config.kinds[kind.slot()].exclusive;
        let multi_device = inner.devices.len() > 1;
        match request.affinity {
            DeviceAffinity::Only(target) => inner
                .devices
                .iter()
                .position(|d| {
                    d.slot.id == target && d.can_admit(request.demand, exclusive, multi_device)
                })
                .map(Some)
                .ok_or(()),
            DeviceAffinity::Prefer(target) => {
                if let Some(idx) = inner.devices.iter().position(|d| {
                    d.slot.id == target && d.can_admit(request.demand, exclusive, multi_device)
                }) {
                    return Ok(Some(idx));
                }
                Self::pick_least_loaded_device(inner, request.demand, exclusive, multi_device)
                    .map(Some)
                    .ok_or(())
            }
            DeviceAffinity::Any => {
                Self::pick_least_loaded_device(inner, request.demand, exclusive, multi_device)
                    .map(Some)
                    .ok_or(())
            }
        }
    }

    fn pick_least_loaded_device(
        inner: &Inner,
        demand: Demand,
        exclusive: bool,
        multi_device: bool,
    ) -> Option<usize> {
        inner
            .devices
            .iter()
            .enumerate()
            .filter(|(_, d)| d.can_admit(demand, exclusive, multi_device))
            .min_by_key(|(idx, d)| (d.committed_gpu_slots, *idx))
            .map(|(idx, _)| idx)
    }

    /// One-way deferral: on the default single-device ledger, an exclusive kind
    /// (long training) refuses to start while ANY lease is live, so interactive
    /// work always keeps the box. On a multi-device ledger, per-device
    /// exclusivity in [`pick_device`] isolates exclusive jobs onto idle GPUs.
    fn exclusive_conflict(inner: &Inner, kind: ResourceKind) -> bool {
        inner.devices.len() <= 1
            && inner.config.kinds[kind.slot()].exclusive
            && inner.counters.running.iter().any(|&running| running > 0)
    }

    /// Commit a grant under the lock (capacity already checked by the
    /// caller). `ledger` is passed explicitly so the lease can carry the
    /// outer reference (a `&mut Inner` cannot rebuild it).
    fn grant<'a>(
        ledger: &'a Ledger,
        inner: &mut Inner,
        kind: ResourceKind,
        demand: Demand,
        device_idx: Option<usize>,
    ) -> Lease<'a> {
        let exclusive = inner.config.kinds[kind.slot()].exclusive;
        let (device_id, device_name) = if let Some(idx) = device_idx {
            let dev = &mut inner.devices[idx];
            dev.committed_gpu_slots += demand.gpu_slots;
            dev.committed_vram_bytes += demand.vram_bytes;
            dev.running_leases += 1;
            if exclusive {
                dev.exclusive_held = true;
            }
            (Some(dev.slot.id), Some(dev.slot.name.clone()))
        } else {
            (None, None)
        };
        inner.committed.add(demand);
        inner.committed_by_kind[kind.slot()].add(demand);
        inner.counters.admissions[kind.slot()] += 1;
        inner.counters.running[kind.slot()] += 1;
        let lease = Lease {
            ledger,
            kind,
            demand,
            device_id,
            device_name,
            exclusive,
            since: Instant::now(),
            host: None,
            model: None,
        };
        Self::note_vram_pressure(inner, kind);
        lease
    }

    /// Name the binding dimension of an oversized demand (for the 503).
    fn oversized_what(config: &LedgerConfig, demand: Demand) -> &'static str {
        let caps = &config.capacities;
        if u64::from(demand.gpu_slots) > u64::from(caps.gpu_slots) {
            "gpu slots"
        } else if caps.vram_bytes > 0 && demand.vram_bytes > caps.vram_bytes {
            "vram budget"
        } else if caps.ram_bytes > 0 && demand.ram_bytes > caps.ram_bytes {
            "ram budget"
        } else {
            "cpu threads"
        }
    }

    /// OOM near-miss hook: an admission whose committed VRAM lands within
    /// `oom_headroom_bytes` of a managed budget. Estimates, not
    /// measurements — the counter is an early-warning signal, nothing more.
    fn note_vram_pressure(inner: &mut Inner, kind: ResourceKind) {
        let caps = inner.config.capacities;
        if caps.vram_bytes == 0 {
            return;
        }
        let headroom = caps.oom_headroom_bytes.min(caps.vram_bytes);
        if inner.committed.vram_bytes >= caps.vram_bytes - headroom {
            inner.counters.oom_near_misses[kind.slot()] += 1;
        }
    }

    /// Release one lease's demand (from `Lease::drop`) + hold-time metric.
    /// `host` is the lease's per-host VRAM commitment and `model` its bound
    /// slug — both are torn down under the same lock, so a dropped lease
    /// never leaks host bytes or keeps a mutation gate closed.
    #[allow(clippy::too_many_arguments)] // device, host and model tags ride the release
    fn release_lease(
        &self,
        kind: ResourceKind,
        demand: Demand,
        device_id: Option<DeviceId>,
        exclusive: bool,
        since: Instant,
        host: Option<&(String, u64)>,
        model: Option<&str>,
    ) {
        let mut inner = lock(&self.inner);
        if let Some(id) = device_id
            && let Some(dev) = inner.devices.iter_mut().find(|d| d.slot.id == id)
        {
            dev.committed_gpu_slots = dev.committed_gpu_slots.saturating_sub(demand.gpu_slots);
            dev.committed_vram_bytes = dev.committed_vram_bytes.saturating_sub(demand.vram_bytes);
            dev.running_leases = dev.running_leases.saturating_sub(1);
            if exclusive {
                dev.exclusive_held = false;
            }
        }
        inner.committed.sub(demand);
        inner.committed_by_kind[kind.slot()].sub(demand);
        inner.last_release[kind.slot()] = Some(Instant::now());
        let slot = kind.slot();
        inner.counters.running[slot] = inner.counters.running[slot].saturating_sub(1);
        inner.counters.hold_count[slot] += 1;
        let held = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
        inner.counters.hold_ns[slot] = inner.counters.hold_ns[slot].saturating_add(held);
        if let Some((host_id, host_vram)) = host {
            let remaining = inner.committed_by_host.get_mut(host_id).map_or(0, |bytes| {
                *bytes = bytes.saturating_sub(*host_vram);
                *bytes
            });
            if remaining == 0 {
                inner.committed_by_host.remove(host_id);
            }
        }
        if let Some(slug) = model
            && let Some(count) = inner.model_leases.get_mut(slug)
        {
            *count = count.saturating_sub(1);
            if *count == 0 {
                inner.model_leases.remove(slug);
            }
        }
    }

    /// Poll a queued ticket (see [`Ticket::poll`]). Grant rule: the ticket
    /// is at ITS kind's queue head, un-expired, and capacity is free — then
    /// it commits and leaves the queue (strict FIFO within a kind; the
    /// fast path may still barge, a queued waiter may not). Expiry is
    /// per-ticket, not per-head: a non-head waiter past its TTL is evicted
    /// in place and reports [`PollOutcome::Expired`] on its own poll.
    fn poll_ticket(&self, id: u64, kind: ResourceKind) -> PollOutcome<'_> {
        let mut inner = lock(&self.inner);
        let slot = kind.slot();
        let Some(waiter_index) = inner.queues[slot].iter().position(|w| w.id == id) else {
            return PollOutcome::Cancelled;
        };
        let ttl = inner.config.kinds[slot].ttl;
        let enqueued_at = inner.queues[slot][waiter_index].enqueued_at;
        if ttl > Duration::ZERO && enqueued_at.elapsed() >= ttl {
            inner.queues[slot].remove(waiter_index);
            inner.counters.evictions[slot] += 1;
            inner.counters.queue_depth[slot] =
                u64::try_from(inner.queues[slot].len()).unwrap_or(u64::MAX);
            return PollOutcome::Expired;
        }
        if waiter_index != 0 {
            return PollOutcome::Waiting;
        }
        let request =
            DeviceDemand::new(inner.queues[slot][0].demand, inner.queues[slot][0].affinity);
        if inner
            .config
            .capacities
            .exhausted(&inner.committed, request.demand)
            || Self::exclusive_conflict(&inner, kind)
        {
            return PollOutcome::Waiting;
        }
        let Ok(picked) = Self::pick_device(&inner, kind, request) else {
            return PollOutcome::Waiting;
        };
        inner.queues[slot].pop_front();
        inner.counters.queue_depth[slot] =
            u64::try_from(inner.queues[slot].len()).unwrap_or(u64::MAX);
        inner.counters.wait_count[slot] += 1;
        let waited = u64::try_from(enqueued_at.elapsed().as_nanos()).unwrap_or(u64::MAX);
        inner.counters.wait_ns[slot] = inner.counters.wait_ns[slot].saturating_add(waited);
        PollOutcome::Granted(Self::grant(self, &mut inner, kind, request.demand, picked))
    }

    /// Cancel a queued ticket: remove it before it can ever acquire.
    /// Returns `true` when it was queued and is now gone.
    fn cancel_ticket(&self, id: u64, kind: ResourceKind) -> bool {
        let mut inner = lock(&self.inner);
        let slot = kind.slot();
        let len_before = inner.queues[slot].len();
        inner.queues[slot].retain(|w| w.id != id);
        let removed = inner.queues[slot].len() != len_before;
        if removed {
            inner.counters.queue_depth[slot] =
                u64::try_from(inner.queues[slot].len()).unwrap_or(u64::MAX);
        }
        removed
    }

    /// `true` while the ticket id sits in its kind's queue.
    fn ticket_queued(&self, id: u64, kind: ResourceKind) -> bool {
        lock(&self.inner).queues[kind.slot()]
            .iter()
            .any(|w| w.id == id)
    }

    // ------------------------------------------------------------------
    // Model-binding & release-before-mutate gate
    // (TASK-model-mutation-release-gate).
    // ------------------------------------------------------------------

    /// Acquire `demand` for `kind` and immediately bind the lease to
    /// `model_slug`: while the lease lives, the model's mutation gate is
    /// closed (see [`Ledger::ensure_model_unleased`]). The binding is
    /// released automatically on `Lease::drop`.
    pub fn try_acquire_for_model(
        &self,
        kind: ResourceKind,
        demand: Demand,
        model_slug: impl Into<String>,
    ) -> Result<Lease<'_>, AcquireError> {
        let slug = model_slug.into();
        let mut inner = lock(&self.inner);
        self.try_acquire_locked(&mut inner, kind, DeviceDemand::from(demand), Some(&slug))
    }

    /// Number of live leases bound to `slug` ([`Lease::bind_model`]).
    #[must_use]
    pub fn active_leases_for_model(&self, slug: &str) -> usize {
        lock(&self.inner)
            .model_leases
            .get(slug)
            .copied()
            .unwrap_or(0)
    }

    /// Release-before-mutate gate: `Ok(())` when NO live lease covers
    /// `slug`, [`ModelBusyError`] (naming the slug and the live lease
    /// count) otherwise. Callers must fail closed — check BEFORE any file
    /// on disk is touched or any catalog snapshot is mutated.
    pub fn ensure_model_unleased(&self, slug: &str) -> Result<(), ModelBusyError> {
        let active = self.active_leases_for_model(slug);
        if active == 0 {
            Ok(())
        } else {
            Err(ModelBusyError {
                model_slug: slug.to_owned(),
                active_leases: active,
            })
        }
    }

    // ------------------------------------------------------------------
    // Idle-TTL / shutdown hooks (`/free`-style sweeps, process stop).
    // ------------------------------------------------------------------

    /// Expire every queued ticket whose TTL passed, across all kinds (the
    /// sweep hook for the swap reaper / a `/free`-style endpoint). Returns
    /// the number evicted; each counts in
    /// `honkbox_ledger_queue_evictions_total`.
    pub fn sweep_expired(&self) -> usize {
        let mut inner = lock(&self.inner);
        let now = Instant::now();
        let mut evicted = 0;
        for slot in 0..inner.queues.len() {
            let ttl = inner.config.kinds[slot].ttl;
            if ttl.is_zero() {
                continue;
            }
            let (gone, depth) = {
                let queue = &mut inner.queues[slot];
                let before = queue.len();
                queue.retain(|w| now.duration_since(w.enqueued_at) < ttl);
                (before - queue.len(), queue.len())
            };
            if gone > 0 {
                let gone64 = u64::try_from(gone).unwrap_or(u64::MAX);
                inner.counters.evictions[slot] += gone64;
                inner.counters.queue_depth[slot] = u64::try_from(depth).unwrap_or(u64::MAX);
                evicted += gone;
            }
        }
        evicted
    }

    /// Cancel every queued ticket (the process-stop hook): waiters observe
    /// [`PollOutcome::Cancelled`] instead of hanging on a dying process.
    /// Returns the number cancelled.
    pub fn cancel_all(&self) -> usize {
        let mut inner = lock(&self.inner);
        let mut cancelled = 0;
        for slot in 0..inner.queues.len() {
            cancelled += inner.queues[slot].len();
            inner.queues[slot].clear();
            inner.counters.queue_depth[slot] = 0;
        }
        cancelled
    }

    /// Idle duration for `kind`: `Some(elapsed)` since the kind's last
    /// lease was released while no lease is held (the `/free`-style readout
    /// for an idle-TTL unload decision), `None` while the kind is running
    /// (or never ran — there is nothing idle to unload yet).
    #[must_use]
    pub fn idle_for(&self, kind: ResourceKind) -> Option<Duration> {
        let inner = lock(&self.inner);
        if inner.counters.running[kind.slot()] > 0 {
            return None;
        }
        inner.last_release[kind.slot()].map(|at| at.elapsed())
    }

    /// Counter snapshot for one kind.
    #[must_use]
    pub fn stats(&self, kind: ResourceKind) -> KindStats {
        let inner = lock(&self.inner);
        let c = &inner.counters;
        let slot = kind.slot();
        KindStats {
            admissions: c.admissions[slot],
            rejections_busy: c.rejections_busy[slot],
            rejections_queue_full: c.rejections_queue_full[slot],
            rejections_capacity: c.rejections_capacity[slot],
            evictions: c.evictions[slot],
            oom_near_misses: c.oom_near_misses[slot],
            queue_depth: c.queue_depth[slot],
            running: c.running[slot],
            wait_total: Duration::from_nanos(c.wait_ns[slot]),
            wait_count: c.wait_count[slot],
            hold_total: Duration::from_nanos(c.hold_ns[slot]),
            hold_count: c.hold_count[slot],
        }
    }

    /// Read the current admission-facing configuration (`Ledger::configure`
    /// swaps it; serve startup installs the resolved `[ledger]` settings) —
    /// the values a capability document needs to report: shared slots, the
    /// queue TTL, and one row per kind's bounded queue length.
    #[must_use]
    pub fn admission_info(&self) -> LedgerAdmission {
        let inner = lock(&self.inner);
        LedgerAdmission {
            gpu_slots: inner.config.capacities.gpu_slots,
            queue_ttl: inner
                .config
                .kinds
                .first()
                .map_or(Duration::ZERO, |settings| settings.ttl),
            queue_caps: ResourceKind::ALL
                .iter()
                .map(|kind| (*kind, inner.config.kinds[kind.slot()].queue_cap))
                .collect(),
            devices: inner.devices.iter().map(|d| d.slot.name.clone()).collect(),
        }
    }

    /// Read the resource snapshot — configured capacities, committed
    /// totals, and per-kind committed rows — under one lock. Pure read:
    /// it acquires no lease, reorders nothing, and touches no counter.
    /// Committed values are sums of admission estimates, not measurements.
    #[must_use]
    pub fn resource_snapshot(&self) -> ResourceSnapshot {
        let inner = lock(&self.inner);
        ResourceSnapshot {
            capacities: inner.config.capacities,
            committed: inner.committed,
            per_kind: ResourceKind::ALL.map(|kind| {
                let slot = kind.slot();
                (
                    kind,
                    KindResourceSnapshot {
                        committed: inner.committed_by_kind[slot],
                        queue_depth: inner.counters.queue_depth[slot],
                        running: inner.counters.running[slot],
                    },
                )
            }),
        }
    }

    /// Render the ledger's Prometheus text fragment (version 0.0.4): the
    /// fixed 10-kind grids for gauges/counters plus queue-wait and lease-hold
    /// summaries. Labels are the closed kind vocabulary and three fixed
    /// rejection reasons — never user data (asserted by the
    /// `metrics_labels_contain_no_user_data` test). Integer math only (the
    /// repo avoids float casts).
    #[must_use]
    pub fn exposition(&self) -> String {
        let inner = lock(&self.inner);
        let c = &inner.counters;
        let mut out = String::new();

        push_grid(
            &mut out,
            "honkbox_ledger_queue_depth",
            "Waiters currently queued per kind.",
            "gauge",
            &c.queue_depth,
        );
        push_grid(
            &mut out,
            "honkbox_ledger_running",
            "Leases currently held per kind.",
            "gauge",
            &c.running,
        );
        push_grid(
            &mut out,
            "honkbox_ledger_admissions_total",
            "Reservations granted per kind.",
            "counter",
            &c.admissions,
        );
        push_grid(
            &mut out,
            "honkbox_ledger_queue_evictions_total",
            "Queued waiters evicted past their TTL per kind.",
            "counter",
            &c.evictions,
        );
        push_grid(
            &mut out,
            "honkbox_ledger_oom_near_misses_total",
            "Admissions landing within the OOM headroom of the VRAM budget, per kind.",
            "counter",
            &c.oom_near_misses,
        );

        push_family(
            &mut out,
            "honkbox_ledger_rejections_total",
            "Rejected reservations per kind and reason (`busy` = fast-path capacity \
             miss, `queue_full` = bounded queue at cap, `capacity` = demand can never \
             fit).",
            "counter",
        );
        for kind in ResourceKind::ALL {
            let slot = kind.slot();
            let _ = writeln!(
                out,
                "honkbox_ledger_rejections_total{{kind=\"{}\",reason=\"busy\"}} {}",
                kind.label(),
                c.rejections_busy[slot]
            );
            let _ = writeln!(
                out,
                "honkbox_ledger_rejections_total{{kind=\"{}\",reason=\"queue_full\"}} {}",
                kind.label(),
                c.rejections_queue_full[slot]
            );
            let _ = writeln!(
                out,
                "honkbox_ledger_rejections_total{{kind=\"{}\",reason=\"capacity\"}} {}",
                kind.label(),
                c.rejections_capacity[slot]
            );
        }

        push_summary(
            &mut out,
            "honkbox_ledger_queue_wait_seconds",
            "Time queued waiters spent before admission, per kind.",
            &c.wait_ns,
            &c.wait_count,
        );
        push_summary(
            &mut out,
            "honkbox_ledger_lease_hold_seconds",
            "Lease hold time per kind.",
            &c.hold_ns,
            &c.hold_count,
        );
        out
    }
}

/// HELP + TYPE header lines for one metric family.
fn push_family(out: &mut String, name: &str, help: &str, kind: &str) {
    let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n");
}

/// Render one fixed 10-kind grid (one series per kind; unpopulated kinds
/// render `0`).
fn push_grid(out: &mut String, name: &str, help: &str, kind: &str, cells: &[u64; 10]) {
    push_family(out, name, help, kind);
    for (label, cell) in ResourceKind::ALL.iter().zip(cells.iter()) {
        let _ = writeln!(out, "{name}{{kind=\"{}\"}} {cell}", label.label());
    }
}

/// Render one per-kind summary (`_sum`/`_count`; integer nanosecond math,
/// 9 fractional digits like the server's histograms).
fn push_summary(out: &mut String, name: &str, help: &str, ns: &[u64; 10], count: &[u64; 10]) {
    push_family(out, name, help, "summary");
    for (kind, (total, n)) in ResourceKind::ALL.iter().zip(ns.iter().zip(count.iter())) {
        let _ = writeln!(
            out,
            "{name}_sum{{kind=\"{}\"}} {}.{:09}",
            kind.label(),
            total / 1_000_000_000,
            total % 1_000_000_000
        );
        let _ = writeln!(out, "{name}_count{{kind=\"{}\"}} {n}", kind.label());
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

/// Property-style hardening for the ledger contract. proptest was judged
/// too heavy for this deliberately dependency-free crate (its dev tree
/// pulls rand/rusty-fork/tempfile), so these tests drive randomized — but
/// SEEDED, hence reproducible — operation sequences through a tiny in-crate
/// LCG and assert the invariants after EVERY step against an independently
/// maintained mirror:
/// - committed demand never exceeds the configured capacities;
/// - gauges (`running`, `queue_depth`) and counters (`admissions`,
///   `wait_count`, `hold_count`) never drift from observable state;
/// - a cancelled/dropped/expired ticket never acquires (it polls
///   `Cancelled` forever and no admission is ever counted for it);
/// - a granted lease frees its demand exactly once, on either exit path
///   (explicit `release` or drop) — double release is impossible by
///   construction (`release` consumes), which the counter parity asserts;
/// - grants within a kind are strictly FIFO (a non-head waiter can never
///   grant before the head);
/// - the TTL sweep evicts EXACTLY the expired waiters — none missing, none
///   extra — and a still-fresh waiter keeps its queue slot.
#[cfg(test)]
#[path = "property_tests.rs"]
mod property_tests;

/// `Ledger::resource_snapshot` contract (TASK-ledger-resource-snapshot).
#[cfg(test)]
#[path = "resource_snapshot_tests.rs"]
mod resource_snapshot_tests;

/// Multi-GPU device-axis & affinity contract (`TASK-multi-gpu-device-axis`).
#[cfg(test)]
#[path = "device_tests.rs"]
mod device_tests;

mod audio_contention;

/// Configure-guard contract (R2-10): `configure`/`configure_devices` must
/// never replace the device inventory while a lease is live.
#[cfg(test)]
mod configure_guard_tests {
    use super::{DeviceId, DeviceSlot, Ledger, LedgerConfig, ResourceKind};

    /// A live lease pins the inventory: same device identities, slots,
    /// VRAM budgets, and committed/running accounting before and after,
    /// while the capacity knob is still applied (second slot wins).
    #[test]
    fn configure_with_live_lease_keeps_inventory_and_applies_knobs() {
        let ledger = Ledger::new();
        let lease = ledger.try_reserve().expect("lease on gpu:0");
        let before = ledger.devices();
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].committed_gpu_slots, 1);
        assert_eq!(before[0].running_leases, 1);

        let mut config = LedgerConfig::new();
        config.capacities.gpu_slots = 3;
        ledger.configure(config);

        assert_eq!(ledger.devices(), before, "inventory must survive");
        // The ledger-level knob was applied (committed 1 < 3, so the busy
        // flag clears), but the KEPT device still has its original single
        // slot, so a second reservation is refused at device admission —
        // the wider slot count arrives only with the post-lease rebuild.
        assert!(!ledger.is_busy());
        assert!(
            ledger.try_reserve().is_err(),
            "kept device still has one slot"
        );
        drop(lease);
    }

    /// Zero leases: configure rebuilds the default inventory from the new
    /// capacities exactly as before the guard.
    #[test]
    fn configure_without_leases_rebuilds_default_inventory() {
        let ledger = Ledger::new();
        let mut config = LedgerConfig::new();
        config.capacities.gpu_slots = 2;
        config.capacities.vram_bytes = 4096;
        ledger.configure(config);

        let devs = ledger.devices();
        assert_eq!(devs.len(), 1);
        assert_eq!(devs[0].id, DeviceId::new(0));
        assert_eq!(devs[0].name, "gpu:0");
        assert_eq!(devs[0].gpu_slots, 2);
        assert_eq!(devs[0].vram_bytes, 4096);
        assert_eq!(devs[0].committed_gpu_slots, 0);
        assert_eq!(devs[0].running_leases, 0);
    }

    /// A live lease blocks `configure_devices`: the old slots and their
    /// accounting are untouched (the capacities sum knob is skipped with
    /// them, per the doc contract).
    #[test]
    fn configure_devices_with_live_lease_keeps_old_slots() {
        let ledger = Ledger::new();
        let lease = ledger.try_reserve().expect("lease on gpu:0");
        let before = ledger.devices();
        assert_eq!(before[0].gpu_slots, 1);

        ledger.configure_devices(vec![DeviceSlot::with_capacity(
            DeviceId::new(5),
            "gpu:5",
            8,
            1 << 20,
        )]);
        assert_eq!(ledger.devices(), before, "inventory must survive");

        // Zero-lease path still installs the new inventory.
        drop(lease);
        ledger.configure_devices(vec![DeviceSlot::with_capacity(
            DeviceId::new(5),
            "gpu:5",
            8,
            1 << 20,
        )]);
        let devs = ledger.devices();
        assert_eq!(devs.len(), 1);
        assert_eq!(devs[0].id, DeviceId::new(5));
        assert_eq!(devs[0].name, "gpu:5");
        assert_eq!(devs[0].gpu_slots, 8);
        assert_eq!(devs[0].vram_bytes, 1 << 20);
        assert_eq!(devs[0].committed_gpu_slots, 0);
        assert_eq!(devs[0].running_leases, 0);
    }

    /// Empty replacement with a live lease is refused the same way: the
    /// default-inventory reset would equally clobber live accounting.
    #[test]
    fn configure_devices_empty_with_live_lease_keeps_inventory() {
        let ledger = Ledger::new();
        let lease = ledger.try_reserve().expect("lease on gpu:0");
        let before = ledger.devices();

        ledger.configure_devices(Vec::new());
        assert_eq!(ledger.devices(), before, "reset must be refused");
        drop(lease);
    }

    /// Zero leases: configure replaces even an explicitly installed
    /// multi-device inventory with the default inventory built from the new
    /// capacities (the stale-inventory skip is gone; re-install an explicit
    /// inventory with `configure_devices` afterwards).
    #[test]
    fn configure_without_leases_replaces_multi_device_inventory() {
        let ledger = Ledger::with_devices(
            LedgerConfig::new(),
            vec![DeviceSlot::single(0), DeviceSlot::single(1)],
        );
        assert_eq!(ledger.devices().len(), 2);

        let mut config = LedgerConfig::new();
        config.capacities.gpu_slots = 3;
        config.capacities.vram_bytes = 4096;
        ledger.configure(config);

        let devs = ledger.devices();
        assert_eq!(devs.len(), 1, "inventory must reflect the new config");
        assert_eq!(devs[0].id, DeviceId::new(0));
        assert_eq!(devs[0].name, "gpu:0");
        assert_eq!(devs[0].gpu_slots, 3);
        assert_eq!(devs[0].vram_bytes, 4096);
        assert_eq!(devs[0].committed_gpu_slots, 0);
        assert_eq!(devs[0].running_leases, 0);
    }

    /// A live lease pins the inventory even when it holds multiple devices:
    /// configure applies the capacity knob but leaves every device row
    /// (identities, slots, VRAM, committed/running accounting) untouched.
    #[test]
    fn configure_with_live_lease_keeps_multi_device_inventory() {
        let ledger = Ledger::with_devices(
            LedgerConfig::new(),
            vec![DeviceSlot::single(0), DeviceSlot::single(1)],
        );
        let lease = ledger
            .try_acquire(ResourceKind::Sd)
            .expect("lease on gpu:0");
        let before = ledger.devices();
        assert_eq!(before.len(), 2);

        let mut config = LedgerConfig::new();
        config.capacities.gpu_slots = 8;
        ledger.configure(config);

        assert_eq!(ledger.devices(), before, "inventory must survive");
        drop(lease);
    }

    /// Re-configuring with an identical configuration is a no-op for the
    /// inventory: the rebuilt default device list equals the old one and
    /// admission still works afterwards.
    #[test]
    fn configure_with_identical_config_is_harmless() {
        let ledger = Ledger::new();
        let before = ledger.devices();
        assert_eq!(before.len(), 1);

        ledger.configure(LedgerConfig::new());
        ledger.configure(LedgerConfig::new());
        assert_eq!(ledger.devices(), before, "identical config keeps the shape");

        let lease = ledger.try_acquire(ResourceKind::Sd).expect("still admits");
        assert_eq!(lease.device_id(), Some(DeviceId::new(0)));
    }
}
