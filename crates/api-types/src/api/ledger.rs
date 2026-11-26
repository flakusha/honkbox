//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Serialize, TS, ToSchema};

/// Configured resource ceilings (`LedgerResourceSnapshot::capacities`). A
/// `null` byte/thread budget means the ledger does not manage that
/// dimension (a `0` `[ledger]` budget) — never a fabricated zero budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ResourceAmounts {
    /// Shared GPU slots the ledger admits against.
    pub gpu_slots: u32,
    /// VRAM budget in bytes; `null` = unmanaged.
    pub vram_bytes: Option<u64>,
    /// RAM budget in bytes; `null` = unmanaged.
    pub ram_bytes: Option<u64>,
    /// CPU thread budget; `null` = unmanaged.
    pub cpu_threads: Option<u64>,
}

/// Resources committed to live leases right now. Every value is a concrete
/// sum of admission ESTIMATES — never a device measurement; `0` means no
/// lease currently claims that dimension.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct CommittedResources {
    /// GPU slots held by live leases.
    pub gpu_slots: u64,
    /// Estimated VRAM bytes pinned by live leases.
    pub vram_bytes: u64,
    /// Estimated RAM bytes pinned by live leases.
    pub ram_bytes: u64,
    /// CPU worker threads occupied by live leases.
    pub cpu_threads: u64,
}

/// One per-kind row of a [`LedgerResourceSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct LedgerKindResources {
    /// Fixed kind label (`sd`, `llm`, `ocr`, `embed`, `rag`, `comfy`,
    /// `blender`, `3d`, `training`) — the closed ledger vocabulary, never
    /// user data.
    pub kind: String,
    /// Estimated resources committed to this kind's live leases.
    pub committed: CommittedResources,
    /// Waiters currently queued for this kind.
    pub queue_depth: u64,
    /// Leases currently held for this kind.
    pub running: u64,
}

/// All-kind resource-ledger snapshot (`QueueSnapshot::resources`): the
/// configured ceilings against the committed totals, in aggregate and per
/// kind, read under one lock. Committed values are sums of admission
/// estimates, not measurements; actual VRAM/RSS measurement is separate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct LedgerResourceSnapshot {
    /// Configured ceilings.
    pub capacities: ResourceAmounts,
    /// Sum of every live lease's admission estimate.
    pub committed: CommittedResources,
    /// One row per kind, in the fixed ledger kind order.
    pub per_kind: Vec<LedgerKindResources>,
}
/// One queued job (ledger ticket) in a [`QueueSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct QueueJob {
    /// Public job id, when the ticket has one; absent for queued ledger
    /// tickets that have not been admitted yet.
    pub id: Option<String>,
    /// Job kind (for example `"chat"` or `"images"`).
    pub kind: String,
    /// Model slug the job runs against, when known.
    pub model: Option<String>,
    /// Current lifecycle state of the ticket.
    pub state: String,
    /// Zero-based position in the queue.
    pub position: usize,
    /// Time-to-live of the queued ticket in seconds.
    pub ttl_secs: u64,
}

/// Queue snapshot: the currently queued tickets plus the aggregate queue
/// depth and GPU slot count.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct QueueSnapshot {
    /// Queued tickets, in queue order.
    pub jobs: Vec<QueueJob>,
    /// Number of GPU slots the server has.
    pub gpu_slots: u64,
    /// Aggregate pending count from the ledger queue depth.
    pub queued: u64,
    /// Current queue wait bound in seconds.
    pub queue_wait_secs: u64,
    /// Resource-ledger snapshot (configured vs committed, aggregate and per
    /// kind); committed values are sums of admission estimates, not
    /// measurements.
    pub resources: LedgerResourceSnapshot,
}
