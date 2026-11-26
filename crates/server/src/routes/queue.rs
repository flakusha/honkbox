//! Read-only queue introspection (`GET /v1/queue`).
//!
//! The snapshot separates two kinds of work honestly:
//!
//! - running jobs come from the live [`crate::jobs_registry`] and carry their real
//!   registry ids, oldest first (the registry already sorts by registration
//!   order, so `position` is stable across reads);
//! - queued ledger tickets have NO public id — admission enqueues a private
//!   ticket, not a job — so they are reported only as the aggregate
//!   [`QueueSnapshot::queued`] depth. No ids are invented for them.
//!
//! Every route goes through the shared `admit_then_register` seam
//! (`routes/chat_prep.rs`): a lease is acquired BEFORE a registry entry is
//! created, so a job that is queued on a busy slot never appears in this
//! snapshot until it actually runs. The fields below are disjoint facts by
//! construction, enforced by `tests/admit_before_register.rs`.
//!
//! `resources` is the all-kind ledger snapshot (`resource_snapshot`:
//! configured capacities vs committed demand, aggregate and per kind, read
//! under one lock). Committed values are sums of admission ESTIMATES, never
//! device measurements — actual VRAM/RSS measurement stays with the model
//! loader, not here.
//!
//! Everything is read through the same sources `/v1/capabilities` reports
//! (the ledger's `admission_info` and `admission::queue_wait_secs`), and the
//! handler acquires nothing, reserves nothing, and reorders nothing.

use honkbox_api_types::{
    CommittedResources, LedgerKindResources, LedgerResourceSnapshot, QueueJob, QueueSnapshot,
    ResourceAmounts,
};
use honkbox_residency::ResourceKind;
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::openai_constraints::json_response;

/// `GET /v1/queue`: side-effect-free snapshot of the live running jobs, the
/// bounded admission queue's aggregate depth, and the resource ledger.'s
/// configured-vs-committed pressure.
#[utoipa::path(
    get,
    path = "/v1/queue",
    responses((status = 200, description = "Live queue snapshot", body = QueueSnapshot))
)]
pub(crate) async fn get_queue() -> Response {
    let ledger = honkbox_residency::global();
    // Same ledger snapshot capabilities uses for `queue.gpu_slots` and the
    // per-kind TTL; one read keeps all derived fields mutually consistent.
    let admission = ledger.admission_info();
    let ttl_secs = admission.queue_ttl.as_secs();
    // One lock: aggregate and per-kind rows always agree with each other.
    let snapshot = ledger.resource_snapshot();
    let resources = LedgerResourceSnapshot {
        capacities: ResourceAmounts {
            gpu_slots: snapshot.capacities.gpu_slots,
            vram_bytes: capacity_bytes(snapshot.capacities.vram_bytes),
            ram_bytes: capacity_bytes(snapshot.capacities.ram_bytes),
            cpu_threads: capacity_bytes(snapshot.capacities.cpu_threads),
        },
        committed: committed_resources(snapshot.committed),
        per_kind: snapshot
            .per_kind
            .iter()
            .map(|(kind, row)| LedgerKindResources {
                kind: kind.label().to_owned(),
                committed: committed_resources(row.committed),
                queue_depth: row.queue_depth,
                running: row.running,
            })
            .collect(),
    };

    let jobs: Vec<QueueJob> = crate::jobs_registry::global()
        .list()
        .into_iter()
        .enumerate()
        .map(|(position, info)| QueueJob {
            id: Some(info.id),
            kind: info.kind,
            model: info.model,
            state: "running".to_owned(),
            position,
            ttl_secs,
        })
        .collect();

    // Ledger waiters are id-less tickets: count them, never name them.
    let queued: u64 = ResourceKind::ALL
        .iter()
        .map(|kind| ledger.stats(*kind).queue_depth)
        .sum();

    json_response(
        StatusCode::OK,
        QueueSnapshot {
            jobs,
            gpu_slots: u64::from(admission.gpu_slots),
            queued,
            queue_wait_secs: crate::admission::queue_wait_secs(),
            resources,
        },
    )
}

/// Map a ledger capacity: `0` byte/thread budget = unmanaged (`null`),
/// never a fabricated zero budget.
fn capacity_bytes(budget: u64) -> Option<u64> {
    (budget > 0).then_some(budget)
}

/// Render the ledger's committed demand as wire totals (sums of
/// admission estimates, not measurements).
fn committed_resources(committed: honkbox_residency::Committed) -> CommittedResources {
    CommittedResources {
        gpu_slots: u64::from(committed.gpu_slots),
        vram_bytes: committed.vram_bytes,
        ram_bytes: committed.ram_bytes,
        cpu_threads: u64::from(committed.cpu_threads),
    }
}
