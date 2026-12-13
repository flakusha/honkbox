//! Per-kind admission adapter over the residency resource ledger (REQ-6
//! Option A, generalized by TASK-resource-ledger-bounded-queue): when a
//! kind's capacity is busy, ONE request per kind may wait up to
//! `[server] queue_wait_secs` in the ledger's bounded queue for that kind;
//! every further concurrent request gets the immediate 429 (`queue_full`),
//! and a waiter that exceeds its bound gets the 429 (`queue_timeout`) with
//! the shared `Retry-After` hint.
//!
//! Depth-1 policy on purpose (local-first, single GPU): a deep queue would
//! just move the 429 retry storm inside the server and turn UI time-outs
//! into silent multi-second waits. The direct `try_acquire` fast path is
//! preserved — idle capacity is never delayed by queue machinery, and a
//! fresh fast-path arrival CAN win against a queued waiter's wake-up
//! (ordering is best-effort at depth 1, not a promised FIFO). Within one
//! kind the ledger grants strictly FIFO.
//!
//! The 429-vs-503 line (TASK decision): 429 covers every TRANSIENT
//! admission rejection (slot busy with queueing disabled, bounded queue
//! full, queue TTL timeout) — the pre-ledger contract, byte-identical. 503
//! covers the new hard-capacity case where a job's configured demand can
//! never fit the configured capacities (e.g. a VRAM estimate above the
//! budget) — no queue wait can ever grant it, so it is a service-shape
//! error, not a rate-limit. The bounded-queue rejections keep the shared
//! middleware `Retry-After: 1` (the ledger's own hint is one full wait
//! window and would regress the pinned `Retry-After: 1` contract).
//!
//! The wait bound is process config ([`configure`], called from `serve`
//! with the resolved `[server] queue_wait_secs`); the static default is
//! ZERO = queueing disabled (immediate `no_wait` 429, the pre-REQ-6
//! behavior), so tests and CLI paths keep the old semantics unless they opt
//! in. The same bound is installed as the ledger queue TTL, so the ledger's
//! eviction clock and this 429's "gave up waiting after Xs" agree.

use std::sync::{LazyLock, RwLock};
use std::time::{Duration, Instant};

use salvo::http::{HeaderValue, StatusCode};
use tokio::sync::Notify;

use crate::config::MAX_QUEUE_WAIT;
use crate::jobs::{AdmissionOutcome, JobPhase};
use crate::metrics::{self, BusyReason};
use honkbox_residency::{
    AcquireError, Demand, DeviceDemand, DeviceId, EnqueueError, PollOutcome, ResourceKind,
};

/// Resolved `[server] queue_wait_secs`; `Duration::ZERO` disables queueing.
static QUEUE_WAIT: LazyLock<RwLock<Duration>> = LazyLock::new(|| RwLock::new(Duration::ZERO));

/// Woken (`notify_waiters`) whenever a `GpuLease` frees capacity — one
/// shared notifier for every kind (each waiter re-checks its own ledger
/// ticket, so a wrong-kind wake costs one poll, never correctness).
static LEDGER_NOTIFY: LazyLock<Notify> = LazyLock::new(Notify::new);

/// Serializes every cfg(test) suite in this crate that reconfigures or
/// leases the process-wide residency ledger (`residency::global()`):
/// `Ledger::configure` swaps capacities for the WHOLE process, so a
/// sibling test holding a lease or enqueueing a ticket during another
/// suite's reconfiguration observes the wrong capacities (seen as
/// `queued` collapsing to 0 in `admit_before_register`). Integration
/// test binaries that include this module take the same lock through
/// their own `mod admission`. Lock order: acquire `TEST_LEDGER_LOCK`
/// before any lease/slot wait; the `admit_before_register` binary takes
/// its `SLOT_LOCK` FIRST and this lock SECOND, and no holder takes the
/// two in the opposite order.
#[cfg(test)]
pub(crate) static TEST_LEDGER_LOCK: LazyLock<std::sync::Mutex<()>> =
    LazyLock::new(|| std::sync::Mutex::new(()));

/// Install the resolved `[server] queue_wait_secs` (called once at serve
/// startup; `Duration::ZERO` keeps the immediate-429 behavior).
pub(crate) fn configure(wait: Duration) {
    *QUEUE_WAIT
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = wait;
}

/// The configured wait bound (test + message introspection).
fn queue_wait() -> Duration {
    *QUEUE_WAIT
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The configured wait bound in whole seconds — the single source the
/// capability advertisement reports (`GET /v1/capabilities`
/// `queue.queue_wait_secs`); no duplicated constant.
pub(crate) fn queue_wait_secs() -> u64 {
    queue_wait().as_secs()
}

/// The `Retry-After` hint (seconds) the server's 429 responses carry — the
/// shared middleware and the capability advertisement both read THIS, so
/// the header and the document can never disagree.
pub(crate) const RETRY_AFTER_HINT_SECS: u64 = 1;

/// Backstop re-poll interval while waiting for a lease-drop notification:
/// even if a wake is lost at an iteration boundary, the cost is one short
/// sleep instead of the whole wait bound. The deadline check still bounds
/// the total wait.
const NOTIFY_BACKSTOP: Duration = Duration::from_millis(100);

/// The header value built from [`RETRY_AFTER_HINT_SECS`].
pub(crate) fn retry_after_header_value() -> HeaderValue {
    HeaderValue::from_str(&RETRY_AFTER_HINT_SECS.to_string())
        .unwrap_or_else(|_| HeaderValue::from_static("1"))
}

/// Reserve capacity for `kind` using its configured static demand. Existing
/// callers keep the exact pre-demand behavior; see [`acquire_with_demand`].
pub(crate) async fn acquire(kind: ResourceKind) -> Result<GpuLease, (StatusCode, String)> {
    acquire_inner(kind, None).await.map(|(lease, _)| lease)
}

/// Demand-bearing admission for command stages. The exact `Demand` is used
/// on the fast path and carried by the queued waiter through to the grant —
/// no default substitution, no silent GPU fallback. A never-fitting demand
/// maps to the 503 hard-capacity contract; transient contention keeps the
/// existing bounded-queue/429 policy. A lease is returned only on grant
/// (released exactly once by [`GpuLease::drop`]); every rejection path has no
/// lease, and an abandoned ticket cancels its queue slot on drop.
#[allow(dead_code)] // convenience wrapper for callers that ignore AdmissionOutcome
pub(crate) async fn acquire_with_demand(
    kind: ResourceKind,
    demand: Demand,
) -> Result<GpuLease, (StatusCode, String)> {
    acquire_inner(kind, Some(DeviceDemand::from(demand)))
        .await
        .map(|(lease, _)| lease)
}

/// Demand-bearing admission returning both the RAII lease and the exact
/// [`AdmissionOutcome`] (`AcquiredFast` or `AcquiredAfterQueue`) for stage
/// records.
pub(crate) async fn acquire_with_demand_outcome(
    kind: ResourceKind,
    demand: Demand,
) -> Result<(GpuLease, AdmissionOutcome), (StatusCode, String)> {
    acquire_inner(kind, Some(DeviceDemand::from(demand))).await
}

/// Shared implementation. `None` keeps the kind-only wrappers byte-identical
/// for existing callers; `Some` routes both the fast path and the queue
/// through the device/demand-bearing ledger API.
async fn acquire_inner(
    kind: ResourceKind,
    demand: Option<DeviceDemand>,
) -> Result<(GpuLease, AdmissionOutcome), (StatusCode, String)> {
    let ledger = honkbox_residency::global();
    let try_acquire = || match demand {
        Some(demand) => ledger.try_acquire_on(kind, demand),
        None => ledger.try_acquire(kind),
    };
    // Fast path first, always: idle capacity never waits behind machinery.
    match try_acquire() {
        Ok(lease) => {
            let outcome = AdmissionOutcome::AcquiredFast;
            return Ok((acquired(outcome, lease), outcome));
        }
        Err(AcquireError::Oversized { what }) => {
            return Err(hard_rejection(
                AdmissionOutcome::RejectedOversized,
                kind,
                what,
            ));
        }
        Err(AcquireError::Busy) => {}
    }
    let wait = queue_wait();
    if wait.is_zero() {
        // Queue disabled: the legacy immediate rejection (REQ-6 Option B).
        return Err(busy_rejection(AdmissionOutcome::RejectedNoWait));
    }
    // Claim a place in the kind's bounded queue; overflow is the 429
    // `queue_full` contract (the ledger counted the rejection).
    let enqueue = || match demand {
        Some(demand) => ledger.enqueue_on(kind, demand),
        None => ledger.enqueue(kind),
    };
    let ticket = match enqueue() {
        Ok(ticket) => ticket,
        Err(EnqueueError::QueueFull { .. }) => {
            return Err(busy_rejection(AdmissionOutcome::RejectedQueueFull));
        }
        Err(EnqueueError::Oversized { what }) => {
            return Err(hard_rejection(
                AdmissionOutcome::RejectedOversized,
                kind,
                what,
            ));
        }
    };
    let deadline = Instant::now() + wait.min(MAX_QUEUE_WAIT);
    loop {
        // Create + pin the notification BEFORE polling the ticket:
        // `notify_waiters` captures a `Notified` from its creation onward,
        // so a lease dropped between the poll and the select below wakes
        // this waiter instead of costing the whole wait bound (I7).
        let notified = LEDGER_NOTIFY.notified();
        tokio::pin!(notified);
        // Poll first: the ledger owns the TTL, so an expired ticket is
        // counted as a ledger eviction AND returns the queue_timeout 429.
        match ticket.poll() {
            PollOutcome::Granted(lease) => {
                let outcome = AdmissionOutcome::AcquiredAfterQueue;
                return Ok((acquired(outcome, lease), outcome));
            }
            PollOutcome::Expired => return Err(busy_rejection(AdmissionOutcome::RejectedTimeout)),
            PollOutcome::Cancelled => {
                return Err(busy_rejection(AdmissionOutcome::CancelledQueued));
            }
            PollOutcome::Waiting => {}
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(busy_rejection(AdmissionOutcome::RejectedTimeout));
        }
        // Short backstop: a missed notify is retried in milliseconds, while
        // the deadline above keeps the overall wait bounded.
        tokio::select! {
            () = &mut notified => {}
            () = tokio::time::sleep(NOTIFY_BACKSTOP.min(deadline - now)) => {}
        }
    }
}

/// Classify a granted admission once, then hand back the lease unchanged.
fn acquired(outcome: AdmissionOutcome, lease: honkbox_residency::Lease<'static>) -> GpuLease {
    debug_assert_eq!(outcome.status(), None);
    debug_assert_eq!(outcome.job_phase(), JobPhase::Admitted);
    GpuLease::held(lease)
}

/// Map a busy outcome onto the 429 contract: metric reason recorded, error
/// message naming what happened (the legacy wording for `no_wait` so the
/// disabled-queue path stays byte-identical with the pre-REQ-6 behavior).
fn busy_rejection(outcome: AdmissionOutcome) -> (StatusCode, String) {
    let reason = match outcome {
        AdmissionOutcome::RejectedNoWait => BusyReason::NoWait,
        AdmissionOutcome::RejectedQueueFull => BusyReason::QueueFull,
        AdmissionOutcome::RejectedTimeout | AdmissionOutcome::CancelledQueued => {
            BusyReason::QueueTimeout
        }
        other => unreachable!("non-busy admission outcome {other:?}"),
    };
    debug_assert_eq!(outcome.status(), Some(429));
    debug_assert_eq!(outcome.job_phase(), JobPhase::Rejected);
    metrics::note_gpu_slot_busy(reason);
    let message = match outcome {
        AdmissionOutcome::RejectedNoWait => honkbox_residency::Busy.to_string(),
        AdmissionOutcome::RejectedQueueFull => {
            "gpu slot busy: another job is running and the admission queue is full; retry later"
                .to_owned()
        }
        AdmissionOutcome::RejectedTimeout | AdmissionOutcome::CancelledQueued => format!(
            "gpu slot busy: another job is running; gave up waiting after {}s",
            queue_wait().as_secs_f64()
        ),
        other => unreachable!("non-busy admission outcome {other:?}"),
    };
    (StatusCode::TOO_MANY_REQUESTS, message)
}

/// Map a never-fitting demand onto the hard-capacity contract: 503 (the
/// ledger counted the rejection; this is a config/size error, not a
/// rate-limit — see the module docs for the 429-vs-503 line).
fn hard_rejection(
    outcome: AdmissionOutcome,
    kind: ResourceKind,
    what: &str,
) -> (StatusCode, String) {
    debug_assert_eq!(outcome, AdmissionOutcome::RejectedOversized);
    debug_assert_eq!(outcome.status(), Some(503));
    debug_assert_eq!(outcome.job_phase(), JobPhase::Rejected);
    (
        StatusCode::SERVICE_UNAVAILABLE,
        format!(
            "resource demand for {kind} jobs exceeds the configured capacity ({what}); \
             no admission queue can ever grant it"
        ),
    )
}

/// A held GPU lease that pokes the queue when capacity actually frees — on
/// EVERY drop path (normal handler end, the stream workers' early
/// `free_gpu_lease`, error returns), so a queued waiter wakes promptly
/// instead of at its deadline. Dropping the inner lease releases the ledger
/// demand (its own `Drop`); the notify fires AFTER the release so the woken
/// waiter's poll sees free capacity.
#[derive(Debug)]
pub(crate) struct GpuLease {
    inner: Option<honkbox_residency::Lease<'static>>,
}

impl GpuLease {
    fn held(lease: honkbox_residency::Lease<'static>) -> Self {
        Self { inner: Some(lease) }
    }

    /// Device id selected by the residency ledger for this lease (`None` for
    /// CPU-only leases).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn device_id(&self) -> Option<DeviceId> {
        self.inner
            .as_ref()
            .and_then(honkbox_residency::Lease::device_id)
    }

    /// Device label selected by the residency ledger (e.g. `"gpu:0"`), `None`
    /// for CPU-only leases.
    #[must_use]
    pub(crate) fn device_name(&self) -> Option<&str> {
        self.inner
            .as_ref()
            .and_then(honkbox_residency::Lease::device_name)
    }
}

impl Drop for GpuLease {
    fn drop(&mut self) {
        if self.inner.take().is_some() {
            LEDGER_NOTIFY.notify_waiters();
        }
    }
}

#[cfg(test)]
#[path = "admission/tests.rs"]
mod tests;

#[cfg(test)]
mod demand_admission_tests {
    use super::*;

    // The guard is deliberately held across the acquire await: the lock is
    // the point (no sibling configure() may change capacities while the
    // demand is classified), so the await-holding-lock lint is suppressed.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn never_fitting_demand_maps_to_503_before_any_lease() {
        // The shared test-ledger lock keeps sibling configure() calls away
        // (with widened sibling capacities this demand would fit and
        // acquire, breaking the expected 503).
        let _ledger = TEST_LEDGER_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let demand = Demand {
            gpu_slots: 2,
            ..Demand::default()
        };
        let (status, message) = acquire_with_demand(ResourceKind::Cpu, demand)
            .await
            .expect_err("oversized demand is refused before admission");
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(message.contains("gpu slots"), "{message}");
    }
}
