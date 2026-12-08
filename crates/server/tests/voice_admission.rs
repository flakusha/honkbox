//! `TASK-voice-pipeline-admission`: one admission decision acquires the
//! STT + LLM + TTS demand before the first audio frame; never-fitting
//! demand is a named 503; transient contention waits in the bounded
//! queues and ends in a bounded 429; every terminal path releases exactly
//! the acquired demand; the idle hold is visible in the memory readout.
//! Every test owns its ledger — no process-global slot, model, GPU, or
//! fixed port.

#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/artifacts.rs"]
mod artifacts;
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/container.rs"]
mod container;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/job_journal.rs"]
mod job_journal;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[path = "../src/routes.rs"]
mod routes;
#[allow(dead_code)]
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[allow(dead_code)]
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

use std::sync::LazyLock;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use honkbox_residency::{Capacities, Committed, Demand, Ledger, LedgerConfig, ResourceKind};
use routes::voice_admission::{
    AdmissionRefusal, DEFAULT_IDLE_HOLD, VoiceProfile, acquire_voice, voice_holds,
};

/// The voice-hold readout is process-wide (like the job registry); tests
/// that assert on it serialize so a sibling lease never flips the answer.
static SERIAL: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn profile(queue_wait: Duration) -> VoiceProfile {
    VoiceProfile {
        queue_wait,
        ..VoiceProfile::DEFAULT
    }
}

fn gpu_slots(slots: u32) -> Demand {
    Demand {
        gpu_slots: slots,
        ..Demand::default()
    }
}

fn running(ledger: &Ledger, kind: ResourceKind) -> u64 {
    ledger
        .resource_snapshot()
        .per_kind
        .iter()
        .find(|(candidate, _)| *candidate == kind)
        .map_or(0, |(_, row)| row.running)
}

#[test]
fn one_decision_acquires_the_whole_triple_before_any_frame() {
    let _serial = serial();
    let ledger = Ledger::new();
    let cancelled = AtomicBool::new(false);
    let lease = acquire_voice(&ledger, profile(Duration::ZERO), &cancelled).expect("admitted");
    assert_eq!(
        lease.held_kinds(),
        vec![ResourceKind::Rag, ResourceKind::Llm, ResourceKind::Rag]
    );
    assert_eq!(lease.idle_hold(), DEFAULT_IDLE_HOLD);
    assert_eq!(running(&ledger, ResourceKind::Llm), 1);
    assert_eq!(running(&ledger, ResourceKind::Rag), 2);
    assert_eq!(ledger.resource_snapshot().committed.gpu_slots, 1);
    lease.release();
    let snapshot = ledger.resource_snapshot();
    assert_eq!(snapshot.committed, Committed::default());
    assert_eq!(
        snapshot
            .per_kind
            .iter()
            .map(|(_, row)| row.running)
            .sum::<u64>(),
        0
    );
    assert!(
        voice_holds().is_empty(),
        "the memory row left with the lease"
    );
}

#[test]
fn never_fitting_demand_is_a_named_503_and_holds_nothing() {
    let ledger = Ledger::new();
    let cancelled = AtomicBool::new(false);
    let oversized = VoiceProfile {
        stt: gpu_slots(2),
        ..VoiceProfile::DEFAULT
    };
    let refusal = acquire_voice(&ledger, oversized, &cancelled).expect_err("never fits");
    assert_eq!(
        refusal,
        AdmissionRefusal::NeverFits {
            member: Some("rag"),
            what: "gpu slots"
        }
    );
    assert_eq!(refusal.status(), 503);
    assert_eq!(refusal.reason(), "voice_demand_never_fits");
    assert!(refusal.message().contains("gpu slots"));
    assert_eq!(refusal.retry_after(), None);
    // The summed demand can also overshoot while each member fits alone.
    let summed = VoiceProfile {
        stt: gpu_slots(1),
        llm: gpu_slots(1),
        ..VoiceProfile::DEFAULT
    };
    let refusal = acquire_voice(&ledger, summed, &cancelled).expect_err("never fits");
    assert_eq!(
        refusal,
        AdmissionRefusal::NeverFits {
            member: None,
            what: "gpu slots"
        }
    );
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());
    // Both refusals are charged to the first member's kind (the joint row).
    assert_eq!(ledger.stats(ResourceKind::Rag).rejections_capacity, 2);
}

#[test]
fn contention_with_no_wait_is_a_bounded_429_that_queues_nothing() {
    let ledger = Ledger::new();
    let other = ledger.try_acquire(ResourceKind::Llm).expect("slot free");
    let cancelled = AtomicBool::new(false);
    let refusal = acquire_voice(&ledger, profile(Duration::ZERO), &cancelled).expect_err("busy");
    assert_eq!(
        refusal,
        AdmissionRefusal::Contention {
            retry_after: Duration::ZERO
        }
    );
    assert_eq!(refusal.status(), 429);
    assert_eq!(refusal.reason(), "voice_admission_busy");
    assert!(refusal.message().contains("gave up waiting after 0s"));
    // Nothing of the voice turn is held or queued afterwards.
    let snapshot = ledger.resource_snapshot();
    assert_eq!(snapshot.committed.gpu_slots, 1, "only the other job's slot");
    assert_eq!(running(&ledger, ResourceKind::Rag), 0);
    assert!(
        snapshot
            .per_kind
            .iter()
            .all(|(_, row)| row.queue_depth == 0)
    );
    drop(other);
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());
}

#[test]
fn queued_turn_is_granted_once_the_slot_frees_within_the_bound() {
    let _serial = serial();
    let ledger = Ledger::new();
    let other = ledger.try_acquire(ResourceKind::Llm).expect("slot free");
    let cancelled = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let releaser = scope.spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            drop(other);
        });
        let lease = acquire_voice(&ledger, profile(Duration::from_secs(5)), &cancelled)
            .expect("granted after the wait");
        releaser.join().expect("releaser");
        assert_eq!(lease.held_kinds().len(), 3);
        assert_eq!(ledger.resource_snapshot().committed.gpu_slots, 1);
        // Dropping without `release` (a failing stage unwinding) frees exactly.
        drop(lease);
    });
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());
    assert_eq!(voice_holds().len(), 0);
}

#[test]
fn expired_waiter_and_closed_stream_release_everything() {
    // A tight queue TTL: the LLM ticket expires long before the wait bound.
    let mut ledger_config = LedgerConfig::new();
    ledger_config.kind_mut(ResourceKind::Llm).ttl = Duration::from_millis(20);
    let ledger = Ledger::with_config(ledger_config);
    let _other = ledger.try_acquire(ResourceKind::Llm).expect("slot free");
    let cancelled = AtomicBool::new(false);
    let refusal = acquire_voice(&ledger, profile(Duration::from_secs(5)), &cancelled)
        .expect_err("the waiter expires");
    assert_eq!(refusal.status(), 429);
    assert_eq!(ledger.stats(ResourceKind::Llm).evictions, 1);
    assert!(
        ledger
            .resource_snapshot()
            .per_kind
            .iter()
            .all(|(_, row)| row.queue_depth == 0)
    );

    // The stream closes while queued: the turn is cancelled, nothing held.
    let cancelled = AtomicBool::new(true);
    let refusal =
        acquire_voice(&ledger, profile(Duration::from_secs(5)), &cancelled).expect_err("cancelled");
    assert_eq!(refusal, AdmissionRefusal::Cancelled);
    let snapshot = ledger.resource_snapshot();
    assert_eq!(snapshot.committed.gpu_slots, 1, "only the other job's slot");
    assert!(
        snapshot
            .per_kind
            .iter()
            .all(|(_, row)| row.queue_depth == 0 && row.running <= 1)
    );
}

#[test]
fn idle_hold_window_and_memory_row_are_published() {
    let _serial = serial();
    let ledger = Ledger::new();
    let cancelled = AtomicBool::new(false);
    let lease = acquire_voice(&ledger, VoiceProfile::DEFAULT, &cancelled).expect("admitted");
    let rows: Vec<_> = voice_holds()
        .into_iter()
        .filter(|row| row.kinds == ["rag", "llm", "rag"] && row.idle_hold_secs == 60)
        .collect();
    assert_eq!(rows.len(), 1, "one row per live voice turn");
    let idle_hold = lease.idle_hold();
    assert!(!lease.idle_expired(Instant::now()));
    let expired_at = Instant::now()
        .checked_sub(idle_hold + Duration::from_secs(1))
        .expect("idle hold fits in the monotonic clock");
    assert!(lease.idle_expired(expired_at));
    drop(lease);
    assert_eq!(voice_holds().len(), 0);
}

#[test]
fn budgeted_slots_admit_the_triple_as_often_as_they_fit() {
    let capacities = Capacities {
        gpu_slots: 2,
        ..Capacities::default()
    };
    let ledger = Ledger::with_config(LedgerConfig {
        capacities,
        ..LedgerConfig::new()
    });
    let cancelled = AtomicBool::new(false);
    let first = acquire_voice(&ledger, VoiceProfile::DEFAULT, &cancelled).expect("first");
    let second = acquire_voice(&ledger, VoiceProfile::DEFAULT, &cancelled).expect("second");
    assert_eq!(ledger.resource_snapshot().committed.gpu_slots, 2);
    let refusal = acquire_voice(&ledger, profile(Duration::ZERO), &cancelled).expect_err("full");
    assert_eq!(refusal.status(), 429);
    drop((first, second));
    assert_eq!(ledger.resource_snapshot().committed.gpu_slots, 0);
}
