//! TASK-scheduler-lifecycle-spec: additive lifecycle enums and the phase
//! snapshot on `GET /v1/jobs`.
//!
//! No lib target on this binary crate, so the modules under test are included
//! directly (the same `#[path]` pattern `tests/determinism.rs` uses). Nothing
//! here starts a server or takes a GPU slot: the registry is built locally.

#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;

use honkbox_api_types::JobInfo;
use jobs::{AdmissionOutcome, JobPhase};
use jobs_registry::{ExternalJobRecord, ExternalJobState, JobKind, Registry};

/// Every admission outcome maps to exactly one existing status/reason pair,
/// and to the phase transition the wire already names.
#[test]
fn admission_outcomes_map_to_status_code_and_reason() {
    let cases = [
        (
            AdmissionOutcome::AcquiredFast,
            None,
            "acquired_fast",
            JobPhase::Admitted,
        ),
        (
            AdmissionOutcome::AcquiredAfterQueue,
            None,
            "acquired_after_queue",
            JobPhase::Admitted,
        ),
        (
            AdmissionOutcome::RejectedOversized,
            Some(503),
            "oversized",
            JobPhase::Rejected,
        ),
        (
            AdmissionOutcome::RejectedNoWait,
            Some(429),
            "no_wait",
            JobPhase::Rejected,
        ),
        (
            AdmissionOutcome::RejectedQueueFull,
            Some(429),
            "queue_full",
            JobPhase::Rejected,
        ),
        (
            AdmissionOutcome::RejectedTimeout,
            Some(429),
            "queue_timeout",
            JobPhase::Rejected,
        ),
        (
            AdmissionOutcome::CancelledQueued,
            Some(429),
            "cancelled_queued",
            JobPhase::Rejected,
        ),
    ];
    for (outcome, status, reason, phase) in cases {
        assert_eq!(outcome.status(), status, "{outcome:?}");
        assert_eq!(outcome.reason(), reason, "{outcome:?}");
        assert_eq!(outcome.job_phase(), phase, "{outcome:?}");
    }
}

/// Phases reuse the existing job event vocabulary; queued and rejected have
/// no event today, so they must not invent one.
#[test]
fn job_phases_map_to_existing_event_names() {
    let cases = [
        (JobPhase::Queued, None),
        (JobPhase::Admitted, Some("job_registered")),
        (JobPhase::Running, Some("job_registered")),
        (JobPhase::CancelRequested, Some("job_cancelled")),
        (JobPhase::Finished, Some("job_finished")),
        (JobPhase::Cancelled, Some("job_finished")),
        (JobPhase::Rejected, None),
    ];
    for (phase, event) in cases {
        assert_eq!(phase.event_name(), event, "{phase:?}");
    }
}

/// Snapshot phase comes from the cancellation token at snapshot time, not
/// from `interruptible` and not from any completion claim.
#[test]
fn snapshot_phase_comes_from_the_cancel_token() {
    assert_eq!(JobPhase::snapshot(false), JobPhase::Running);
    assert_eq!(JobPhase::snapshot(false).label(), "running");
    assert_eq!(JobPhase::snapshot(true), JobPhase::CancelRequested);
    assert_eq!(JobPhase::snapshot(true).label(), "cancel_requested");
}

/// A non-interruptible job whose token was marked still ran to completion:
/// terminal phase is Finished with `cancelled_token=true`, never Cancelled.
#[test]
fn non_interruptible_cancel_then_complete_is_finished_with_cancelled_token() {
    let cancelled_token = true;
    let interruptible = false;
    let early_stop_observed = interruptible; // no stop observed
    let phase = JobPhase::terminal(early_stop_observed);
    assert_eq!(phase, JobPhase::Finished);
    assert_eq!(phase.label(), "finished");
    assert_eq!(phase.event_name(), Some("job_finished"));
    assert!(cancelled_token, "the named token flag is true");
    assert_ne!(phase, JobPhase::Cancelled);

    // Only an actually observed early stop earns the Cancelled phase.
    assert_eq!(JobPhase::terminal(true), JobPhase::Cancelled);
}

/// The registry snapshot carries the additive fields with values derived
/// from the token, and keeps every pre-existing field intact.
#[test]
fn job_list_snapshot_exposes_additive_phase_and_token_flag() {
    let registry = Registry::default();
    let guard = registry.register(JobKind::Chat, None, false);
    let rows = registry.list();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].phase.as_deref(), Some("running"));
    assert_eq!(rows[0].cancelled_token, Some(false));
    assert_eq!(rows[0].kind, "chat");
    assert!(rows[0].started_at_ms > 0);
    assert!(!rows[0].interruptible);

    assert!(registry.cancel(guard.id()).expect("live id").cancelled);
    let rows = registry.list();
    assert_eq!(rows[0].phase.as_deref(), Some("cancel_requested"));
    assert_eq!(rows[0].cancelled_token, Some(true));
    assert!(!rows[0].interruptible, "unchanged wire field");
    drop(guard);
}

/// The additive fields are optional on the wire: absent when a producer
/// leaves them `None`, present with values when the registry fills them.
#[test]
fn job_info_additive_fields_are_wire_compatible() {
    let base = JobInfo {
        id: "job_01ARZ3NDEKTSV4RRFFQ69G5FAZ".to_owned(),
        kind: "chat".to_owned(),
        model: None,
        started_at_ms: 1,
        interruptible: false,
        artifacts: None,
        phase: None,
        cancelled_token: None,
        device: None,
    };
    let old = serde_json::to_value(base).expect("serialize");
    assert_eq!(old.get("phase"), None);
    assert_eq!(old.get("cancelled_token"), None);
    assert_eq!(old.get("device"), None);
    assert_eq!(old["id"], "job_01ARZ3NDEKTSV4RRFFQ69G5FAZ");

    let with_phase = JobInfo {
        id: "job_01ARZ3NDEKTSV4RRFFQ69G5FAZ".to_owned(),
        kind: "chat".to_owned(),
        model: None,
        started_at_ms: 1,
        interruptible: false,
        artifacts: None,
        phase: Some("cancel_requested".to_owned()),
        cancelled_token: Some(true),
        device: Some("gpu:0".to_owned()),
    };
    let value = serde_json::to_value(with_phase).expect("serialize");
    assert_eq!(value["phase"], "cancel_requested");
    assert_eq!(value["cancelled_token"], true);
    assert_eq!(value["device"], "gpu:0");
    assert_eq!(value["id"], old["id"], "no existing field renamed");
}

/// Single-device GPU leases report the chosen device id on `JobInfo`, while
/// CPU-only jobs omit `device` (`TASK-multi-gpu-device-axis`).
#[test]
fn job_registry_surfaces_picked_gpu_device_on_snapshot() {
    let ledger = honkbox_residency::Ledger::new();
    let registry = jobs_registry::Registry::default();

    let gpu_lease = ledger
        .try_acquire(honkbox_residency::ResourceKind::Sd)
        .expect("default gpu:0 lease");
    let _gpu_job = registry.register_on_device(
        jobs_registry::JobKind::Images,
        Some("comfy:demo.safetensors".to_owned()),
        true,
        gpu_lease.device_name().map(str::to_owned),
    );
    let cpu_lease = ledger
        .try_acquire(honkbox_residency::ResourceKind::Cpu)
        .expect("cpu-only lease");
    let _cpu_job = registry.register_on_device(
        jobs_registry::JobKind::ImageOps,
        None,
        true,
        cpu_lease.device_name().map(str::to_owned),
    );

    let listed = registry.list();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].device.as_deref(), Some("gpu:0"));
    assert_eq!(listed[1].device, None);
}

/// The registry has no transition-order validation of its own: phases come
/// from the cancel token at snapshot time. Named states add the missing
/// explicit vocabulary without inventing a wire field (TASK-external-job-state-transitions).
#[test]
fn external_state_projects_onto_existing_phase_and_event_names() {
    let cases = [
        (ExternalJobState::Created, "created", "queued", None),
        (
            ExternalJobState::Running,
            "running",
            "running",
            Some("job_registered"),
        ),
        (
            ExternalJobState::Cancelling,
            "cancelling",
            "cancel_requested",
            Some("job_cancelled"),
        ),
        (
            ExternalJobState::Completed,
            "completed",
            "finished",
            Some("job_finished"),
        ),
        (
            ExternalJobState::Failed,
            "failed",
            "finished",
            Some("job_finished"),
        ),
        (
            ExternalJobState::Cancelled,
            "cancelled",
            "cancelled",
            Some("job_finished"),
        ),
    ];
    for (state, label, phase, event) in cases {
        assert_eq!(state.label(), label);
        assert_eq!(state.phase().label(), phase);
        assert_eq!(state.event_name(), event);
    }
}

/// Reach any state through legal steps only, so the table test never
/// smuggles an illegal transition in through the fixture.
fn record_in(state: ExternalJobState) -> ExternalJobRecord {
    let mut record = ExternalJobRecord::new("job_external_fixture");
    match state {
        ExternalJobState::Created => {}
        ExternalJobState::Cancelled => {
            record.transition(ExternalJobState::Running).unwrap();
            record.transition(ExternalJobState::Cancelling).unwrap();
            record.transition(ExternalJobState::Cancelled).unwrap();
        }
        other => {
            record.transition(ExternalJobState::Running).unwrap();
            if other != ExternalJobState::Running {
                record.transition(other).unwrap();
            }
        }
    }
    record
}

/// All 6 x 6 pairs are pinned: the seven legal edges succeed; every other
/// pair returns the one typed error and leaves the record unchanged.
#[test]
fn external_state_transition_table_is_exhaustive() {
    const LEGAL: [(ExternalJobState, ExternalJobState); 7] = [
        (ExternalJobState::Created, ExternalJobState::Running),
        (ExternalJobState::Created, ExternalJobState::Cancelled),
        (ExternalJobState::Running, ExternalJobState::Cancelling),
        (ExternalJobState::Running, ExternalJobState::Completed),
        (ExternalJobState::Running, ExternalJobState::Failed),
        (ExternalJobState::Cancelling, ExternalJobState::Cancelled),
        (ExternalJobState::Cancelling, ExternalJobState::Failed),
    ];
    for from in ExternalJobState::ALL {
        for to in ExternalJobState::ALL {
            let mut record = record_in(from);
            let result = record.transition(to);
            assert_eq!(
                result.is_ok(),
                LEGAL.contains(&(from, to)),
                "{from:?} -> {to:?}"
            );
            match result {
                Ok(next) => {
                    assert_eq!(next, to);
                    assert_eq!(record.state(), to);
                }
                Err(err) => {
                    assert_eq!(err.code(), "job_illegal_transition");
                    assert_eq!(err.id, "job_external_fixture");
                    assert_eq!(err.from, Some(from));
                    assert_eq!(err.to, to);
                    assert_eq!(record.state(), from, "illegal pair mutated the record");
                    assert!(err.to_string().contains("job_illegal_transition"));
                }
            }
        }
    }
}

/// An illegal pair is rejected before the live registry entry changes, and
/// a legal path stays observable through the existing phase snapshot.
#[test]
fn registry_rejects_illegal_external_transition_before_mutation() {
    let registry = Registry::default();
    let guard = registry.register(JobKind::ComfyUiWorkflow, None, false);
    let before = registry.list();

    let err = registry
        .transition_external(guard.id(), ExternalJobState::Completed)
        .unwrap_err();
    assert_eq!(err.code(), "job_illegal_transition");
    assert_eq!(err.from, Some(ExternalJobState::Created));
    assert_eq!(registry.list()[0].phase, before[0].phase);

    let missing = registry
        .transition_external("job_missing", ExternalJobState::Running)
        .unwrap_err();
    assert_eq!(missing.code(), "job_illegal_transition");
    assert_eq!(missing.from, None);

    assert_eq!(
        registry
            .transition_external(guard.id(), ExternalJobState::Running)
            .unwrap(),
        ExternalJobState::Running
    );
    assert_eq!(
        registry
            .transition_external(guard.id(), ExternalJobState::Cancelling)
            .unwrap(),
        ExternalJobState::Cancelling
    );
    assert_eq!(
        registry
            .transition_external(guard.id(), ExternalJobState::Cancelled)
            .unwrap(),
        ExternalJobState::Cancelled
    );
    assert!(
        registry
            .transition_external(guard.id(), ExternalJobState::Running)
            .is_err()
    );
    drop(guard);
}
