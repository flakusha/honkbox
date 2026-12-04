//! TASK-command-stage-admission (first slice): the demand-bearing ledger
//! seam a command stage uses before loading a model or spawning a process.
//! Test-local ledgers only — no global singleton, GPU, or fixed port.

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
#[allow(dead_code)]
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
#[allow(dead_code)]
#[path = "../src/routes.rs"]
mod routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use honkbox_residency::{
    AcquireError, Committed, Demand, DemandSource, EnqueueError, Ledger, LedgerConfig,
    MemoryDemand, PollOutcome, ResourceKind,
};
use jobs::{AdmissionOutcome, JobPhase};
use routes::stage_admission::{
    BlockResourceProfile, admit_stage, resolve_stage_profile, run_admitted_stage,
};

fn cpu_stage_demand(cpu_threads: u32, ram_bytes: u64) -> Demand {
    MemoryDemand {
        weights_bytes: 100,
        kv_bytes: 20,
        ram_bytes,
        headroom_bytes: 8,
        ..MemoryDemand::default()
    }
    .to_cpu_demand(cpu_threads)
}

#[test]
fn cpu_stage_reserves_cpu_without_touching_the_gpu_slot() {
    let ledger = Ledger::new();
    let gpu = ledger.try_acquire(ResourceKind::Sd).expect("gpu held");
    let demand = cpu_stage_demand(2, 40);
    assert_eq!(demand.gpu_slots, 0);
    assert_eq!(demand.vram_bytes, 0);
    assert_eq!(demand.ram_bytes, 168);

    let lease = ledger
        .try_acquire_with_demand(ResourceKind::Cpu, demand)
        .expect("cpu stage admits while the gpu slot is held");
    let snapshot = ledger.resource_snapshot();
    assert_eq!(snapshot.committed.gpu_slots, 1, "only sd holds a slot");
    assert_eq!(snapshot.committed.ram_bytes, 168);
    drop(lease);
    assert_eq!(ledger.resource_snapshot().committed.ram_bytes, 0);
    drop(gpu);
}

#[test]
fn never_fitting_demand_is_hard_rejected_without_a_lease() {
    let mut config = LedgerConfig::new();
    config.capacities.cpu_threads = 2;
    let ledger = Ledger::with_config(config);
    let demand = Demand {
        cpu_threads: 3,
        ..Demand::for_kind(ResourceKind::Cpu)
    };
    assert_eq!(
        ledger
            .try_acquire_with_demand(ResourceKind::Cpu, demand)
            .unwrap_err(),
        AcquireError::Oversized {
            what: "cpu threads"
        }
    );
    assert_eq!(
        ledger
            .enqueue_with_demand(ResourceKind::Cpu, demand)
            .unwrap_err(),
        EnqueueError::Oversized {
            what: "cpu threads"
        }
    );
    let stats = ledger.stats(ResourceKind::Cpu);
    assert_eq!(stats.rejections_capacity, 2);
    assert_eq!(stats.running, 0);
    assert_eq!(stats.queue_depth, 0);
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());
}

#[test]
fn transient_busy_demand_queues_its_exact_demand_and_releases_it() {
    let mut config = LedgerConfig::new();
    config.capacities.cpu_threads = 2;
    let ledger = Ledger::with_config(config);
    let held = ledger
        .try_acquire_with_demand(
            ResourceKind::Cpu,
            Demand {
                cpu_threads: 1,
                ..Demand::for_kind(ResourceKind::Cpu)
            },
        )
        .expect("first stage admits");

    let waiting_demand = cpu_stage_demand(2, 64);
    assert_eq!(
        ledger
            .try_acquire_with_demand(ResourceKind::Cpu, waiting_demand)
            .unwrap_err(),
        AcquireError::Busy,
        "transient contention maps to the 429 path"
    );
    let ticket = ledger
        .enqueue_with_demand(ResourceKind::Cpu, waiting_demand)
        .expect("bounded queue admits one waiter");
    assert!(matches!(
        ledger.enqueue_with_demand(ResourceKind::Cpu, waiting_demand),
        Err(EnqueueError::QueueFull { .. })
    ));
    assert!(matches!(ticket.poll(), PollOutcome::Waiting));

    drop(held);
    match ticket.poll() {
        PollOutcome::Granted(lease) => {
            let snapshot = ledger.resource_snapshot();
            assert_eq!(snapshot.committed.cpu_threads, 2, "queued demand was kept");
            assert_eq!(
                snapshot.committed.ram_bytes, waiting_demand.ram_bytes,
                "queued demand was kept"
            );
            assert_eq!(snapshot.committed.gpu_slots, 0);
            drop(lease);
        }
        other => panic!("expected grant, got {other:?}"),
    }
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());
    let stats = ledger.stats(ResourceKind::Cpu);
    assert_eq!(stats.admissions, 2);
    assert_eq!(stats.rejections_busy, 1);
    assert_eq!(stats.rejections_queue_full, 1);
    assert_eq!(stats.hold_count, 2);
}

#[test]
fn cpu_kind_is_in_the_closed_admission_vocabulary() {
    assert_eq!(ResourceKind::from_label("cpu"), Some(ResourceKind::Cpu));
    assert_eq!(ResourceKind::Cpu.to_string(), "cpu");
    let info = Ledger::new().admission_info();
    assert_eq!(info.gpu_slots, 1);
    assert!(info.queue_caps.contains(&(ResourceKind::Cpu, 1)));
}

#[test]
fn never_fitting_stage_profile_rejects_503_before_loader_invoked() {
    let mut config = LedgerConfig::new();
    config.capacities.vram_bytes = 16 * 1024 * 1024; // smaller than sd.gpu.v1 estimate
    let ledger = Ledger::with_config(config);
    let profile = resolve_stage_profile("sd.gpu.v1", 512, 512).expect("sd profile");
    assert_eq!(profile.sha256.len(), 64);
    assert!(!profile.memory.measured);
    assert_eq!(profile.memory.source, DemandSource::Estimated);
    let loader_calls = AtomicUsize::new(0);
    let err = run_admitted_stage(
        &ledger,
        profile,
        Duration::ZERO,
        |_lease| -> Result<(), ()> {
            loader_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap_err()
    .expect("admission error, not stage error");
    assert_eq!(err.status(), 503);
    assert_eq!(err.outcome(), AdmissionOutcome::RejectedOversized);
    assert_eq!(
        loader_calls.load(Ordering::SeqCst),
        0,
        "loader must never run before demand-bearing lease is granted"
    );
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());
}

#[test]
fn stage_admission_releases_exact_demand_across_success_error_drop_and_timeout() {
    let mut config = LedgerConfig::new();
    config.capacities.ram_bytes = 64 * 1024 * 1024;
    config.capacities.cpu_threads = 2;
    let ledger = Ledger::with_config(config);
    let profile = resolve_stage_profile("image.cpu.v1", 512, 512).expect("cpu profile");
    assert_eq!(profile.gpu_slots, 0);
    let expected_demand = profile.demand();
    assert_eq!(expected_demand.gpu_slots, 0);
    assert_eq!(expected_demand.vram_bytes, 0);

    // Success path: loader sees committed demand inside closure, then clean release.
    let (val, record) = run_admitted_stage(&ledger, profile.clone(), Duration::ZERO, |lease| {
        assert_eq!(lease.outcome(), AdmissionOutcome::AcquiredFast);
        assert_eq!(
            ledger.resource_snapshot().committed.ram_bytes,
            expected_demand.ram_bytes
        );
        Ok::<u32, &'static str>(42)
    })
    .expect("success path");
    assert_eq!(val, 42);
    assert_eq!(record.profile_sha256, profile.sha256);
    assert_eq!(record.release_reason, "completed");
    assert_eq!(record.phase, JobPhase::Finished);
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());

    // Error path: exact release.
    let (stage_err, err_record) =
        run_admitted_stage(&ledger, profile.clone(), Duration::ZERO, |_lease| {
            Err::<(), &'static str>("boom")
        })
        .unwrap_err()
        .unwrap_err();
    assert_eq!(stage_err, "boom");
    assert_eq!(err_record.release_reason, "failed");
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());

    // Implicit drop / cancel path: exact release.
    {
        let held = admit_stage(&ledger, profile.clone(), Duration::ZERO).expect("held");
        assert_eq!(
            ledger.resource_snapshot().committed.ram_bytes,
            expected_demand.ram_bytes
        );
        drop(held);
    }
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());

    // Timeout path: 429 while capacity is held, zero leak afterward.
    let blocker = ledger
        .try_acquire_with_demand(
            ResourceKind::Cpu,
            Demand {
                gpu_slots: 0,
                vram_bytes: 0,
                ram_bytes: 60 * 1024 * 1024,
                cpu_threads: 2,
            },
        )
        .expect("blocker");
    let timed_out = admit_stage(&ledger, profile, Duration::from_millis(10)).unwrap_err();
    assert_eq!(timed_out.status(), 429);
    assert_eq!(timed_out.outcome(), AdmissionOutcome::RejectedTimeout);
    drop(blocker);
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());
}

#[test]
fn offloaded_memory_profile_never_double_counts_vram_and_ram() {
    let base = MemoryDemand {
        weights_bytes: 4_000,
        projector_bytes: 500,
        kv_bytes: 1_000,
        scratch_bytes: 300,
        ram_bytes: 200,
        headroom_bytes: 100,
        measured: false,
        source: DemandSource::Estimated,
    };
    let split = base.with_offloaded_bytes(1_500, 400);
    let profile = BlockResourceProfile::new(
        "llm.split.v1",
        1,
        ResourceKind::Llm,
        split,
        1,
        2,
        1_000,
        false,
        false,
    );
    let demand = profile.demand();
    assert_eq!(demand.vram_bytes, 4_000);
    assert_eq!(demand.ram_bytes, 2_100);
    assert_eq!(
        demand.vram_bytes + demand.ram_bytes,
        base.vram_total_bytes() + base.ram_total_bytes()
    );
}

#[test]
fn managed_comfy_stage_reuses_lifetime_lease_without_double_acquiring() {
    let ledger = Ledger::new();
    // Managed ComfyUI process already holds the single GPU slot for its lifetime.
    let lifetime_lease = ledger
        .try_acquire(ResourceKind::Comfy)
        .expect("managed comfy lifetime lease");
    let profile = resolve_stage_profile("comfy.managed.v1", 512, 512).expect("comfy profile");
    assert!(profile.reuse_managed_permit);
    let stage_lease = admit_stage(&ledger, profile, Duration::ZERO)
        .expect("managed comfy stage reuses lifetime permit instead of deadlocking");
    assert_eq!(stage_lease.demand(), Demand::default());
    assert_eq!(ledger.resource_snapshot().committed.gpu_slots, 1);
    drop(stage_lease);
    assert_eq!(
        ledger.resource_snapshot().committed.gpu_slots,
        1,
        "dropping stage permit must leave managed lifetime lease intact"
    );
    drop(lifetime_lease);
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());
}
