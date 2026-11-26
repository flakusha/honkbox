//! TASK-command-stage-admission (first slice): the demand-bearing ledger
//! seam a command stage uses before loading a model or spawning a process.
//! Test-local ledgers only — no global singleton, GPU, or fixed port.

use honkbox_residency::{
    AcquireError, Committed, Demand, EnqueueError, Ledger, LedgerConfig, MemoryDemand, PollOutcome,
    ResourceKind,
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
