use super::*;

/// Config with every dimension managed and distinct demands per kind.
/// Every ledger below is test-local: no global, GPU, model, or port.
#[must_use]
fn budgeted_config() -> LedgerConfig {
    let mut config = LedgerConfig::new();
    config.capacities = Capacities {
        gpu_slots: 3,
        vram_bytes: 10_000,
        ram_bytes: 20_000,
        cpu_threads: 16,
        oom_headroom_bytes: 0,
    };
    config.kind_mut(ResourceKind::Sd).demand = Demand {
        gpu_slots: 1,
        vram_bytes: 4_000,
        ram_bytes: 1_000,
        cpu_threads: 2,
    };
    config.kind_mut(ResourceKind::Llm).demand = Demand {
        gpu_slots: 1,
        vram_bytes: 2_000,
        ram_bytes: 3_000,
        cpu_threads: 4,
    };
    config.kind_mut(ResourceKind::Rag).demand = Demand {
        gpu_slots: 0,
        vram_bytes: 1_000,
        ram_bytes: 5_000,
        cpu_threads: 8,
    };
    config
}

fn zero() -> Committed {
    Committed::default()
}

/// The aggregate must equal the sum of the per-kind rows.
fn assert_consistent(snapshot: &ResourceSnapshot) {
    let sum = snapshot
        .per_kind
        .iter()
        .fold(zero(), |acc, (_, row)| Committed {
            gpu_slots: acc.gpu_slots + row.committed.gpu_slots,
            vram_bytes: acc.vram_bytes + row.committed.vram_bytes,
            ram_bytes: acc.ram_bytes + row.committed.ram_bytes,
            cpu_threads: acc.cpu_threads + row.committed.cpu_threads,
        });
    assert_eq!(sum, snapshot.committed);
}

fn row(snapshot: &ResourceSnapshot, kind: ResourceKind) -> &KindResourceSnapshot {
    &snapshot
        .per_kind
        .iter()
        .find(|(k, _)| *k == kind)
        .expect("kind row")
        .1
}

fn committed_for(config: &LedgerConfig, kind: ResourceKind) -> Committed {
    let d = config.kind(kind).demand;
    Committed {
        gpu_slots: d.gpu_slots,
        vram_bytes: d.vram_bytes,
        ram_bytes: d.ram_bytes,
        cpu_threads: d.cpu_threads,
    }
}

#[test]
fn resource_snapshot_idle_reports_capacities_and_zero_commitments() {
    let config = budgeted_config();
    let ledger = Ledger::with_config(config.clone());
    let snapshot = ledger.resource_snapshot();
    assert_eq!(snapshot.capacities, config.capacities);
    assert_eq!(snapshot.committed, zero());
    assert_eq!(snapshot.per_kind.len(), ResourceKind::ALL.len());
    for (index, (kind, state)) in snapshot.per_kind.iter().enumerate() {
        assert_eq!(*kind, ResourceKind::ALL[index]);
        assert_eq!(state.committed, zero());
        assert_eq!(state.queue_depth, 0);
        assert_eq!(state.running, 0);
    }
    assert_consistent(&snapshot);
}

#[test]
fn resource_snapshot_aggregate_equals_sum_of_per_kind_rows() {
    let config = budgeted_config();
    let ledger = Ledger::with_config(config.clone());
    let sd = ledger.try_acquire(ResourceKind::Sd).expect("sd");
    let llm = ledger.try_acquire(ResourceKind::Llm).expect("llm");
    let rag = ledger.try_acquire(ResourceKind::Rag).expect("rag");
    let snapshot = ledger.resource_snapshot();
    assert_eq!(snapshot.capacities, config.capacities);
    assert_eq!(
        row(&snapshot, ResourceKind::Sd).committed,
        committed_for(&config, ResourceKind::Sd)
    );
    assert_eq!(
        row(&snapshot, ResourceKind::Llm).committed,
        committed_for(&config, ResourceKind::Llm)
    );
    assert_eq!(
        row(&snapshot, ResourceKind::Rag).committed,
        committed_for(&config, ResourceKind::Rag)
    );
    assert_eq!(row(&snapshot, ResourceKind::Ocr).committed, zero());
    for kind in [ResourceKind::Sd, ResourceKind::Llm, ResourceKind::Rag] {
        assert_eq!(row(&snapshot, kind).running, 1);
    }
    assert_consistent(&snapshot);
    assert_eq!(
        snapshot.committed,
        Committed {
            gpu_slots: 2,
            vram_bytes: 7_000,
            ram_bytes: 9_000,
            cpu_threads: 14,
        }
    );
    drop((sd, llm, rag));
    assert_eq!(ledger.resource_snapshot().committed, zero());
}

#[test]
fn resource_snapshot_release_paths_free_exactly() {
    let config = budgeted_config();

    // Explicit release.
    let ledger = Ledger::with_config(config.clone());
    ledger.try_acquire(ResourceKind::Sd).expect("sd").release();
    let after = ledger.resource_snapshot();
    assert_eq!(after.committed, zero());
    assert_eq!(row(&after, ResourceKind::Sd).committed, zero());
    assert_eq!(row(&after, ResourceKind::Sd).running, 0);
    assert_consistent(&after);

    // Drop.
    drop(ledger.try_acquire(ResourceKind::Llm).expect("llm"));
    let after = ledger.resource_snapshot();
    assert_eq!(after.committed, zero());
    assert_eq!(row(&after, ResourceKind::Llm).committed, zero());
    assert_eq!(row(&after, ResourceKind::Llm).running, 0);

    // Two leases of the same kind free one demand each, exactly once.
    let first = ledger.try_acquire(ResourceKind::Sd).expect("sd 1");
    let second = ledger.try_acquire(ResourceKind::Sd).expect("sd 2");
    drop(first);
    assert_eq!(
        ledger.resource_snapshot().committed,
        committed_for(&config, ResourceKind::Sd)
    );
    drop(second);
    let after = ledger.resource_snapshot();
    assert_eq!(after.committed, zero());
    assert_consistent(&after);
}

#[test]
fn resource_snapshot_cancel_never_commits() {
    let ledger = Ledger::with_config(budgeted_config());
    let lease = ledger.try_acquire(ResourceKind::Sd).expect("sd");
    let ticket = ledger.enqueue(ResourceKind::Llm).expect("queue llm");
    let queued = ledger.resource_snapshot();
    assert_eq!(row(&queued, ResourceKind::Llm).queue_depth, 1);
    assert_eq!(row(&queued, ResourceKind::Llm).committed, zero());
    assert_consistent(&queued);

    assert!(ticket.cancel());
    assert!(!ticket.cancel(), "cancel is idempotent");
    assert!(matches!(ticket.poll(), PollOutcome::Cancelled));
    let cancelled = ledger.resource_snapshot();
    assert_eq!(row(&cancelled, ResourceKind::Llm).queue_depth, 0);
    assert_eq!(row(&cancelled, ResourceKind::Llm).committed, zero());
    assert_eq!(
        cancelled.committed,
        committed_for(&budgeted_config(), ResourceKind::Sd)
    );
    assert_consistent(&cancelled);
    drop(lease);
}

#[test]
fn resource_snapshot_dropped_ticket_never_commits() {
    let ledger = Ledger::with_config(budgeted_config());
    let lease = ledger.try_acquire(ResourceKind::Sd).expect("sd");
    drop(ledger.enqueue(ResourceKind::Llm).expect("queue llm"));
    let after = ledger.resource_snapshot();
    assert_eq!(row(&after, ResourceKind::Llm).queue_depth, 0);
    assert_eq!(
        after.committed,
        committed_for(&budgeted_config(), ResourceKind::Sd)
    );
    assert_consistent(&after);
    drop(lease);
    assert_eq!(ledger.resource_snapshot().committed, zero());
}

#[test]
fn resource_snapshot_timeout_commits_nothing() {
    let mut config = budgeted_config();
    config.kind_mut(ResourceKind::Llm).ttl = Duration::from_millis(20);
    let ledger = Ledger::with_config(config.clone());
    let lease = ledger.try_acquire(ResourceKind::Sd).expect("sd");
    let ticket = ledger.enqueue(ResourceKind::Llm).expect("queue llm");
    std::thread::sleep(Duration::from_millis(40));
    assert!(matches!(ticket.poll(), PollOutcome::Expired));
    let expired = ledger.resource_snapshot();
    assert_eq!(row(&expired, ResourceKind::Llm).queue_depth, 0);
    assert_eq!(row(&expired, ResourceKind::Llm).committed, zero());
    assert_eq!(expired.committed, committed_for(&config, ResourceKind::Sd));
    assert_consistent(&expired);
    drop(ticket);
    drop(lease);
    assert_eq!(ledger.resource_snapshot().committed, zero());
}

#[test]
fn resource_snapshot_sweep_expiry_commits_nothing() {
    let mut config = budgeted_config();
    config.kind_mut(ResourceKind::Llm).ttl = Duration::from_millis(20);
    let ledger = Ledger::with_config(config);
    let ticket = ledger.enqueue(ResourceKind::Llm).expect("queue llm");
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(ledger.sweep_expired(), 1);
    assert_eq!(ledger.resource_snapshot().committed, zero());
    assert!(matches!(ticket.poll(), PollOutcome::Cancelled));
}

#[test]
fn resource_snapshot_grant_from_queue_then_release_is_exact() {
    let mut config = budgeted_config();
    config.capacities.gpu_slots = 1;
    let ledger = Ledger::with_config(config.clone());
    let lease = ledger.try_acquire(ResourceKind::Sd).expect("sd");
    let ticket = ledger.enqueue(ResourceKind::Llm).expect("queue llm");
    assert!(matches!(ticket.poll(), PollOutcome::Waiting));
    assert_eq!(
        ledger.resource_snapshot().committed,
        committed_for(&config, ResourceKind::Sd)
    );
    lease.release();
    let PollOutcome::Granted(granted) = ticket.poll() else {
        panic!("queued waiter must be granted once the slot frees");
    };
    let held = ledger.resource_snapshot();
    assert_eq!(held.committed, committed_for(&config, ResourceKind::Llm));
    assert_eq!(row(&held, ResourceKind::Sd).running, 0);
    assert_eq!(row(&held, ResourceKind::Llm).running, 1);
    assert_eq!(row(&held, ResourceKind::Llm).queue_depth, 0);
    assert_consistent(&held);
    granted.release();
    assert_eq!(ledger.resource_snapshot().committed, zero());
}

#[test]
fn resource_snapshot_rejections_commit_nothing() {
    let mut config = budgeted_config();
    config.capacities.gpu_slots = 1;
    config.kind_mut(ResourceKind::Ocr).demand.vram_bytes = 50_000;
    let ledger = Ledger::with_config(config.clone());
    let lease = ledger.try_acquire(ResourceKind::Sd).expect("sd");
    assert!(matches!(
        ledger.try_acquire(ResourceKind::Llm),
        Err(AcquireError::Busy)
    ));
    assert!(matches!(
        ledger.try_acquire(ResourceKind::Ocr),
        Err(AcquireError::Oversized { .. })
    ));
    assert!(matches!(
        ledger.enqueue(ResourceKind::Ocr),
        Err(EnqueueError::Oversized { .. })
    ));
    let after = ledger.resource_snapshot();
    assert_eq!(after.committed, committed_for(&config, ResourceKind::Sd));
    assert_consistent(&after);
    drop(lease);
}

#[test]
fn resource_snapshot_two_reads_are_equal_and_inert() {
    let ledger = Ledger::with_config(budgeted_config());
    let lease = ledger.try_acquire(ResourceKind::Llm).expect("llm");
    let ticket = ledger.enqueue(ResourceKind::Sd).expect("queue sd");
    let first = ledger.resource_snapshot();
    let stats_before = ResourceKind::ALL.map(|kind| ledger.stats(kind));
    let admissions: u64 = stats_before.iter().map(|s| s.admissions).sum();
    let second = ledger.resource_snapshot();
    assert_eq!(first, second);
    for kind in ResourceKind::ALL {
        assert_eq!(ledger.stats(kind), stats_before[kind.slot()]);
    }
    assert_eq!(
        ResourceKind::ALL
            .iter()
            .map(|k| ledger.stats(*k).admissions)
            .sum::<u64>(),
        admissions
    );
    // The queued waiter keeps its place and can still be granted.
    assert!(ticket.is_queued());
    drop(ticket);
    drop(lease);
    let idle = ledger.resource_snapshot();
    assert_eq!(idle.committed, zero());
    assert_eq!(idle.capacities, first.capacities);
    assert_consistent(&idle);
}

#[test]
fn resource_snapshot_unmanaged_zero_capacity_is_distinguishable() {
    // Default: byte/thread budgets unmanaged (`0`), so committed `0`
    // means "nothing claimed" and capacity `0` means "unmanaged" —
    // the two stay separate fields and never blur into each other.
    let ledger = Ledger::new();
    let lease = ledger.try_reserve().expect("slot");
    let snapshot = ledger.resource_snapshot();
    assert_eq!(snapshot.capacities, Capacities::default());
    assert_eq!(snapshot.capacities.vram_bytes, 0);
    assert_eq!(snapshot.capacities.ram_bytes, 0);
    assert_eq!(snapshot.capacities.cpu_threads, 0);
    assert_eq!(snapshot.committed.gpu_slots, 1);
    assert_eq!(snapshot.committed.vram_bytes, 0);
    assert_eq!(snapshot.committed.ram_bytes, 0);
    assert_eq!(snapshot.committed.cpu_threads, 0);
    assert_eq!(snapshot.capacities.gpu_slots, 1);
    drop(lease);
    let after = ledger.resource_snapshot();
    assert_eq!(after.committed.gpu_slots, 0);
    assert_eq!(after.capacities.gpu_slots, 1);
}
