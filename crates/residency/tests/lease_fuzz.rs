//! Deterministic property/fuzz driver over [`honkbox_residency::Ledger`] covering
//! sequences F1-F9 (`TASK-lease-safety-fuzz`).
//!
//! Zero external dependencies: uses a deterministic 64-bit LCG and per-test
//! `Ledger` instances (never `global()`).

use std::time::Duration;

use honkbox_residency::{
    AcquireError, Committed, Demand, EnqueueError, KindResourceSnapshot, Lease, Ledger,
    LedgerConfig, PollOutcome, ResourceKind, Ticket,
};

const D1: Demand = Demand {
    gpu_slots: 1,
    vram_bytes: 64,
    ram_bytes: 128,
    cpu_threads: 1,
};
const D2: Demand = Demand {
    gpu_slots: 1,
    vram_bytes: 128,
    ram_bytes: 256,
    cpu_threads: 2,
};
const BLOCK: Demand = Demand {
    gpu_slots: 2,
    vram_bytes: 0,
    ram_bytes: 0,
    cpu_threads: 0,
};
const OVERSIZED: Demand = Demand {
    gpu_slots: 3,
    vram_bytes: 0,
    ram_bytes: 0,
    cpu_threads: 0,
};

fn test_config() -> LedgerConfig {
    let mut cfg = LedgerConfig::new();
    cfg.capacities.gpu_slots = 2;
    cfg.capacities.vram_bytes = 1024;
    cfg.capacities.ram_bytes = 2048;
    cfg.capacities.cpu_threads = 4;
    cfg.kind_mut(ResourceKind::Llm).queue_cap = 2;
    cfg.kind_mut(ResourceKind::Llm).ttl = Duration::from_millis(20);
    cfg
}

fn assert_baseline(ledger: &Ledger) {
    let snap = ledger.resource_snapshot();
    assert_eq!(snap.committed, Committed::default(), "aggregate leak");
    for (kind, row) in snap.per_kind {
        assert_eq!(
            row,
            KindResourceSnapshot::default(),
            "kind {} leaked resources",
            kind.label()
        );
        let stats = ledger.stats(kind);
        assert_eq!(stats.running, 0, "kind {} running leak", kind.label());
        assert_eq!(stats.queue_depth, 0, "kind {} queue leak", kind.label());
    }
}

#[test]
fn f1_through_f8_deterministic_sequences_return_to_baseline() {
    let ledger = Ledger::with_config(test_config());

    // F1: immediate acquire + drop.
    let lease = ledger
        .try_acquire_with_demand(ResourceKind::Llm, D1)
        .expect("F1 acquire");
    drop(lease);
    assert_baseline(&ledger);

    // F2: pre-admission cancel never acquires.
    let blocker = ledger
        .try_acquire_with_demand(ResourceKind::Sd, BLOCK)
        .expect("F2 blocker");
    let ticket = ledger
        .enqueue_with_demand(ResourceKind::Llm, D1)
        .expect("F2 enqueue");
    assert!(ticket.cancel());
    assert!(!ticket.cancel()); // F8: idempotent double-cancel
    assert!(matches!(ticket.poll(), PollOutcome::Cancelled));
    drop(ticket);
    drop(blocker);
    assert_baseline(&ledger);

    // F3: queue TTL timeout counts as eviction.
    let blocker = ledger
        .try_acquire_with_demand(ResourceKind::Sd, BLOCK)
        .expect("F3 blocker");
    let before_evicted = ledger.stats(ResourceKind::Llm).evictions;
    let ticket = ledger
        .enqueue_with_demand(ResourceKind::Llm, D1)
        .expect("F3 enqueue");
    std::thread::sleep(Duration::from_millis(30));
    assert!(matches!(ticket.poll(), PollOutcome::Expired));
    assert_eq!(
        ledger.stats(ResourceKind::Llm).evictions,
        before_evicted + 1
    );
    drop(ticket);
    drop(blocker);
    assert_baseline(&ledger);

    // F4: normal admit-then-drop frees exact Demand.
    let l1 = ledger
        .try_acquire_with_demand(ResourceKind::Llm, D1)
        .expect("F4 l1");
    let l2 = ledger
        .try_acquire_with_demand(ResourceKind::Sd, D2)
        .expect("F4 l2");
    assert_eq!(ledger.resource_snapshot().committed.gpu_slots, 2);
    assert_eq!(ledger.resource_snapshot().committed.vram_bytes, 192);
    l1.release();
    l2.release();
    assert_baseline(&ledger);

    // F5: engine-crash unwind drops lease and returns to baseline.
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _lease = ledger
            .try_acquire_with_demand(ResourceKind::Llm, D1)
            .expect("F5 acquire");
        panic!("simulated engine crash");
    }));
    assert!(panic_res.is_err());
    assert_baseline(&ledger);

    // F6 & F7: Oversized + QueueFull leave queue order unchanged.
    let blocker = ledger
        .try_acquire_with_demand(ResourceKind::Sd, BLOCK)
        .expect("F6 blocker");
    let t1 = ledger
        .enqueue_with_demand(ResourceKind::Llm, D1)
        .expect("F7 t1");
    let t2 = ledger
        .enqueue_with_demand(ResourceKind::Llm, D2)
        .expect("F7 t2");
    assert!(matches!(
        ledger.try_acquire_with_demand(ResourceKind::Llm, OVERSIZED),
        Err(AcquireError::Oversized { .. })
    ));
    assert!(matches!(
        ledger.enqueue_with_demand(ResourceKind::Llm, OVERSIZED),
        Err(EnqueueError::Oversized { .. })
    ));
    assert!(matches!(
        ledger.enqueue_with_demand(ResourceKind::Llm, D1),
        Err(EnqueueError::QueueFull { retry_after }) if retry_after > Duration::ZERO
    ));
    assert_eq!(ledger.stats(ResourceKind::Llm).queue_depth, 2);

    drop(blocker);
    // FIFO order preserved: t2 still waits until t1 is granted.
    assert!(matches!(t2.poll(), PollOutcome::Waiting));
    let g1 = match t1.poll() {
        PollOutcome::Granted(lease) => lease,
        other => panic!("expected t1 Granted, got {other:?}"),
    };
    let g2 = match t2.poll() {
        PollOutcome::Granted(lease) => lease,
        other => panic!("expected t2 Granted, got {other:?}"),
    };
    drop(g1);
    drop(g2);
    assert_baseline(&ledger);
}

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        usize::try_from(self.next_u64() % u64::try_from(bound).unwrap_or(1)).unwrap_or(0)
    }
}

#[test]
fn f9_randomized_interleave_returns_to_baseline_across_64_seeds() {
    let kinds = [ResourceKind::Llm, ResourceKind::Sd, ResourceKind::Embed];
    let demands = [D1, D2, OVERSIZED];

    for seed in 1_u64..=64 {
        let ledger = Ledger::with_config(test_config());
        let mut rng = Lcg(seed);
        let mut leases: Vec<Lease<'_>> = Vec::new();
        let mut tickets: Vec<Ticket<'_>> = Vec::new();

        for _ in 0..128 {
            match rng.next_usize(6) {
                0 => {
                    let kind = kinds[rng.next_usize(kinds.len())];
                    let demand = demands[rng.next_usize(demands.len())];
                    if let Ok(lease) = ledger.try_acquire_with_demand(kind, demand) {
                        leases.push(lease);
                    }
                }
                1 => {
                    let kind = kinds[rng.next_usize(kinds.len())];
                    let demand = demands[rng.next_usize(demands.len())];
                    if let Ok(ticket) = ledger.enqueue_with_demand(kind, demand) {
                        tickets.push(ticket);
                    }
                }
                2 if !tickets.is_empty() => {
                    let idx = rng.next_usize(tickets.len());
                    match tickets[idx].poll() {
                        PollOutcome::Granted(lease) => {
                            tickets.remove(idx);
                            leases.push(lease);
                        }
                        PollOutcome::Expired | PollOutcome::Cancelled => {
                            tickets.remove(idx);
                        }
                        PollOutcome::Waiting => {}
                    }
                }
                3 if !tickets.is_empty() => {
                    let idx = rng.next_usize(tickets.len());
                    let ticket = tickets.remove(idx);
                    let _ = ticket.cancel();
                    drop(ticket);
                }
                4 if !leases.is_empty() => {
                    let idx = rng.next_usize(leases.len());
                    leases.remove(idx).release();
                }
                _ => {
                    let _ = ledger.sweep_expired();
                }
            }
        }

        drop(tickets);
        drop(leases);
        let _ = ledger.cancel_all();
        assert_baseline(&ledger);
    }
}
