use super::*;

/// F1-F8: each named acquire/cancel/timeout/drop path drains to the same
/// zero-demand, zero-running, zero-queue baseline.
#[test]
#[allow(clippy::too_many_lines)]
fn lease_fuzz_stub_named_sequences_return_to_baseline() {
    // F1: immediate RAII drop.
    {
        let ledger = Ledger::with_config(config());
        let lease = ledger
            .try_acquire_with_demand(ResourceKind::Sd, D1)
            .expect("F1 acquire");
        assert_eq!(ledger.resource_snapshot().committed, committed_of(D1));
        drop(lease);
        assert_idle(&ledger);
    }

    // F2: pre-admission cancel is idempotent and never acquires later.
    {
        let ledger = Ledger::with_config(config());
        let held = ledger
            .try_acquire_with_demand(ResourceKind::Llm, BLOCK)
            .expect("F2 blocker");
        let ticket = ledger
            .enqueue_with_demand(ResourceKind::Sd, D2)
            .expect("F2 queue");
        assert!(ticket.cancel());
        assert!(!ticket.cancel());
        drop(held);
        assert!(matches!(ticket.poll(), PollOutcome::Cancelled));
        assert_idle(&ledger);
    }

    // F3: a real TTL expiry is one eviction, never a later grant.
    {
        let mut config = config();
        config.kind_mut(ResourceKind::Sd).ttl = Duration::from_millis(1);
        let ledger = Ledger::with_config(config);
        let held = ledger
            .try_acquire_with_demand(ResourceKind::Sd, BLOCK)
            .expect("F3 blocker");
        let ticket = ledger
            .enqueue_with_demand(ResourceKind::Sd, D2)
            .expect("F3 queue");
        assert!(matches!(ticket.poll(), PollOutcome::Waiting));
        std::thread::sleep(Duration::from_millis(5));
        assert!(matches!(ticket.poll(), PollOutcome::Expired));
        assert_eq!(ledger.stats(ResourceKind::Sd).evictions, 1);
        assert_eq!(ledger.sweep_expired(), 0, "poll already evicted it");
        drop(held);
        assert!(matches!(ticket.poll(), PollOutcome::Cancelled));
        assert_idle(&ledger);
    }

    // F4: explicit release frees every demand dimension exactly once.
    {
        let ledger = Ledger::with_config(config());
        let lease = ledger
            .try_acquire_with_demand(ResourceKind::Sd, D3)
            .expect("F4 acquire");
        assert_eq!(ledger.resource_snapshot().committed, committed_of(D3));
        lease.release();
        assert_eq!(ledger.stats(ResourceKind::Sd).hold_count, 1);
        assert_idle(&ledger);
    }

    // F5: panic unwinding behaves like engine-crash teardown.
    {
        let ledger = Ledger::with_config(config());
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _lease = ledger
                .try_acquire_with_demand(ResourceKind::Sd, D1)
                .expect("F5 acquire");
            panic!("simulated engine crash");
        }));
        assert!(outcome.is_err());
        assert_idle(&ledger);
    }

    // F6: oversized acquire/enqueue leave the existing waiter untouched.
    {
        let ledger = Ledger::with_config(config());
        let ticket = ledger
            .enqueue_with_demand(ResourceKind::Sd, D1)
            .expect("F6 queue");
        assert_eq!(
            ledger
                .try_acquire_with_demand(ResourceKind::Sd, OVERSIZED)
                .unwrap_err(),
            AcquireError::Oversized { what: "gpu slots" }
        );
        assert_eq!(
            ledger
                .enqueue_with_demand(ResourceKind::Sd, OVERSIZED)
                .unwrap_err(),
            EnqueueError::Oversized { what: "gpu slots" }
        );
        assert!(ticket.is_queued());
        assert_eq!(ledger.stats(ResourceKind::Sd).queue_depth, 1);
        assert!(matches!(ticket.poll(), PollOutcome::Granted(_)));
        assert_eq!(ledger.stats(ResourceKind::Sd).rejections_capacity, 2);
        assert_idle(&ledger);
    }

    // F7: QueueFull preserves FIFO order, each waiter's demand, and TTL.
    {
        let mut config = config();
        config.kind_mut(ResourceKind::Sd).queue_cap = 2;
        config.kind_mut(ResourceKind::Sd).ttl = Duration::from_secs(7);
        let ledger = Ledger::with_config(config);
        let held = ledger
            .try_acquire_with_demand(ResourceKind::Sd, BLOCK)
            .expect("F7 blocker");
        let first = ledger
            .enqueue_with_demand(ResourceKind::Sd, D1)
            .expect("F7 head");
        let second = ledger
            .enqueue_with_demand(ResourceKind::Sd, D2)
            .expect("F7 tail");
        assert_eq!(
            ledger
                .enqueue_with_demand(ResourceKind::Sd, D3)
                .unwrap_err(),
            EnqueueError::QueueFull {
                retry_after: Duration::from_secs(7)
            }
        );
        assert!(matches!(second.poll(), PollOutcome::Waiting));
        assert!(first.cancel());
        drop(first);
        drop(held);
        let PollOutcome::Granted(granted) = second.poll() else {
            panic!("F7 surviving tail must grant");
        };
        assert_eq!(ledger.resource_snapshot().committed, committed_of(D2));
        drop(granted);
        assert!(matches!(second.poll(), PollOutcome::Cancelled));
        let stats = ledger.stats(ResourceKind::Sd);
        assert_eq!(stats.rejections_queue_full, 1);
        assert_eq!(stats.wait_count, 1);
        assert_idle(&ledger);
    }

    // F8: consuming an Option lease twice and cancelling twice are no-ops.
    {
        let ledger = Ledger::with_config(config());
        let mut lease = Some(
            ledger
                .try_acquire_with_demand(ResourceKind::Sd, D1)
                .expect("F8 first lease"),
        );
        drop(lease.take());
        drop(lease.take());
        assert_eq!(ledger.stats(ResourceKind::Sd).hold_count, 1);

        let held = ledger
            .try_acquire_with_demand(ResourceKind::Sd, D1)
            .expect("F8 blocker");
        let ticket = ledger
            .enqueue_with_demand(ResourceKind::Llm, D2)
            .expect("F8 ticket");
        assert!(ticket.cancel());
        assert!(!ticket.cancel());
        drop(ticket);
        drop(held);
        assert_eq!(ledger.stats(ResourceKind::Sd).hold_count, 2);
        assert_idle(&ledger);
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x5EED_1D5E_5EED_1D5E)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 % bound
    }

    fn index(&mut self, len: usize) -> usize {
        usize::try_from(self.below(len as u64)).expect("bounded index")
    }
}

#[derive(Default)]
struct Oracle {
    committed: Committed,
    running: u64,
    queue_depth: u64,
    admissions: u64,
    busy: u64,
    queue_full: u64,
    capacity: u64,
    waits: u64,
    holds: u64,
}

impl Oracle {
    fn grant(&mut self, demand: Demand, queued: bool) {
        self.committed.gpu_slots += demand.gpu_slots;
        self.committed.vram_bytes += demand.vram_bytes;
        self.committed.ram_bytes += demand.ram_bytes;
        self.committed.cpu_threads += demand.cpu_threads;
        self.running += 1;
        self.admissions += 1;
        if queued {
            self.waits += 1;
        }
    }

    fn release(&mut self, demand: Demand) {
        self.committed.gpu_slots -= demand.gpu_slots;
        self.committed.vram_bytes -= demand.vram_bytes;
        self.committed.ram_bytes -= demand.ram_bytes;
        self.committed.cpu_threads -= demand.cpu_threads;
        self.running -= 1;
        self.holds += 1;
    }

    fn check(&self, ledger: &Ledger) {
        let snapshot = ledger.resource_snapshot();
        assert_eq!(snapshot.committed, self.committed, "aggregate drift");
        let (_, row) = snapshot
            .per_kind
            .iter()
            .find(|(kind, _)| *kind == ResourceKind::Sd)
            .expect("fixed kind grid");
        assert_eq!(row.committed, self.committed, "per-kind demand drift");
        assert_eq!(row.running, self.running, "running gauge drift");
        assert_eq!(row.queue_depth, self.queue_depth, "queue gauge drift");
        let stats = ledger.stats(ResourceKind::Sd);
        assert_eq!(stats.admissions, self.admissions, "admission drift");
        assert_eq!(stats.rejections_busy, self.busy, "busy drift");
        assert_eq!(
            stats.rejections_queue_full, self.queue_full,
            "queue-full drift"
        );
        assert_eq!(stats.rejections_capacity, self.capacity, "capacity drift");
        assert_eq!(stats.wait_count, self.waits, "wait-count drift");
        assert_eq!(stats.hold_count, self.holds, "hold-count drift");
        assert_eq!(stats.evictions, 0, "zero TTL cannot evict");
        assert_eq!(stats.oom_near_misses, 0, "zero headroom cannot fire");
    }
}

fn oversized(capacities: &residency::Capacities, demand: Demand) -> bool {
    demand.gpu_slots > capacities.gpu_slots
        || (capacities.vram_bytes > 0 && demand.vram_bytes > capacities.vram_bytes)
        || (capacities.ram_bytes > 0 && demand.ram_bytes > capacities.ram_bytes)
        || (capacities.cpu_threads > 0
            && u64::from(demand.cpu_threads) > capacities.cpu_threads)
}

fn fits(capacities: &residency::Capacities, committed: Committed, demand: Demand) -> bool {
    !oversized(capacities, demand)
        && committed.gpu_slots.saturating_add(demand.gpu_slots) <= capacities.gpu_slots
        && (capacities.vram_bytes == 0
            || committed.vram_bytes + demand.vram_bytes <= capacities.vram_bytes)
        && (capacities.ram_bytes == 0
            || committed.ram_bytes + demand.ram_bytes <= capacities.ram_bytes)
        && (capacities.cpu_threads == 0
            || u64::from(committed.cpu_threads.saturating_add(demand.cpu_threads))
                <= capacities.cpu_threads)
}

/// F9: fixed-seed acquire/enqueue/poll/cancel/drop/sweep interleaves are
/// checked against an independent demand/gauge oracle after every step.
#[test]
#[allow(clippy::too_many_lines)]
fn lease_fuzz_stub_seeded_interleave_matches_oracle() {
    const DEMANDS: [Demand; 4] = [D1, D2, D3, OVERSIZED];

    for seed in 0..16u64 {
        let mut config = config();
        config.kind_mut(ResourceKind::Sd).queue_cap = 3;
        let ledger = Ledger::with_config(config);
        let capacities = ledger.resource_snapshot().capacities;
        let mut rng = Rng::new(seed);
        let mut oracle = Oracle::default();
        let mut leases: Vec<Option<(residency::Lease<'_>, Demand)>> = Vec::new();
        let mut tickets: Vec<Option<(residency::Ticket<'_>, Demand)>> = Vec::new();
        let mut queued: Vec<usize> = Vec::new();

        for _ in 0..64 {
            match rng.below(8) {
                0 => {
                    let demand = DEMANDS[rng.index(DEMANDS.len())];
                    match ledger.try_acquire_with_demand(ResourceKind::Sd, demand) {
                        Ok(lease) => {
                            assert!(fits(&capacities, oracle.committed, demand));
                            oracle.grant(demand, false);
                            leases.push(Some((lease, demand)));
                        }
                        Err(AcquireError::Busy) => {
                            assert!(!fits(&capacities, oracle.committed, demand));
                            oracle.busy += 1;
                        }
                        Err(AcquireError::Oversized { .. }) => {
                            assert!(oversized(&capacities, demand));
                            oracle.capacity += 1;
                        }
                    }
                }
                1 => {
                    let demand = DEMANDS[rng.index(DEMANDS.len())];
                    match ledger.enqueue_with_demand(ResourceKind::Sd, demand) {
                        Ok(ticket) => {
                            assert!(!oversized(&capacities, demand));
                            assert!(queued.len() < 3);
                            oracle.queue_depth += 1;
                            tickets.push(Some((ticket, demand)));
                            queued.push(tickets.len() - 1);
                        }
                        Err(EnqueueError::QueueFull { retry_after }) => {
                            assert_eq!(retry_after, Duration::ZERO);
                            assert_eq!(queued.len(), 3);
                            oracle.queue_full += 1;
                        }
                        Err(EnqueueError::Oversized { .. }) => {
                            assert!(oversized(&capacities, demand));
                            oracle.capacity += 1;
                        }
                    }
                }
                2 if !queued.is_empty() => {
                    let idx = rng.index(queued.len());
                    let slot = queued[idx];
                    let demand = tickets[slot].as_ref().expect("live ticket").1;
                    let outcome = tickets[slot].as_ref().expect("live ticket").0.poll();
                    match outcome {
                        PollOutcome::Granted(lease) => {
                            assert_eq!(idx, 0, "FIFO head jumped");
                            assert!(fits(&capacities, oracle.committed, demand));
                            tickets[slot].take();
                            queued.remove(idx);
                            oracle.queue_depth -= 1;
                            oracle.grant(demand, true);
                            leases.push(Some((lease, demand)));
                        }
                        PollOutcome::Waiting => {
                            assert!(idx != 0 || !fits(&capacities, oracle.committed, demand));
                        }
                        other => panic!("unexpected poll: {other:?}"),
                    }
                }
                3 if !queued.is_empty() => {
                    let idx = rng.index(queued.len());
                    let slot = queued.remove(idx);
                    assert!(tickets[slot].take().expect("live ticket").0.cancel());
                    oracle.queue_depth -= 1;
                }
                4 if !leases.is_empty() => {
                    let idx = rng.index(leases.len());
                    if let Some((lease, demand)) = leases[idx].take() {
                        drop(lease);
                        oracle.release(demand);
                    }
                }
                5 if !queued.is_empty() => {
                    let idx = rng.index(queued.len());
                    let slot = queued.remove(idx);
                    drop(tickets[slot].take().expect("live ticket"));
                    oracle.queue_depth -= 1;
                }
                6 => assert_eq!(ledger.sweep_expired(), 0),
                7 if !leases.is_empty() => {
                    let idx = rng.index(leases.len());
                    if let Some((lease, demand)) = leases[idx].take() {
                        lease.release();
                        oracle.release(demand);
                    }
                }
                _ => {}
            }
            oracle.check(&ledger);
        }

        for slot in &mut leases {
            if let Some((lease, demand)) = slot.take() {
                drop(lease);
                oracle.release(demand);
            }
        }
        for slot in &mut tickets {
            if let Some((ticket, _)) = slot.take() {
                drop(ticket);
                oracle.queue_depth -= 1;
            }
        }
        assert_eq!(oracle.committed, Committed::default(), "oracle leak");
        assert_eq!(oracle.running, 0, "oracle running leak");
        assert_eq!(oracle.queue_depth, 0, "oracle queue leak");
        oracle.check(&ledger);
        assert_idle(&ledger);
    }
}
