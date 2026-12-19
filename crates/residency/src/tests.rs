use super::*;

/// VRAM-budgeted config: 1 GPU slot, `vram` VRAM budget, 10% headroom.
fn vram_config(vram: u64, sd_vram: u64, llm_vram: u64) -> LedgerConfig {
    let mut config = LedgerConfig::new();
    config.capacities.vram_bytes = vram;
    config.capacities.oom_headroom_bytes = vram / 10;
    config.kind_mut(ResourceKind::Sd).demand.vram_bytes = sd_vram;
    config.kind_mut(ResourceKind::Llm).demand.vram_bytes = llm_vram;
    config
}

// ------------------------------------------------------------------
// Preserved legacy behavior (pre-ledger unit tests).
// ------------------------------------------------------------------

#[test]
fn second_reserve_fails_until_drop() {
    let ledger = Ledger::new();
    let lease = ledger.try_reserve().expect("first reserve");
    assert_eq!(ledger.try_reserve().unwrap_err(), Busy);
    drop(lease);
    assert!(ledger.try_reserve().is_ok());
}

/// Updated for the ledger: the unconditional `Ledger::release()` is gone
/// (it cannot know WHICH lease's demand to free); explicit release is
/// now `Lease::release(self)`. Contract change disclosed in the ticket
/// report — no production caller ever used the old method.
#[test]
fn explicit_lease_release_frees_slot() {
    let ledger = Ledger::new();
    let lease = ledger.try_reserve().expect("first reserve");
    assert!(ledger.is_busy());
    lease.release();
    assert!(!ledger.is_busy());
    assert!(ledger.try_reserve().is_ok());
}

#[test]
fn holder_blocks_other_threads() {
    let ledger = Ledger::new();
    let _lease = ledger.try_reserve().expect("first reserve");
    let blocked = std::thread::scope(|s| s.spawn(|| ledger.try_reserve().is_err()).join().unwrap());
    assert!(blocked);
}

/// Expiry is per-ticket, not per-head: a non-head waiter past its TTL
/// reports `Expired` on its own poll instead of waiting forever behind a
/// head that never polls.
#[test]
fn ttl_expires_a_non_head_waiter_on_its_own_poll() {
    let mut config = LedgerConfig::new();
    config.kind_mut(ResourceKind::Rag).queue_cap = 2;
    config.kind_mut(ResourceKind::Rag).ttl = Duration::from_millis(20);
    let ledger = Ledger::with_config(config);
    let head = ledger.enqueue(ResourceKind::Rag).expect("head ticket");
    let tail = ledger.enqueue(ResourceKind::Rag).expect("tail ticket");
    assert!(matches!(tail.poll(), PollOutcome::Waiting));
    std::thread::sleep(Duration::from_millis(40));
    // The non-head waiter expires on ITS poll, without the head moving.
    assert!(matches!(tail.poll(), PollOutcome::Expired));
    assert_eq!(ledger.stats(ResourceKind::Rag).evictions, 1);
    // The head waiter expires on its poll too.
    assert!(matches!(head.poll(), PollOutcome::Expired));
    assert_eq!(ledger.stats(ResourceKind::Rag).queue_depth, 0);
}

/// The defaults preserve the pre-ledger topology exactly: `embed` (which
/// serves a GPU pipeline today) contends with an `sd` lease for the one
/// shared slot, and every budget stays unmanaged.
#[test]
fn default_config_preserves_single_slot_topology() {
    let config = LedgerConfig::new();
    assert_eq!(config.capacities.gpu_slots, 1);
    assert_eq!(config.capacities.vram_bytes, 0);
    assert_eq!(config.kind(ResourceKind::Embed).demand.gpu_slots, 1);
    assert_eq!(config.kind(ResourceKind::Rag).demand.gpu_slots, 0);
    assert_eq!(config.kind(ResourceKind::Sd).queue_cap, 1);
    assert_eq!(config.kind(ResourceKind::Sd).ttl, Duration::ZERO);

    let ledger = Ledger::with_config(config);
    let lease = ledger.try_reserve().expect("sd holds the slot");
    assert!(ledger.is_busy());
    assert_eq!(
        ledger.try_acquire(ResourceKind::Embed).unwrap_err(),
        AcquireError::Busy
    );
    drop(lease);
    assert!(ledger.try_acquire(ResourceKind::Embed).is_ok());
}

/// Kind labels round-trip and stay inside the fixed vocabulary.
#[test]
fn kind_labels_round_trip() {
    for kind in ResourceKind::ALL {
        assert_eq!(ResourceKind::from_label(kind.label()), Some(kind));
    }
    assert_eq!(ResourceKind::from_label("audio"), None);
    assert_eq!(ResourceKind::from_label("sd"), Some(ResourceKind::Sd));
    assert_eq!(ResourceKind::ThreeD.to_string(), "3d");
    assert_eq!(ResourceKind::Training.to_string(), "training");
}

/// Training defers to live work, but never locks interactive or CPU-only
/// kinds out once it holds the box: only the training side is exclusive.
#[test]
fn training_defers_to_live_work() {
    let mut config = LedgerConfig::new();
    config.capacities.gpu_slots = 2;
    let ledger = Ledger::with_config(config);
    let chat = ledger.try_acquire(ResourceKind::Llm).expect("chat slot");
    assert_eq!(
        ledger.try_acquire(ResourceKind::Training).unwrap_err(),
        AcquireError::Busy,
        "training cannot start beside interactive work"
    );
    drop(chat);
    let training = ledger
        .try_acquire(ResourceKind::Training)
        .expect("training slot");
    assert!(
        ledger.try_acquire(ResourceKind::Rag).is_ok(),
        "CPU-only bucket must keep working during training"
    );
    assert!(
        ledger.try_acquire(ResourceKind::Sd).is_ok(),
        "interactive work stays authoritative even with a live training lease"
    );
    drop(training);
}

// ------------------------------------------------------------------
// Ticketed queues: cancel / TTL / bounded caps.
// ------------------------------------------------------------------

/// Acceptance: a queued job cancelled before admission NEVER acquires a
/// lease — even once the capacity it was waiting for frees up.
#[test]
fn queued_cancel_never_acquires() {
    let ledger = Ledger::new();
    let lease = ledger.try_reserve().expect("sd holds the slot");
    let ticket = ledger.enqueue(ResourceKind::Llm).expect("cap 1 queue");
    assert!(ticket.is_queued());
    assert!(ticket.cancel());
    // Idempotent: a second cancel is a no-op.
    assert!(!ticket.cancel());
    assert!(!ticket.is_queued());

    drop(lease); // the waited-for capacity frees
    assert!(matches!(ticket.poll(), PollOutcome::Cancelled));
    // The slot is genuinely free for a fresh acquisition — the cancelled
    // ticket did not silently take it. The fresh lease is HELD while the
    // stats assert runs (a temporary would drop and free immediately).
    let fresh = ledger.try_acquire(ResourceKind::Llm).expect("slot free");
    assert_eq!(ledger.stats(ResourceKind::Llm).running, 1);
    assert_eq!(ledger.stats(ResourceKind::Llm).admissions, 1);
    assert_eq!(ledger.stats(ResourceKind::Llm).evictions, 0);
    drop(fresh);
}

/// Acceptance: a RUNNING job's cancel releases its lease (the token
/// path drops the lease; RAII frees the demand), and a ticket cancelled
/// after admission is inert — capacity frees exactly once.
#[test]
fn running_cancel_releases() {
    let ledger = Ledger::new();
    let lease = ledger.try_acquire(ResourceKind::Llm).expect("running");
    assert_eq!(ledger.stats(ResourceKind::Llm).running, 1);
    assert!(ledger.is_busy());

    // The ticket view of an ADMITTED job: once `poll` granted its lease,
    // the ticket is inert — cancel reports false (the RUNNING job's
    // cancel releases its LEASE, not the ticket).
    let mut config = LedgerConfig::new();
    config.kind_mut(ResourceKind::Llm).queue_cap = 2;
    let other = Ledger::with_config(config);
    let ticket = other.enqueue(ResourceKind::Llm).expect("queued");
    let PollOutcome::Granted(admitted) = ticket.poll() else {
        panic!("idle ledger must grant the queued head");
    };
    assert!(!ticket.is_queued());
    assert!(!ticket.cancel(), "already-admitted job: nothing to cancel");
    assert_eq!(other.stats(ResourceKind::Llm).running, 1);
    drop(admitted); // the running job's cancel = lease drop → released
    assert_eq!(other.stats(ResourceKind::Llm).running, 0);

    // Cancelling the RUNNING job = dropping its lease.
    drop(lease);
    assert_eq!(ledger.stats(ResourceKind::Llm).running, 0);
    assert!(!ledger.is_busy());
    assert!(ledger.try_reserve().is_ok());
}

/// Acceptance: no queue grows past its configured cap — the overflow is
/// rejected with a `Retry-After` hint equal to the queue TTL.
#[test]
fn queue_cap_rejects_with_retry_after() {
    let mut config = LedgerConfig::new();
    config.kind_mut(ResourceKind::Sd).queue_cap = 2;
    config.kind_mut(ResourceKind::Sd).ttl = Duration::from_secs(7);
    let ledger = Ledger::with_config(config);

    let lease = ledger.try_reserve().expect("slot busy for the test");
    let first = ledger.enqueue(ResourceKind::Sd).expect("cap 2");
    let second = ledger.enqueue(ResourceKind::Sd).expect("cap 2");
    assert_eq!(
        ledger.enqueue(ResourceKind::Sd).unwrap_err(),
        EnqueueError::QueueFull {
            retry_after: Duration::from_secs(7)
        }
    );
    assert_eq!(ledger.stats(ResourceKind::Sd).rejections_queue_full, 1);
    assert_eq!(ledger.stats(ResourceKind::Sd).queue_depth, 2);

    drop(first);
    drop(second);
    assert!(
        ledger.enqueue(ResourceKind::Sd).is_ok(),
        "dropped tickets freed their queue slots"
    );
    drop(lease);
}

/// Acceptance: dropping the lease frees capacity on every path; the
/// hold-time metric records the run.
#[test]
fn lease_drop_frees_capacity() {
    let ledger = Ledger::new();
    {
        let _lease = ledger.try_reserve().expect("first");
        assert!(ledger.is_busy());
        assert_eq!(ledger.stats(ResourceKind::Sd).running, 1);
    }
    assert!(!ledger.is_busy());
    assert_eq!(ledger.stats(ResourceKind::Sd).running, 0);
    {
        let _lease = ledger.try_reserve().expect("second");
    }
    let stats = ledger.stats(ResourceKind::Sd);
    assert_eq!(stats.admissions, 2);
    assert_eq!(stats.hold_count, 2);
    assert_eq!(stats.running, 0);
}

/// Acceptance: TTL eviction — a waiter past its bound is expired
/// (evicted), never granted afterwards; the sweep hook finds the same
/// class of tickets.
#[test]
fn ttl_eviction() {
    let mut config = LedgerConfig::new();
    config.kind_mut(ResourceKind::Sd).ttl = Duration::from_millis(40);
    let ledger = Ledger::with_config(config);

    let lease = ledger.try_reserve().expect("slot busy for the test");
    let ticket = ledger.enqueue(ResourceKind::Sd).expect("queued");
    assert!(matches!(ticket.poll(), PollOutcome::Waiting));
    std::thread::sleep(Duration::from_millis(90));
    assert!(matches!(ticket.poll(), PollOutcome::Expired));
    assert!(!ticket.is_queued());
    assert_eq!(ledger.stats(ResourceKind::Sd).evictions, 1);
    assert_eq!(ledger.stats(ResourceKind::Sd).queue_depth, 0);

    // The sweep hook expires the same class of tickets.
    let ticket2 = ledger.enqueue(ResourceKind::Sd).expect("queued");
    std::thread::sleep(Duration::from_millis(90));
    assert_eq!(ledger.sweep_expired(), 1);
    assert!(matches!(ticket2.poll(), PollOutcome::Cancelled));
    assert_eq!(ledger.stats(ResourceKind::Sd).evictions, 2);

    // An expired ticket never grabs the freed slot.
    drop(lease);
    assert!(matches!(ticket.poll(), PollOutcome::Cancelled));
    assert!(ledger.try_reserve().is_ok());
}

/// FIFO within a kind: the queued head grants once capacity frees, the
/// queue-wait metric records the wait, and the next waiter never jumps
/// ahead.
#[test]
fn queued_waiter_grants_fifo_when_capacity_frees() {
    let mut config = LedgerConfig::new();
    config.kind_mut(ResourceKind::Sd).queue_cap = 2;
    let ledger = Ledger::with_config(config);

    let lease = ledger.try_reserve().expect("slot busy for the test");
    let first = ledger.enqueue(ResourceKind::Sd).expect("queued");
    let second = ledger.enqueue(ResourceKind::Sd).expect("queued");

    assert!(matches!(first.poll(), PollOutcome::Waiting));
    // The LATER waiter is refused a grant while the head waits (FIFO).
    drop(lease);
    let PollOutcome::Granted(granted) = first.poll() else {
        panic!("head waiter must grant once capacity frees");
    };
    assert_eq!(granted.kind(), ResourceKind::Sd);
    drop(granted);
    // Now the second waiter is at the head and capacity is free again.
    assert!(matches!(second.poll(), PollOutcome::Granted(_)));

    let stats = ledger.stats(ResourceKind::Sd);
    assert_eq!(stats.admissions, 3);
    assert_eq!(stats.wait_count, 2);
    assert_eq!(stats.queue_depth, 0);
}

/// The process-stop hook cancels every queued waiter in one call.
#[test]
fn cancel_all_frees_every_queue() {
    let mut config = LedgerConfig::new();
    config.kind_mut(ResourceKind::Sd).queue_cap = 2;
    config.kind_mut(ResourceKind::Llm).queue_cap = 2;
    let ledger = Ledger::with_config(config);
    let lease = ledger.try_reserve().expect("slot busy for the test");
    let sd = ledger.enqueue(ResourceKind::Sd).expect("queued");
    let llm = ledger.enqueue(ResourceKind::Llm).expect("queued");
    assert_eq!(ledger.cancel_all(), 2);
    assert!(matches!(sd.poll(), PollOutcome::Cancelled));
    assert!(matches!(llm.poll(), PollOutcome::Cancelled));
    assert_eq!(ledger.stats(ResourceKind::Sd).queue_depth, 0);
    assert_eq!(ledger.stats(ResourceKind::Llm).queue_depth, 0);
    drop(lease);
}

/// The idle hook reads None while running/never-used, and the elapsed
/// idle time once the last lease releases.
#[test]
fn idle_for_tracks_release() {
    let ledger = Ledger::new();
    assert_eq!(ledger.idle_for(ResourceKind::Sd), None);
    let lease = ledger.try_reserve().expect("running");
    assert_eq!(ledger.idle_for(ResourceKind::Sd), None);
    drop(lease);
    let idle = ledger.idle_for(ResourceKind::Sd).expect("idle now");
    assert!(idle < Duration::from_secs(1));
}

// ------------------------------------------------------------------
// VRAM awareness.
// ------------------------------------------------------------------

/// A demand that can never fit is a hard rejection EVEN when the box is
/// completely idle (the server maps this to a 503 — queueing cannot
/// help).
#[test]
fn capacities_admits_matches_the_oversized_rule() {
    let capacities = Capacities {
        vram_bytes: 1024,
        ..Capacities::default()
    };
    assert!(capacities.admits(Demand {
        vram_bytes: 1024,
        ..Demand::default()
    }));
    assert!(!capacities.admits(Demand {
        vram_bytes: 1025,
        ..Demand::default()
    }));
    assert!(Capacities::default().admits(Demand {
        vram_bytes: u64::MAX,
        ..Demand::default()
    }));
}

#[test]
fn oversized_demand_rejected_even_when_idle() {
    let ledger = Ledger::with_config(vram_config(100, 10, 200));
    let err = ledger.try_acquire(ResourceKind::Llm).unwrap_err();
    assert_eq!(
        err,
        AcquireError::Oversized {
            what: "vram budget"
        }
    );
    assert_eq!(ledger.stats(ResourceKind::Llm).rejections_capacity, 1);
    assert_eq!(
        ledger.enqueue(ResourceKind::Llm).unwrap_err(),
        EnqueueError::Oversized {
            what: "vram budget"
        }
    );
}

/// Managed VRAM budgets gate admission: a fitting-but-tight admission
/// counts an OOM near miss; a second commitment that would exceed the
/// budget is refused until the first releases.
#[test]
fn vram_budget_gates_admission_and_counts_near_misses() {
    let ledger = Ledger::with_config(vram_config(100, 95, 30));
    // 95 of 100 with headroom 10: admitted, and a near miss (95 >= 90).
    let lease = ledger.try_acquire(ResourceKind::Sd).expect("fits");
    assert_eq!(ledger.stats(ResourceKind::Sd).oom_near_misses, 1);
    // 95 + 30 > 100: transient refusal (the busy path).
    assert_eq!(
        ledger.try_acquire(ResourceKind::Llm).unwrap_err(),
        AcquireError::Busy
    );
    drop(lease);
    assert!(ledger.try_acquire(ResourceKind::Llm).is_ok());
}

// ------------------------------------------------------------------
// Metrics: bounded labels only, never user data.
// ------------------------------------------------------------------

/// Every label value the ledger can ever render is from the closed kind
/// vocabulary or the fixed reason set. The ledger API takes no strings
/// from requests at all, so this holds by construction — the test pins
/// it by exercising every counter family and parsing the exposition.
#[test]
fn metrics_labels_contain_no_user_data() {
    const KINDS: [&str; 10] = [
        "sd", "llm", "ocr", "embed", "rag", "comfy", "blender", "3d", "training", "cpu",
    ];
    const REASONS: [&str; 3] = ["busy", "queue_full", "capacity"];

    let mut config = vram_config(100, 95, 200);
    config.kind_mut(ResourceKind::Sd).queue_cap = 1;
    config.kind_mut(ResourceKind::Sd).ttl = Duration::from_millis(30);
    let ledger = Ledger::with_config(config);

    // Exercise every family: admissions, busy + queue_full + capacity
    // rejections, evictions, near misses, gauges, both summaries.
    let lease = ledger.try_acquire(ResourceKind::Sd).expect("fits");
    assert_eq!(
        ledger.try_acquire(ResourceKind::Sd).unwrap_err(),
        AcquireError::Busy
    );
    let ticket = ledger.enqueue(ResourceKind::Sd).expect("queued");
    std::thread::sleep(Duration::from_millis(60));
    assert!(matches!(ticket.poll(), PollOutcome::Expired));
    assert_eq!(
        ledger.try_acquire(ResourceKind::Llm).unwrap_err(),
        AcquireError::Oversized {
            what: "vram budget"
        }
    );
    drop(lease);
    let again = ledger.try_acquire(ResourceKind::Sd).expect("fits");
    drop(again);

    let body = ledger.exposition();
    let mut admissions = 0;
    let mut near_misses = 0;
    let mut evictions = 0;
    let mut capacity_rejects = 0;
    for line in body.lines() {
        let Some((series, value)) = line.split_once(' ') else {
            continue; // HELP/TYPE lines
        };
        if series.starts_with('#') || !series.contains('{') {
            continue;
        }
        let labels = &series[series.find('{').expect("series has brace") + 1..series.len() - 1];
        for pair in labels.split(',') {
            let (key, val) = pair.split_once('=').expect("label k=v");
            let val = val.trim_matches('"');
            match key {
                "kind" => assert!(
                    KINDS.contains(&val),
                    "label value {val:?} is outside the kind vocabulary"
                ),
                "reason" => assert!(
                    REASONS.contains(&val),
                    "label value {val:?} is outside the reason set"
                ),
                other => panic!("unexpected label {other:?} in {series}"),
            }
        }
        let name = &series[..series.find('{').expect("series has brace")];
        // Summary `_sum` values are dotted seconds — skip their parse.
        if value.contains('.') {
            continue;
        }
        let value: u64 = value.parse().expect("numeric series value");
        match name {
            "honkbox_ledger_admissions_total" => admissions += value,
            "honkbox_ledger_oom_near_misses_total" => near_misses += value,
            "honkbox_ledger_queue_evictions_total" => evictions += value,
            "honkbox_ledger_rejections_total" if labels.contains("capacity") => {
                capacity_rejects += value;
            }
            _ => {}
        }
    }
    assert_eq!(admissions, 2, "one fast-path grant + one re-acquire");
    assert_eq!(near_misses, 2, "both sd admissions land within headroom");
    assert_eq!(evictions, 1, "the expired waiter");
    assert_eq!(capacity_rejects, 1, "the oversized llm demand");
    assert!(body.contains("# TYPE honkbox_ledger_queue_depth gauge"));
    assert!(body.contains("honkbox_ledger_queue_depth{kind=\"sd\"} 0"));
    assert!(body.contains("# TYPE honkbox_ledger_queue_wait_seconds summary"));
    // The only queue touch in this flow expired before any grant, so the
    // wait summary stays empty.
    assert!(body.contains("honkbox_ledger_queue_wait_seconds_count{kind=\"sd\"} 0"));
    assert!(body.contains("honkbox_ledger_lease_hold_seconds_sum{kind=\"sd\"} 0."));
    assert!(body.ends_with('\n'));
}

// ------------------------------------------------------------------
// Lease-baseline invariant fuzz (F1-F9, TASK-lease-safety-fuzz). Each
// case uses its own ledger instance (never `global()`) and ends with
// zero committed demand, zero running/queue gauges, and exact event
// counters. No GPU, no shared state, no production-code change.
// ------------------------------------------------------------------

/// Integer event counters an F-case must report at baseline. Gauges and
/// committed demand are checked separately by `assert_baseline`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FuzzCounters {
    admissions: u64,
    rejections_busy: u64,
    rejections_queue_full: u64,
    rejections_capacity: u64,
    evictions: u64,
    oom_near_misses: u64,
    wait_count: u64,
    hold_count: u64,
}

/// Assert the zero-demand baseline and the exact event-counter result.
fn assert_baseline(ledger: &Ledger, kind: ResourceKind, expected: FuzzCounters) {
    let snapshot = ledger.resource_snapshot();
    assert_eq!(
        snapshot.committed,
        Committed::default(),
        "aggregate demand leaked"
    );
    let (_, row) = snapshot
        .per_kind
        .iter()
        .find(|(k, _)| *k == kind)
        .expect("kind is in the fixed grid");
    assert_eq!(
        *row,
        KindResourceSnapshot::default(),
        "demand/gauge row is not at baseline"
    );

    let stats = ledger.stats(kind);
    assert_eq!(stats.running, 0, "running gauge leaked");
    assert_eq!(stats.queue_depth, 0, "queue gauge leaked");
    assert_eq!(stats.admissions, expected.admissions, "admissions counter");
    assert_eq!(
        stats.rejections_busy, expected.rejections_busy,
        "busy rejections"
    );
    assert_eq!(
        stats.rejections_queue_full, expected.rejections_queue_full,
        "queue-full rejections"
    );
    assert_eq!(
        stats.rejections_capacity, expected.rejections_capacity,
        "capacity rejections"
    );
    assert_eq!(stats.evictions, expected.evictions, "eviction counter");
    assert_eq!(
        stats.oom_near_misses, expected.oom_near_misses,
        "near-miss counter"
    );
    assert_eq!(stats.wait_count, expected.wait_count, "queue-wait count");
    assert_eq!(stats.hold_count, expected.hold_count, "lease hold count");
}

/// The `Committed` view of a supplied `Demand` (CPU threads widen to u64).
fn committed_of(demand: Demand) -> Committed {
    Committed {
        gpu_slots: demand.gpu_slots,
        vram_bytes: demand.vram_bytes,
        ram_bytes: demand.ram_bytes,
        cpu_threads: demand.cpu_threads,
    }
}

/// F1: a lease dropped immediately frees the exact demand it committed.
#[test]
fn lease_fuzz_f1_immediate_drop_returns_to_baseline() {
    let ledger = Ledger::new();
    let demand = Demand {
        gpu_slots: 1,
        vram_bytes: 64,
        ram_bytes: 128,
        cpu_threads: 1,
    };
    let lease = ledger
        .try_acquire_with_demand(ResourceKind::Sd, demand)
        .expect("slot acquired");
    assert_eq!(ledger.resource_snapshot().committed, committed_of(demand));
    assert_eq!(ledger.stats(ResourceKind::Sd).running, 1);
    drop(lease);
    assert_baseline(
        &ledger,
        ResourceKind::Sd,
        FuzzCounters {
            admissions: 1,
            hold_count: 1,
            ..FuzzCounters::default()
        },
    );
}

/// F2: a ticket cancelled before admission never materialises demand,
/// even after the capacity it waited for becomes free.
#[test]
fn lease_fuzz_f2_pre_admission_cancel_never_commits() {
    let ledger = Ledger::new();
    let held = ledger
        .try_acquire_with_demand(ResourceKind::Sd, Demand::for_kind(ResourceKind::Sd))
        .expect("slot held");
    let queued_demand = Demand {
        gpu_slots: 1,
        vram_bytes: 256,
        ram_bytes: 512,
        cpu_threads: 2,
    };
    let ticket = ledger
        .enqueue_with_demand(ResourceKind::Llm, queued_demand)
        .expect("queued");
    assert!(ticket.is_queued());
    assert_eq!(ledger.stats(ResourceKind::Llm).queue_depth, 1);
    assert!(ticket.cancel(), "first cancel removes the waiter");
    assert!(!ticket.cancel(), "second cancel is a no-op");
    assert!(!ticket.is_queued());
    drop(held); // the waited-for capacity frees, but the ticket stays dead
    assert!(matches!(ticket.poll(), PollOutcome::Cancelled));
    assert_baseline(
        &ledger,
        ResourceKind::Sd,
        FuzzCounters {
            admissions: 1,
            hold_count: 1,
            ..FuzzCounters::default()
        },
    );
    assert_baseline(&ledger, ResourceKind::Llm, FuzzCounters::default());
}

/// F3: TTL expiry is a counted eviction, never a silent drop, and an
/// expired ticket cannot take the slot after capacity frees.
#[test]
fn lease_fuzz_f3_ttl_expiry_counts_an_eviction() {
    const TTL: Duration = Duration::from_millis(20);
    let mut config = LedgerConfig::new();
    config.kind_mut(ResourceKind::Sd).ttl = TTL;
    let ledger = Ledger::with_config(config);

    let held = ledger
        .try_acquire_with_demand(ResourceKind::Sd, Demand::for_kind(ResourceKind::Sd))
        .expect("slot held");
    let ticket = ledger
        .enqueue_with_demand(
            ResourceKind::Sd,
            Demand {
                gpu_slots: 1,
                vram_bytes: 32,
                ram_bytes: 64,
                cpu_threads: 1,
            },
        )
        .expect("queued");
    assert!(matches!(ticket.poll(), PollOutcome::Waiting));
    std::thread::sleep(TTL + Duration::from_millis(40));
    assert!(matches!(ticket.poll(), PollOutcome::Expired));
    assert!(!ticket.is_queued());
    assert_eq!(ledger.sweep_expired(), 0, "poll already evicted the waiter");
    drop(held);
    assert!(
        matches!(ticket.poll(), PollOutcome::Cancelled),
        "expired ticket must never acquire freed capacity"
    );
    assert_baseline(
        &ledger,
        ResourceKind::Sd,
        FuzzCounters {
            admissions: 1,
            hold_count: 1,
            evictions: 1,
            ..FuzzCounters::default()
        },
    );
}

/// F4: a normal admit-then-drop frees each field of the supplied demand
/// exactly once (all four dimensions are managed here).
#[test]
fn lease_fuzz_f4_admit_then_drop_frees_exact_demand() {
    let mut config = LedgerConfig::new();
    config.capacities.vram_bytes = 1000;
    config.capacities.ram_bytes = 2000;
    config.capacities.cpu_threads = 4;
    let ledger = Ledger::with_config(config);
    let demand = Demand {
        gpu_slots: 1,
        vram_bytes: 300,
        ram_bytes: 500,
        cpu_threads: 2,
    };
    let lease = ledger
        .try_acquire_with_demand(ResourceKind::Sd, demand)
        .expect("demand fits");
    assert_eq!(ledger.resource_snapshot().committed, committed_of(demand));
    lease.release();
    assert_baseline(
        &ledger,
        ResourceKind::Sd,
        FuzzCounters {
            admissions: 1,
            hold_count: 1,
            ..FuzzCounters::default()
        },
    );
}

/// F5: an engine-crash-style unwind still drops the RAII lease, so
/// supervisor teardown cannot leak the slot.
#[test]
fn lease_fuzz_f5_engine_crash_unwind_releases_lease() {
    let ledger = Ledger::new();
    let demand = Demand {
        gpu_slots: 1,
        vram_bytes: 128,
        ram_bytes: 256,
        cpu_threads: 1,
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _lease = ledger
            .try_acquire_with_demand(ResourceKind::Sd, demand)
            .expect("slot acquired");
        assert_eq!(ledger.stats(ResourceKind::Sd).running, 1);
        panic!("simulated engine crash");
    }));
    assert!(outcome.is_err(), "the simulated crash must unwind");
    assert_baseline(
        &ledger,
        ResourceKind::Sd,
        FuzzCounters {
            admissions: 1,
            hold_count: 1,
            ..FuzzCounters::default()
        },
    );
}

/// F6: an oversized demand is rejected synchronously by both entry
/// points, names the binding dimension, and leaves the queue untouched.
#[test]
fn lease_fuzz_f6_oversized_keeps_queue_and_counters_consistent() {
    let mut config = LedgerConfig::new();
    config.kind_mut(ResourceKind::Sd).queue_cap = 2;
    let ledger = Ledger::with_config(config);
    let queued = ledger
        .enqueue_with_demand(ResourceKind::Sd, Demand::for_kind(ResourceKind::Sd))
        .expect("queued");
    assert!(queued.is_queued());

    let oversized = Demand {
        gpu_slots: 2,
        ..Demand::default()
    };
    assert_eq!(
        ledger
            .try_acquire_with_demand(ResourceKind::Sd, oversized)
            .unwrap_err(),
        AcquireError::Oversized { what: "gpu slots" }
    );
    assert_eq!(
        ledger
            .enqueue_with_demand(ResourceKind::Sd, oversized)
            .unwrap_err(),
        EnqueueError::Oversized { what: "gpu slots" }
    );
    assert!(queued.is_queued(), "rejection must not cancel the waiter");
    assert_eq!(ledger.stats(ResourceKind::Sd).queue_depth, 1);
    assert_eq!(ledger.stats(ResourceKind::Sd).rejections_capacity, 2);
    drop(queued);
    assert_baseline(
        &ledger,
        ResourceKind::Sd,
        FuzzCounters {
            rejections_capacity: 2,
            ..FuzzCounters::default()
        },
    );
}

/// F7: a full queue reports the configured `Retry-After` hint, rejects
/// without reordering existing waiters, and grants the old head first
/// with its own demand intact.
#[test]
fn lease_fuzz_f7_queue_full_preserves_order_and_retry_after() {
    let mut config = LedgerConfig::new();
    config.capacities.vram_bytes = 1000;
    config.kind_mut(ResourceKind::Sd).queue_cap = 2;
    config.kind_mut(ResourceKind::Sd).ttl = Duration::from_secs(5);
    let ledger = Ledger::with_config(config);

    let held = ledger
        .try_acquire_with_demand(
            ResourceKind::Sd,
            Demand {
                gpu_slots: 1,
                vram_bytes: 100,
                ..Demand::default()
            },
        )
        .expect("slot held");
    let first_demand = Demand {
        gpu_slots: 1,
        vram_bytes: 200,
        ..Demand::default()
    };
    let second_demand = Demand {
        gpu_slots: 1,
        vram_bytes: 300,
        ..Demand::default()
    };
    let first = ledger
        .enqueue_with_demand(ResourceKind::Sd, first_demand)
        .expect("first waiter");
    let second = ledger
        .enqueue_with_demand(ResourceKind::Sd, second_demand)
        .expect("second waiter");
    assert_eq!(
        ledger
            .enqueue_with_demand(
                ResourceKind::Sd,
                Demand {
                    gpu_slots: 1,
                    vram_bytes: 400,
                    ..Demand::default()
                },
            )
            .unwrap_err(),
        EnqueueError::QueueFull {
            retry_after: Duration::from_secs(5)
        }
    );
    assert_eq!(ledger.stats(ResourceKind::Sd).queue_depth, 2);
    assert!(matches!(first.poll(), PollOutcome::Waiting));
    assert!(
        matches!(second.poll(), PollOutcome::Waiting),
        "the tail waiter cannot grant ahead of the head"
    );

    assert!(first.cancel(), "remove the head");
    drop(first);
    drop(held); // capacity frees after the rejection
    let PollOutcome::Granted(granted) = second.poll() else {
        panic!("the surviving waiter must grant");
    };
    assert_eq!(
        ledger.resource_snapshot().committed,
        committed_of(second_demand),
        "the QueueFull rejection preserved order and demand"
    );
    drop(granted);
    assert!(matches!(second.poll(), PollOutcome::Cancelled));
    assert_baseline(
        &ledger,
        ResourceKind::Sd,
        FuzzCounters {
            admissions: 2,
            rejections_queue_full: 1,
            wait_count: 1,
            hold_count: 2,
            ..FuzzCounters::default()
        },
    );
}

/// F8: a second drop of a lease and a second cancel of a ticket are
/// no-ops; a dropped `Option<Lease>` cannot release twice.
#[test]
fn lease_fuzz_f8_double_drop_and_double_cancel_are_idempotent() {
    let ledger = Ledger::new();
    let mut lease = Some(
        ledger
            .try_acquire_with_demand(ResourceKind::Sd, Demand::for_kind(ResourceKind::Sd))
            .expect("first lease"),
    );
    drop(lease.take());
    drop(lease.take()); // None: no second release
    assert_eq!(ledger.stats(ResourceKind::Sd).hold_count, 1);

    let held = ledger
        .try_acquire_with_demand(ResourceKind::Sd, Demand::for_kind(ResourceKind::Sd))
        .expect("slot held");
    let ticket = ledger
        .enqueue_with_demand(ResourceKind::Llm, Demand::for_kind(ResourceKind::Llm))
        .expect("queued");
    assert!(ticket.cancel());
    assert!(!ticket.cancel());
    assert!(!ticket.is_queued());
    assert!(matches!(ticket.poll(), PollOutcome::Cancelled));
    drop(ticket); // Drop's cancel is a third, still idempotent, no-op
    drop(held);
    assert_baseline(
        &ledger,
        ResourceKind::Sd,
        FuzzCounters {
            admissions: 2,
            hold_count: 2,
            ..FuzzCounters::default()
        },
    );
    assert_baseline(&ledger, ResourceKind::Llm, FuzzCounters::default());
}

/// Deterministic LCG (MMIX constants) for F9. Fixed seeds make any
/// failing interleave reproducible without a process-wide RNG.
struct LeaseFuzzRng(u64);

impl LeaseFuzzRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x5EED_1D5E_5EED_1D5E)
    }

    /// Uniform in `[0, bound)`; `0` for a zero bound.
    fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            return 0;
        }
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 % bound
    }

    fn index(&mut self, len: usize) -> usize {
        let bound = u64::try_from(len).unwrap_or(u64::MAX);
        usize::try_from(self.below(bound)).unwrap_or(0)
    }
}

/// Independent mirror of committed demand, gauges and event counters,
/// checked after every F9 operation and again after the final drain.
#[derive(Debug, Default)]
struct LeaseFuzzOracle {
    committed: Committed,
    running: u64,
    queue_depth: u64,
    counters: FuzzCounters,
}

impl LeaseFuzzOracle {
    fn grant(&mut self, demand: Demand, from_queue: bool) {
        self.committed.gpu_slots += demand.gpu_slots;
        self.committed.vram_bytes += demand.vram_bytes;
        self.committed.ram_bytes += demand.ram_bytes;
        self.committed.cpu_threads += demand.cpu_threads;
        self.running += 1;
        self.counters.admissions += 1;
        if from_queue {
            self.counters.wait_count += 1;
        }
    }

    fn release(&mut self, demand: Demand) {
        self.committed.gpu_slots -= demand.gpu_slots;
        self.committed.vram_bytes -= demand.vram_bytes;
        self.committed.ram_bytes -= demand.ram_bytes;
        self.committed.cpu_threads -= demand.cpu_threads;
        self.running -= 1;
        self.counters.hold_count += 1;
    }

    fn check(&self, ledger: &Ledger, kind: ResourceKind) {
        let snapshot = ledger.resource_snapshot();
        assert_eq!(
            snapshot.committed, self.committed,
            "aggregate demand drifted"
        );
        let (_, row) = snapshot
            .per_kind
            .iter()
            .find(|(k, _)| *k == kind)
            .expect("kind is in the fixed grid");
        assert_eq!(row.committed, self.committed, "per-kind demand drifted");
        assert_eq!(row.running, self.running, "per-kind running gauge drifted");
        assert_eq!(
            row.queue_depth, self.queue_depth,
            "per-kind queue gauge drifted"
        );
        let stats = ledger.stats(kind);
        assert_eq!(stats.running, self.running, "running gauge drifted");
        assert_eq!(stats.queue_depth, self.queue_depth, "queue gauge drifted");
        assert_eq!(
            stats.admissions, self.counters.admissions,
            "admissions drifted"
        );
        assert_eq!(
            stats.rejections_busy, self.counters.rejections_busy,
            "busy rejections drifted"
        );
        assert_eq!(
            stats.rejections_queue_full, self.counters.rejections_queue_full,
            "queue-full rejections drifted"
        );
        assert_eq!(
            stats.rejections_capacity, self.counters.rejections_capacity,
            "capacity rejections drifted"
        );
        assert_eq!(
            stats.evictions, self.counters.evictions,
            "evictions drifted"
        );
        assert_eq!(
            stats.oom_near_misses, self.counters.oom_near_misses,
            "near-miss counter drifted"
        );
        assert_eq!(
            stats.wait_count, self.counters.wait_count,
            "wait count drifted"
        );
        assert_eq!(
            stats.hold_count, self.counters.hold_count,
            "hold count drifted"
        );
    }
}

/// F9: seeded acquire/enqueue/poll/cancel/drop/sweep interleave checked
/// against the mirror after every step; draining every live lease and
/// ticket must land exactly on the demand baseline.
#[test]
#[allow(clippy::too_many_lines)]
fn lease_fuzz_f9_seeded_interleave_matches_baseline_oracle() {
    const DEMANDS: [Demand; 3] = [
        Demand {
            gpu_slots: 1,
            vram_bytes: 0,
            ram_bytes: 0,
            cpu_threads: 0,
        },
        Demand {
            gpu_slots: 1,
            vram_bytes: 128,
            ram_bytes: 256,
            cpu_threads: 1,
        },
        Demand {
            gpu_slots: 1,
            vram_bytes: 64,
            ram_bytes: 0,
            cpu_threads: 2,
        },
    ];

    for seed in 0..12u64 {
        let mut config = LedgerConfig::new();
        config.capacities.gpu_slots = 2;
        config.capacities.vram_bytes = 1024;
        config.capacities.cpu_threads = 4;
        config.kind_mut(ResourceKind::Sd).queue_cap = 3;
        let ledger = Ledger::with_config(config);
        let mut rng = LeaseFuzzRng::new(seed);
        let mut oracle = LeaseFuzzOracle::default();
        let mut leases: Vec<Option<(Lease<'_>, Demand)>> = Vec::new();
        let mut tickets: Vec<Option<(Ticket<'_>, Demand)>> = Vec::new();
        let mut queued: Vec<usize> = Vec::new(); // ticket slots, FIFO head first

        for _ in 0..48 {
            match rng.below(7) {
                // Fast-path acquire (may barge past the queue by design).
                0 => {
                    let demand = DEMANDS[rng.index(DEMANDS.len())];
                    match ledger.try_acquire_with_demand(ResourceKind::Sd, demand) {
                        Ok(lease) => {
                            oracle.grant(demand, false);
                            leases.push(Some((lease, demand)));
                        }
                        Err(AcquireError::Busy) => oracle.counters.rejections_busy += 1,
                        Err(AcquireError::Oversized { .. }) => {
                            oracle.counters.rejections_capacity += 1;
                        }
                    }
                }
                // Join the bounded queue; the ticket keeps its demand.
                1 => {
                    let demand = DEMANDS[rng.index(DEMANDS.len())];
                    match ledger.enqueue_with_demand(ResourceKind::Sd, demand) {
                        Ok(ticket) => {
                            oracle.queue_depth += 1;
                            tickets.push(Some((ticket, demand)));
                            queued.push(tickets.len() - 1);
                        }
                        Err(EnqueueError::QueueFull { retry_after }) => {
                            assert_eq!(retry_after, Duration::ZERO, "configured queue TTL");
                            oracle.counters.rejections_queue_full += 1;
                        }
                        Err(EnqueueError::Oversized { .. }) => {
                            oracle.counters.rejections_capacity += 1;
                        }
                    }
                }
                // Poll a random queued ticket: only the FIFO head grants.
                2 if !queued.is_empty() => {
                    let idx = rng.index(queued.len());
                    let ticket_slot = queued[idx];
                    let (demand, outcome) = {
                        let (ticket, demand) = tickets[ticket_slot]
                            .as_ref()
                            .expect("queued ticket is live");
                        (*demand, ticket.poll())
                    };
                    match outcome {
                        PollOutcome::Granted(lease) => {
                            assert_eq!(idx, 0, "queued grant jumped the FIFO head");
                            oracle.queue_depth -= 1;
                            oracle.grant(demand, true);
                            queued.remove(idx);
                            leases.push(Some((lease, demand)));
                        }
                        PollOutcome::Waiting => {}
                        other => panic!("unexpected poll outcome: {other:?}"),
                    }
                }
                // Explicit cancel removes one waiter.
                3 if !queued.is_empty() => {
                    let idx = rng.index(queued.len());
                    let ticket_slot = queued[idx];
                    let cancelled = tickets[ticket_slot]
                        .as_ref()
                        .expect("queued ticket is live")
                        .0
                        .cancel();
                    assert!(cancelled, "a queued ticket must cancel once");
                    oracle.queue_depth -= 1;
                    queued.remove(idx);
                }
                // RAII lease exit (drop path).
                4 if leases.iter().any(Option::is_some) => {
                    let idx = rng.index(leases.len());
                    if let Some((lease, demand)) = leases[idx].take() {
                        drop(lease);
                        oracle.release(demand);
                    }
                }
                // Drop a queued ticket (cancel-on-drop path).
                5 if !queued.is_empty() => {
                    let idx = rng.index(queued.len());
                    let ticket_slot = queued[idx];
                    let (ticket, _) = tickets[ticket_slot].take().expect("queued ticket is live");
                    drop(ticket);
                    oracle.queue_depth -= 1;
                    queued.remove(idx);
                }
                // A zero TTL never expires anything (F3 covers TTL).
                6 => assert_eq!(ledger.sweep_expired(), 0, "zero TTL must not evict"),
                _ => {}
            }
            oracle.check(&ledger, ResourceKind::Sd);
        }

        // Drain: every lease exits, every surviving ticket cancels on
        // drop. The mirror must land on the exact zero-demand baseline.
        for slot in &mut leases {
            if let Some((lease, demand)) = slot.take() {
                drop(lease);
                oracle.release(demand);
            }
        }
        for ticket_slot in queued.iter().copied() {
            let (ticket, _) = tickets[ticket_slot].take().expect("queued ticket is live");
            drop(ticket);
            oracle.queue_depth -= 1;
        }
        assert_eq!(oracle.committed, Committed::default(), "oracle demand leak");
        assert_eq!(oracle.running, 0, "oracle running leak");
        assert_eq!(oracle.queue_depth, 0, "oracle queue leak");
        oracle.check(&ledger, ResourceKind::Sd);
        assert_baseline(&ledger, ResourceKind::Sd, oracle.counters);
    }
}
