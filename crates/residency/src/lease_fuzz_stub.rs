//! Disconnected deterministic lease-baseline fuzz driver (MC-17).
//!
//! This file is intentionally not wired from `lib.rs`. Compile it directly
//! with `rustc --test` to exercise the real residency implementation without
//! adding a dependency or changing production module wiring.

#![allow(dead_code)]

#[path = "lib.rs"]
pub mod residency;

pub use residency::{DemandSource, MemoryDemand};

use residency::{
    AcquireError, Committed, Demand, EnqueueError, KindResourceSnapshot, Ledger, LedgerConfig,
    PollOutcome, ResourceKind,
};
use std::time::Duration;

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
const D3: Demand = Demand {
    gpu_slots: 1,
    vram_bytes: 256,
    ram_bytes: 512,
    cpu_threads: 1,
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

fn config() -> LedgerConfig {
    let mut config = LedgerConfig::new();
    config.capacities.gpu_slots = 2;
    config.capacities.vram_bytes = 1024;
    config.capacities.ram_bytes = 2048;
    config.capacities.cpu_threads = 4;
    config
}

fn committed_of(demand: Demand) -> Committed {
    Committed {
        gpu_slots: demand.gpu_slots,
        vram_bytes: demand.vram_bytes,
        ram_bytes: demand.ram_bytes,
        cpu_threads: demand.cpu_threads,
    }
}

fn assert_idle(ledger: &Ledger) {
    let snapshot = ledger.resource_snapshot();
    assert_eq!(snapshot.committed, Committed::default(), "aggregate leak");
    for (kind, row) in snapshot.per_kind {
        assert_eq!(
            row,
            KindResourceSnapshot::default(),
            "kind {} did not return to baseline",
            kind.label()
        );
        let stats = ledger.stats(kind);
        assert_eq!(stats.running, 0, "kind {} running leak", kind.label());
        assert_eq!(stats.queue_depth, 0, "kind {} queue leak", kind.label());
    }
}

#[cfg(test)]
#[path = "lease_fuzz_stub/tests.rs"]
mod tests;
