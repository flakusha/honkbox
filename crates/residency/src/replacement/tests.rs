//! Table-driven replacement-arithmetic contract
//! (TASK-residency-vram-exclude-incoming) plus the model-binding gate
//! invariants (TASK-model-mutation-release-gate).

use super::*;
use std::time::Duration;

use crate::{KindSettings, LedgerConfig, ResourceKind};

const GIB: u64 = 1024 * 1024 * 1024;

/// A ledger with a 16 GiB VRAM budget and roomy GPU slots (the slot
/// dimension is not under test here).
fn budgeted_ledger() -> Ledger {
    let mut config = LedgerConfig::new();
    config.capacities.gpu_slots = 8;
    config.capacities.vram_bytes = 16 * GIB;
    config.kinds[ResourceKind::Llm.slot()] = KindSettings {
        queue_cap: 1,
        ttl: Duration::ZERO,
        demand: crate::Demand::for_kind(ResourceKind::Llm),
        exclusive: false,
    };
    Ledger::with_config(config)
}

/// One LLM-shaped demand carrying `vram` VRAM bytes.
fn vram_demand(vram: u64) -> Demand {
    Demand {
        vram_bytes: vram,
        ..Demand::for_kind(ResourceKind::Llm)
    }
}

/// One replacement-arithmetic decision row.
struct Row {
    name: &'static str,
    /// `(host, vram)` leases held before the replacement attempt.
    residents: &'static [(&'static str, u64)],
    /// The host whose replacement is being admitted.
    incoming_host: &'static str,
    incoming_vram: u64,
    admitted: bool,
}

const REPLACEMENT_ROWS: &[Row] = &[
    // Sole-resident replacement: the host's own 12 GiB is NOT another
    // resident, so 12 GiB -> 14 GiB on a 16 GiB budget is admitted.
    Row {
        name: "sole-resident replacement admitted",
        residents: &[("host-a", 12 * GIB)],
        incoming_host: "host-a",
        incoming_vram: 14 * GIB,
        admitted: true,
    },
    // Multi-resident, exactly fills the budget after exclusion.
    Row {
        name: "multi-resident fills budget exactly",
        residents: &[("host-a", 6 * GIB), ("host-b", 6 * GIB)],
        incoming_host: "host-a",
        incoming_vram: 10 * GIB,
        admitted: true,
    },
    // A genuinely full budget still rejects: exclusion only removes the
    // incoming host's OWN bytes, never another resident's.
    Row {
        name: "multi-resident over-commit rejected",
        residents: &[("host-a", 10 * GIB), ("host-b", 6 * GIB)],
        incoming_host: "host-a",
        incoming_vram: 12 * GIB,
        admitted: false,
    },
    // Unmanaged (zero-byte) VRAM demand is unchanged: nothing to commit.
    Row {
        name: "zero-vram replacement admitted",
        residents: &[("host-a", 14 * GIB)],
        incoming_host: "host-a",
        incoming_vram: 0,
        admitted: true,
    },
];

#[test]
fn replacement_budget_table() {
    for row in REPLACEMENT_ROWS {
        let ledger = budgeted_ledger();
        // The resident leases must stay alive for the whole row: a dropped
        // lease releases its per-host commitment by design.
        let mut residents = Vec::new();
        for (host, vram) in row.residents {
            residents.push(
                ledger
                    .try_acquire_for_host(ResourceKind::Llm, vram_demand(*vram), host)
                    .unwrap_or_else(|err| panic!("{}: resident {host} refused: {err}", row.name)),
            );
            assert_eq!(
                ledger.committed_for_host(host),
                *vram,
                "{}: per-host commitment must track the resident",
                row.name
            );
        }
        let subject = LeaseSubject {
            host_id: Some(row.incoming_host.to_owned()),
            model_slug: None,
        };
        let admitted = ledger
            .try_acquire_replacement(ResourceKind::Llm, vram_demand(row.incoming_vram), &subject)
            .is_ok();
        assert_eq!(admitted, row.admitted, "row: {}", row.name);
        if admitted {
            // Dropping the replacement lease frees its per-host bytes
            // cleanly: the host is back to exactly its resident sum.
            let before: u64 = row
                .residents
                .iter()
                .filter(|(host, _)| *host == row.incoming_host)
                .map(|(_, vram)| *vram)
                .sum();
            let replacement = ledger
                .try_acquire_replacement(
                    ResourceKind::Llm,
                    vram_demand(row.incoming_vram),
                    &subject,
                )
                .expect("second identical replacement also admitted");
            drop(replacement);
            assert_eq!(
                ledger.committed_for_host(row.incoming_host),
                before,
                "{}: dropped replacement must free its per-host bytes",
                row.name
            );
        }
    }
}

#[test]
fn underflow_floors_at_zero() {
    assert_eq!(effective_other_vram(5, 9), 0);
    assert_eq!(effective_other_vram(9, 5), 4);
    assert_eq!(effective_other_vram(0, 0), 0);
}

#[test]
fn lease_drop_frees_per_host_bytes() {
    let ledger = budgeted_ledger();
    let lease = ledger
        .try_acquire_for_host(ResourceKind::Llm, vram_demand(12 * GIB), "host-a")
        .expect("sole resident admitted");
    assert_eq!(ledger.committed_for_host("host-a"), 12 * GIB);
    drop(lease);
    assert_eq!(ledger.committed_for_host("host-a"), 0);
    // The freed budget admits a large replacement for another host.
    let subject = LeaseSubject {
        host_id: Some("host-b".to_owned()),
        model_slug: None,
    };
    ledger
        .try_acquire_replacement(ResourceKind::Llm, vram_demand(14 * GIB), &subject)
        .expect("freed budget admits host-b");
}

#[test]
fn unmanaged_budget_never_rejects_a_replacement() {
    let ledger = Ledger::new(); // vram budget 0 = unmanaged
    let subject = LeaseSubject {
        host_id: Some("host-a".to_owned()),
        model_slug: None,
    };
    ledger
        .try_acquire_replacement(ResourceKind::Llm, vram_demand(u64::MAX), &subject)
        .expect("unmanaged budget never rejects");
    // Diagnostics agree: budget 0 => admitted, nothing excluded.
    let diagnostic = ledger.replacement_diagnostic(vram_demand(u64::MAX), &subject);
    assert!(diagnostic.admitted);
    assert_eq!(diagnostic.budget_bytes, 0);
    assert_eq!(diagnostic.excluded_host_bytes, 0);
    assert_eq!(diagnostic.other_residents_bytes, 0);
}

#[test]
fn diagnostic_names_excluded_host_and_other_residents() {
    let ledger = budgeted_ledger();
    // The resident leases must stay alive: dropping one releases its
    // per-host commitment by design.
    // Bound (not dropped): a dropped lease releases its per-host
    // commitment, which would void the exclusion arithmetic under test.
    let _resident_a = ledger
        .try_acquire_for_host(ResourceKind::Llm, vram_demand(12 * GIB), "host-a")
        .expect("resident admitted");
    let _resident_b = ledger
        .try_acquire_for_host(ResourceKind::Llm, vram_demand(3 * GIB), "host-b")
        .expect("second resident admitted");
    let subject = LeaseSubject {
        host_id: Some("host-a".to_owned()),
        model_slug: None,
    };
    let diagnostic = ledger.replacement_diagnostic(vram_demand(14 * GIB), &subject);
    assert_eq!(diagnostic.incoming_host.as_deref(), Some("host-a"));
    assert_eq!(diagnostic.excluded_host_bytes, 12 * GIB);
    assert_eq!(diagnostic.other_residents_bytes, 3 * GIB);
    assert_eq!(diagnostic.budget_bytes, 16 * GIB);
    // 3 + 14 > 16: a genuine over-commit is never turned into an admission.
    assert!(!diagnostic.admitted);
}

#[test]
fn model_binding_gate_counts_and_releases() {
    let ledger = Ledger::new();
    let mut lease = ledger
        .try_acquire_for_model(
            ResourceKind::Llm,
            Demand {
                gpu_slots: 0,
                ..Demand::default()
            },
            "m1",
        )
        .expect("CPU-only lease admitted");
    assert_eq!(ledger.active_leases_for_model("m1"), 1);
    let busy = ledger
        .ensure_model_unleased("m1")
        .expect_err("bound model is busy");
    assert_eq!(busy.code(), "model_busy");
    assert_eq!(busy.active_leases, 1);
    assert_eq!(busy.model_slug, "m1");
    // Unrelated models stay mutable while m1 is leased.
    ledger
        .ensure_model_unleased("m2")
        .expect("unrelated model is unleased");
    // Re-binding replaces the count; dropping the lease releases it once.
    lease.bind_model("m2");
    assert_eq!(ledger.active_leases_for_model("m1"), 0);
    assert_eq!(ledger.active_leases_for_model("m2"), 1);
    assert_eq!(lease.model_slug(), Some("m2"));
    lease.bind_model("m2");
    assert_eq!(
        ledger.active_leases_for_model("m2"),
        1,
        "re-bind is a no-op"
    );
    drop(lease);
    assert_eq!(ledger.active_leases_for_model("m2"), 0);
}

#[test]
fn replacement_subject_can_bind_a_model() {
    let ledger = budgeted_ledger();
    let subject = LeaseSubject {
        host_id: Some("host-a".to_owned()),
        model_slug: Some("m1".to_owned()),
    };
    let lease = ledger
        .try_acquire_replacement(ResourceKind::Llm, vram_demand(2 * GIB), &subject)
        .expect("replacement admitted");
    assert_eq!(lease.model_slug(), Some("m1"));
    ledger
        .ensure_model_unleased("m1")
        .expect_err("replacement lease keeps the gate closed");
    drop(lease);
    ledger
        .ensure_model_unleased("m1")
        .expect("dropped replacement lease reopens the gate");
}
