//! Device-axis and affinity tests (`TASK-multi-gpu-device-axis`).
//!
//! Uses injected multi-GPU device inventories on isolated `Ledger` instances —
//! no real second GPU, no shared global state.

use super::{
    AcquireError, Demand, DeviceAffinity, DeviceId, DeviceSlot, EnqueueError, Ledger, LedgerConfig,
    PollOutcome, ResourceKind,
};

fn two_gpu_ledger() -> Ledger {
    let config = LedgerConfig::new();
    Ledger::with_devices(config, vec![DeviceSlot::single(0), DeviceSlot::single(1)])
}

#[test]
fn default_single_slot_ledger_picks_gpu_zero_and_keeps_mutual_exclusion() {
    let ledger = Ledger::new();
    let first = ledger
        .try_acquire(ResourceKind::Sd)
        .expect("default single slot grants");
    assert_eq!(first.device_id(), Some(DeviceId::new(0)));
    assert_eq!(first.device_name(), Some("gpu:0"));
    assert_eq!(
        ledger.try_acquire(ResourceKind::Llm).unwrap_err(),
        AcquireError::Busy
    );
    let info = ledger.admission_info();
    assert_eq!(info.gpu_slots, 1);
    assert_eq!(info.devices, vec!["gpu:0".to_owned()]);
    drop(first);

    let second = ledger
        .try_acquire(ResourceKind::Llm)
        .expect("slot freed after drop");
    assert_eq!(second.device_id(), Some(DeviceId::new(0)));
}

#[test]
fn multi_device_inventory_routes_any_affinity_without_sharing_a_device() {
    let ledger = two_gpu_ledger();
    let first = ledger
        .try_acquire(ResourceKind::Sd)
        .expect("first GPU job admitted");
    let second = ledger
        .try_acquire(ResourceKind::Llm)
        .expect("second GPU job admitted on second device");

    assert_ne!(
        first.device_id(),
        second.device_id(),
        "two mutually exclusive jobs must never land on the same device"
    );
    assert_eq!(first.device_id(), Some(DeviceId::new(0)));
    assert_eq!(second.device_id(), Some(DeviceId::new(1)));

    // Both devices are now occupied: a third exclusive GPU job is Busy.
    assert_eq!(
        ledger.try_acquire(ResourceKind::Embed).unwrap_err(),
        AcquireError::Busy
    );

    // Dropping the first lease frees gpu:0 for the next job.
    drop(first);
    let third = ledger
        .try_acquire(ResourceKind::Embed)
        .expect("gpu:0 free after drop");
    assert_eq!(third.device_id(), Some(DeviceId::new(0)));
}

#[test]
fn only_affinity_pins_device_and_rejects_second_exclusive_job_on_same_device() {
    let ledger = two_gpu_ledger();
    let gpu1 = DeviceId::new(1);
    let demand = Demand::for_kind(ResourceKind::Sd).with_affinity(DeviceAffinity::Only(gpu1));

    let first = ledger
        .try_acquire_on(ResourceKind::Sd, demand)
        .expect("gpu:1 admitted");
    assert_eq!(first.device_id(), Some(gpu1));
    assert_eq!(first.device_name(), Some("gpu:1"));

    // Even though gpu:0 is completely idle, Only(gpu:1) must NOT steal gpu:0
    // or assign a second exclusive job to gpu:1.
    assert_eq!(
        ledger
            .try_acquire_on(ResourceKind::Llm, demand)
            .unwrap_err(),
        AcquireError::Busy
    );

    // Meanwhile a job targeting gpu:0 succeeds immediately.
    let on_zero = ledger
        .try_acquire_on(
            ResourceKind::Llm,
            Demand::for_kind(ResourceKind::Llm)
                .with_affinity(DeviceAffinity::Only(DeviceId::new(0))),
        )
        .expect("gpu:0 still idle");
    assert_eq!(on_zero.device_id(), Some(DeviceId::new(0)));
}

#[test]
fn prefer_affinity_uses_preferred_when_free_and_falls_back_when_busy() {
    let ledger = two_gpu_ledger();
    let prefer_one =
        Demand::for_kind(ResourceKind::Sd).with_affinity(DeviceAffinity::Prefer(DeviceId::new(1)));

    let first = ledger
        .try_acquire_on(ResourceKind::Sd, prefer_one)
        .expect("preferred gpu:1 free");
    assert_eq!(first.device_id(), Some(DeviceId::new(1)));

    let second = ledger
        .try_acquire_on(ResourceKind::Llm, prefer_one)
        .expect("falls back to free gpu:0");
    assert_eq!(second.device_id(), Some(DeviceId::new(0)));
}

#[test]
fn unknown_device_affinity_is_oversized_hard_rejection() {
    let ledger = two_gpu_ledger();
    let unknown =
        Demand::for_kind(ResourceKind::Sd).with_affinity(DeviceAffinity::Only(DeviceId::new(99)));

    assert_eq!(
        ledger
            .try_acquire_on(ResourceKind::Sd, unknown)
            .unwrap_err(),
        AcquireError::Oversized {
            what: "device affinity"
        }
    );
    assert_eq!(
        ledger.enqueue_on(ResourceKind::Sd, unknown).unwrap_err(),
        EnqueueError::Oversized {
            what: "device affinity"
        }
    );
}

#[test]
fn queued_ticket_honors_device_affinity_across_release() {
    let ledger = two_gpu_ledger();
    let gpu0 = DeviceId::new(0);
    let only_zero = Demand::for_kind(ResourceKind::Sd).with_affinity(DeviceAffinity::Only(gpu0));

    let held = ledger
        .try_acquire_on(ResourceKind::Sd, only_zero)
        .expect("gpu:0 acquired");
    let ticket = ledger
        .enqueue_on(ResourceKind::Sd, only_zero)
        .expect("waiter queued for gpu:0");

    // gpu:1 is free, yet ticket pinned to gpu:0 must stay Waiting.
    assert!(matches!(ticket.poll(), PollOutcome::Waiting));

    drop(held);
    match ticket.poll() {
        PollOutcome::Granted(lease) => {
            assert_eq!(lease.device_id(), Some(gpu0));
            assert_eq!(lease.device_name(), Some("gpu:0"));
        }
        other => panic!("expected Granted on gpu:0, got {other:?}"),
    }
}

#[test]
fn cpu_only_demand_binds_no_gpu_device_and_never_contends_with_gpu_slots() {
    let ledger = Ledger::new();
    let gpu_lease = ledger.try_acquire(ResourceKind::Sd).expect("gpu:0 leased");
    assert_eq!(gpu_lease.device_id(), Some(DeviceId::new(0)));

    let cpu_lease = ledger
        .try_acquire(ResourceKind::Cpu)
        .expect("cpu-only lease never contends with GPU slots");
    assert_eq!(cpu_lease.device_id(), None);
    assert_eq!(cpu_lease.device_name(), None);
}

#[test]
fn exclusive_job_never_shares_multi_slot_device_with_running_lease() {
    let mut config = LedgerConfig::new();
    config.capacities.gpu_slots = 4;
    let devices = vec![
        DeviceSlot::with_capacity(DeviceId::new(0), "gpu:0", 2, 0),
        DeviceSlot::with_capacity(DeviceId::new(1), "gpu:1", 2, 0),
    ];
    let ledger = Ledger::with_devices(config, devices);

    let interactive = ledger
        .try_acquire_on(
            ResourceKind::Sd,
            Demand::for_kind(ResourceKind::Sd)
                .with_affinity(DeviceAffinity::Only(DeviceId::new(0))),
        )
        .expect("sd on gpu:0");
    assert_eq!(interactive.device_id(), Some(DeviceId::new(0)));

    // Training is exclusive: cannot land on gpu:0 (already has running lease),
    // so it lands on idle gpu:1.
    let training = ledger
        .try_acquire(ResourceKind::Training)
        .expect("training lands on idle gpu:1");
    assert_eq!(training.device_id(), Some(DeviceId::new(1)));

    // Another interactive job targeting gpu:1 is refused while exclusive
    // training holds gpu:1, even though gpu:1 has 2 raw slots.
    assert_eq!(
        ledger
            .try_acquire_on(
                ResourceKind::Llm,
                Demand::for_kind(ResourceKind::Llm)
                    .with_affinity(DeviceAffinity::Only(DeviceId::new(1))),
            )
            .unwrap_err(),
        AcquireError::Busy
    );
}
