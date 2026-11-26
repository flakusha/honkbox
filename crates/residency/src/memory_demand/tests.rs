use super::MemoryDemand;
use crate::DemandSource;

fn sample() -> MemoryDemand {
    MemoryDemand {
        weights_bytes: 4_000,
        projector_bytes: 300,
        kv_bytes: 1_000,
        scratch_bytes: 200,
        ram_bytes: 500,
        headroom_bytes: 100,
        measured: false,
        source: DemandSource::Estimated,
    }
}

#[test]
fn decomposition_sums_totals() {
    let d = sample();
    // VRAM includes the device-side headroom margin.
    assert_eq!(d.vram_total_bytes(), 5_600);
    assert_eq!(d.ram_total_bytes(), 500);
    let demand = d.to_demand();
    assert_eq!(demand.vram_bytes, 5_600);
    assert_eq!(demand.ram_bytes, 500);
    assert_eq!(demand.gpu_slots, 1);
    assert_eq!(demand.cpu_threads, 0);
    assert_eq!(d.over_budget_bytes(0), 0);
    assert_eq!(d.over_budget_bytes(5_000), 600);
    assert_eq!(d.over_budget_bytes(10_000), 0);
}

#[test]
fn saturating_math_never_panics() {
    let d = MemoryDemand {
        weights_bytes: u64::MAX,
        scratch_bytes: u64::MAX,
        ram_bytes: u64::MAX,
        headroom_bytes: u64::MAX,
        ..MemoryDemand::default()
    };
    assert_eq!(d.vram_total_bytes(), u64::MAX);
    assert_eq!(d.ram_total_bytes(), u64::MAX);
}

#[test]
fn clamp_reduces_kv_only_and_relabels() {
    let d = sample();
    // Budget 5_000: non-KV part (4_600) fits; the 600-byte excess is
    // taken from KV alone.
    let c = d.clamped_to_budget(5_000);
    assert_eq!(c.source, DemandSource::Clamped);
    assert_eq!(c.kv_bytes, 400);
    assert_eq!(c.vram_total_bytes(), 5_000);
    // Inelastic components are untouched.
    assert_eq!(c.weights_bytes, 4_000);
    assert_eq!(c.projector_bytes, 300);
    assert_eq!(c.scratch_bytes, 200);
    assert_eq!(c.headroom_bytes, 100);
    assert_eq!(c.ram_total_bytes(), 500);
    assert_eq!(c.over_budget_bytes(5_000), 0);
}

#[test]
fn clamp_relables_only_when_bytes_removed() {
    let d = sample();
    let satisfied = d.clamped_to_budget(6_000);
    assert_eq!(satisfied, d);
    assert_eq!(satisfied.source, DemandSource::Estimated);
}

#[test]
fn inelastic_over_budget_plan_is_refused_not_clamped() {
    let mut d = sample();
    d.measured = true;
    d.source = DemandSource::Measured;
    // Non-KV part (4_600) alone exceeds the 1_000 budget: nothing is
    // removed and the source stays Measured; admission must refuse.
    let refused = d.clamped_to_budget(1_000);
    assert_eq!(refused, d);
    assert_eq!(refused.source, DemandSource::Measured);
    assert!(refused.measured);
    assert_eq!(refused.over_budget_bytes(1_000), 4_600);
    // Budget 0 = unmanaged: unchanged, never over budget.
    let unmanaged = d.clamped_to_budget(0);
    assert_eq!(unmanaged, d);
    assert_eq!(unmanaged.over_budget_bytes(0), 0);
}

#[test]
fn mapping_never_understates_vram_on_unknown_components() {
    // Unmeasured components entered as upper bounds still count fully,
    // headroom included.
    let d = sample();
    let demand = d.to_demand();
    assert!(demand.vram_bytes >= d.weights_bytes + d.projector_bytes + d.headroom_bytes);
    assert!(demand.vram_bytes >= d.vram_total_bytes());
    // A clamped estimate never reports more than the budget.
    let c = d.clamped_to_budget(4_800);
    assert!(c.to_demand().vram_bytes <= 4_800);
    assert_eq!(c.source, DemandSource::Clamped);
}

#[test]
fn readout_label_covers_every_source() {
    for (source, word) in [
        (DemandSource::Estimated, "estimated"),
        (DemandSource::Clamped, "clamped"),
        (DemandSource::Measured, "measured"),
    ] {
        let mut d = sample();
        d.source = source;
        assert_eq!(d.source.is_measured(), source == DemandSource::Measured);
        let text = d.to_string();
        assert!(
            text.contains(&format!("memory demand ({word})")),
            "label {word} missing from readout: {text}"
        );
    }
}
