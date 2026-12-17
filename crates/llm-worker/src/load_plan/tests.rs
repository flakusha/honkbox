use super::LlmLoadPlan;
use honkbox_residency::{AcquireError, Ledger, LedgerConfig};

fn model_file(bytes: usize) -> std::path::PathBuf {
    let path = honkbox_residency::bucket_dir("llm-worker-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-load-plan-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
    std::fs::write(&path, vec![0_u8; bytes]).expect("write test model");
    path
}

#[test]
fn load_plan_keeps_quant_unknown_unless_probed_identity_is_supplied() {
    let path = model_file(16);
    let unknown = LlmLoadPlan::new(path.clone(), crate::LlmOptions::default());
    assert_eq!(unknown.quant(), None);

    let known =
        LlmLoadPlan::new(path.clone(), crate::LlmOptions::default()).with_quant(Some("Q4_K_M"));
    assert_eq!(known.quant(), Some("Q4_K_M"));
    let _ = std::fs::remove_file(path);
}

#[test]
fn over_budget_plan_is_refused_before_a_load_can_start() {
    let path = model_file(400);
    let options = crate::LlmOptions {
        vram_budget_bytes: Some(100),
        ..Default::default()
    };
    let plan = LlmLoadPlan::new(path.clone(), options);
    assert!(plan.demand().vram_bytes >= 1600);

    let mut config = LedgerConfig::new();
    config.capacities.vram_bytes = 1_000;
    let ledger = Ledger::with_config(config);
    assert!(matches!(
        plan.admit(&ledger),
        Err(AcquireError::Oversized {
            what: "vram budget"
        })
    ));
    let _ = std::fs::remove_file(path);
}

#[test]
fn within_budget_plan_holds_the_slot_until_dropped() {
    let path = model_file(400);
    let plan = LlmLoadPlan::new(path.clone(), crate::LlmOptions::default());
    let mut config = LedgerConfig::new();
    config.capacities.vram_bytes = 10_000;
    let ledger = Ledger::with_config(config);
    let lease = plan.admit(&ledger).expect("admit");
    assert_eq!(
        ledger.stats(honkbox_residency::ResourceKind::Llm).running,
        1
    );
    drop(lease);
    assert_eq!(
        ledger.stats(honkbox_residency::ResourceKind::Llm).running,
        0
    );
    let _ = std::fs::remove_file(path);
}
