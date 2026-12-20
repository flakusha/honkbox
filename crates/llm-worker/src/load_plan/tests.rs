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

// --- `MoE` expert-cache admission (TASK-llm-moe-cache-exposure) ---

fn le_bytes(v: &mut Vec<u8>, value: u64, width: usize) {
    v.extend_from_slice(&value.to_le_bytes()[..width]);
}

fn push_string(v: &mut Vec<u8>, s: &str) {
    let len = u64::try_from(s.len()).expect("string length");
    le_bytes(v, len, 8);
    v.extend_from_slice(s.as_bytes());
}

fn kv_u32(v: &mut Vec<u8>, key: &str, value: u32) {
    push_string(v, key);
    le_bytes(v, 4, 4); // GGUF value type u32
    le_bytes(v, u64::from(value), 4);
}

fn tensor_info(v: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32) {
    push_string(v, name);
    let n_dims = u32::try_from(dims.len()).expect("dims count");
    le_bytes(v, u64::from(n_dims), 4);
    for dim in dims {
        le_bytes(v, *dim, 8);
    }
    le_bytes(v, u64::from(ty), 4);
    le_bytes(v, 0, 8); // data offset (unused by the probe)
}

fn tmp_path(tag: &str) -> std::path::PathBuf {
    honkbox_residency::bucket_dir("llm-worker-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-load-plan-d3-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ))
}

fn write_gguf(
    path: &std::path::Path,
    kv_count: u64,
    kvs: &[u8],
    tensor_count: u64,
    tensors: &[u8],
) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    le_bytes(&mut bytes, 3, 4); // version
    le_bytes(&mut bytes, tensor_count, 8);
    le_bytes(&mut bytes, kv_count, 8);
    bytes.extend_from_slice(kvs);
    bytes.extend_from_slice(tensors);
    std::fs::write(path, &bytes).expect("write gguf fixture");
}

/// A synthetic Qwen-style `MoE` header: 2 blocks, 4 experts, 2 used per
/// token, embedding 8, expert FFN 16.
fn moe_kvs() -> (u64, Vec<u8>) {
    let mut v = Vec::new();
    kv_u32(&mut v, "llama.expert_count", 4);
    kv_u32(&mut v, "llama.expert_used_count", 2);
    kv_u32(&mut v, "llama.embedding_length", 8);
    kv_u32(&mut v, "llama.block_count", 2);
    kv_u32(&mut v, "llama.expert_feed_forward_length", 16);
    (5, v)
}

/// Per block three expert stacks (gate/up/down) of dims [8, 16, 4] in F16 =
/// 8 * 16 * 4 * 2 = 1024 bytes each; 2 blocks -> 6144 total. One dense
/// attention tensor that must NOT be counted.
fn expert_tensors() -> (u64, Vec<u8>) {
    let mut v = Vec::new();
    for block in 0..2_u32 {
        for part in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            tensor_info(
                &mut v,
                &format!("blk.{block}.{part}.weight"),
                &[8, 16, 4],
                1,
            );
        }
    }
    tensor_info(&mut v, "blk.0.attn_q.weight", &[8, 8], 1);
    (7, v)
}

fn moe_options(bytes: u64) -> crate::LlmOptions {
    crate::LlmOptions {
        moe_cache: crate::MoeCacheSettings {
            bytes: Some(bytes),
            cpu_share: None,
        },
        ..Default::default()
    }
}

#[test]
fn moe_cache_demand_books_header_derived_expert_bytes() {
    let path = tmp_path("header");
    let (kv_count, kvs) = moe_kvs();
    let (tensor_count, tensors) = expert_tensors();
    write_gguf(&path, kv_count, &kvs, tensor_count, &tensors);
    let file_len = std::fs::metadata(&path).expect("stat").len();

    let plan = LlmLoadPlan::new(path.clone(), moe_options(1 << 20));
    let demand = plan.memory_demand();
    // Six F16 [8,16,4] expert tensors = 6144 bytes; the dense tensor excluded.
    assert_eq!(demand.scratch_bytes, 6_144);
    assert_eq!(demand.weights_bytes, file_len.saturating_mul(4));
    assert_eq!(demand.kv_bytes, 0);
    assert_eq!(demand.ram_bytes, 0);
    let _ = std::fs::remove_file(path);
}

#[test]
fn moe_cache_demand_is_clamped_by_the_configured_cap() {
    let path = tmp_path("clamp");
    let (kv_count, kvs) = moe_kvs();
    let (tensor_count, tensors) = expert_tensors();
    write_gguf(&path, kv_count, &kvs, tensor_count, &tensors);

    let plan = LlmLoadPlan::new(path.clone(), moe_options(3_000));
    assert_eq!(plan.memory_demand().scratch_bytes, 3_000);
    let _ = std::fs::remove_file(path);
}

#[test]
fn moe_cache_demand_degrades_to_the_scalar_formula_when_tensors_are_unreadable() {
    let path = tmp_path("scalars");
    let (kv_count, kvs) = moe_kvs();
    // The count promises three tensors but the file ends after the KVs.
    write_gguf(&path, kv_count, &kvs, 3, b"");
    // 2 blocks * 4 experts * 3 stacks * 8 embedding * 16 ffn * 4 = 12288.
    let plan = LlmLoadPlan::new(path.clone(), moe_options(1 << 20));
    assert_eq!(plan.memory_demand().scratch_bytes, 12_288);
    let _ = std::fs::remove_file(path);
}

#[test]
fn moe_cache_demand_falls_back_to_the_cap_when_the_header_is_unreadable() {
    // Missing file.
    let missing = tmp_path("missing");
    let plan = LlmLoadPlan::new(missing.clone(), moe_options(12_345));
    assert_eq!(plan.memory_demand().scratch_bytes, 12_345);

    // Not a GGUF at all.
    let junk = tmp_path("junk");
    std::fs::write(&junk, b"not a gguf").expect("write junk");
    let plan = LlmLoadPlan::new(junk.clone(), moe_options(12_345));
    assert_eq!(plan.memory_demand().scratch_bytes, 12_345);

    // GGUF magic but an unsupported header version.
    let mut v3 = Vec::new();
    v3.extend_from_slice(b"GGUF");
    le_bytes(&mut v3, 2, 4);
    let old_version = tmp_path("v2");
    std::fs::write(&old_version, &v3).expect("write v2");
    let plan = LlmLoadPlan::new(old_version.clone(), moe_options(12_345));
    assert_eq!(plan.memory_demand().scratch_bytes, 12_345);
    let _ = std::fs::remove_file(junk);
    let _ = std::fs::remove_file(old_version);
}

#[test]
fn non_moe_demand_is_byte_identical_without_the_cache_option() {
    let path = tmp_path("nonmoe");
    let (kv_count, kvs) = moe_kvs();
    let (tensor_count, tensors) = expert_tensors();
    write_gguf(&path, kv_count, &kvs, tensor_count, &tensors);
    let file_len = std::fs::metadata(&path).expect("stat").len();

    // Default options: the expert cache is disabled, nothing booked.
    let plan = LlmLoadPlan::new(path.clone(), crate::LlmOptions::default());
    let demand = plan.memory_demand();
    assert_eq!(demand.scratch_bytes, 0);
    assert_eq!(demand.kv_bytes, 0);
    assert_eq!(demand.ram_bytes, 0);
    assert_eq!(demand.weights_bytes, file_len.saturating_mul(4));
    assert!(!demand.measured);
    assert_eq!(demand.source, honkbox_residency::DemandSource::Estimated);

    // The KV-ceiling path is untouched by the expert-cache booking.
    let options = crate::LlmOptions {
        vram_budget_bytes: Some(100),
        offload_kqv: true,
        ..Default::default()
    };
    let plan = LlmLoadPlan::new(path.clone(), options);
    let demand = plan.memory_demand();
    assert_eq!(demand.kv_bytes, 100);
    assert_eq!(demand.scratch_bytes, 0);
    let _ = std::fs::remove_file(path);
}

#[test]
fn moe_cache_demand_is_zero_for_a_non_moe_model_with_a_cap() {
    let path = tmp_path("nomoe-arch");
    // Full header, no MoE scalars, no expert tensors.
    write_gguf(&path, 0, b"", 0, b"");
    let plan = LlmLoadPlan::new(path.clone(), moe_options(1 << 20));
    assert_eq!(plan.memory_demand().scratch_bytes, 0);
    let _ = std::fs::remove_file(path);
}
