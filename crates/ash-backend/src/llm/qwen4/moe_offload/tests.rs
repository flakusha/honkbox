//! Synthetic CPU proofs for routed-expert offload: placement policy, grouped
//! sparse reads, memory accounting and named refusals.

use super::*;
use crate::checkpoint::GgufMap;
use crate::checkpoint::fixture::{Scratch, Tensor, kv_str, tensor, write_gguf};
use crate::llm::qwen4::tests::{dense_weights, expert, geometry, matmul, values};
use crate::llm::qwen4::{Qwen4ExpertWeights, Qwen4Geometry, Qwen4MoeWeights};
use crate::llm::qwen4::{Qwen4FfnWeights, prefill};
use honkbox_residency::MemoryDemand;

fn approx(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "row {index}: {actual} vs {expected}"
        );
    }
}

fn f32_tensor(name: &str, dims: &[usize], values: Vec<f32>) -> Tensor {
    let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
    tensor(
        name,
        &dims,
        0,
        values.into_iter().flat_map(f32::to_le_bytes).collect(),
    )
}

/// Packed `ffn_{gate,up,down}_exps.weight` tensors for `experts` and the same
/// weights in the reference f32 layout.
fn expert_tensors(
    prefix: &str,
    geometry: &Qwen4Geometry,
    experts: usize,
    seed: u64,
) -> (Vec<Tensor>, Vec<Qwen4ExpertWeights>) {
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let mut gate = vec![0.0; hidden * ffn * experts];
    let mut up = vec![0.0; hidden * ffn * experts];
    let mut down = vec![0.0; ffn * hidden * experts];
    let mut rows = Vec::with_capacity(experts);
    for index in 0..experts {
        let weights = expert(geometry, seed + index as u64 * 3);
        for input in 0..hidden {
            for output in 0..ffn {
                let source = input + output * hidden + index * hidden * ffn;
                gate[source] = weights.gate_up[input * 2 * ffn + output];
                up[source] = weights.gate_up[input * 2 * ffn + ffn + output];
            }
        }
        for input in 0..ffn {
            for output in 0..hidden {
                down[input + output * ffn + index * ffn * hidden] =
                    weights.down[input * hidden + output];
            }
        }
        rows.push(weights);
    }
    let tensors = vec![
        f32_tensor(
            &format!("{prefix}ffn_gate_exps.weight"),
            &[hidden, ffn, experts],
            gate,
        ),
        f32_tensor(
            &format!("{prefix}ffn_up_exps.weight"),
            &[hidden, ffn, experts],
            up,
        ),
        f32_tensor(
            &format!("{prefix}ffn_down_exps.weight"),
            &[ffn, hidden, experts],
            down,
        ),
    ];
    (tensors, rows)
}

fn open_host(
    scratch: &Scratch,
    prefix: &str,
    geometry: &Qwen4Geometry,
    experts: usize,
) -> HostExperts {
    let map = GgufMap::read(&scratch.path).expect("map");
    HostExperts::open(&scratch.path, &map, prefix, geometry, experts).expect("host experts")
}

/// One offloaded MoE layer: 4 experts, top-2, router/shared shared by callers.
fn offloaded(
    scratch: &Scratch,
    geometry: &Qwen4Geometry,
    prefix: &str,
    experts: usize,
    seed: u64,
) -> (Qwen4MoeWeights, HostExperts, Vec<Qwen4ExpertWeights>) {
    let (tensors, rows) = expert_tensors(prefix, geometry, experts, seed);
    write_gguf(
        &scratch.path,
        &[kv_str("general.architecture", "qwen4exp")],
        &tensors,
    );
    let host = open_host(scratch, prefix, geometry, experts);
    let moe = Qwen4MoeWeights {
        router: values(geometry.hidden * experts, seed + 1),
        experts: Vec::new(),
        shared: expert(geometry, seed + 2),
        top_k: 2,
        host: Some(Box::new(host.clone())),
    };
    (moe, host, rows)
}

fn device(moe: &Qwen4MoeWeights, rows: Vec<Qwen4ExpertWeights>) -> Qwen4MoeWeights {
    Qwen4MoeWeights {
        experts: rows,
        host: None,
        ..moe.clone()
    }
}

#[test]
fn qwen4_cpu_moe_policy_places_only_the_last_layers() {
    assert!(CpuMoePolicy { cpu_moe_layers: 0 }.validate(3).is_ok());
    assert!(CpuMoePolicy { cpu_moe_layers: 3 }.validate(3).is_ok());
    assert!(CpuMoePolicy { cpu_moe_layers: 4 }.validate(3).is_err());
    let none = CpuMoePolicy { cpu_moe_layers: 0 };
    let one = CpuMoePolicy { cpu_moe_layers: 1 };
    let all = CpuMoePolicy { cpu_moe_layers: 3 };
    let placement: Vec<(bool, bool, bool)> = (0..3)
        .map(|ordinal| {
            (
                none.offloads(ordinal, 3),
                one.offloads(ordinal, 3),
                all.offloads(ordinal, 3),
            )
        })
        .collect();
    assert_eq!(
        placement,
        vec![
            (false, false, true),
            (false, false, true),
            (false, true, true)
        ]
    );
}

#[test]
fn qwen4_cpu_moe_mixed_placement_matches_the_device_path() {
    let mut geometry = geometry();
    geometry.layers = 3;
    let experts = 4;
    let scratch = Scratch::new("qwen4-moe-mixed");
    let (first, first_rows) = expert_tensors("blk.1.", &geometry, experts, 130);
    let (second, second_rows) = expert_tensors("blk.2.", &geometry, experts, 140);
    write_gguf(
        &scratch.path,
        &[kv_str("general.architecture", "qwen4exp")],
        &[first, second].into_iter().flatten().collect::<Vec<_>>(),
    );
    let host_first = open_host(&scratch, "blk.1.", &geometry, experts);
    let host_second = open_host(&scratch, "blk.2.", &geometry, experts);
    let router = values(geometry.hidden * experts, 121);
    let shared = expert(&geometry, 122);
    let layer_moe =
        |host: Option<Box<HostExperts>>, rows: Vec<Qwen4ExpertWeights>| Qwen4MoeWeights {
            router: router.clone(),
            experts: if host.is_some() { Vec::new() } else { rows },
            shared: shared.clone(),
            top_k: 2,
            host,
        };
    let base = dense_weights(&geometry);
    let tokens = [0, 1, 2, 4];
    let reference = {
        let mut model = base.clone();
        model.layers[1].ffn = Qwen4FfnWeights::Moe(layer_moe(None, first_rows.clone()));
        model.layers[2].ffn = Qwen4FfnWeights::Moe(layer_moe(None, second_rows.clone()));
        prefill(&tokens, &[true; 4], &geometry, &model).expect("reference")
    };
    for policy in [
        CpuMoePolicy { cpu_moe_layers: 0 },
        CpuMoePolicy { cpu_moe_layers: 1 },
        CpuMoePolicy { cpu_moe_layers: 2 },
    ] {
        let mut model = base.clone();
        let hosts = [host_first.clone(), host_second.clone()];
        let rows = [first_rows.clone(), second_rows.clone()];
        for (ordinal, layer) in [1usize, 2].into_iter().enumerate() {
            model.layers[layer].ffn = Qwen4FfnWeights::Moe(if policy.offloads(ordinal, 2) {
                layer_moe(Some(Box::new(hosts[ordinal].clone())), Vec::new())
            } else {
                layer_moe(None, rows[ordinal].clone())
            });
        }
        let actual = prefill(&tokens, &[true; 4], &geometry, &model).expect("offloaded prefill");
        approx(&actual, &reference, 1e-5);
    }
}

#[test]
fn qwen4_cpu_moe_reads_only_unique_experts() {
    let geometry = geometry();
    let experts = 6;
    let hidden = geometry.hidden;
    let scratch = Scratch::new("qwen4-moe-unique");
    let (moe, host, rows) = offloaded(&scratch, &geometry, "blk.0.", experts, 160);
    let x = values(hidden, 153);
    let input = [x.clone(), x.clone(), x.clone()].concat();
    let mut out = vec![0.0; input.len()];
    let stats = apply_hosted(&moe, &host, &geometry, &input, &mut out).expect("hosted");
    assert_eq!(stats.rows, 3);
    assert_eq!(stats.selections, 6);
    // Identical rows select the same two experts: six selections, two reads.
    assert_eq!(stats.experts_read, 2);
    assert_eq!(stats.staged_bytes, host.staging_bytes());
    // Staging holds one expert, never the packed set.
    assert!(stats.staged_bytes as u64 <= host.packed_bytes());

    // Same values as the f32 device path.
    let device_ffn = Qwen4FfnWeights::Moe(device(&moe, rows));
    let mut expected = vec![0.0; input.len()];
    for row in 0..3 {
        device_ffn
            .apply(
                &geometry,
                &input[row * hidden..(row + 1) * hidden],
                &mut expected[row * hidden..(row + 1) * hidden],
            )
            .expect("device");
    }
    approx(&out, &expected, 1e-6);

    // The staging bound is set by one expert, not the expert count.
    let scratch_small = Scratch::new("qwen4-moe-small");
    let (_moe, host_small, _rows) = offloaded(&scratch_small, &geometry, "blk.0.", 2, 180);
    assert_eq!(host_small.staging_bytes(), host.staging_bytes());
    assert!(host_small.packed_bytes() < host.packed_bytes());
}

#[test]
fn qwen4_cpu_moe_demand_conserves_host_and_device_bytes() {
    let geometry = geometry();
    let experts = 4;
    let scratch = Scratch::new("qwen4-moe-demand");
    let (moe, host, _rows) = offloaded(&scratch, &geometry, "blk.0.", experts, 190);
    let demand = moe.memory_demand(&geometry);
    let float = std::mem::size_of::<f32>() as u64;
    let per_expert = ((geometry.hidden * 2 * geometry.ffn_width
        + geometry.ffn_width * geometry.hidden) as u64)
        * float;
    let device = moe.router.len() as u64 * float + per_expert;
    assert_eq!(demand.weights_bytes, device);
    assert_eq!(demand.ram_bytes, host.packed_bytes());
    let direct = MemoryDemand {
        weights_bytes: device + host.packed_bytes(),
        scratch_bytes: demand.scratch_bytes,
        source: demand.source,
        ..MemoryDemand::default()
    };
    // Moving the host bytes out of VRAM conserves the total, exactly once.
    assert_eq!(
        demand.vram_total_bytes() + demand.ram_total_bytes(),
        direct.vram_total_bytes() + direct.ram_total_bytes()
    );
    assert_eq!(demand.over_budget_bytes(0), 0);
}

#[test]
fn qwen4_cpu_moe_admission_refuses_named_errors_without_state() {
    let geometry = geometry();
    let experts = 4;
    let hidden = geometry.hidden;
    let scratch = Scratch::new("qwen4-moe-admit");
    let (moe, host, _rows) = offloaded(&scratch, &geometry, "blk.0.", experts, 200);
    let demand = admit(&moe, &host, &geometry, 0, 0).expect("unmanaged");
    assert!(
        admit(
            &moe,
            &host,
            &geometry,
            demand.vram_total_bytes(),
            demand.ram_total_bytes()
        )
        .is_ok()
    );
    let error = admit(&moe, &host, &geometry, demand.vram_total_bytes() - 1, 0)
        .expect_err("VRAM budget must be refused");
    assert!(format!("{error}").contains("VRAM budget"), "{error}");
    let error = admit(&moe, &host, &geometry, 0, demand.ram_total_bytes() - 1)
        .expect_err("RAM budget must be refused");
    assert!(format!("{error}").contains("host RAM budget"), "{error}");

    // Refusals retain nothing: the same layer still runs afterwards.
    let x = values(hidden, 201);
    let mut out = vec![0.0; hidden];
    apply_hosted(&moe, &host, &geometry, &x, &mut out).expect("still usable");
}

#[test]
fn qwen4_cpu_moe_refuses_unaligned_rows() {
    let geometry = geometry();
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let experts = 2;
    let scratch = Scratch::new("qwen4-moe-dtype");
    // Q8_0 rows are decodable, but these tiny rows are not a block multiple.
    let payload = vec![0u8; hidden * ffn * experts * 34 / 32];
    let tensors = vec![
        tensor(
            "blk.0.ffn_gate_exps.weight",
            &[hidden as u64, ffn as u64, experts as u64],
            8,
            payload.clone(),
        ),
        tensor(
            "blk.0.ffn_up_exps.weight",
            &[hidden as u64, ffn as u64, experts as u64],
            8,
            payload.clone(),
        ),
        tensor(
            "blk.0.ffn_down_exps.weight",
            &[ffn as u64, hidden as u64, experts as u64],
            8,
            payload,
        ),
    ];
    write_gguf(
        &scratch.path,
        &[kv_str("general.architecture", "qwen4exp")],
        &tensors,
    );
    let map = GgufMap::read(&scratch.path).expect("map");
    let error = HostExperts::open(&scratch.path, &map, "blk.0.", &geometry, experts)
        .expect_err("unaligned Q8_0 rows must be refused");
    assert!(
        format!("{error}").contains("not a quant block multiple"),
        "{error}"
    );
}

#[test]
fn qwen4_cpu_moe_router_gpu_matches_cpu() {
    let Some(matmul) = matmul() else { return };
    let geometry = geometry();
    let scratch = Scratch::new("qwen4-moe-gpu");
    let (moe, host, _rows) = offloaded(&scratch, &geometry, "blk.0.", 6, 260);
    let input = values(3 * geometry.hidden, 261);
    let mut cpu = vec![0.0; input.len()];
    let cpu_stats = apply_hosted(&moe, &host, &geometry, &input, &mut cpu).expect("cpu");
    let mut gpu = vec![0.0; input.len()];
    let gpu_stats =
        apply_hosted_gpu(&moe, &host, &geometry, &input, &mut gpu, &matmul).expect("gpu");
    assert_eq!(gpu_stats, cpu_stats);
    approx(&gpu, &cpu, 1.0e-5);
}
