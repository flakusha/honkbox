//! Synthetic CPU proofs for the Qwen4 skeleton: geometry from metadata,
//! interleaved partial mrope, hyper-connection mixing, and dense/MoE
//! composition with causal and state-isolation checks.

use super::*;
use crate::model::decoder_ops::rope;
use honkbox_llm_worker::RequestCancel;

fn geometry() -> Qwen4Geometry {
    Qwen4Geometry {
        hidden: 4,
        heads: 1,
        kv_heads: 1,
        head_dim: 4,
        rotary_dim: 2,
        theta: 10_000.0,
        eps: 1.0e-6,
        gdn_kernel: 2,
        ffn_width: 4,
        max_tokens: 8,
        layers: 2,
        full_attention_interval: 2,
        hc_count: 2,
        hc_lowrank: 2,
        mrope_sections: MropeSections {
            time: 1,
            height: 0,
            width: 0,
        },
        qsa: QsaGeometry {
            group: 2,
            top_k: 2,
            heads: 1,
            head_dim: 2,
        },
    }
}

/// Deterministic LCG values in `[-0.5, 0.5]`.
fn values(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(17);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / 16_777_215.0 - 0.5) * 0.5
        })
        .collect()
}

fn approx(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance,
            "index {index}: {a} vs {e} (tolerance {tolerance})"
        );
    }
}

fn hc_weights(geometry: &Qwen4Geometry, seed: u64, inject: bool) -> Qwen4HyperConnectionWeights {
    let hc_dim = geometry.hc_dim();
    let lowrank = geometry.hc_lowrank;
    Qwen4HyperConnectionWeights {
        norm: values(hc_dim, seed),
        down: values(lowrank * hc_dim, seed + 1),
        up: values(hc_dim * lowrank, seed + 2),
        inject: if inject {
            values(geometry.hc_count * hc_dim, seed + 3)
        } else {
            Vec::new()
        },
    }
}

fn gdn_weights(geometry: &Qwen4Geometry) -> Qwen35GdnWeights {
    let hidden = geometry.hidden;
    Qwen35GdnWeights {
        qkv: values(hidden * 3 * hidden, 11),
        conv: values(3 * hidden * geometry.gdn_kernel, 12),
        conv_bias: vec![0.0; 3 * hidden],
        gate: values(hidden * hidden, 13),
        beta: values(hidden * hidden, 14),
        alpha: values(hidden * hidden, 15),
        a: vec![-0.5; geometry.heads],
        dt: vec![0.0; geometry.heads],
        out: values(hidden * hidden, 16),
    }
}

fn attention_weights(geometry: &Qwen4Geometry) -> Qwen35AttentionWeights {
    let hidden = geometry.hidden;
    let kv_dim = geometry.kv_heads * geometry.head_dim;
    Qwen35AttentionWeights {
        qkv: values(hidden * (hidden + 2 * kv_dim), 21),
        gate: values(hidden * hidden, 22),
        q_norm: vec![1.0; geometry.head_dim],
        k_norm: vec![1.0; geometry.head_dim],
        out: values(hidden * hidden, 23),
    }
}

fn indexer_weights(geometry: &Qwen4Geometry) -> QsaIndexerWeights {
    let hidden = geometry.hidden;
    let qsa = &geometry.qsa;
    QsaIndexerWeights {
        q_proj: values(hidden * qsa.query_width(), 24),
        k_proj: values(hidden * qsa.head_dim, 25),
        q_norm: vec![1.0; qsa.head_dim],
        k_norm: vec![1.0; qsa.head_dim],
    }
}

fn expert(geometry: &Qwen4Geometry, seed: u64) -> Qwen4ExpertWeights {
    Qwen4ExpertWeights {
        gate_up: values(geometry.hidden * 2 * geometry.ffn_width, seed),
        down: values(geometry.ffn_width * geometry.hidden, seed + 1),
    }
}

fn dense_weights(geometry: &Qwen4Geometry) -> Qwen4DenseWeights {
    let hidden = geometry.hidden;
    let vocab = 5;
    let layers = (0..geometry.layers)
        .map(|index| {
            let qsa = geometry.layer_kind(index) == Qwen4BlockKind::Qsa;
            Qwen4LayerWeights {
                hc_attn: hc_weights(geometry, 31 + index as u64 * 4, true),
                hc_ffn: hc_weights(geometry, 33 + index as u64 * 4, true),
                gdn: (!qsa).then(|| gdn_weights(geometry)),
                attention: qsa.then(|| attention_weights(geometry)),
                indexer: qsa.then(|| indexer_weights(geometry)),
                ffn: Qwen4FfnWeights::Dense(expert(geometry, 41 + index as u64)),
            }
        })
        .collect();
    Qwen4DenseWeights {
        embedding: values(vocab * hidden, 51),
        layers,
        hc_head: hc_weights(geometry, 61, false),
        output_head: Some(values(hidden * vocab, 63)),
    }
}

#[test]
fn qwen4_mrope_matches_hand_computed_rotation() {
    let input = [1.0, 2.0, 3.0, 4.0];
    let mut out = [0.0; 4];
    mrope(
        &input,
        &mut out,
        1,
        1,
        4,
        4,
        10_000.0,
        MropeSections {
            time: 1,
            height: 1,
            width: 0,
        },
        &[MropePositions {
            time: 1,
            height: 2,
            width: 3,
        }],
    )
    .unwrap();
    // Pair 0 rotates (x0, x2) by time=1 rad; pair 1 rotates (x1, x3) by
    // height=2 * 10000^(-2/4) = 0.02 rad. Expected values were computed by hand
    // from those two angles.
    let expected = [-1.984_110_6, 1.919_605_3, 2.462_377_9, 4.039_197_4];
    approx(&out, &expected, 1e-5);
}

#[test]
fn qwen4_mrope_text_positions_match_standard_rope() {
    let geometry = geometry();
    let input = values(8, 7);
    let positions = [MropePositions::text(3), MropePositions::text(7)];
    let mut mroted = vec![0.0; input.len()];
    mrope(
        &input,
        &mut mroted,
        2,
        1,
        geometry.head_dim,
        geometry.rotary_dim,
        geometry.theta,
        geometry.mrope_sections,
        &positions,
    )
    .unwrap();
    let mut roped = vec![0.0; input.len()];
    for row in 0..2 {
        let range = row * geometry.head_dim..(row + 1) * geometry.head_dim;
        rope(
            &input[range.clone()],
            &mut roped[range],
            1,
            1,
            geometry.head_dim,
            positions[row].time,
            geometry.rotary_dim,
            geometry.theta,
        )
        .unwrap();
    }
    approx(&mroted, &roped, 1e-7);
}

#[test]
fn qwen4_mrope_axes_cycle_through_sections() {
    let sections = MropeSections {
        time: 2,
        height: 2,
        width: 1,
    };
    let axes: Vec<usize> = (0..10).map(|pair| mrope_axis(sections, pair)).collect();
    assert_eq!(axes, vec![0, 1, 2, 0, 1, 0, 1, 2, 0, 1]);
}

fn hand_geometry() -> Qwen4Geometry {
    Qwen4Geometry {
        hidden: 2,
        heads: 1,
        kv_heads: 1,
        head_dim: 2,
        rotary_dim: 2,
        theta: 10_000.0,
        eps: 1.0e-6,
        gdn_kernel: 1,
        ffn_width: 2,
        max_tokens: 4,
        layers: 1,
        full_attention_interval: 1,
        hc_count: 2,
        hc_lowrank: 1,
        mrope_sections: MropeSections {
            time: 1,
            height: 0,
            width: 0,
        },
        qsa: QsaGeometry {
            group: 2,
            top_k: 2,
            heads: 1,
            head_dim: 2,
        },
    }
}

#[test]
fn qwen4_hyper_connection_pre_hand_computed() {
    let geometry = hand_geometry();
    // Two one-wide streams [3, 0] and [4, 0]; unit gammas; zero low-rank
    // projections, so each stream gate is sigmoid(0) = 0.5.
    let weights = Qwen4HyperConnectionWeights {
        norm: vec![1.0; 4],
        down: vec![0.0; 4],
        up: vec![0.0; 4],
        inject: vec![0.0; 8],
    };
    let output = hyper_connection_pre(&[3.0, 0.0, 4.0, 0.0], &geometry, &weights).unwrap();
    // x[0] stream0 = 3/sqrt(4.5) = sqrt(2), stream1 = 4/sqrt(8) = sqrt(2);
    // mixed[0] = (sqrt(2)*0.5 + sqrt(2)*0.5)/2 = 0.7071068, mixed[1] = 0.
    approx(&output.mixed, &[std::f32::consts::FRAC_1_SQRT_2, 0.0], 1e-5);
    approx(&output.inject, &[0.0, 0.0], 0.0);
}

#[test]
fn qwen4_hyper_connection_post_scales_streams() {
    let geometry = geometry();
    let mut streams = vec![1.0; geometry.hc_dim()];
    hyper_connection_post(&mut streams, &[1.0; 4], &[0.0, 0.0], &geometry).unwrap();
    // 2 * sigmoid(0) = 1: each stream gains the block output once.
    approx(&streams, &[2.0; 8], 1e-7);
}

/// Independent f64 reference for [`hyper_connection_pre`], accumulated in
/// reversed loop order so it does not mirror the kernel's arithmetic.
fn scalar_hc_pre(
    streams: &[f32],
    geometry: &Qwen4Geometry,
    weights: &Qwen4HyperConnectionWeights,
) -> (Vec<f32>, Vec<f32>) {
    let hidden = geometry.hidden;
    let hc = geometry.hc_count;
    let lowrank = geometry.hc_lowrank;
    let hc_dim = geometry.hc_dim();
    let eps = f64::from(geometry.eps);
    let mut xn = vec![0.0f64; hc_dim];
    for dim in 0..hidden {
        for stream in 0..hc {
            let index = stream * hidden + dim;
            let squares: f64 = (0..hidden)
                .map(|d| f64::from(streams[stream * hidden + d]).powi(2))
                .sum();
            let inv = 1.0 / (squares / hidden as f64 + eps).sqrt();
            xn[index] = f64::from(streams[index]) * inv * f64::from(weights.norm[index]);
        }
    }
    let mut lo = vec![0.0f64; lowrank];
    for rank in 0..lowrank {
        let mut sum = 0.0;
        for stream in (0..hc).rev() {
            for dim in (0..hidden).rev() {
                sum += f64::from(weights.down[rank * hc_dim + stream * hidden + dim])
                    * xn[stream * hidden + dim];
            }
        }
        let scaled = sum / hc as f64;
        lo[rank] = scaled / (1.0 + (-scaled).exp());
    }
    let mut gate = vec![0.0f64; hc_dim];
    for dim in 0..hidden {
        for stream in 0..hc {
            let index = stream * hidden + dim;
            gate[index] = (0..lowrank)
                .map(|rank| f64::from(weights.up[index * lowrank + rank]) * lo[rank])
                .sum();
        }
    }
    let mixed = (0..hidden)
        .map(|dim| {
            let mut sum = 0.0;
            for stream in 0..hc {
                let index = stream * hidden + dim;
                sum += xn[index] / (1.0 + (-gate[index]).exp());
            }
            (sum / hc as f64) as f32
        })
        .collect();
    let inject = if weights.inject.is_empty() {
        Vec::new()
    } else {
        (0..hc)
            .map(|stream| {
                let mut sum = 0.0;
                for source in 0..hc {
                    for dim in 0..hidden {
                        sum += f64::from(weights.inject[stream * hc_dim + source * hidden + dim])
                            * xn[source * hidden + dim];
                    }
                }
                (sum / hc as f64) as f32
            })
            .collect()
    };
    (mixed, inject)
}

#[test]
fn qwen4_hyper_connection_matches_independent_reference() {
    let geometry = Qwen4Geometry {
        hc_count: 3,
        hc_lowrank: 2,
        ..geometry()
    };
    let weights = hc_weights(&geometry, 71, true);
    let streams = values(geometry.hc_dim(), 73);
    let kernel = hyper_connection_pre(&streams, &geometry, &weights).unwrap();
    let (mixed, inject) = scalar_hc_pre(&streams, &geometry, &weights);
    approx(&kernel.mixed, &mixed, 1e-5);
    approx(&kernel.inject, &inject, 1e-5);
}

#[test]
fn qwen4_layer_kinds_follow_metadata() {
    let mut geometry = geometry();
    geometry.layers = 8;
    geometry.full_attention_interval = 3;
    let kinds: Vec<Qwen4BlockKind> = (0..8).map(|index| geometry.layer_kind(index)).collect();
    assert_eq!(kinds[2], Qwen4BlockKind::Qsa);
    assert_eq!(kinds[5], Qwen4BlockKind::Qsa);
    assert_eq!(kinds[0], Qwen4BlockKind::GatedDeltaNet);
    assert_eq!(
        kinds
            .iter()
            .filter(|kind| **kind == Qwen4BlockKind::Qsa)
            .count(),
        2
    );
    // The real Qwen4-35B-A3B metadata (40 layers, interval 4) derives ten QSA
    // blocks and thirty GDN blocks; neither count is hardcoded.
    geometry.layers = 40;
    geometry.full_attention_interval = 4;
    assert_eq!(
        (0..40)
            .filter(|&index| geometry.layer_kind(index) == Qwen4BlockKind::Qsa)
            .count(),
        10
    );
    assert_eq!(
        (0..40)
            .filter(|&index| geometry.layer_kind(index) == Qwen4BlockKind::GatedDeltaNet)
            .count(),
        30
    );
}

#[test]
fn qwen4_geometry_rejects_bad_metadata() {
    let mut geometry = geometry();
    geometry.hc_count = 1;
    assert!(geometry.validate().is_err());
    geometry.hc_count = 2;
    geometry.mrope_sections = MropeSections {
        time: 2,
        height: 0,
        width: 0,
    };
    assert!(geometry.validate().is_err());
    geometry.mrope_sections = MropeSections {
        time: 1,
        height: 0,
        width: 0,
    };
    geometry.heads = 3;
    assert!(geometry.validate().is_err());
}

#[test]
fn qwen4_prefill_and_chunk_decode_agree() {
    let geometry = geometry();
    let weights = dense_weights(&geometry);
    let tokens = [1, 3, 2];
    let rows = prefill(&tokens, &[true; 3], &geometry, &weights).unwrap();
    let again = prefill(&tokens, &[true; 3], &geometry, &weights).unwrap();
    assert_eq!(rows, again);
    let mut state = Qwen4State::new(&geometry, &weights).unwrap();
    let decoded = state
        .decode_chunk(&tokens, &geometry, &weights, &RequestCancel::new())
        .unwrap();
    approx(&rows, &decoded, 1e-4);
    assert_eq!(state.len(), 3);
}

#[test]
fn qwen4_prefill_is_causal() {
    let geometry = geometry();
    let weights = dense_weights(&geometry);
    let a = prefill(&[1, 2, 3], &[true; 3], &geometry, &weights).unwrap();
    let b = prefill(&[1, 2, 4], &[true; 3], &geometry, &weights).unwrap();
    approx(&a[..8], &b[..8], 0.0);
    assert_ne!(a[8..], b[8..]);
}

#[test]
fn qwen4_prefill_mask_blocks_padding() {
    let geometry = geometry();
    let weights = dense_weights(&geometry);
    let a = prefill(&[1, 2], &[true, true], &geometry, &weights).unwrap();
    let b = prefill(&[1, 2], &[true, false], &geometry, &weights).unwrap();
    approx(&a[..4], &b[..4], 0.0);
}

#[test]
fn qwen4_state_copy_rewind_clear_and_isolation() {
    let geometry = geometry();
    let weights = dense_weights(&geometry);
    let cancel = RequestCancel::new();
    let mut a = Qwen4State::new(&geometry, &weights).unwrap();
    a.decode_token(1, &geometry, &weights, &cancel).unwrap();
    let mut b = a.copy();
    let second = a.decode_token(2, &geometry, &weights, &cancel).unwrap();
    assert_eq!(a.len(), 2);
    assert_eq!(b.len(), 1);
    let replay = b.decode_token(2, &geometry, &weights, &cancel).unwrap();
    assert_eq!(second, replay);

    // Diverging the copy leaves the original untouched.
    b.decode_token(4, &geometry, &weights, &cancel).unwrap();
    assert_eq!(a.len(), 2);
    b.rewind(1).unwrap();
    assert_eq!(b.len(), 1);
    b.clear();
    assert!(b.is_empty());
    assert_eq!(a.len(), 2);

    // The original continues exactly as a fresh replay would.
    let third = a.decode_token(3, &geometry, &weights, &cancel).unwrap();
    let mut fresh = Qwen4State::new(&geometry, &weights).unwrap();
    for token in [1, 2] {
        fresh
            .decode_token(token, &geometry, &weights, &cancel)
            .unwrap();
    }
    let expected = fresh.decode_token(3, &geometry, &weights, &cancel).unwrap();
    assert_eq!(third, expected);
}

#[test]
fn qwen4_dense_and_moe_layers_compose() {
    let geometry = geometry();
    let dense = dense_weights(&geometry);
    let mut mixed = dense.clone();
    mixed.layers[1].ffn = Qwen4FfnWeights::Moe(Qwen4MoeWeights {
        router: values(geometry.hidden * 2, 81),
        experts: vec![expert(&geometry, 82), expert(&geometry, 83)],
        shared: expert(&geometry, 84),
        top_k: 1,
    });
    let tokens = [0, 1, 2];
    let dense_rows = prefill(&tokens, &[true; 3], &geometry, &dense).unwrap();
    let mixed_rows = prefill(&tokens, &[true; 3], &geometry, &mixed).unwrap();
    assert_eq!(mixed_rows.len(), 12);
    assert!(mixed_rows.iter().all(|value| value.is_finite()));
    assert_ne!(dense_rows, mixed_rows);
}

#[test]
fn qwen4_rejects_bad_inputs_without_mutation() {
    let geometry = geometry();
    let weights = dense_weights(&geometry);
    let cancel = RequestCancel::new();
    assert!(prefill(&[], &[], &geometry, &weights).is_err());
    assert!(prefill(&[1], &[true, false], &geometry, &weights).is_err());
    let mut state = Qwen4State::new(&geometry, &weights).unwrap();
    state.decode_token(1, &geometry, &weights, &cancel).unwrap();
    assert!(state.decode_token(5, &geometry, &weights, &cancel).is_err());
    assert_eq!(state.len(), 1);
    assert!(state.rewind(2).is_err());
    assert_eq!(state.len(), 1);
    let cancelled = RequestCancel::new();
    cancelled.cancel();
    assert!(
        state
            .decode_token(2, &geometry, &weights, &cancelled)
            .is_err()
    );
    assert_eq!(state.len(), 1);
}

#[test]
fn qwen4_moe_sigmoid_gate_matches_hand_computed_fixture() {
    let geometry = geometry();
    let hidden = geometry.hidden;
    // Router columns [hidden, 3]; with x = [0, 1, 0, 0] the logits are exactly
    // [2.0, 0.0, 1.0].
    let moe = Qwen4MoeWeights {
        router: vec![
            0.0, 0.0, 0.0, //
            2.0, 0.0, 1.0, //
            -1.0, 0.0, 0.0, //
            0.0, 0.0, 0.0,
        ],
        experts: vec![
            expert(&geometry, 90),
            expert(&geometry, 91),
            expert(&geometry, 92),
        ],
        shared: expert(&geometry, 93),
        top_k: 2,
    };
    let x = vec![0.0, 1.0, 0.0, 0.0];
    let mut out = vec![0.0; hidden];
    Qwen4FfnWeights::Moe(moe.clone())
        .apply(&geometry, &x, &mut out)
        .unwrap();

    // Hand-computed sigmoid gate over the top-2 logits [2.0, 1.0], normalized.
    let s2 = 1.0 / (1.0 + (-2.0f32).exp());
    let s1 = 1.0 / (1.0 + (-1.0f32).exp());
    let w0 = s2 / (s2 + s1);
    let w2 = s1 / (s2 + s1);
    let mut expected = vec![0.0; hidden];
    for (index, weight) in [(0usize, w0), (2, w2)] {
        let mut single = vec![0.0; hidden];
        apply_expert(&geometry, &moe.experts[index], &x, &mut single).unwrap();
        for (value, delta) in expected.iter_mut().zip(&single) {
            *value += delta * weight;
        }
    }
    let mut shared = vec![0.0; hidden];
    apply_expert(&geometry, &moe.shared, &x, &mut shared).unwrap();
    for (value, delta) in expected.iter_mut().zip(&shared) {
        *value += delta;
    }
    approx(&out, &expected, 1e-6);

    // Explicitly differs from the Qwen3.5 softmax gate over the same logits.
    let logits = [2.0, 0.0, 1.0];
    let sigmoid_routes = route_inkling2(&logits, 2, 1.0).unwrap();
    let softmax_routes = crate::moe_route_stub::route_qwen3_next(&logits, 2).unwrap();
    assert_eq!(
        sigmoid_routes
            .iter()
            .map(|route| route.expert)
            .collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert_eq!(
        softmax_routes
            .iter()
            .map(|route| route.expert)
            .collect::<Vec<_>>(),
        vec![0, 2]
    );
    for (sigmoid, softmax) in sigmoid_routes.iter().zip(&softmax_routes) {
        assert!((sigmoid.weight - softmax.weight).abs() > 1e-3);
    }
}

#[test]
fn qwen4_moe_routes_top8_of_256_experts() {
    let geometry = geometry();
    let hidden = geometry.hidden;
    let experts = 256;
    let moe = Qwen4MoeWeights {
        router: values(hidden * experts, 95),
        experts: (0..experts)
            .map(|index| expert(&geometry, 100 + index as u64 * 2))
            .collect(),
        shared: expert(&geometry, 96),
        top_k: 8,
    };
    let x = values(hidden, 97);
    let mut out = vec![0.0; hidden];
    Qwen4FfnWeights::Moe(moe.clone())
        .apply(&geometry, &x, &mut out)
        .unwrap();
    assert!(out.iter().all(|value| value.is_finite()));

    let mut logits = vec![0.0; experts];
    matmul_rows(&x, &moe.router, &mut logits, 1, hidden, experts).unwrap();
    let routes = route_inkling2(&logits, 8, 1.0).unwrap();
    assert_eq!(routes.len(), 8);
    let mut expected: Vec<usize> = (0..experts).collect();
    expected.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    expected.truncate(8);
    assert_eq!(
        routes.iter().map(|route| route.expert).collect::<Vec<_>>(),
        expected
    );
    let total: f32 = routes.iter().map(|route| route.weight).sum();
    assert!((total - 1.0).abs() < 1e-5);
}

#[test]
fn qwen4_moe_memory_demand_is_bounded_by_resident_experts() {
    let geometry = geometry();
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let experts = 256;
    let moe = Qwen4MoeWeights {
        router: vec![0.0; hidden * experts],
        experts: (0..experts)
            .map(|index| expert(&geometry, 200 + index as u64 * 2))
            .collect(),
        shared: expert(&geometry, 201),
        top_k: 8,
    };
    let demand = moe.memory_demand(&geometry);
    let float = std::mem::size_of::<f32>() as u64;
    let per_expert = ((hidden * 2 * ffn + ffn * hidden) as u64) * float;
    let router = (hidden * experts) as u64 * float;
    // Router plus the shared expert and one slot per routed selection.
    assert_eq!(demand.weights_bytes, router + 9 * per_expert);
    // Never all experts at once: even one more slot stays below the full pack.
    assert!(demand.weights_bytes + per_expert < router + experts as u64 * per_expert);
    assert_eq!(demand.source, honkbox_residency::DemandSource::Estimated);
    let total = demand.vram_total_bytes();
    assert_eq!(demand.over_budget_bytes(total), 0);
    assert!(demand.over_budget_bytes(total - 1) > 0);
}
