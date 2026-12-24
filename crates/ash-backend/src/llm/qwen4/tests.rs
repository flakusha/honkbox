//! Synthetic CPU proofs for the Qwen4 skeleton: geometry from metadata,
//! interleaved partial mrope, hyper-connection mixing, and dense/MoE
//! composition with causal and state-isolation checks.

use super::ple::{PleGeometry, PleTable, PleWeights};
use super::*;
use crate::checkpoint::GgufMap;
use crate::checkpoint::fixture::{
    Scratch, Tensor, kv_f32, kv_str, kv_u32, kv_u32_array, kv_u64_array, tensor, write_gguf,
};
use crate::decoder_ops_gpu::{RmsNorm, Rope, ShortConv, SwiGlu};
use crate::model::decoder_ops::rope;
use honkbox_llm_worker::RequestCancel;

pub(crate) fn geometry() -> Qwen4Geometry {
    Qwen4Geometry {
        hidden: 4,
        heads: 1,
        kv_heads: 1,
        head_dim: 4,
        q_width: 4,
        k_width: 4,
        v_width: 4,
        gdn_inner: 4,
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
pub(super) fn values(len: usize, seed: u64) -> Vec<f32> {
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

pub(super) fn hc_weights(
    geometry: &Qwen4Geometry,
    seed: u64,
    inject: bool,
) -> Qwen4HyperConnectionWeights {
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
        qkv: crate::llm::qwen35::ProjectionWeight::from(values(hidden * 3 * hidden, 11)),
        conv: values(3 * hidden * geometry.gdn_kernel, 12),
        conv_bias: vec![0.0; 3 * hidden],
        gate: crate::llm::qwen35::ProjectionWeight::from(values(hidden * hidden, 13)),
        beta: crate::llm::qwen35::ProjectionWeight::from(values(hidden * hidden, 14)),
        alpha: crate::llm::qwen35::ProjectionWeight::from(values(hidden * hidden, 15)),
        a: vec![-0.5; geometry.heads],
        dt: vec![0.0; geometry.heads],
        out: crate::llm::qwen35::ProjectionWeight::from(values(hidden * hidden, 16)),
        norm: Vec::new(),
    }
}

pub(super) fn attention_weights(geometry: &Qwen4Geometry) -> Qwen35AttentionWeights {
    let hidden = geometry.hidden;
    let kv_dim = geometry.kv_heads * geometry.head_dim;
    Qwen35AttentionWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::from(values(hidden * (hidden + 2 * kv_dim), 21)),
        gate: crate::llm::qwen35::ProjectionWeight::from(values(hidden * hidden, 22)),
        q_norm: vec![1.0; geometry.head_dim],
        k_norm: vec![1.0; geometry.head_dim],
        out: crate::llm::qwen35::ProjectionWeight::from(values(hidden * hidden, 23)),
    }
}

pub(super) fn indexer_weights(geometry: &Qwen4Geometry) -> QsaIndexerWeights {
    let hidden = geometry.hidden;
    let qsa = &geometry.qsa;
    QsaIndexerWeights {
        q_proj: values(hidden * qsa.query_width(), 24),
        k_proj: values(hidden * qsa.head_dim, 25),
        q_norm: vec![1.0; qsa.head_dim],
        k_norm: vec![1.0; qsa.head_dim],
    }
}

pub(super) fn expert(geometry: &Qwen4Geometry, seed: u64) -> Qwen4ExpertWeights {
    Qwen4ExpertWeights {
        gate_up: values(geometry.hidden * 2 * geometry.ffn_width, seed),
        down: values(geometry.ffn_width * geometry.hidden, seed + 1),
    }
}

pub(crate) fn dense_weights(geometry: &Qwen4Geometry) -> Qwen4DenseWeights {
    let hidden = geometry.hidden;
    let vocab = 5;
    let layers = (0..geometry.layers)
        .map(|index| {
            let qsa = geometry.layer_kind(index) == Qwen4BlockKind::Qsa;
            Qwen4LayerWeights {
                hc_attn: hc_weights(geometry, 31 + index as u64 * 4, true),
                hc_ffn: hc_weights(geometry, 33 + index as u64 * 4, true),
                gdn: (!qsa).then(|| gdn_weights(geometry)),
                gdn_dims: (!qsa).then(|| GdnDims::from_geometry(&geometry.hybrid_geometry())),
                attention: qsa.then(|| attention_weights(geometry)),
                indexer: qsa.then(|| indexer_weights(geometry)),
                ffn: Qwen4FfnWeights::Dense(expert(geometry, 41 + index as u64)),
                ple: None,
            }
        })
        .collect();
    Qwen4DenseWeights {
        embedding: values(vocab * hidden, 51),
        layers,
        hc_head: hc_weights(geometry, 61, false),
        output_head: Some(values(hidden * vocab, 63)),
        mtp: None,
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
        q_width: 2,
        k_width: 2,
        v_width: 2,
        gdn_inner: 2,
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
        host: None,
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
        host: None,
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
        host: None,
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

/// Geometry wide enough for an `IQ4_NL` PLE table (`head_dim` 32).
fn ple_geometry() -> Qwen4Geometry {
    Qwen4Geometry {
        hidden: 64,
        heads: 2,
        kv_heads: 1,
        head_dim: 32,
        q_width: 64,
        k_width: 32,
        v_width: 32,
        gdn_inner: 64,
        rotary_dim: 8,
        theta: 10_000.0,
        eps: 1.0e-6,
        gdn_kernel: 2,
        ffn_width: 8,
        max_tokens: 8,
        layers: 2,
        full_attention_interval: 2,
        hc_count: 2,
        hc_lowrank: 2,
        mrope_sections: MropeSections {
            time: 2,
            height: 0,
            width: 0,
        },
        qsa: QsaGeometry {
            group: 2,
            top_k: 2,
            heads: 1,
            head_dim: 8,
        },
    }
}

fn ple_table_weights(geometry: &Qwen4Geometry, scratch: &Scratch) -> PleWeights {
    let rows = 64_u64;
    let payload: Vec<u8> = (0..rows)
        .flat_map(|row| {
            let mut bytes = vec![0_u8; 18];
            bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
            for (index, byte) in bytes[2..].iter_mut().enumerate() {
                *byte = ((row as usize + index) % 16) as u8
                    | ((((row as usize + 2 * index) % 16) as u8) << 4);
            }
            bytes
        })
        .collect();
    write_gguf(
        &scratch.path,
        &[kv_str("general.architecture", "test")],
        &[tensor(
            "per_layer_token_embd.weight",
            &[32, rows],
            20,
            payload,
        )],
    );
    let map = GgufMap::read(&scratch.path).expect("map");
    let ple_geometry = PleGeometry {
        ngram_size: 2,
        heads_per_ngram: 2,
        conv_kernel: 4,
        head_dim: 32,
        layer_multipliers: vec![1, 2],
        head_offsets: vec![0, 10],
        head_vocab_sizes: vec![50, 50],
        eos_token: 0,
    };
    PleWeights {
        table: PleTable::open(
            &scratch.path,
            &map,
            "per_layer_token_embd.weight",
            ple_geometry.clone(),
            geometry.hidden,
        )
        .expect("table"),
        geometry: ple_geometry,
        conv: values(geometry.hc_dim() * 4, 71),
    }
}

#[test]
fn qwen4_ple_feeds_prefill_decode_and_state_isolation() {
    let geometry = ple_geometry();
    let scratch = Scratch::new("qwen4-ple");
    let mut weights = dense_weights(&geometry);
    weights.layers[0].ple = Some(ple_table_weights(&geometry, &scratch));
    let tokens = [1_u32, 2, 3];
    let valid = [true; 3];
    let expected = prefill(&tokens, &valid, &geometry, &weights).expect("prefill");

    // PLE changes the streams: the same model without it differs.
    let mut plain = dense_weights(&geometry);
    plain.layers[0].ple = None;
    let without = prefill(&tokens, &valid, &geometry, &plain).expect("plain");
    assert!(
        without
            .iter()
            .zip(&expected)
            .any(|(a, b)| (a - b).abs() > 1e-6),
        "the PLE contribution must reach the layer streams"
    );

    let cancel = RequestCancel::new();
    let mut state = Qwen4State::new(&geometry, &weights).expect("state");
    let mut decoded = Vec::new();
    for &token in &tokens {
        decoded.extend(
            state
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode"),
        );
    }
    approx(&decoded, &expected, 1e-5);

    // Rewind restores the exact n-gram window and conv history.
    state.rewind(1).expect("rewind");
    let replayed = state
        .decode_token(2, &geometry, &weights, &cancel)
        .expect("replay");
    approx(
        &replayed,
        &expected[geometry.hidden..2 * geometry.hidden],
        1e-5,
    );
    state.clear();
    let first = state
        .decode_token(1, &geometry, &weights, &cancel)
        .expect("first");
    approx(&first, &expected[..geometry.hidden], 1e-5);

    // A second state never sees the first one's history: decoding token 2
    // without the prefix differs from decoding it after token 1.
    let mut alone = Qwen4State::new(&geometry, &weights).expect("alone");
    let second = alone
        .decode_token(2, &geometry, &weights, &cancel)
        .expect("second");
    let mut prefixed = Qwen4State::new(&geometry, &weights).expect("prefixed");
    let _ = prefixed
        .decode_token(1, &geometry, &weights, &cancel)
        .expect("prefix");
    let pair = prefixed
        .decode_token(2, &geometry, &weights, &cancel)
        .expect("pair");
    assert!(
        second.iter().zip(&pair).any(|(a, b)| (a - b).abs() > 1e-6),
        "a fresh state must not inherit another sequence's n-gram context"
    );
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

fn iq4_payload(rows: usize) -> Vec<u8> {
    (0..rows)
        .flat_map(|row| {
            let mut bytes = vec![0_u8; 18];
            bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
            for (index, byte) in bytes[2..].iter_mut().enumerate() {
                *byte = ((row + index) % 16) as u8 | ((((row + 2 * index) % 16) as u8) << 4);
            }
            bytes
        })
        .collect()
}

/// A complete two-layer `qwen4exp` bundle: layer 0 is GDN (and carries the PLE
/// when `ple_layers` names it), layer 1 is QSA.
fn qwen4_ple_gguf(
    scratch: &Scratch,
    ple_layers: &[u32],
    dtype: u32,
    head_offsets: &[u64],
    mtp: Option<f32>,
) {
    let hc_dim = 2 * 64;
    let mut kvs = vec![
        kv_str("general.architecture", "qwen4exp"),
        kv_u32("qwen4exp.block_count", 2),
        kv_u32("qwen4exp.context_length", 8),
        kv_u32("qwen4exp.embedding_length", 64),
        kv_u32("qwen4exp.feed_forward_length", 8),
        kv_u32("qwen4exp.attention.head_count", 2),
        kv_u32("qwen4exp.attention.head_count_kv", 1),
        kv_u32("qwen4exp.attention.key_length", 32),
        kv_f32("qwen4exp.rope.freq_base", 10_000.0),
        kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
        kv_u32("qwen4exp.ssm.conv_kernel", 2),
        kv_u32("qwen4exp.full_attention_interval", 2),
        kv_u32("qwen4exp.hyper_connection.count", 2),
        kv_u32("qwen4exp.hyper_connection.low_rank", 2),
        kv_u32("qwen4exp.rope.dimension_count", 8),
        kv_u32_array("qwen4exp.rope.dimension_sections", &[2, 0, 0]),
        kv_u32("qwen4exp.attention.compress_ratios", 2),
        kv_u32("qwen4exp.attention.indexer.top_k", 2),
        kv_u32("qwen4exp.attention.indexer.head_count", 1),
        kv_u32("qwen4exp.attention.indexer.key_length", 8),
        kv_u32("qwen4exp.expert_used_count", 1),
        kv_u32_array("qwen4exp.ple.layers", ple_layers),
        kv_u32("qwen4exp.ple.ngram_size", 2),
        kv_u32("qwen4exp.ple.heads_per_ngram", 2),
        kv_u32("qwen4exp.ple.conv_kernel", 4),
        kv_u32("qwen4exp.ple.eos_token_id", 0),
        kv_u32("qwen4exp.embedding_length_per_layer_input", 32),
        kv_u64_array("qwen4exp.ple.layer_multipliers", &[1, 2]),
        kv_u64_array("qwen4exp.ple.head_offsets", head_offsets),
        kv_u64_array("qwen4exp.ple.head_vocab_sizes", &[50, 50]),
    ];
    if let Some(theta) = mtp {
        kvs.push(kv_f32("qwen4exp.mtp.rope_theta", theta));
    }
    let mut tensors = vec![
        f32_tensor("token_embd.weight", &[64, 5], values(64 * 5, 1)),
        tensor(
            "per_layer_token_embd.weight",
            &[32, 64],
            dtype,
            if dtype == 20 {
                iq4_payload(64)
            } else {
                vec![0_u8; 32 * 64 * 4]
            },
        ),
        f32_tensor(
            "blk.0.ple_conv1d.weight",
            &[4, 1, hc_dim],
            values(4 * hc_dim, 2),
        ),
    ];
    // The MTP block is the extra QSA block after the trunk when requested.
    for index in 0..if mtp.is_some() { 3 } else { 2 } {
        let prefix = format!("blk.{index}.");
        for mixer in ["hc_attn", "hc_ffn"] {
            tensors.push(f32_tensor(
                &format!("{prefix}{mixer}_norm.weight"),
                &[64, 2],
                values(128, 3),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}{mixer}_down.weight"),
                &[128, 2],
                values(256, 4),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}{mixer}_up.weight"),
                &[2, 128],
                values(256, 5),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}{mixer}_inject.weight"),
                &[128, 2],
                values(256, 6),
            ));
        }
        if index == 0 {
            tensors.push(f32_tensor(
                &format!("{prefix}ssm_qkv.weight"),
                &[64, 192],
                values(64 * 192, 7),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}ssm_conv1d.weight"),
                &[2, 192],
                values(2 * 192, 8),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}ssm_gate.weight"),
                &[64, 64],
                values(64 * 64, 9),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}ssm_beta.weight"),
                &[64, 64],
                values(64 * 64, 10),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}ssm_alpha.weight"),
                &[64, 64],
                values(64 * 64, 11),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}ssm_out.weight"),
                &[64, 64],
                values(64 * 64, 12),
            ));
            tensors.push(f32_tensor(&format!("{prefix}ssm_a"), &[2], vec![-0.5; 2]));
            tensors.push(f32_tensor(
                &format!("{prefix}ssm_dt.bias"),
                &[2],
                vec![0.0; 2],
            ));
        } else {
            tensors.push(f32_tensor(
                &format!("{prefix}attn_q.weight"),
                &[64, 128],
                values(64 * 128, 13),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}attn_k.weight"),
                &[64, 32],
                values(64 * 32, 14),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}attn_v.weight"),
                &[64, 32],
                values(64 * 32, 20),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}attn_q_norm.weight"),
                &[32],
                vec![1.0; 32],
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}attn_k_norm.weight"),
                &[32],
                vec![1.0; 32],
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}attn_output.weight"),
                &[64, 64],
                values(64 * 64, 15),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}indexer.q_proj.weight"),
                &[64, 8],
                values(64 * 8, 16),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}indexer.k_proj.weight"),
                &[64, 8],
                values(64 * 8, 17),
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}indexer.q_norm.weight"),
                &[8],
                vec![1.0; 8],
            ));
            tensors.push(f32_tensor(
                &format!("{prefix}indexer.k_norm.weight"),
                &[8],
                vec![1.0; 8],
            ));
        }
        tensors.push(f32_tensor(
            &format!("{prefix}ffn_gate.weight"),
            &[64, 8],
            values(64 * 8, 18),
        ));
        tensors.push(f32_tensor(
            &format!("{prefix}ffn_up.weight"),
            &[64, 8],
            values(64 * 8, 19),
        ));
        tensors.push(f32_tensor(
            &format!("{prefix}ffn_down.weight"),
            &[8, 64],
            values(8 * 64, 20),
        ));
    }
    if mtp.is_some() {
        let prefix = "blk.2.nextn.";
        tensors.push(f32_tensor(
            &format!("{prefix}enorm.weight"),
            &[64],
            values(64, 30),
        ));
        tensors.push(f32_tensor(
            &format!("{prefix}hnorm.weight"),
            &[64, 2],
            values(128, 31),
        ));
        tensors.push(f32_tensor(
            &format!("{prefix}eh_proj.weight"),
            &[128, 64],
            values(128 * 64, 32),
        ));
        tensors.push(f32_tensor(
            &format!("{prefix}hc_head_norm.weight"),
            &[64, 2],
            values(128, 33),
        ));
        tensors.push(f32_tensor(
            &format!("{prefix}hc_head_down.weight"),
            &[128, 2],
            values(256, 34),
        ));
        tensors.push(f32_tensor(
            &format!("{prefix}hc_head_up.weight"),
            &[2, 128],
            values(256, 35),
        ));
    }
    tensors.push(f32_tensor(
        "output_hc_norm.weight",
        &[64, 2],
        values(128, 21),
    ));
    tensors.push(f32_tensor(
        "output_hc_down.weight",
        &[128, 2],
        values(256, 22),
    ));
    tensors.push(f32_tensor(
        "output_hc_up.weight",
        &[2, 128],
        values(256, 23),
    ));
    tensors.push(f32_tensor("output.weight", &[64, 5], values(64 * 5, 24)));
    write_gguf(&scratch.path, &kvs, &tensors);
}

#[test]
fn qwen4_loader_maps_ple_and_refuses_bad_tables() {
    let scratch = Scratch::new("qwen4-ple-load");
    qwen4_ple_gguf(&scratch, &[0], 20, &[0, 10], None);
    let model = loader::load(&scratch.path).expect("synthetic PLE bundle loads");
    let ple = model.weights.layers[0].ple.as_ref().expect("PLE layer");
    assert!(model.weights.layers[1].ple.is_none());
    assert_eq!(ple.geometry.heads(), 2);
    assert_eq!(ple.geometry.head_dim, 32);
    assert_eq!(ple.conv.len(), model.geometry.hc_dim() * 4);
    // The loaded table feeds prefill and decode.
    let valid = [true; 3];
    let hidden = prefill(&[1, 2, 3], &valid, &model.geometry, &model.weights).expect("prefill");
    let cancel = RequestCancel::new();
    let mut state = Qwen4State::new(&model.geometry, &model.weights).expect("state");
    let mut decoded = Vec::new();
    for token in [1u32, 2, 3] {
        decoded.extend(
            state
                .decode_token(token, &model.geometry, &model.weights, &cancel)
                .expect("decode"),
        );
    }
    approx(&decoded, &hidden, 1e-5);

    // A row width that is not a multiple of the dtype block is refused.
    let wrong = Scratch::new("qwen4-ple-iq4_xs");
    qwen4_ple_gguf(&wrong, &[0], 23, &[0, 10], None);
    let error = loader::load(&wrong.path).expect_err("IQ4_XS table must be refused");
    assert!(
        format!("{error:?}").contains("not a multiple of the dtype block"),
        "{error:?}"
    );

    // PLE must sit on a linear-attention layer.
    let qsa = Scratch::new("qwen4-ple-qsa");
    qwen4_ple_gguf(&qsa, &[1], 20, &[0, 10], None);
    assert!(loader::load(&qsa.path).is_err());

    // Head ranges must stay inside the table.
    let beyond = Scratch::new("qwen4-ple-beyond");
    qwen4_ple_gguf(&beyond, &[0], 20, &[0, 60], None);
    assert!(loader::load(&beyond.path).is_err());

    // Out-of-range layer index.
    let out = Scratch::new("qwen4-ple-out");
    qwen4_ple_gguf(&out, &[2], 20, &[0, 10], None);
    assert!(loader::load(&out.path).is_err());
}

#[test]
fn qwen4_loader_maps_the_mtp_draft_block() {
    let scratch = Scratch::new("qwen4-mtp-load");
    qwen4_ple_gguf(&scratch, &[0], 20, &[0, 10], Some(5_000_000.0));
    let model = loader::load(&scratch.path).expect("synthetic MTP bundle loads");
    let mtp = model.weights.mtp.as_ref().expect("MTP block");
    assert_eq!(mtp.theta, 5_000_000.0);
    assert_eq!(mtp.enorm.len(), model.geometry.hidden);
    assert_eq!(mtp.hnorm.len(), model.geometry.hc_dim());
    assert_eq!(
        mtp.eh_proj.len(),
        2 * model.geometry.hidden * model.geometry.hidden
    );
    let policy = mtp::MtpPolicy { n_draft_max: 2 };
    assert_eq!(
        policy.admit(&model.weights),
        mtp::MtpAdmission::Accepted { n_draft: 2 }
    );
    assert_eq!(
        mtp::MtpPolicy { n_draft_max: 0 }.admit(&model.weights),
        mtp::MtpAdmission::Refused("n_draft_max must be at least 1".to_owned())
    );

    let cancel = RequestCancel::new();
    let mut target = Qwen4State::new(&model.geometry, &model.weights).expect("target");
    target
        .decode_token(1, &model.geometry, &model.weights, &cancel)
        .expect("decode");
    let hidden = target
        .decode_token(2, &model.geometry, &model.weights, &cancel)
        .expect("decode");
    let mut draft = mtp::MtpState::new(&model.geometry, &model.weights).expect("draft state");
    let outcome = mtp::draft_and_verify(
        &mut target,
        &mut draft,
        policy,
        &hidden,
        2,
        &model.geometry,
        &model.weights,
        &cancel,
    )
    .expect("draft and verify");
    assert_eq!(outcome.drafted.len(), 2);
    assert!(outcome.accepted.len() <= outcome.drafted.len());

    // Without the sidecar the policy refuses by name, never falling back.
    let plain = Scratch::new("qwen4-mtp-absent");
    qwen4_ple_gguf(&plain, &[0], 20, &[0, 10], None);
    let model = loader::load(&plain.path).expect("plain bundle loads");
    assert!(model.weights.mtp.is_none());
    let mtp::MtpAdmission::Refused(reason) = policy.admit(&model.weights) else {
        panic!("a sidecar-less checkpoint must be refused");
    };
    assert!(reason.contains("MTP draft sidecar missing"), "{reason}");
    assert!(mtp::MtpState::new(&model.geometry, &model.weights).is_err());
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
        host: None,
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

/// Bound Vulkan device, or `None` on a host without Vulkan.
pub(crate) fn device() -> Option<std::sync::Arc<crate::device::VulkanDevice>> {
    match crate::device::VulkanDevice::headless() {
        Ok(device) => Some(std::sync::Arc::new(device)),
        Err(
            crate::VkError::Loader(_) | crate::VkError::NoDevices | crate::VkError::NoComputeQueue,
        ) => {
            eprintln!("skipping: no usable Vulkan environment");
            None
        }
        Err(error) => panic!("vulkan api failed: {error:?}"),
    }
}

/// Device-bound matmul pipeline, or `None` on a host without Vulkan.
pub(super) fn matmul() -> Option<crate::matmul::MatMul> {
    device().map(|device| crate::matmul::MatMul::new(device).expect("matmul pipeline"))
}

#[test]
fn qwen4_gpu_twins_match_cpu_oracles() {
    let Some(device) = device() else { return };
    let matmul =
        crate::matmul::MatMul::new(std::sync::Arc::clone(&device)).expect("matmul pipeline");
    let geometry = geometry();
    let dense = dense_weights(&geometry);
    let rows = values(2 * geometry.hidden, 71);
    approx(
        &project_logits_gpu(&rows, &geometry, &dense, &matmul).expect("head gpu"),
        &project_logits(&rows, &geometry, &dense).expect("head cpu"),
        1.0e-4,
    );

    let ffn = Qwen4FfnWeights::Moe(Qwen4MoeWeights {
        router: values(geometry.hidden * 3, 72),
        experts: vec![
            expert(&geometry, 73),
            expert(&geometry, 75),
            expert(&geometry, 77),
        ],
        shared: expert(&geometry, 79),
        top_k: 2,
        host: None,
    });
    let mut cpu = vec![0.0; rows.len()];
    ffn.apply_rows(&geometry, &rows, &mut cpu).expect("ffn cpu");
    let mut prepared = ResidentWeights::new(std::sync::Arc::clone(&device));
    prepared
        .prepare_qwen4_ffn(&geometry, &ffn)
        .expect("prepared ffn");
    if let Qwen4FfnWeights::Moe(moe) = &ffn {
        assert!(prepared.contains_f32(&moe.shared.gate_up));
    }
    let mut gpu = vec![0.0; rows.len()];
    ffn.apply_rows_gpu(
        &geometry,
        &rows,
        &mut gpu,
        &matmul,
        &DecoderOps::matmul_prepared(&matmul, &prepared),
    )
    .expect("ffn gpu prepared");
    approx(&gpu, &cpu, 1.0e-4);
}

#[test]
fn qwen4_gpu_prefill_and_decode_match_cpu_oracles() {
    let Some(matmul) = matmul() else { return };
    let geometry = geometry();
    let weights = dense_weights(&geometry);
    let tokens = [1u32, 2, 3];
    let valid = [true, true, false];
    let cpu = prefill(&tokens, &valid, &geometry, &weights).expect("prefill cpu");
    let gpu = prefill_gpu(&tokens, &valid, &geometry, &weights, &matmul).expect("prefill gpu");
    approx(&gpu, &cpu, 1.0e-4);

    let cancel = RequestCancel::new();
    let mut cpu_state = Qwen4State::new(&geometry, &weights).expect("cpu state");
    let mut gpu_state = Qwen4State::new(&geometry, &weights).expect("gpu state");
    for token in tokens {
        let expected = cpu_state
            .decode_token(token, &geometry, &weights, &cancel)
            .expect("decode cpu");
        let actual = gpu_state
            .decode_token_gpu(token, &geometry, &weights, &matmul, &cancel)
            .expect("decode gpu");
        approx(&actual, &expected, 1.0e-4);
    }
}

#[test]
fn qwen4_gpu_decoder_ops_match_cpu_oracle() {
    let device = match crate::device::VulkanDevice::headless() {
        Ok(device) => std::sync::Arc::new(device),
        Err(
            crate::VkError::Loader(_) | crate::VkError::NoDevices | crate::VkError::NoComputeQueue,
        ) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(error) => panic!("vulkan api failed: {error:?}"),
    };
    let matmul =
        crate::matmul::MatMul::new(std::sync::Arc::clone(&device)).expect("matmul pipeline");
    let rms_norm = RmsNorm::new(std::sync::Arc::clone(&device)).expect("rms pipeline");
    let rope = Rope::new(std::sync::Arc::clone(&device)).expect("rope pipeline");
    let swiglu = SwiGlu::new(std::sync::Arc::clone(&device)).expect("swiglu pipeline");
    let short_conv = ShortConv::new(std::sync::Arc::clone(&device)).expect("short-conv pipeline");
    let ops = DecoderOps::device(&matmul, &rms_norm, &rope, &swiglu, &short_conv);
    let geometry = geometry();
    let weights = dense_weights(&geometry);
    let mut prepared = ResidentWeights::new(std::sync::Arc::clone(&device));
    for layer in &weights.layers {
        prepared
            .prepare_qwen4_ffn(&geometry, &layer.ffn)
            .expect("prepared ffn");
    }
    let prepared_ops =
        DecoderOps::device_prepared(&matmul, &rms_norm, &rope, &swiglu, &short_conv, &prepared);
    let tokens = [1u32, 2, 3];
    let valid = [true, true, false];
    let cpu = prefill(&tokens, &valid, &geometry, &weights).expect("prefill cpu");
    let gpu = prefill_with(&tokens, &valid, &geometry, &weights, Some(&matmul), &ops)
        .expect("prefill gpu");
    approx(&gpu, &cpu, 1.0e-4);
    let gpu_prepared = prefill_with(
        &tokens,
        &valid,
        &geometry,
        &weights,
        Some(&matmul),
        &prepared_ops,
    )
    .expect("prefill gpu prepared");
    approx(&gpu_prepared, &cpu, 1.0e-4);
    let cancel = RequestCancel::new();
    let mut cpu_state = Qwen4State::new(&geometry, &weights).expect("cpu state");
    let mut gpu_state = Qwen4State::new(&geometry, &weights).expect("gpu state");
    for token in tokens {
        let expected = cpu_state
            .decode_token(token, &geometry, &weights, &cancel)
            .expect("decode cpu");
        let actual = gpu_state
            .decode_chunk_with(&[token], &geometry, &weights, Some(&matmul), &ops, &cancel)
            .expect("decode gpu");
        approx(&actual, &expected, 1.0e-4);
    }
}

use super::qsa::{BLOCKED, MAX_SELECTED_GROUPS, QsaGeometry, QsaIndexerState, cell_ranges};
use crate::llm::qwen35::Qwen35AttentionState;

fn wide_geometry(max_tokens: usize) -> Qwen4Geometry {
    Qwen4Geometry {
        max_tokens,
        ..geometry()
    }
}

fn ranges_from(kept: &[bool]) -> Vec<(u32, u32)> {
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    let mut index = 0;
    while index < kept.len() {
        if !kept[index] {
            index += 1;
            continue;
        }
        let start = index;
        while index < kept.len() && kept[index] {
            index += 1;
        }
        ranges.push((start as u32, index as u32));
    }
    ranges
}

#[test]
fn qwen4_qsa_sparse_selection_matches_dense_mask() {
    let geometry = geometry();
    let weights = indexer_weights(&geometry);
    let mut state = QsaIndexerState::new(&geometry).unwrap();
    for token in 0..24u64 {
        state
            .push_key(&[token as f32 * 0.25, 1.0], token, &geometry, &weights)
            .unwrap();
        let query = [1.0, 0.5];
        let dense = state.select(&query, token).unwrap();
        let sparse = state.select_ranges(&query, token).unwrap();
        assert_eq!(dense.groups, sparse.groups);
        let mut kept = vec![false; token as usize + 1];
        for &(start, stop) in &sparse.ranges {
            assert!(start < stop, "empty range at token {token}");
            for key in start as usize..stop as usize {
                assert!(!kept[key], "range overlap at {key}");
                kept[key] = true;
            }
        }
        assert!(
            sparse.ranges.windows(2).all(|pair| pair[0].1 < pair[1].0),
            "ranges must stay merged at token {token}"
        );
        let dense_kept: Vec<bool> = dense.mask.iter().map(|&value| value == 0.0).collect();
        assert_eq!(kept, dense_kept, "token {token}");
    }
}

type KeepCase = (&'static str, fn(usize, usize) -> bool);

#[test]
fn qwen4_qsa_sparse_attention_matches_dense_row() {
    let geometry = wide_geometry(160);
    let hybrid = geometry.hybrid_geometry();
    let weights = attention_weights(&geometry);
    let cancel = RequestCancel::new();
    let cases: [KeepCase; 5] = [
        ("single", |key, position| key == position),
        ("full block", |key, position| key < 64 || key == position),
        ("partial last block", |key, position| {
            key < 100 || key == position
        }),
        ("sparse multi-block", |key, position| {
            key % 7 == 0 || key == position
        }),
        ("short tail", |key, position| key + 3 > position),
    ];
    for (name, keep) in cases {
        for key_block in [1, 7, 64] {
            let mut dense = Qwen35AttentionState::new(&hybrid).unwrap();
            let mut sparse = Qwen35AttentionState::new(&hybrid).unwrap();
            dense.set_key_block(key_block).unwrap();
            sparse.set_key_block(key_block).unwrap();
            for token in 0..128usize {
                let x = values(hybrid.hidden, token as u64 + 3);
                let kept: Vec<bool> = (0..=token).map(|key| keep(key, token)).collect();
                let dense_row: Vec<f32> = kept
                    .iter()
                    .map(|&ok| if ok { 0.0 } else { BLOCKED })
                    .collect();
                let ranges = ranges_from(&kept);
                let expected = dense
                    .append_masked(&x, &hybrid, &weights, Some(&dense_row), &cancel)
                    .unwrap();
                let actual = sparse
                    .append_sparse_masked(&x, &hybrid, &weights, &ranges, &cancel)
                    .unwrap();
                for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{name} block={key_block} token={token} index={index}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn qwen4_qsa_empty_or_malformed_sparse_selection_is_rejected() {
    let geometry = wide_geometry(4);
    let hybrid = geometry.hybrid_geometry();
    let weights = attention_weights(&geometry);
    let cancel = RequestCancel::new();
    let x = values(hybrid.hidden, 1);
    let mut dense = Qwen35AttentionState::new(&hybrid).unwrap();
    let mut sparse = Qwen35AttentionState::new(&hybrid).unwrap();
    assert!(
        dense
            .append_masked(&x, &hybrid, &weights, Some(&[f32::NEG_INFINITY]), &cancel)
            .is_err()
    );
    assert!(
        sparse
            .append_sparse_masked(&x, &hybrid, &weights, &[], &cancel)
            .is_err()
    );
    for bad in [vec![(1, 2)], vec![(0, 1), (0, 1)], vec![(0, 4)]] {
        assert!(
            sparse
                .append_sparse_masked(&x, &hybrid, &weights, &bad, &cancel)
                .is_err(),
            "{bad:?}"
        );
    }
    assert_eq!(dense.len(), 0, "failed attention restores the checkpoint");
    assert_eq!(sparse.len(), 0, "failed attention restores the checkpoint");
}

#[test]
fn qwen4_qsa_sparse_selection_is_bounded_by_selection_not_context() {
    let geometry = QsaGeometry {
        group: 4,
        top_k: 2048,
        heads: 1,
        head_dim: 2,
    };
    geometry.validate().unwrap();
    let groups: Vec<usize> = (0..MAX_SELECTED_GROUPS).map(|pool| pool * 2).collect();
    let position = 131_071usize;
    let ranges = cell_ranges(&groups, position, &geometry).unwrap();
    assert_eq!(ranges.len(), MAX_SELECTED_GROUPS + 1);
    assert!(ranges.windows(2).all(|pair| pair[0].1 < pair[1].0));
    assert_eq!(ranges.last().unwrap().1, position as u32 + 1);
    let range_bytes = ranges.len() * std::mem::size_of::<(u32, u32)>();
    assert_eq!(range_bytes, 4104);
    let dense_bytes = (position + 1) * std::mem::size_of::<f32>();
    assert!(
        range_bytes * 100 < dense_bytes,
        "{range_bytes} vs {dense_bytes}"
    );
    let far = cell_ranges(&groups, position * 16, &geometry).unwrap();
    let far_bytes = far.len() * std::mem::size_of::<(u32, u32)>();
    assert_eq!(
        far_bytes, range_bytes,
        "representation is context-independent"
    );
}

use super::qsa::{
    clip_ranges, prefill as qsa_prefill, queries as qsa_queries, raw_keys as qsa_raw_keys,
};

/// The pre-ranged prefill: one dense additive mask row per query row.
fn dense_qsa_prefill_reference(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen4Geometry,
    attention: &Qwen35AttentionWeights,
    weights: &QsaIndexerWeights,
) -> Vec<f32> {
    let rows = valid.len();
    let hidden = geometry.hidden;
    let qsa = &geometry.qsa;
    let width = qsa.query_width();
    let dim = qsa.head_dim;
    let query_rows = qsa_queries(x, rows, 0, geometry, weights).unwrap();
    let raw_rows = qsa_raw_keys(x, rows, geometry, weights).unwrap();
    let hybrid = geometry.hybrid_geometry();
    let mut indexer = QsaIndexerState::new(geometry).unwrap();
    let mut attention_state = Qwen35AttentionState::new(&hybrid).unwrap();
    let cancel = RequestCancel::new();
    let mut out = vec![0.0; rows * hidden];
    for row in 0..rows {
        indexer
            .push_key(
                &raw_rows[row * dim..(row + 1) * dim],
                row as u64,
                geometry,
                weights,
            )
            .unwrap();
        let selection = indexer
            .select(&query_rows[row * width..(row + 1) * width], row as u64)
            .unwrap();
        let mut mask = selection.mask;
        for (key, value) in mask.iter_mut().enumerate() {
            if !valid[row] || !valid[key] {
                *value = BLOCKED;
            }
        }
        let attended = attention_state
            .append_masked(
                &x[row * hidden..(row + 1) * hidden],
                &hybrid,
                attention,
                Some(&mask),
                &cancel,
            )
            .unwrap();
        out[row * hidden..(row + 1) * hidden].copy_from_slice(&attended);
    }
    out
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{context} index {index}: {actual} vs {expected}"
        );
    }
}

#[test]
fn qwen4_qsa_prefill_ranges_match_dense_bit_exactly() {
    let geometry = geometry();
    let attention = attention_weights(&geometry);
    let indexer = indexer_weights(&geometry);
    // Seven rows exercise the tail group (row 6 is a partial own group) and
    // the padding pattern covers padding rows plus padding keys that fall
    // inside a selected range.
    let valid = [true, true, false, true, true, false, true];
    let x = values(valid.len() * geometry.hidden, 91);
    let dense = dense_qsa_prefill_reference(&x, &valid, &geometry, &attention, &indexer);
    let ranged = qsa_prefill(&x, &valid, &geometry, &attention, &indexer).unwrap();
    assert_bits_eq(&ranged, &dense, "padded prefill");
}

#[test]
fn qwen4_qsa_prefill_padding_rows_stay_blocked() {
    let geometry = geometry();
    let attention = attention_weights(&geometry);
    let indexer = indexer_weights(&geometry);
    let rows = 6;
    let x = values(rows * geometry.hidden, 93);
    let all_valid = [true; 6];
    let padded = [true, true, false, true, true, true];
    let reference = qsa_prefill(&x, &all_valid, &geometry, &attention, &indexer).unwrap();
    let ranged = qsa_prefill(&x, &padded, &geometry, &attention, &indexer).unwrap();
    let dense = dense_qsa_prefill_reference(&x, &padded, &geometry, &attention, &indexer);
    assert_bits_eq(&ranged, &dense, "padding rows vs dense reference");
    let hidden = geometry.hidden;
    // The padding row is blocked as a query: at position 2 its dense row is
    // entirely `BLOCKED`, so the softmax is uniform, unlike real attention.
    assert_ne!(
        ranged[2 * hidden..3 * hidden],
        reference[2 * hidden..3 * hidden],
        "padding row must not attend like a valid row"
    );
    // The padding cell is never inside a later valid row's kept ranges.
    let qsa = &geometry.qsa;
    let raw_rows = qsa_raw_keys(&x, rows, &geometry, &indexer).unwrap();
    let query_rows = qsa_queries(&x, rows, 0, &geometry, &indexer).unwrap();
    let mut state = QsaIndexerState::new(&geometry).unwrap();
    for row in 0..rows {
        state
            .push_key(
                &raw_rows[row * qsa.head_dim..(row + 1) * qsa.head_dim],
                row as u64,
                &geometry,
                &indexer,
            )
            .unwrap();
        if row < 3 {
            continue;
        }
        let selection = state
            .select_ranges(
                &query_rows[row * qsa.query_width()..(row + 1) * qsa.query_width()],
                row as u64,
            )
            .unwrap();
        let kept = clip_ranges(&selection.ranges, &padded);
        assert!(
            !kept
                .iter()
                .any(|&(start, stop)| (start as usize..stop as usize).contains(&2)),
            "row {row} attends the padding cell: {kept:?}"
        );
        assert!(
            kept.iter()
                .any(|&(start, stop)| (start as usize..stop as usize).contains(&row)),
            "row {row} must attend its own cell: {kept:?}"
        );
    }
}

#[test]
fn qwen4_qsa_prefill_empty_and_single_token() {
    let geometry = geometry();
    let attention = attention_weights(&geometry);
    let indexer = indexer_weights(&geometry);
    assert!(qsa_prefill(&[], &[], &geometry, &attention, &indexer).is_err());
    let x = values(geometry.hidden, 95);
    for valid in [true, false] {
        let dense = dense_qsa_prefill_reference(&x, &[valid], &geometry, &attention, &indexer);
        let ranged = qsa_prefill(&x, &[valid], &geometry, &attention, &indexer).unwrap();
        assert_bits_eq(&ranged, &dense, &format!("single token valid={valid}"));
    }
}

#[test]
fn qwen4_qsa_prefill_mask_is_bounded_by_selection_not_context() {
    let geometry = QsaGeometry {
        group: 4,
        top_k: 2048,
        heads: 1,
        head_dim: 2,
    };
    geometry.validate().unwrap();
    let groups: Vec<usize> = (0..MAX_SELECTED_GROUPS).map(|pool| pool * 2).collect();
    let position = 131_071usize;
    let ranges = cell_ranges(&groups, position, &geometry).unwrap();
    let mut valid = vec![true; position + 1];
    for padding in [5usize, 9, 10, 131_000] {
        valid[padding] = false;
    }
    let kept = clip_ranges(&ranges, &valid);
    // Only padding keys inside a range split it; padding keys outside any
    // range cost nothing.
    assert!(
        kept.len() <= ranges.len() + 3,
        "{} vs {}",
        kept.len(),
        ranges.len()
    );
    assert!(kept.windows(2).all(|pair| pair[0].1 <= pair[1].0));
    let kept_bytes = kept.len() * std::mem::size_of::<(u32, u32)>();
    let dense_bytes = (position + 1) * std::mem::size_of::<f32>();
    assert!(
        kept_bytes * 100 < dense_bytes,
        "{kept_bytes} vs {dense_bytes}"
    );
}
