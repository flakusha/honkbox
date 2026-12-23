use super::*;
use crate::llm::state::plan::{
    ConvolutionPlan, KvPlan, LayerPlan, MatrixPlan, RecurrentPlan, StatePlan,
};
use honkbox_llm_worker::RequestCancel;
use std::sync::Arc;

fn kv_plan() -> KvPlan {
    KvPlan {
        name: "kv".into(),
        query_heads: 2,
        kv_heads: 1,
        head_dim: 2,
        value_dim: 2,
        context_capacity: 256,
        sliding_window: None,
        element_bytes: 4,
    }
}

fn recurrent_plan() -> RecurrentPlan {
    RecurrentPlan {
        name: "r".into(),
        convolution: Some(ConvolutionPlan {
            name: "conv".into(),
            channels: 2,
            history: 2,
        }),
        matrix_slots: vec![
            MatrixPlan {
                name: "m0".into(),
                rows: 2,
                cols: 2,
            },
            MatrixPlan {
                name: "m1".into(),
                rows: 1,
                cols: 3,
            },
        ],
        element_bytes: 4,
    }
}

fn mixed_plan() -> StatePlan {
    StatePlan::new(vec![
        LayerPlan::Stateless { name: "s".into() },
        LayerPlan::Kv(kv_plan()),
        LayerPlan::Recurrent(recurrent_plan()),
    ])
    .expect("plan")
}

// Test steps and indices are tiny (bounded well below 2^24), so the
// fixture-value casts to f32 are exact.
#[allow(clippy::cast_precision_loss)]
fn token_update(plan: &StatePlan, step: u64, segment: u32) -> TokenUpdate {
    let mut layers = Vec::new();
    for layer in plan.layers() {
        let update = match layer {
            LayerPlan::Stateless { .. } => LayerUpdate::default(),
            LayerPlan::Kv(kv) => {
                let key_len = kv.kv_heads * kv.head_dim;
                let value_len = kv.kv_heads * kv.value_dim;
                LayerUpdate {
                    key: (0..key_len)
                        .map(|i| step as f32 * 10.0 + i as f32)
                        .collect(),
                    value: (0..value_len)
                        .map(|i| -(step as f32 * 10.0 + i as f32) - 0.5)
                        .collect(),
                    convolution: Vec::new(),
                    matrices: Vec::new(),
                }
            }
            LayerPlan::Recurrent(r) => {
                let conv_len = r.convolution.as_ref().map_or(0, |c| c.channels * c.history);
                LayerUpdate {
                    key: Vec::new(),
                    value: Vec::new(),
                    convolution: (0..conv_len)
                        .map(|i| 100.0 + step as f32 + i as f32 * 0.1)
                        .collect(),
                    matrices: r
                        .matrix_slots
                        .iter()
                        .enumerate()
                        .map(|(slot, m)| {
                            (0..(m.rows * m.cols))
                                .map(|i| (step as f32 + 1.0) * (slot as f32 + 2.0) + i as f32)
                                .collect()
                        })
                        .collect(),
                }
            }
        };
        layers.push(update);
    }
    TokenUpdate { segment, layers }
}

fn assert_state_eq(actual: &SequenceState, expected: &SequenceState) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.positions(), expected.positions());
    assert_eq!(actual.next_position(), expected.next_position());
    let a = actual.attention_views("kv").expect("actual kv");
    let e = expected.attention_views("kv").expect("expected kv");
    assert_eq!(a.keys, e.keys);
    assert_eq!(a.values, e.values);
    assert_eq!(a.positions, e.positions);
    let ar = actual.recurrent_views("r").expect("actual r");
    let er = expected.recurrent_views("r").expect("expected r");
    assert_eq!(ar.convolution, er.convolution);
    let am: Vec<Vec<f32>> = ar.matrices.to_vec();
    let em: Vec<Vec<f32>> = er.matrices.to_vec();
    assert_eq!(am, em);
}

fn rebuild_reference(
    plan: &StatePlan,
    history: &[TokenUpdate],
    len: usize,
    offset: u64,
) -> SequenceState {
    let mut s = SequenceState::new(plan.clone(), offset).expect("state");
    let cancel = RequestCancel::new();
    for update in history.iter().take(len) {
        s.decode(update.clone(), &cancel).expect("replay decode");
    }
    s
}

#[test]
fn randomized_append_rewind_replay_equivalent() {
    let plan = mixed_plan();
    let cancel = RequestCancel::new();
    let mut state = SequenceState::new(plan.clone(), 7).expect("state");
    let mut history: Vec<TokenUpdate> = Vec::new();

    let mut rng: u64 = 0xC0_FFEE_1234;
    let mut rand = |bound: u64| -> u64 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (rng >> 32) % bound.max(1)
    };

    for step in 0..160u64 {
        let op = if history.is_empty() { 0 } else { rand(4) };
        match op {
            0 => {
                let seg = u32::try_from(rand(3)).expect("rand(3) fits u32") + 1;
                let update = token_update(&plan, step, seg);
                state.decode(update.clone(), &cancel).expect("decode");
                history.push(update);
            }
            1 => {
                let n = usize::try_from(rand(4)).expect("rand(4) fits usize") + 1;
                let mut chunk = Vec::new();
                for i in 0..n {
                    chunk.push(token_update(
                        &plan,
                        step * 10 + i as u64,
                        u32::try_from(rand(2)).expect("rand(2) fits u32") + 1,
                    ));
                }
                state
                    .append_prefill(chunk.clone(), &cancel)
                    .expect("prefill");
                history.extend(chunk);
            }
            2 => {
                // Exact rewind is retained for the recent window and for
                // checkpoint multiples; older arbitrary targets are rejected.
                let len = history.len();
                let target = if rand(2) == 0 {
                    len - usize::try_from(rand(len.min(RECURRENT_CHECKPOINT_INTERVAL) as u64))
                        .expect("window offset fits usize")
                } else {
                    usize::try_from(rand((len / RECURRENT_CHECKPOINT_INTERVAL + 1) as u64))
                        .expect("checkpoint index fits usize")
                        * RECURRENT_CHECKPOINT_INTERVAL
                };
                state.rewind(target).expect("rewind");
                history.truncate(target);
            }
            _ => {
                let cloned = state.copy();
                let reference = rebuild_reference(&plan, &history, history.len(), 7);
                assert_state_eq(&cloned, &reference);
            }
        }

        let reference = rebuild_reference(&plan, &history, history.len(), 7);
        assert_state_eq(&state, &reference);
    }
}

#[test]
fn cancellation_and_error_restore_valid_prefix() {
    let plan = mixed_plan();
    let cancel = RequestCancel::new();
    let mut state = SequenceState::new(plan.clone(), 0).expect("state");

    for i in 0..5u64 {
        state
            .decode(token_update(&plan, i, 1), &cancel)
            .expect("decode");
    }
    let before = state.copy();

    let cancel_mid = RequestCancel::new();
    let mut calls = 0usize;
    let updates: Vec<_> = (10..15u64).map(|i| token_update(&plan, i, 1)).collect();
    let err = state
        .append_prefill_impl(updates, &cancel_mid, |_| {
            calls += 1;
            if calls == 3 {
                cancel_mid.cancel();
            }
        })
        .unwrap_err();
    assert!(matches!(err, honkbox_llm_worker::LlmError::Cancelled));
    assert_state_eq(&state, &before);

    let mut bad = token_update(&plan, 99, 1);
    bad.layers[1].key = vec![1.0, 2.0, 3.0];
    let err = state.decode(bad, &cancel).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("key"), "{msg}");
    assert_state_eq(&state, &before);

    state
        .decode(token_update(&plan, 20, 1), &cancel)
        .expect("decode after failure");
    let mut expected = before.copy();
    expected
        .decode(token_update(&plan, 20, 1), &cancel)
        .expect("expected");
    assert_state_eq(&state, &expected);
}

#[test]
fn clone_is_cow_and_growth_not_full_snapshot_per_token() {
    let plan = mixed_plan();
    let cancel = RequestCancel::new();
    let mut state = SequenceState::new(plan.clone(), 0).expect("state");
    for i in 0..40u64 {
        state
            .decode(token_update(&plan, i, 1), &cancel)
            .expect("decode");
    }

    let cloned = state.clone();
    let (orig_conv, orig_mat) = match &state.layers[2] {
        LayerState::Recurrent(r) => (
            r.window.back().unwrap().convolution.clone(),
            r.window.back().unwrap().matrices.clone(),
        ),
        _ => panic!("recurrent"),
    };
    let (clone_conv, clone_mat) = match &cloned.layers[2] {
        LayerState::Recurrent(r) => (
            r.window.back().unwrap().convolution.clone(),
            r.window.back().unwrap().matrices.clone(),
        ),
        _ => panic!("recurrent"),
    };
    assert!(Arc::ptr_eq(&orig_conv, &clone_conv));
    assert!(Arc::ptr_eq(&orig_mat, &clone_mat));
    assert!(Arc::strong_count(&orig_conv) >= 3);

    // 40 tokens: the window keeps the last interval and one checkpoint
    // (token 0) has already left it.
    let (window_len, checkpoints) = match &state.layers[2] {
        LayerState::Recurrent(r) => (r.window.len(), r.checkpoints.len()),
        _ => panic!("recurrent"),
    };
    assert_eq!(window_len, RECURRENT_CHECKPOINT_INTERVAL);
    assert_eq!(checkpoints, 1);

    let bytes_40 = state.bytes_for(1).expect("bytes").recurrent_bytes;
    for i in 40..80u64 {
        state
            .decode(token_update(&plan, i, 1), &cancel)
            .expect("decode");
    }
    let bytes_80 = state.bytes_for(1).expect("bytes").recurrent_bytes;
    for i in 80..120u64 {
        state
            .decode(token_update(&plan, i, 1), &cancel)
            .expect("decode");
    }
    let bytes_120 = state.bytes_for(1).expect("bytes").recurrent_bytes;
    let delta_1 = bytes_80.saturating_sub(bytes_40);
    let delta_2 = bytes_120.saturating_sub(bytes_80);
    assert!(
        delta_2 <= delta_1 + 4096,
        "non-linear growth: {delta_1} then {delta_2}"
    );
    assert!(delta_1 > 0);
}

#[test]
fn rewind_restores_window_and_checkpoints() {
    let plan = mixed_plan();
    let cancel = RequestCancel::new();
    let mut state = SequenceState::new(plan.clone(), 0).expect("state");
    let history: Vec<_> = (0..70u64).map(|i| token_update(&plan, i, 1)).collect();
    for update in &history {
        state.decode(update.clone(), &cancel).expect("decode");
    }
    let reference = rebuild_reference(&plan, &history, 70, 0);

    state.rewind(45).expect("rewind");
    let reference_45 = rebuild_reference(&plan, &history, 45, 0);
    assert_state_eq(&state, &reference_45);

    let mut state2 = reference.copy();
    state2.rewind(32).expect("rewind");
    let reference_32 = rebuild_reference(&plan, &history, 32, 0);
    assert_state_eq(&state2, &reference_32);

    let mut state3 = reference.copy();
    state3.rewind(0).expect("rewind");
    assert_eq!(state3.len(), 0);
    let rec = state3.recurrent_views("r").expect("rec");
    assert!(rec.convolution.iter().all(|v| *v == 0.0));

    // Beyond the window and off a checkpoint: explicit rejection, no mutation.
    let mut rejected = reference.copy();
    let failure = rejected.rewind(1).expect_err("pruned target");
    assert!(failure.to_string().contains("not retained"), "{failure}");
    assert_state_eq(&rejected, &reference);
}

#[test]
fn recurrent_append_and_rewind_share_payloads_by_refcount() {
    let plan = mixed_plan();
    let cancel = RequestCancel::new();
    let mut state = SequenceState::new(plan.clone(), 0).expect("state");
    for i in 0..3u64 {
        state
            .decode(token_update(&plan, i, 1), &cancel)
            .expect("decode");
    }
    let LayerState::Recurrent(rec) = &state.layers[2] else {
        panic!("recurrent");
    };
    // Append journaled the slot by refcount: current and tip are one payload.
    assert!(Arc::ptr_eq(&rec.convolution, &rec.window[3].convolution));
    assert!(Arc::ptr_eq(&rec.matrices, &rec.window[3].matrices));
    let tip = Arc::clone(&rec.window[3].convolution);

    state.rewind(1).expect("rewind");
    let LayerState::Recurrent(rec) = &state.layers[2] else {
        panic!("recurrent");
    };
    // Rewind re-points at the retained entry instead of copying values.
    assert!(Arc::ptr_eq(&rec.convolution, &rec.window[1].convolution));
    assert!(!Arc::ptr_eq(&rec.convolution, &tip));
    assert_eq!(rec.window.len(), 2);
}

#[test]
fn clone_isolated_from_clear_and_rewind() {
    let plan = mixed_plan();
    let cancel = RequestCancel::new();
    let mut state = SequenceState::new(plan.clone(), 0).expect("state");
    for i in 0..5u64 {
        state
            .decode(token_update(&plan, i, 1), &cancel)
            .expect("decode");
    }
    let reference = state.copy();
    let cloned = state.copy();
    let expected = reference.recurrent_views("r").expect("reference");
    let expected_conv = expected.convolution.to_vec();
    let expected_mats = expected.matrices.to_vec();

    // make_mut in clear()/rewind() must not corrupt a live clone.
    state.clear();
    let got = cloned.recurrent_views("r").expect("clone after clear");
    assert_eq!(got.convolution, expected_conv);
    assert_eq!(got.matrices.to_vec(), expected_mats);
    assert_state_eq(&cloned, &reference);

    for i in 5..10u64 {
        state
            .decode(token_update(&plan, i, 1), &cancel)
            .expect("decode again");
    }
    state.rewind(2).expect("rewind");
    let got = cloned.recurrent_views("r").expect("clone after rewind");
    assert_eq!(got.convolution, expected_conv);
    assert_eq!(got.matrices.to_vec(), expected_mats);
    assert_state_eq(&cloned, &reference);
}

#[test]
fn prefill_cancel_mid_chunk_restores_prefix() {
    let plan = mixed_plan();
    let mut state = SequenceState::new(plan.clone(), 0).expect("state");
    let cancel = RequestCancel::new();
    state
        .decode(token_update(&plan, 1, 1), &cancel)
        .expect("seed");
    let before = state.copy();

    let cancel2 = RequestCancel::new();
    let updates = vec![
        token_update(&plan, 2, 1),
        token_update(&plan, 3, 1),
        token_update(&plan, 4, 1),
    ];
    let err = state
        .append_prefill_impl(updates, &cancel2, |i| {
            if i == 1 {
                cancel2.cancel();
            }
        })
        .unwrap_err();
    assert!(matches!(err, honkbox_llm_worker::LlmError::Cancelled));
    assert_state_eq(&state, &before);
}

#[test]
#[allow(clippy::cast_precision_loss)] // small step/index test values
fn f16_kv_round_trip_rewind_and_bytes() {
    let make = |element_bytes: usize| {
        StatePlan::new(vec![LayerPlan::Kv(KvPlan {
            name: "kv".into(),
            query_heads: 2,
            kv_heads: 1,
            head_dim: 4,
            value_dim: 4,
            context_capacity: 8,
            sliding_window: None,
            element_bytes,
        })])
        .expect("plan")
    };
    let cancel = RequestCancel::new();
    let updates: Vec<_> = (0..5u64)
        .map(|step| TokenUpdate {
            segment: 0,
            layers: vec![LayerUpdate {
                key: (0..4)
                    .map(|i| step as f32 * 0.1 + i as f32 * 0.01)
                    .collect(),
                value: (0..4)
                    .map(|i| -(step as f32 * 0.1 + i as f32 * 0.01) - 0.5)
                    .collect(),
                convolution: Vec::new(),
                matrices: Vec::new(),
            }],
        })
        .collect();

    let mut f16 = SequenceState::new(make(2), 0).expect("f16");
    let mut f32s = SequenceState::new(make(4), 0).expect("f32");
    for u in &updates {
        f16.decode(u.clone(), &cancel).expect("f16 decode");
        f32s.decode(u.clone(), &cancel).expect("f32 decode");
    }

    let v16 = f16.attention_views("kv").expect("f16 views");
    let v32 = f32s.attention_views("kv").expect("f32 views");
    assert_eq!(v16.positions, v32.positions);
    for (h16, h32) in v16.keys.iter().zip(&v32.keys) {
        for (a, b) in h16.iter().zip(h32) {
            let tol = b.abs() * 0.002 + 0.002;
            assert!((a - b).abs() <= tol, "key {a} vs {b}");
        }
    }
    for (h16, h32) in v16.values.iter().zip(&v32.values) {
        for (a, b) in h16.iter().zip(h32) {
            let tol = b.abs() * 0.002 + 0.002;
            assert!((a - b).abs() <= tol, "value {a} vs {b}");
        }
    }

    let b16 = f16.bytes_for(1).expect("bytes").kv_bytes;
    let b32 = f32s.bytes_for(1).expect("bytes").kv_bytes;
    assert!(b16 < b32, "f16 kv bytes {b16} should be < f32 {b32}");
    assert!(
        b16 <= b32 / 2,
        "f16 should be about half of f32: {b16} vs {b32}"
    );

    // Rewind preserves exact f16-stored values.
    f16.rewind(3).expect("rewind");
    let mut fresh = SequenceState::new(make(2), 0).expect("fresh");
    for u in updates.iter().take(3) {
        fresh.decode(u.clone(), &cancel).expect("fresh decode");
    }
    let rewound = f16.attention_views("kv").expect("rewound");
    let expected = fresh.attention_views("kv").expect("fresh views");
    assert_eq!(rewound.keys, expected.keys);
    assert_eq!(rewound.values, expected.values);
}

#[test]
#[allow(clippy::cast_precision_loss)] // small step/index test values
fn q8_0_kv_round_trip_rewind_and_bytes() {
    let make = |element_bytes: usize| {
        StatePlan::new(vec![LayerPlan::Kv(KvPlan {
            name: "kv".into(),
            query_heads: 2,
            kv_heads: 1,
            head_dim: 64,
            value_dim: 64,
            context_capacity: 8,
            sliding_window: None,
            element_bytes,
        })])
        .expect("plan")
    };
    let cancel = RequestCancel::new();
    let updates: Vec<_> = (0..5u64)
        .map(|step| TokenUpdate {
            segment: 0,
            layers: vec![LayerUpdate {
                key: (0..64)
                    .map(|i| step as f32 * 0.01 + i as f32 * 0.001)
                    .collect(),
                value: (0..64)
                    .map(|i| -(step as f32 * 0.01 + i as f32 * 0.001) - 0.25)
                    .collect(),
                convolution: Vec::new(),
                matrices: Vec::new(),
            }],
        })
        .collect();

    let mut q8 = SequenceState::new(make(0), 0).expect("q8_0");
    let mut f16 = SequenceState::new(make(2), 0).expect("f16");
    let mut f32s = SequenceState::new(make(4), 0).expect("f32");
    for u in &updates {
        q8.decode(u.clone(), &cancel).expect("q8 decode");
        f16.decode(u.clone(), &cancel).expect("f16 decode");
        f32s.decode(u.clone(), &cancel).expect("f32 decode");
    }

    // Prefill equivalence: chunk append matches stepwise decode.
    let mut q8_prefill = SequenceState::new(make(0), 0).expect("q8 prefill");
    q8_prefill
        .append_prefill(updates.clone(), &cancel)
        .expect("q8 prefill");
    let v_step = q8.attention_views("kv").expect("q8 step views");
    let v_prefill = q8_prefill.attention_views("kv").expect("q8 prefill views");
    assert_eq!(v_step.keys, v_prefill.keys);
    assert_eq!(v_step.values, v_prefill.values);

    let v8 = q8.attention_views("kv").expect("q8 views");
    let _v16 = f16.attention_views("kv").expect("f16 views");
    let v32 = f32s.attention_views("kv").expect("f32 views");
    assert_eq!(v8.positions, v32.positions);
    let mut max_key_err = 0.0f32;
    let mut max_val_err = 0.0f32;
    for (h8, h32) in v8.keys.iter().zip(&v32.keys) {
        for (&a, &b) in h8.iter().zip(h32) {
            let err = (a - b).abs();
            max_key_err = max_key_err.max(err);
            let tol = b.abs() / 127.0 + 0.01;
            assert!((a - b).abs() <= tol, "q8 key {a} vs f32 {b} (tol {tol})");
        }
    }
    for (h8, h32) in v8.values.iter().zip(&v32.values) {
        for (&a, &b) in h8.iter().zip(h32) {
            let err = (a - b).abs();
            max_val_err = max_val_err.max(err);
            let tol = b.abs() / 127.0 + 0.01;
            assert!((a - b).abs() <= tol, "q8 value {a} vs f32 {b} (tol {tol})");
        }
    }
    assert!(
        max_key_err > 0.0 || max_val_err > 0.0,
        "q8 should quantize non-zero values"
    );

    let b8 = q8.bytes_for(1).expect("bytes").kv_bytes;
    let b16 = f16.bytes_for(1).expect("bytes").kv_bytes;
    let b32 = f32s.bytes_for(1).expect("bytes").kv_bytes;
    assert!(b8 < b16, "q8 kv bytes {b8} should be < f16 {b16}");
    assert!(b16 < b32, "f16 kv bytes {b16} should be < f32 {b32}");
    // head_dim=64: q8 = 2 blocks * 34 = 68 bytes/token/head vs f16 = 128, f32 = 256.
    assert!(
        b8 <= b16 * 3 / 4,
        "q8 should be materially smaller than f16: {b8} vs {b16}"
    );

    // Rewind preserves exact q8-stored values (journaled encoded blocks).
    q8.rewind(3).expect("rewind");
    let mut fresh = SequenceState::new(make(0), 0).expect("fresh");
    for u in updates.iter().take(3) {
        fresh.decode(u.clone(), &cancel).expect("fresh decode");
    }
    let rewound = q8.attention_views("kv").expect("rewound");
    let expected = fresh.attention_views("kv").expect("fresh views");
    assert_eq!(rewound.keys, expected.keys);
    assert_eq!(rewound.values, expected.values);
}

#[test]
fn recurrent_retention_bounded_and_exact() {
    let mut kv = kv_plan();
    kv.context_capacity = 4096;
    let plan = StatePlan::new(vec![
        LayerPlan::Stateless { name: "s".into() },
        LayerPlan::Kv(kv),
        LayerPlan::Recurrent(recurrent_plan()),
    ])
    .expect("plan");
    let cancel = RequestCancel::new();
    let mut state = SequenceState::new(plan.clone(), 0).expect("state");
    let mut history = Vec::new();
    let mut per_token_payload = 0usize;
    for step in 0..2048u64 {
        let update = token_update(&plan, step, 1);
        let LayerUpdate {
            convolution,
            matrices,
            ..
        } = &update.layers[2];
        per_token_payload += convolution.len() * std::mem::size_of::<f32>()
            + matrices
                .iter()
                .map(|matrix| matrix.len() * std::mem::size_of::<f32>())
                .sum::<usize>();
        state.decode(update.clone(), &cancel).expect("decode");
        history.push(update);
    }

    let LayerState::Recurrent(recurrent) = &state.layers[2] else {
        panic!("recurrent");
    };
    assert_eq!(recurrent.window.len(), RECURRENT_CHECKPOINT_INTERVAL);
    let retained = recurrent.checkpoints.len() + recurrent.window.len();
    let bytes = state.bytes_for(1).expect("bytes").recurrent_bytes;
    // Before: the unbounded journal retained one full snapshot per token.
    // After: one snapshot per checkpoint plus the recent window. A quarter of
    // the per-token payload is already a generous bound for 2048 tokens.
    let naive = u64::try_from(per_token_payload * history.len()).expect("fits u64");
    assert!(
        bytes * 4 < naive,
        "bounded {bytes} vs per-token {naive} over {retained} snapshots"
    );

    // Every retained target is exact: window offsets and checkpoint multiples.
    for target in [0usize, 32, 1024, 2016, 2017, 2047, 2048] {
        let mut rewound = state.copy();
        rewound.rewind(target).expect("retained target");
        let reference = rebuild_reference(&plan, &history, target, 0);
        assert_state_eq(&rewound, &reference);
    }

    // A pruned non-checkpoint target is an explicit error, not a guess, and
    // leaves every layer (KV included) untouched.
    let before = state.copy();
    for target in [1usize, 33, 2015] {
        let failure = state.rewind(target).expect_err("pruned target");
        assert!(failure.to_string().contains("not retained"), "{failure}");
        assert_state_eq(&state, &before);
    }
}
