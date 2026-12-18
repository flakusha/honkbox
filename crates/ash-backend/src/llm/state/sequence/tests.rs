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
                let target = usize::try_from(rand((history.len() + 1) as u64))
                    .expect("history length fits usize");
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
            r.journal.last().unwrap().convolution.clone(),
            r.journal.last().unwrap().matrices[0].clone(),
        ),
        _ => panic!("recurrent"),
    };
    let (clone_conv, clone_mat) = match &cloned.layers[2] {
        LayerState::Recurrent(r) => (
            r.journal.last().unwrap().convolution.clone(),
            r.journal.last().unwrap().matrices[0].clone(),
        ),
        _ => panic!("recurrent"),
    };
    assert!(Arc::ptr_eq(&orig_conv, &clone_conv));
    assert!(Arc::ptr_eq(&orig_mat, &clone_mat));
    assert!(Arc::strong_count(&orig_conv) >= 3);

    let (journal_len, checkpoints) = match &state.layers[2] {
        LayerState::Recurrent(r) => (r.journal.len(), r.checkpoint_indices.clone()),
        _ => panic!("recurrent"),
    };
    assert_eq!(journal_len, 41);
    assert_eq!(checkpoints.first().copied(), Some(0));
    assert!(checkpoints.contains(&32));
    assert!(checkpoints.windows(2).all(|w| w[1] > w[0]));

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
fn rewind_uses_sparse_checkpoint_restore() {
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
