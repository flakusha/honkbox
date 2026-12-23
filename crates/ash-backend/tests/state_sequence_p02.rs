//! Consumer-level proofs for the request-local sequence-state plan
//! application: KV and recurrent layer updates over synthetic plans, with
//! no GPU device or model assets read.

#![cfg(feature = "ash-llm")]

use honkbox_ash_backend::llm::state::{
    ConvolutionPlan, KvPlan, LayerPlan, LayerUpdate, MatrixPlan, RecurrentPlan, SequenceState,
    StatePlan, TokenUpdate,
};
use honkbox_llm_worker::RequestCancel;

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
                // Exact recurrent rewind is retained for the recent window
                // and for checkpoint multiples; older targets are rejected.
                let len = history.len();
                let target = if rand(2) == 0 {
                    len - usize::try_from(rand(len.min(32) as u64)).expect("offset fits usize")
                } else {
                    usize::try_from(rand((len / 32 + 1) as u64)).expect("index fits usize") * 32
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

    let cancelled = RequestCancel::new();
    cancelled.cancel();
    let err = state
        .append_prefill(
            vec![token_update(&plan, 10, 1), token_update(&plan, 11, 1)],
            &cancelled,
        )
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
fn bytes_growth_linear_not_full_snapshot_per_token() {
    let plan = mixed_plan();
    let cancel = RequestCancel::new();
    let mut state = SequenceState::new(plan.clone(), 0).expect("state");
    for i in 0..40u64 {
        state
            .decode(token_update(&plan, i, 1), &cancel)
            .expect("decode");
    }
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
    assert!(delta_1 > 0);
    assert!(
        delta_2 <= delta_1 + 4096,
        "non-linear growth: {delta_1} then {delta_2}"
    );

    // Cloning does not change state semantics (COW-backed clone keeps prefix valid).
    let cloned = state.copy();
    assert_state_eq(&cloned, &state);
}
