//! Consumer-level proof of the synthetic `lfm2` stack.
//!
//! The inline module tests compare the reduced stack with a hand reference.
//! This harness drives the public API at a second geometry and schedule — ten
//! convolution layers followed by six attention layers — and pins the
//! properties a decoder consumer relies on: token-by-token, chunked and
//! full-prompt decode agree, a rolled-back state replays exactly, a reset
//! state does not leak the previous sequence, and a malformed call is refused
//! by name before any state changes. Synthetic f32 host math only: no device,
//! checkpoint, tokenizer or network.

#![cfg(feature = "ash-compute")]
// Fixture loops convert exact small dimensions to floats.
#![allow(clippy::cast_precision_loss)]

use honkbox_ash_backend::lfm2::{
    ConvWeights, GqaWeights, LayerKind, LayerWeights, Lfm2Metadata, Schedule, StackGeometry,
    StackState, StackWeights,
    spec::{
        ADMITTED_DTYPE, ARCHITECTURE, BOS, CONV_LAYERS, EOS, FFN_WIDTH, GQA_LAYERS, HEAD_DIM,
        K_WIDTH, KV_HEADS, L_CACHE, LAYER_COUNT, MAX_CONTEXT, Q_HEADS, Q_WIDTH, RMS_EPS, ROPE_BASE,
        V_WIDTH, VOCAB_SIZE, WIDTH,
    },
    stack::forward,
};

/// The second schedule: every convolution layer before every attention layer.
const ORDER: [LayerKind; LAYER_COUNT] = [
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Gqa,
    LayerKind::Gqa,
    LayerKind::Gqa,
    LayerKind::Gqa,
    LayerKind::Gqa,
    LayerKind::Gqa,
];

/// Second geometry; the admitted metadata keeps the pinned counts.
const GEOMETRY: StackGeometry = StackGeometry {
    width: 4,
    ffn_width: 12,
    q_heads: 2,
    kv_heads: 1,
    head_dim: 4,
};

/// Scaled absolute tolerance between two f32 runs of the same synthetic math.
const SCALE: f32 = 1e-4;

fn admitted() -> Schedule {
    Lfm2Metadata {
        architecture: ARCHITECTURE,
        layer_kinds: &ORDER,
        width: WIDTH,
        q_width: Q_WIDTH,
        k_width: K_WIDTH,
        v_width: V_WIDTH,
        ffn_width: FFN_WIDTH,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rms_eps: RMS_EPS,
        rope_base: ROPE_BASE,
        l_cache: L_CACHE,
        vocab_size: VOCAB_SIZE,
        bos: BOS,
        eos: EOS,
        context_length: MAX_CONTEXT,
        dtype: ADMITTED_DTYPE,
        moe: false,
        decision_heads: 0,
        colbert: false,
        sliding_window: false,
        causal: true,
        token_embd_norm: true,
    }
    .admit()
    .expect("verified dense lfm2 schedule")
}

/// Deterministic token states in `[-0.5, 0.5)`, distinct per row and channel.
fn tokens(rows: usize, width: usize, salt: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|row| {
            (0..width)
                .map(move |dim| ((row * 31 + dim * 17 + salt * 13) % 101) as f32 / 101.0 - 0.5)
        })
        .collect()
}

/// Scaled absolute tolerance: `SCALE * (1 + |expected|)` per element.
fn assert_close(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        let tolerance = SCALE * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "{label}[{index}]: got {got}, expected {want}"
        );
    }
}

/// Chunked driver through the public API: returns every block boundary and
/// the final normed state.
fn run(
    weights: &StackWeights,
    schedule: &Schedule,
    tokens: &[f32],
    chunks: &[usize],
    state: &mut StackState,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let width = GEOMETRY.width;
    let mut states = vec![tokens.to_vec()];
    let mut output = Vec::with_capacity(tokens.len());
    let mut position = u64::try_from(state.kv_len(0).unwrap_or(0)).expect("kv len fits u64");
    let mut offset = 0;
    for &chunk in chunks {
        let end = offset + chunk * width;
        let mut part = vec![0.0_f32; chunk * width];
        let trace = forward(
            &tokens[offset..end],
            position,
            weights,
            schedule,
            state,
            &mut part,
        )
        .expect("chunk");
        states.extend(trace.states.into_iter().skip(1));
        output.extend_from_slice(&part);
        position += chunk as u64;
        offset = end;
    }
    assert_eq!(offset, tokens.len());
    (states, output)
}

/// Run one call that must be refused and return its message.
fn refusal(
    x: &[f32],
    position: u64,
    weights: &StackWeights,
    schedule: &Schedule,
    state: &mut StackState,
    out: &mut [f32],
) -> String {
    match forward(x, position, weights, schedule, state, out) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("expected a refusal"),
    }
}

#[test]
fn lfm2_stack_public_token_chunk_and_full_prompt_agree() {
    let schedule = admitted();
    let weights = StackWeights::synthetic(&schedule, GEOMETRY, 9001);
    let tokens = tokens(5, GEOMETRY.width, 0);

    let mut full_state = StackState::new(&weights);
    let (full, full_output) = run(&weights, &schedule, &tokens, &[5], &mut full_state);
    assert_eq!(full.len(), LAYER_COUNT + 1);
    assert_eq!(full[0], tokens);
    let mut token_state = StackState::new(&weights);
    let (token, token_output) = run(
        &weights,
        &schedule,
        &tokens,
        &[1, 1, 1, 1, 1],
        &mut token_state,
    );
    let mut chunk_state = StackState::new(&weights);
    let (chunked, chunked_output) = run(&weights, &schedule, &tokens, &[3, 2], &mut chunk_state);
    let width = GEOMETRY.width;
    let compare = |chunks: &[usize], got: &[Vec<f32>]| {
        let mut offset = 0;
        for (chunk_index, &chunk) in chunks.iter().enumerate() {
            for layer in 0..LAYER_COUNT {
                let state = &got[1 + chunk_index * LAYER_COUNT + layer];
                assert_close(
                    "chunked vs full",
                    state,
                    &full[1 + layer][offset * width..(offset + chunk) * width],
                );
            }
            offset += chunk;
        }
    };
    compare(&[1, 1, 1, 1, 1], &token);
    compare(&[3, 2], &chunked);
    assert_close("token output", &token_output, &full_output);
    assert_close("chunked output", &chunked_output, &full_output);
    assert_eq!(token_state, full_state);
    assert_eq!(chunk_state, full_state);
    assert_eq!(full_state.conv_layer_count(), CONV_LAYERS);
    assert_eq!(full_state.attn_layer_count(), GQA_LAYERS);
    assert!(full_output.iter().any(|&value| value.abs() > 1e-3));
}

#[test]
fn lfm2_stack_public_rollback_and_reset_isolate_sequences() {
    let schedule = admitted();
    let weights = StackWeights::synthetic(&schedule, GEOMETRY, 9001);
    let width = GEOMETRY.width;
    let tok = tokens(5, width, 0);
    let (whole, _) = run(
        &weights,
        &schedule,
        &tok,
        &[5],
        &mut StackState::new(&weights),
    );

    // A prefix plus a replayed continuation reproduces the whole prompt.
    let mut state = StackState::new(&weights);
    let (prefix, _) = run(&weights, &schedule, &tok[..2 * width], &[2], &mut state);
    let snapshot = state.snapshot();
    let (_first, first_output) = run(&weights, &schedule, &tok[2 * width..], &[3], &mut state);
    let after_first = state.clone();
    state.restore(&snapshot).expect("rollback");
    assert_eq!(state, snapshot);
    let (replay, replay_output) = run(&weights, &schedule, &tok[2 * width..], &[3], &mut state);
    assert_eq!(replay_output, first_output);
    assert_eq!(state, after_first);
    for (layer, got) in prefix.iter().enumerate() {
        assert_close(
            &format!("prefix, layer {layer}"),
            got,
            &whole[layer][..2 * width],
        );
    }
    for (layer, got) in replay.iter().skip(1).enumerate() {
        assert_close(
            &format!("continuation, layer {layer}"),
            got,
            &whole[1 + layer][2 * width..],
        );
    }

    // Another continuation from the same snapshot diverges.
    let other = tokens(3, width, 7);
    state.restore(&snapshot).expect("rollback again");
    let (_, diverged_output) = run(&weights, &schedule, &other, &[3], &mut state);
    assert_ne!(diverged_output, replay_output);

    // A reset state carries nothing into the next sequence.
    state.reset();
    for layer in 0..state.conv_layer_count() {
        assert!(
            state
                .conv_state(layer)
                .expect("convolution state")
                .iter()
                .all(|&value| value == 0.0)
        );
    }
    for layer in 0..state.attn_layer_count() {
        assert_eq!(state.kv_len(layer), Some(0));
    }
    let (_, reused_output) = run(&weights, &schedule, &other, &[3], &mut state);
    let mut fresh = StackState::new(&weights);
    let (_, clean_output) = run(&weights, &schedule, &other, &[3], &mut fresh);
    assert_eq!(reused_output, clean_output);
    assert_eq!(state, fresh);
}

#[test]
fn lfm2_stack_public_refuses_by_name_before_touching_state() {
    let schedule = admitted();
    let weights = StackWeights::synthetic(&schedule, GEOMETRY, 9001);
    let width = GEOMETRY.width;
    let tokens = tokens(2, width, 0);
    let mut state = StackState::new(&weights);
    let mut out = vec![0.0_f32; tokens.len()];

    assert!(
        refusal(
            &tokens[..width + 1],
            0,
            &weights,
            &schedule,
            &mut state,
            &mut out
        )
        .contains("token shape")
    );
    assert!(
        refusal(
            &tokens,
            0,
            &weights,
            &schedule,
            &mut state,
            &mut out[..width]
        )
        .contains("output length")
    );
    assert!(
        refusal(&tokens, 1, &weights, &schedule, &mut state, &mut out).contains("position/cache")
    );
    let cap = u64::try_from(MAX_CONTEXT).expect("context cap fits u64");
    assert!(
        refusal(
            &tokens[..width],
            cap,
            &weights,
            &schedule,
            &mut state,
            &mut out[..width]
        )
        .contains("context_length")
    );

    let mut swapped = StackWeights::synthetic(&schedule, GEOMETRY, 9001);
    swapped.layers[0] = LayerWeights::Gqa {
        attn_norm: vec![1.0; width],
        gqa: GqaWeights::synthetic(width, 2, 1, 4, 12, 3),
    };
    assert!(
        refusal(&tokens, 0, &swapped, &schedule, &mut state, &mut out)
            .contains("layer 0 is Conv in the schedule but Gqa")
    );

    let mut truncated = StackWeights::synthetic(&schedule, GEOMETRY, 9001);
    truncated.layers.pop();
    assert!(
        refusal(&tokens, 0, &truncated, &schedule, &mut state, &mut out).contains("layer count")
    );
    assert!(
        refusal(
            &tokens,
            0,
            &weights,
            &schedule,
            &mut StackState::new(&truncated),
            &mut out
        )
        .contains("state")
    );

    let mut widened = StackWeights::synthetic(&schedule, GEOMETRY, 9001);
    widened.layers[0] = LayerWeights::Conv {
        attn_norm: vec![1.0; width],
        conv: ConvWeights::synthetic(width + 1, 5),
        ffn_width: GEOMETRY.ffn_width,
        ffn_norm: vec![1.0; width],
        ffn_gate: vec![0.5; GEOMETRY.ffn_width * width],
        ffn_up: vec![0.5; GEOMETRY.ffn_width * width],
        ffn_down: vec![0.5; width * GEOMETRY.ffn_width],
    };
    assert!(
        refusal(&tokens, 0, &widened, &schedule, &mut state, &mut out)
            .contains("feed-forward shape does not match")
    );

    let foreign = StackState::new(&truncated).snapshot();
    assert!(
        state
            .restore(&foreign)
            .expect_err("foreign snapshot")
            .to_string()
            .contains("snapshot")
    );
    assert_eq!(state, StackState::new(&weights));
}
