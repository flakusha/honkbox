// f64 reference uses small fixture dimensions and mathematical short names.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use super::*;
use crate::lfm2::{
    ConvWeights, GqaWeights,
    spec::{
        ADMITTED_DTYPE, ARCHITECTURE, BOS, CONV_KERNEL, CONV_LAYERS, EOS, FFN_WIDTH, GQA_LAYERS,
        HEAD_DIM, K_WIDTH, KV_HEADS, L_CACHE, LAYER_COUNT, LayerKind, Lfm2Metadata, Q_HEADS,
        Q_WIDTH, ROPE_BASE, V_WIDTH, VOCAB_SIZE, WIDTH,
    },
    test_support::values,
};

/// The admitted 10-convolution / 6-attention schedule, interleaved so every
/// kind transition and a pair of adjacent attention layers are exercised.
const ORDER: [LayerKind; LAYER_COUNT] = [
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Gqa,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Gqa,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Gqa,
    LayerKind::Gqa,
    LayerKind::Conv,
    LayerKind::Conv,
    LayerKind::Gqa,
    LayerKind::Gqa,
];

/// Reduced geometry; the admitted metadata keeps the pinned counts.
const GEOMETRY: StackGeometry = StackGeometry {
    width: 8,
    ffn_width: 16,
    q_heads: 4,
    kv_heads: 2,
    head_dim: 4,
};

/// Scaled absolute tolerance between the f32 stack and its f64 reference.
const SCALE: f32 = 1e-4;

const _: () = assert!(
    CONV_KERNEL == 3,
    "the reference transcribes a two-token state"
);

fn admitted(order: &[LayerKind]) -> Schedule {
    Lfm2Metadata {
        architecture: ARCHITECTURE,
        layer_kinds: order,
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

/// Scaled absolute tolerance: `SCALE * (1 + |expected|)` per element.
fn assert_close(name: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length mismatch");
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        let tolerance = f64::from(SCALE * (1.0 + want.abs() as f32));
        assert!(
            (f64::from(*got) - want).abs() <= tolerance,
            "{name}[{index}]: got {got}, want {want}"
        );
    }
}

/// f64 view of an f32 buffer.
fn f64s(source: &[f32]) -> Vec<f64> {
    source.iter().map(|&value| f64::from(value)).collect()
}

/// Chunked driver: returns every block boundary and the final normed state.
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

/// Independent f64 state: two-token convolution rows and per-head KV lanes.
type KvLanes = Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)>;

struct RefState {
    conv: Vec<Vec<f64>>,
    kv: KvLanes,
}

impl RefState {
    fn new(schedule: &Schedule, geometry: StackGeometry) -> Self {
        let count = |kind: LayerKind| {
            schedule
                .layers
                .iter()
                .filter(|layer| **layer == kind)
                .count()
        };
        Self {
            conv: vec![vec![0.0; (CONV_KERNEL - 1) * geometry.width]; count(LayerKind::Conv)],
            kv: vec![
                (
                    vec![Vec::new(); geometry.kv_heads],
                    vec![Vec::new(); geometry.kv_heads],
                );
                count(LayerKind::Gqa)
            ],
        }
    }
}

/// RMS norm of every row of a `[tokens, gain.len()]` buffer.
fn rms(x: &[f64], gain: &[f32]) -> Vec<f64> {
    let width = gain.len();
    let mut out = vec![0.0; x.len()];
    for (row, target) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let energy: f64 = row.iter().map(|value| value * value).sum::<f64>() / width as f64;
        let inverse = (energy + f64::from(RMS_EPS)).sqrt().recip();
        for ((dst, &value), &scale) in target.iter_mut().zip(row).zip(gain) {
            *dst = value * inverse * f64::from(scale);
        }
    }
    out
}

/// One f64 row product against a row-major `[cols, inner]` f32 weight;
/// deliberately separate from `math::matmul`.
fn row_mm(n: &[f64], w: &[f32], cols: usize) -> Vec<f64> {
    let inner = n.len();
    (0..cols)
        .map(|column| {
            (0..inner)
                .map(|k| n[k] * f64::from(w[column * inner + k]))
                .sum()
        })
        .collect()
}

/// Per-head RMS norm of one `[heads, head_dim]` row.
fn head_norm(v: &[f64], heads: usize, hd: usize, gain: &[f32]) -> Vec<f64> {
    let mut out = vec![0.0; v.len()];
    for head in 0..heads {
        let (from, to) = (head * hd, (head + 1) * hd);
        let energy: f64 = v[from..to].iter().map(|value| value * value).sum::<f64>() / hd as f64;
        let inverse = (energy + f64::from(RMS_EPS)).sqrt().recip();
        for d in 0..hd {
            out[from + d] = v[from + d] * inverse * f64::from(gain[d]);
        }
    }
    out
}

/// Half-split rotary embedding of one `[heads, hd]` row at `position`.
fn rotary(v: &mut [f64], heads: usize, hd: usize, position: u64) {
    let half = hd / 2;
    for head in 0..heads {
        let base = head * hd;
        for i in 0..half {
            let frequency = f64::from(ROPE_BASE).powf(-2.0 * i as f64 / hd as f64);
            let angle = position as f64 * frequency;
            let (sin, cos) = angle.sin_cos();
            let first = v[base + i];
            let second = v[base + half + i];
            v[base + i] = first * cos - second * sin;
            v[base + half + i] = second * cos + first * sin;
        }
    }
}

/// `x + down(swiglu(gate(n), up(n)))` with `n = rms_norm(x, norm)`.
fn ffn(
    x: &[f64],
    norm: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    ffn_width: usize,
) -> Vec<f64> {
    let width = norm.len();
    let tokens = x.len() / width;
    let normed = rms(x, norm);
    let mut out = vec![0.0; x.len()];
    for token in 0..tokens {
        let n = &normed[token * width..(token + 1) * width];
        let g = row_mm(n, gate, ffn_width);
        let u = row_mm(n, up, ffn_width);
        let activated: Vec<f64> = g
            .iter()
            .zip(&u)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let delta = row_mm(&activated, down, width);
        for d in 0..width {
            out[token * width + d] = x[token * width + d] + delta[d];
        }
    }
    out
}

/// f64 transcription of the pinned short-convolution operator for a chunk.
fn conv_operator(normed: &[f64], conv: &ConvWeights, state: &mut [f64]) -> Vec<f64> {
    let width = conv.width;
    let tokens = normed.len() / width;
    let mut out = vec![0.0; normed.len()];
    for token in 0..tokens {
        let n = &normed[token * width..(token + 1) * width];
        let bcx = row_mm(n, &conv.in_proj, 3 * width);
        // Each in_proj row is B | C | X; u = B . X gates the convolution.
        let u: Vec<f64> = (0..width).map(|c| bcx[c] * bcx[2 * width + c]).collect();
        let mut operator = vec![0.0; width];
        for c in 0..width {
            // Sliding three-tap window: two state slots precede the new u.
            let mut convolved = 0.0;
            for (tap, &weight) in conv.conv[c * CONV_KERNEL..(c + 1) * CONV_KERNEL]
                .iter()
                .enumerate()
            {
                let history = if tap < CONV_KERNEL - 1 {
                    state[tap * width + c]
                } else {
                    u[c]
                };
                convolved += f64::from(weight) * history;
            }
            let gated = bcx[width + c] * convolved;
            for (row, target) in operator.iter_mut().enumerate() {
                *target += gated * f64::from(conv.out_proj[row * width + c]);
            }
        }
        state.copy_within(width..2 * width, 0);
        state[width..2 * width].copy_from_slice(&u);
        out[token * width..(token + 1) * width].copy_from_slice(&operator);
    }
    out
}

/// f64 transcription of the pinned attention operator for one token.
fn gqa_token(
    n: &[f64],
    position: u64,
    w: &GqaWeights,
    keys: &mut [Vec<f64>],
    values: &mut [Vec<f64>],
) -> Vec<f64> {
    let (width, qh, kh, hd) = (w.width, w.q_heads, w.kv_heads, w.head_dim);
    let qw = qh * hd;
    let kw = kh * hd;
    let qkv = row_mm(n, &w.wqkv, qw + 2 * kw);
    let mut q = head_norm(&qkv[..qw], qh, hd, &w.q_norm);
    let mut k = head_norm(&qkv[qw..qw + kw], kh, hd, &w.k_norm);
    let v = &qkv[qw + kw..];
    rotary(&mut q, qh, hd, position);
    rotary(&mut k, kh, hd, position);
    for head in 0..kh {
        keys[head].extend_from_slice(&k[head * hd..(head + 1) * hd]);
        values[head].extend_from_slice(&v[head * hd..(head + 1) * hd]);
    }
    let mut attended = vec![0.0; qw];
    let count = keys[0].len() / hd;
    for head in 0..qh {
        let group = head * kh / qh;
        let scores: Vec<f64> = (0..count)
            .map(|step| {
                (0..hd)
                    .map(|d| q[head * hd + d] * keys[group][step * hd + d])
                    .sum::<f64>()
                    / (hd as f64).sqrt()
            })
            .collect();
        let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|score| (score - peak).exp()).collect();
        let total: f64 = exps.iter().sum();
        for d in 0..hd {
            attended[head * hd + d] = (0..count)
                .map(|step| exps[step] / total * values[group][step * hd + d])
                .sum();
        }
    }
    row_mm(&attended, &w.wo, width)
}

/// f64 transcription of the pinned graph; returns the input, every block
/// boundary and the final normed state.
fn reference(
    x: &[f32],
    position: u64,
    weights: &StackWeights,
    state: &mut RefState,
) -> Vec<Vec<f32>> {
    let width = match &weights.layers[0] {
        LayerWeights::Conv { conv, .. } => conv.width,
        LayerWeights::Gqa { gqa, .. } => gqa.width,
    };
    let tokens = x.len() / width;
    let mut states = vec![x.to_vec()];
    let mut current = f64s(x);
    let (mut conv_index, mut kv_index) = (0, 0);
    for layer in &weights.layers {
        let (operated, ffn_tensors) = match layer {
            LayerWeights::Conv {
                attn_norm,
                conv,
                ffn_width,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            } => {
                let operated =
                    conv_operator(&rms(&current, attn_norm), conv, &mut state.conv[conv_index]);
                conv_index += 1;
                (
                    operated,
                    (
                        *ffn_width,
                        ffn_norm.as_slice(),
                        ffn_gate.as_slice(),
                        ffn_up.as_slice(),
                        ffn_down.as_slice(),
                    ),
                )
            }
            LayerWeights::Gqa { attn_norm, gqa } => {
                let normed = rms(&current, attn_norm);
                let (keys, values) = &mut state.kv[kv_index];
                let mut operated = vec![0.0; current.len()];
                for token in 0..tokens {
                    let at = token * width;
                    let attended = gqa_token(
                        &normed[at..at + width],
                        position + token as u64,
                        gqa,
                        keys,
                        values,
                    );
                    operated[at..at + width].copy_from_slice(&attended);
                }
                kv_index += 1;
                (
                    operated,
                    (
                        gqa.ffn_width,
                        gqa.ffn_norm.as_slice(),
                        gqa.ffn_gate.as_slice(),
                        gqa.ffn_up.as_slice(),
                        gqa.ffn_down.as_slice(),
                    ),
                )
            }
        };
        let residual: Vec<f64> = current
            .iter()
            .zip(operated)
            .map(|(&value, extra)| value + extra)
            .collect();
        let (ffn_width, norm, gate, up, down) = ffn_tensors;
        current = ffn(&residual, norm, gate, up, down, ffn_width);
        states.push(current.iter().map(|&value| value as f32).collect());
    }
    current = rms(&current, &weights.output_norm);
    states.push(current.iter().map(|&value| value as f32).collect());
    states
}

#[test]
fn lfm2_synthetic_decoder_stack_matches_independent_f64_reference() {
    let schedule = admitted(&ORDER);
    let weights = StackWeights::synthetic(&schedule, GEOMETRY, 101);
    let tokens = values(5 * GEOMETRY.width, 7);
    let mut expected_state = RefState::new(&schedule, GEOMETRY);
    let expected = reference(&tokens, 0, &weights, &mut expected_state);

    let mut state = StackState::new(&weights);
    let mut output = vec![0.0_f32; tokens.len()];
    let trace =
        forward(&tokens, 0, &weights, &schedule, &mut state, &mut output).expect("full prompt");
    assert_eq!(trace.states.len(), LAYER_COUNT + 1);
    assert_eq!(trace.states[0], tokens);
    for (layer, (got, want)) in trace.states.iter().zip(&expected).enumerate() {
        assert_close(&format!("state after layer {layer}"), got, &f64s(want));
    }
    assert_close("final norm", &output, &f64s(&expected[LAYER_COUNT + 1]));
    assert_eq!(trace.output, output);
    for (layer, want) in expected_state.conv.iter().enumerate() {
        let got = state.conv_state(layer).expect("convolution state");
        assert_close("convolution state", got, want);
    }
    assert_eq!(state.conv_layer_count(), CONV_LAYERS);
    assert_eq!(state.attn_layer_count(), GQA_LAYERS);
    for layer in 0..GQA_LAYERS {
        assert_eq!(state.kv_len(layer), Some(5));
    }
}

#[test]
fn lfm2_synthetic_decoder_stack_token_chunk_full_equivalence() {
    let schedule = admitted(&ORDER);
    let weights = StackWeights::synthetic(&schedule, GEOMETRY, 211);
    let tokens = values(5 * GEOMETRY.width, 13);
    let mut full_state = StackState::new(&weights);
    let (full, full_output) = run(&weights, &schedule, &tokens, &[5], &mut full_state);
    let mut token_state = StackState::new(&weights);
    let (token, token_output) = run(
        &weights,
        &schedule,
        &tokens,
        &[1, 1, 1, 1, 1],
        &mut token_state,
    );
    let mut chunked_state = StackState::new(&weights);
    let (chunked, chunked_output) =
        run(&weights, &schedule, &tokens, &[2, 1, 2], &mut chunked_state);
    let width = GEOMETRY.width;
    let compare = |chunks: &[usize], got: &[Vec<f32>]| {
        let mut offset = 0;
        for (chunk_index, &chunk) in chunks.iter().enumerate() {
            for layer in 0..LAYER_COUNT {
                let state = &got[1 + chunk_index * LAYER_COUNT + layer];
                assert_close(
                    "chunked vs full",
                    state,
                    &f64s(&full[1 + layer][offset * width..(offset + chunk) * width]),
                );
            }
            offset += chunk;
        }
    };
    compare(&[1, 1, 1, 1, 1], &token);
    compare(&[2, 1, 2], &chunked);
    assert_close("token output", &token_output, &f64s(&full_output));
    assert_close("chunked output", &chunked_output, &f64s(&full_output));
    assert_eq!(token_state, full_state);
    assert_eq!(chunked_state, full_state);
}

#[test]
fn lfm2_synthetic_decoder_stack_reset_rollback_and_sequence_isolation() {
    let schedule = admitted(&ORDER);
    let weights = StackWeights::synthetic(&schedule, GEOMETRY, 307);
    let tokens = values(5 * GEOMETRY.width, 17);
    let width = GEOMETRY.width;
    let mut full_state = StackState::new(&weights);
    let (full, _) = run(&weights, &schedule, &tokens, &[5], &mut full_state);

    // A prefix followed by a continuation is exactly the whole prompt.
    let mut state = StackState::new(&weights);
    let (prefix, _) = run(&weights, &schedule, &tokens[..2 * width], &[2], &mut state);
    let snapshot = state.snapshot();
    let (first, first_output) = run(&weights, &schedule, &tokens[2 * width..], &[3], &mut state);
    let after_first = state.clone();
    state.restore(&snapshot).expect("rollback");
    assert_eq!(state, snapshot);
    let (_second, second_output) = run(&weights, &schedule, &tokens[2 * width..], &[3], &mut state);
    assert_eq!(second_output, first_output);
    assert_eq!(state, after_first);
    for (layer, got) in prefix.iter().enumerate() {
        assert_close(
            &format!("prefix, layer {layer}"),
            got,
            &f64s(&full[layer][..2 * width]),
        );
    }
    for (layer, got) in first.iter().skip(1).enumerate() {
        assert_close(
            &format!("continuation, layer {layer}"),
            got,
            &f64s(&full[1 + layer][2 * width..]),
        );
    }

    // Reset clears both halves of the hybrid state.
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

    // A new sequence after reset matches the same sequence on a fresh state.
    let other = values(3 * width, 23);
    let (reused, reused_output) = run(&weights, &schedule, &other, &[3], &mut state);
    let mut fresh_state = StackState::new(&weights);
    let (fresh, fresh_output) = run(&weights, &schedule, &other, &[3], &mut fresh_state);
    for (layer, (got, want)) in reused.iter().zip(&fresh).enumerate() {
        assert_close(&format!("reset isolation, layer {layer}"), got, &f64s(want));
    }
    assert_eq!(reused_output, fresh_output);
    assert_eq!(state, fresh_state);

    // A snapshot from a different stack is refused and changes nothing.
    let mut short = weights.clone();
    short.layers.pop();
    let foreign = StackState::new(&short).snapshot();
    assert!(state.restore(&foreign).is_err());
    assert_eq!(state, fresh_state);
}

#[test]
fn lfm2_synthetic_decoder_stack_has_no_future_token_leakage() {
    let schedule = admitted(&ORDER);
    let weights = StackWeights::synthetic(&schedule, GEOMETRY, 401);
    let tokens = values(5 * GEOMETRY.width, 29);
    let before = 3 * GEOMETRY.width;
    let mut changed = tokens.clone();
    for value in &mut changed[before..] {
        *value += 0.3;
    }
    let (base, base_output) = run(
        &weights,
        &schedule,
        &tokens,
        &[5],
        &mut StackState::new(&weights),
    );
    let (altered, altered_output) = run(
        &weights,
        &schedule,
        &changed,
        &[5],
        &mut StackState::new(&weights),
    );
    for (layer, (a, b)) in base.iter().zip(&altered).enumerate() {
        assert_eq!(&a[..before], &b[..before], "layer {layer}");
    }
    assert_ne!(base[LAYER_COUNT][before..], altered[LAYER_COUNT][before..]);
    assert_eq!(&base_output[..before], &altered_output[..before]);
    assert_ne!(base_output[before..], altered_output[before..]);
}

#[test]
fn lfm2_synthetic_decoder_stack_names_every_refusal_before_touching_state() {
    let schedule = admitted(&ORDER);
    let weights = StackWeights::synthetic(&schedule, GEOMETRY, 503);
    let width = GEOMETRY.width;
    let tokens = values(2 * width, 31);
    let mut state = StackState::new(&weights);
    let mut out = vec![0.0_f32; tokens.len()];

    let mut short = weights.clone();
    short.layers.pop();
    assert!(refusal(&tokens, 0, &short, &schedule, &mut state, &mut out).contains("layer count"));

    let mut swapped = weights.clone();
    swapped.layers[0] = LayerWeights::Gqa {
        attn_norm: vec![1.0; width],
        gqa: GqaWeights::synthetic(
            width,
            GEOMETRY.q_heads,
            GEOMETRY.kv_heads,
            GEOMETRY.head_dim,
            GEOMETRY.ffn_width,
            3,
        ),
    };
    assert!(
        refusal(&tokens, 0, &swapped, &schedule, &mut state, &mut out)
            .contains("layer 0 is Conv in the schedule but Gqa")
    );

    let LayerWeights::Conv {
        attn_norm,
        conv: _,
        ffn_width,
        ffn_norm,
        ffn_gate,
        ffn_up,
        ffn_down,
    } = &weights.layers[0]
    else {
        panic!("convolution layer")
    };
    let mut wider = weights.clone();
    wider.layers[0] = LayerWeights::Conv {
        attn_norm: attn_norm.clone(),
        conv: ConvWeights::synthetic(width + 1, 5),
        ffn_width: *ffn_width,
        ffn_norm: ffn_norm.clone(),
        ffn_gate: ffn_gate.clone(),
        ffn_up: ffn_up.clone(),
        ffn_down: ffn_down.clone(),
    };
    assert!(
        refusal(&tokens, 0, &wider, &schedule, &mut state, &mut out)
            .contains("feed-forward shape does not match")
    );

    let mut headless = weights.clone();
    let LayerWeights::Gqa { gqa, .. } = &mut headless.layers[3] else {
        panic!("attention layer")
    };
    gqa.kv_heads = 0;
    assert!(
        refusal(&tokens, 0, &headless, &schedule, &mut state, &mut out)
            .contains("attention shape must be non-zero")
    );

    let mut nan = weights.clone();
    let LayerWeights::Conv { ffn_norm, .. } = &mut nan.layers[0] else {
        panic!("convolution layer")
    };
    ffn_norm[0] = f32::NAN;
    assert!(refusal(&tokens, 0, &nan, &schedule, &mut state, &mut out).contains("must be finite"));

    let mut headless_norm = weights.clone();
    headless_norm.output_norm.pop();
    assert!(
        refusal(&tokens, 0, &headless_norm, &schedule, &mut state, &mut out)
            .contains("output_norm")
    );

    let short_out = out.len() - 1;
    assert!(
        refusal(&tokens[..3], 0, &weights, &schedule, &mut state, &mut out).contains("token shape")
    );
    assert!(
        refusal(
            &tokens,
            0,
            &weights,
            &schedule,
            &mut state,
            &mut out[..short_out]
        )
        .contains("output length")
    );
    let mut poisoned = tokens.clone();
    poisoned[0] = f32::NAN;
    assert!(
        refusal(&poisoned, 0, &weights, &schedule, &mut state, &mut out).contains("must be finite")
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
    assert!(
        refusal(
            &tokens,
            0,
            &weights,
            &schedule,
            &mut StackState::new(&short),
            &mut out
        )
        .contains("state")
    );
    assert_eq!(state, StackState::new(&weights));
}
