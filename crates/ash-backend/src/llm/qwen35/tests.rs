use super::*;
use crate::decoder_ops_gpu::{RmsNorm, Rope, ShortConv, SwiGlu};
use crate::device::VulkanDevice;
use crate::matmul::MatMul;
use std::sync::Arc;

fn geometry() -> Qwen35Geometry {
    Qwen35Geometry {
        hidden: 16,
        heads: 2,
        kv_heads: 1,
        head_dim: 8,
        rotary_dim: 4,
        theta: 10_000.0,
        eps: 1e-5,
        gdn_kernel: 3,
        gdn_key_heads: 0,
        gdn_value_heads: 0,
        gdn_head_dim: 0,
        ffn_width: 32,
        max_tokens: 8,
    }
}

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let phase = ((index + seed * 7) % 17) as f32 / 17.0;
            (phase - 0.5) * 0.2
        })
        .collect()
}

fn assert_gdn_state_eq(actual: &Qwen35GdnState, expected: &Qwen35GdnState) {
    assert_eq!(actual.tokens(), expected.tokens());
    assert_eq!(actual.matrix_states(), expected.matrix_states());
    assert_eq!(actual.convolution_history(), expected.convolution_history());
}

fn gdn_weights() -> Qwen35GdnWeights {
    Qwen35GdnWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::from(values(16 * 48, 1)),
        conv: values(48 * 3, 2),
        conv_bias: values(48, 7),
        gate: crate::llm::qwen35::ProjectionWeight::from(values(16 * 16, 3)),
        beta: crate::llm::qwen35::ProjectionWeight::from(values(16 * 16, 4)),
        alpha: crate::llm::qwen35::ProjectionWeight::from(values(16 * 16, 5)),
        a: vec![-1.0; 2],
        dt: values(2, 8),
        out: crate::llm::qwen35::ProjectionWeight::from(values(16 * 16, 6)),
        norm: Vec::new(),
    }
}

fn attention_weights() -> Qwen35AttentionWeights {
    Qwen35AttentionWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::from(values(16 * 32, 7)),
        gate: crate::llm::qwen35::ProjectionWeight::from(values(16 * 16, 8)),
        q_norm: values(8, 9),
        k_norm: values(8, 10),
        out: crate::llm::qwen35::ProjectionWeight::from(values(16 * 16, 11)),
    }
}

#[test]
fn qwen35_hybrid_layers_emit_finite_rows_and_states() {
    let geometry = geometry();
    let x = values(3 * geometry.hidden, 12);
    let valid = [true, true, true];
    let (gdn, state) = gdn_prefill(&x, &valid, &geometry, &gdn_weights()).expect("gdn");
    assert_eq!(gdn.len(), x.len());
    assert_eq!(state.matrix_states().len(), geometry.heads);
    assert!(state.matrix_states().iter().all(|state| state.len() == 64));
    assert!(gdn.iter().all(|value| value.is_finite()));
    let attention =
        gated_attention(&x, &valid, &geometry, &attention_weights()).expect("attention");
    assert_eq!(attention.len(), x.len());
    assert!(attention.iter().all(|value| value.is_finite()));
}

#[test]
fn qwen35_gdn_output_is_causal() {
    let geometry = geometry();
    let x = values(4 * geometry.hidden, 13);
    let weights = gdn_weights();
    let all = [true, true, true, true];
    let prefix = [true, true];
    let (full, _) = gdn_prefill(&x, &all, &geometry, &weights).expect("full");
    let (short, _) =
        gdn_prefill(&x[..2 * geometry.hidden], &prefix, &geometry, &weights).expect("prefix");
    assert_eq!(short, full[..short.len()]);
}

#[test]
fn qwen35_gdn_decode_matches_prefill_at_context_boundaries() {
    for len in [1, 2, 3, 4, 63, 64, 65] {
        let geometry = Qwen35Geometry {
            hidden: 4,
            heads: 1,
            kv_heads: 1,
            head_dim: 4,
            rotary_dim: 2,
            theta: 10_000.0,
            eps: 1e-5,
            gdn_kernel: 4,
            gdn_key_heads: 0,
            gdn_value_heads: 0,
            gdn_head_dim: 0,
            ffn_width: 8,
            max_tokens: 65,
        };
        let weights = Qwen35GdnWeights {
            qkv: crate::llm::qwen35::ProjectionWeight::from(values(4 * 12, 1)),
            conv: values(12 * 4, 2),
            conv_bias: values(12, 7),
            gate: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 3)),
            beta: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 4)),
            alpha: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 5)),
            a: vec![-1.0],
            dt: values(1, 8),
            out: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 6)),
            norm: Vec::new(),
        };
        let x = values(len * geometry.hidden, 16 + len);
        let valid = vec![true; len];
        let cancel = RequestCancel::new();
        let (full, expected) = gdn_prefill(&x, &valid, &geometry, &weights).expect("prefill");
        let mut state = Qwen35GdnState::new(&geometry).expect("state");
        for token in 0..len {
            let start = token * geometry.hidden;
            let row = gdn_decode(
                &mut state,
                &x[start..start + geometry.hidden],
                true,
                &geometry,
                &weights,
                &cancel,
            )
            .expect("decode");
            assert_eq!(
                row,
                full[start..start + geometry.hidden],
                "length {len}, token {token}"
            );
        }
        assert_gdn_state_eq(&state, &expected);
        if len == geometry.max_tokens {
            assert!(
                gdn_decode(
                    &mut state,
                    &vec![0.0; geometry.hidden],
                    true,
                    &geometry,
                    &weights,
                    &cancel,
                )
                .is_err()
            );
            assert_gdn_state_eq(&state, &expected);
        }
    }
}

#[test]
fn qwen35_gdn_decode_masked_rows_match_prefill() {
    let geometry = Qwen35Geometry {
        hidden: 4,
        heads: 1,
        kv_heads: 1,
        head_dim: 4,
        rotary_dim: 2,
        theta: 10_000.0,
        eps: 1e-5,
        gdn_kernel: 3,
        gdn_key_heads: 0,
        gdn_value_heads: 0,
        gdn_head_dim: 0,
        ffn_width: 8,
        max_tokens: 4,
    };
    let weights = Qwen35GdnWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::from(values(4 * 12, 1)),
        conv: values(12 * 3, 2),
        conv_bias: values(12, 7),
        gate: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 3)),
        beta: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 4)),
        alpha: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 5)),
        a: vec![-1.0],
        dt: values(1, 8),
        out: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 6)),
        norm: Vec::new(),
    };
    let x = values(4 * geometry.hidden, 29);
    let valid = [true, false, true, false];
    let cancel = RequestCancel::new();
    let (full, expected) = gdn_prefill(&x, &valid, &geometry, &weights).expect("prefill");
    let mut state = Qwen35GdnState::new(&geometry).expect("state");
    for token in 0..valid.len() {
        let start = token * geometry.hidden;
        let row = gdn_decode(
            &mut state,
            &x[start..start + geometry.hidden],
            valid[token],
            &geometry,
            &weights,
            &cancel,
        )
        .expect("decode");
        assert_eq!(row, full[start..start + geometry.hidden], "token {token}");
    }
    assert_gdn_state_eq(&state, &expected);
}

#[test]
fn qwen35_gdn_state_save_restore_rewind_clear_and_isolation() {
    let geometry = geometry();
    let weights = gdn_weights();
    let x = values(4 * geometry.hidden, 33);
    let cancel = RequestCancel::new();
    let mut state = Qwen35GdnState::new(&geometry).expect("state");
    let first = gdn_decode(
        &mut state,
        &x[..geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("first");
    let snapshot = state.copy();
    let snapshot_matrices = snapshot.matrix_states().to_vec();
    let second = gdn_decode(
        &mut state,
        &x[geometry.hidden..2 * geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("second");

    state = snapshot.clone();
    assert_eq!(state.tokens(), 1);
    let restored = gdn_decode(
        &mut state,
        &x[geometry.hidden..2 * geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("restored second");
    assert_eq!(restored, second);
    gdn_decode(
        &mut state,
        &x[2 * geometry.hidden..3 * geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("third");
    assert_eq!(snapshot.tokens(), 1);
    assert_eq!(snapshot.matrix_states(), snapshot_matrices);

    state.rewind(1).expect("rewind");
    let alternate = gdn_decode(
        &mut state,
        &x[2 * geometry.hidden..3 * geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("alternate");
    let mut reference = Qwen35GdnState::new(&geometry).expect("reference");
    gdn_decode(
        &mut reference,
        &x[..geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("reference first");
    let expected = gdn_decode(
        &mut reference,
        &x[2 * geometry.hidden..3 * geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("reference alternate");
    assert_eq!(alternate, expected);

    state.clear();
    assert_eq!(state.tokens(), 0);
    assert!(
        state
            .matrix_states()
            .iter()
            .all(|matrix| matrix.iter().all(|&v| v == 0.0))
    );
    assert!(
        state
            .convolution_history()
            .iter()
            .all(|&value| value == 0.0)
    );
    assert_eq!(
        gdn_decode(
            &mut state,
            &x[..geometry.hidden],
            true,
            &geometry,
            &weights,
            &cancel,
        )
        .expect("cleared first"),
        first
    );
}

#[test]
fn qwen35_gdn_cancel_and_context_are_atomic() {
    let mut geometry = geometry();
    geometry.max_tokens = 2;
    let weights = gdn_weights();
    let x = values(3 * geometry.hidden, 34);
    let mut state = Qwen35GdnState::new(&geometry).expect("state");
    let cancelled = RequestCancel::new();
    cancelled.cancel();
    assert!(
        gdn_decode(
            &mut state,
            &x[..geometry.hidden],
            true,
            &geometry,
            &weights,
            &cancelled,
        )
        .is_err()
    );
    assert_eq!(state.tokens(), 0);

    let cancel = RequestCancel::new();
    gdn_decode(
        &mut state,
        &x[..geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("first");
    let checkpoint = state.copy();
    assert!(
        gdn_decode(
            &mut state,
            &x[geometry.hidden..2 * geometry.hidden],
            true,
            &geometry,
            &weights,
            &cancelled,
        )
        .is_err()
    );
    assert_gdn_state_eq(&state, &checkpoint);

    gdn_decode(
        &mut state,
        &x[geometry.hidden..2 * geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("second");
    let full = state.copy();
    assert!(
        gdn_decode(
            &mut state,
            &x[2 * geometry.hidden..],
            true,
            &geometry,
            &weights,
            &cancel,
        )
        .is_err()
    );
    assert_gdn_state_eq(&state, &full);
}

#[test]
fn qwen35_gdn_rejects_bad_inputs_without_mutation() {
    let geometry = geometry();
    let weights = gdn_weights();
    let x = values(2 * geometry.hidden, 35);
    let cancel = RequestCancel::new();
    let mut state = Qwen35GdnState::new(&geometry).expect("state");
    gdn_decode(
        &mut state,
        &x[..geometry.hidden],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("first");
    let checkpoint = state.copy();

    let error = gdn_decode(
        &mut state,
        &x[..geometry.hidden - 1],
        true,
        &geometry,
        &weights,
        &cancel,
    )
    .expect_err("bad row shape");
    assert!(error.to_string().contains(": x "), "{}", error);
    assert_gdn_state_eq(&state, &checkpoint);

    let mut nonfinite = x[..geometry.hidden].to_vec();
    nonfinite[0] = f32::NAN;
    let error = gdn_decode(&mut state, &nonfinite, true, &geometry, &weights, &cancel)
        .expect_err("non-finite row");
    assert!(error.to_string().contains(": x "), "{}", error);
    assert_gdn_state_eq(&state, &checkpoint);

    let mut bad_weights = weights.clone();
    match &mut bad_weights.qkv {
        crate::llm::qwen35::ProjectionWeight::F32(v) => {
            v.pop();
        }
        crate::llm::qwen35::ProjectionWeight::Q8_0 { .. }
        | crate::llm::qwen35::ProjectionWeight::KQuant { .. } => panic!("expected f32"),
    }
    let error = gdn_decode(
        &mut state,
        &x[..geometry.hidden],
        true,
        &geometry,
        &bad_weights,
        &cancel,
    )
    .expect_err("bad weights");
    assert!(error.to_string().contains("qkv"));
    assert_gdn_state_eq(&state, &checkpoint);

    let mut bad_weights = weights.clone();
    match &mut bad_weights.out {
        crate::llm::qwen35::ProjectionWeight::F32(v) => {
            v[0] = f32::NAN;
        }
        crate::llm::qwen35::ProjectionWeight::Q8_0 { .. }
        | crate::llm::qwen35::ProjectionWeight::KQuant { .. } => panic!("expected f32"),
    }
    assert!(
        gdn_decode(
            &mut state,
            &x[..geometry.hidden],
            true,
            &geometry,
            &bad_weights,
            &cancel,
        )
        .is_err()
    );
    assert_gdn_state_eq(&state, &checkpoint);

    let mut mismatched = geometry;
    mismatched.gdn_kernel = 4;
    let error = gdn_decode(
        &mut state,
        &x[..geometry.hidden],
        true,
        &mismatched,
        &weights,
        &cancel,
    )
    .expect_err("mismatched geometry");
    assert!(error.to_string().contains("geometry"));
    assert_gdn_state_eq(&state, &checkpoint);
}

#[test]
fn qwen35_gdn_kernel_one_has_no_convolution_history() {
    let mut geometry = geometry();
    geometry.gdn_kernel = 1;
    let mut weights = gdn_weights();
    weights.conv = values(48, 36);
    let x = values(3 * geometry.hidden, 37);
    let valid = [true; 3];
    let cancel = RequestCancel::new();
    let (full, expected) = gdn_prefill(&x, &valid, &geometry, &weights).expect("prefill");
    let mut state = Qwen35GdnState::new(&geometry).expect("state");
    for token in 0..valid.len() {
        let start = token * geometry.hidden;
        assert_eq!(
            gdn_decode(
                &mut state,
                &x[start..start + geometry.hidden],
                true,
                &geometry,
                &weights,
                &cancel,
            )
            .expect("decode"),
            full[start..start + geometry.hidden]
        );
    }
    assert_gdn_state_eq(&state, &expected);
    assert_eq!(state.convolution_history().len(), 0);
}

#[test]
fn qwen35_attention_mask_blocks_future_and_padding() {
    let geometry = geometry();
    let mut x = values(3 * geometry.hidden, 14);
    let weights = attention_weights();
    let valid = [true, true, false];
    let masked = gated_attention(&x, &valid, &geometry, &weights).expect("masked");
    let start = 2 * geometry.hidden;
    x[start..].fill(99.0);
    let changed = gated_attention(&x, &valid, &geometry, &weights).expect("changed");
    assert_eq!(masked[..start], changed[..start]);
    assert_ne!(masked[start..], changed[start..]);
}

#[test]
fn qwen35_rejects_bad_geometry_and_lengths() {
    let mut bad = geometry();
    bad.heads = 3;
    bad.kv_heads = 2;
    assert!(bad.validate().is_err());
    let geometry = geometry();
    let x = values(geometry.hidden, 15);
    assert!(gdn_prefill(&x, &[true, true], &geometry, &gdn_weights()).is_err());
    assert!(gated_attention(&x, &[true, true], &geometry, &attention_weights()).is_err());
}

fn dense_weights() -> Qwen35DenseWeights {
    let geometry = geometry();
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let mut layers = Vec::new();
    for index in 0..4 {
        let mut layer = Qwen35LayerWeights {
            pre_norm: values(hidden, 20 + index),
            ffn_norm: values(hidden, 30 + index),
            gdn: None,
            attention: None,
            gate_up: crate::llm::qwen35::ProjectionWeight::from(values(
                hidden * 2 * ffn,
                40 + index,
            )),
            down: crate::llm::qwen35::ProjectionWeight::from(values(ffn * hidden, 50 + index)),
        };
        if index == 3 {
            layer.attention = Some(attention_weights());
        } else {
            layer.gdn = Some(gdn_weights());
        }
        layers.push(layer);
    }
    Qwen35DenseWeights {
        embedding: values(8 * hidden, 60),
        layers,
        final_norm: values(hidden, 70),
        output_head: None,
    }
}

fn scalar_matmul(lhs: &[f32], rhs: &[f32], rows: usize, inner: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0_f64;
            for index in 0..inner {
                sum += f64::from(lhs[row * inner + index]) * f64::from(rhs[index * cols + col]);
            }
            out[row * cols + col] = sum as f32;
        }
    }
    out
}

fn scalar_rms(values: &[f32], gain: &[f32], width: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; values.len()];
    for (row, dst) in values.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let sum_sq: f64 = row.iter().map(|&value| f64::from(value).powi(2)).sum();
        let inv = (sum_sq / width as f64 + f64::from(eps)).sqrt().recip();
        for (target, (&source, &scale)) in dst.iter_mut().zip(row.iter().zip(gain)) {
            *target = (f64::from(source) * inv * f64::from(scale)) as f32;
        }
    }
    out
}

fn scalar_dense_logits(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Vec<f32> {
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let vocab = weights.embedding.len() / hidden;
    let mut x = vec![0.0; tokens.len() * hidden];
    for (row, &token) in tokens.iter().enumerate() {
        let start = token as usize * hidden;
        x[row * hidden..(row + 1) * hidden]
            .copy_from_slice(&weights.embedding[start..start + hidden]);
    }
    for layer in &weights.layers {
        let normed = scalar_rms(&x, &layer.pre_norm, hidden, geometry.eps);
        let hybrid = if let Some(gdn) = &layer.gdn {
            gdn_prefill(&normed, valid, geometry, gdn)
                .expect("reference gdn")
                .0
        } else {
            gated_attention(&normed, valid, geometry, layer.attention.as_ref().unwrap())
                .expect("reference attention")
        };
        for (value, delta) in x.iter_mut().zip(&hybrid) {
            *value += delta;
        }
        let normed = scalar_rms(&x, &layer.ffn_norm, hidden, geometry.eps);
        let width = 2 * ffn;
        let gate_up_w = layer.gate_up.as_f32_reference();
        let gate_up = scalar_matmul(&normed, &gate_up_w, tokens.len(), hidden, width);
        let mut activated = vec![0.0; tokens.len() * ffn];
        for row in 0..tokens.len() {
            for col in 0..ffn {
                let gate = f64::from(gate_up[row * width + col]);
                let up = f64::from(gate_up[row * width + ffn + col]);
                activated[row * ffn + col] = (gate / (1.0 + (-gate).exp()) * up) as f32;
            }
        }
        let down_w = layer.down.as_f32_reference();
        let down = scalar_matmul(&activated, &down_w, tokens.len(), ffn, hidden);
        for (value, delta) in x.iter_mut().zip(&down) {
            *value += delta;
        }
    }
    let normed = scalar_rms(&x, &weights.final_norm, hidden, geometry.eps);
    // Untied head is `[hidden, vocab]`; a tied head is the `[vocab, hidden]`
    // embedding table, so each logit is the dot product with one token row.
    if let Some(head) = weights.output_head.as_ref().map(|w| w.as_f32_reference()) {
        let head: &[f32] = &head;
        return scalar_matmul(&normed, head, tokens.len(), hidden, vocab);
    }
    {
        {
            let mut out = vec![0.0; tokens.len() * vocab];
            for (row, hidden_row) in normed.chunks_exact(hidden).enumerate() {
                for (token, embedding_row) in weights.embedding.chunks_exact(hidden).enumerate() {
                    out[row * vocab + token] = hidden_row
                        .iter()
                        .zip(embedding_row)
                        .map(|(value, weight)| value * weight)
                        .sum();
                }
            }
            out
        }
    }
}

#[test]
fn qwen35_dense_logits_match_scalar_reference() {
    for untied in [false, true] {
        let geometry = geometry();
        let mut weights = dense_weights();
        if untied {
            weights.output_head = Some(crate::llm::qwen35::ProjectionWeight::from(values(
                weights.embedding.len(),
                71,
            )));
        }
        let tokens = [1, 2, 3];
        let valid = [true; 3];
        let actual = logits(&tokens, &valid, &geometry, &weights).expect("logits");
        let expected = scalar_dense_logits(&tokens, &valid, &geometry, &weights);
        let vocab = weights.embedding.len() / geometry.hidden;
        assert_eq!(actual.len(), tokens.len() * vocab);
        assert!(actual.iter().all(|value| value.is_finite()));

        let squared_error: f64 = actual
            .iter()
            .zip(&expected)
            .map(|(&actual, &expected)| {
                let delta = f64::from(actual) - f64::from(expected);
                delta * delta
            })
            .sum();
        let squared_reference: f64 = expected.iter().map(|&value| f64::from(value).powi(2)).sum();
        let relative_l2 = (squared_error / squared_reference).sqrt();
        let max_abs_error = actual
            .iter()
            .zip(&expected)
            .map(|(&actual, &expected)| (f64::from(actual) - f64::from(expected)).abs())
            .fold(0.0_f64, f64::max);
        let max_abs_reference = expected
            .iter()
            .map(|&value| f64::from(value).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            relative_l2 <= 1e-4,
            "relative L2 {relative_l2} exceeds tolerance (untied={untied})"
        );
        assert!(
            max_abs_error <= 1e-3 * max_abs_reference.max(1.0),
            "max absolute error {max_abs_error} exceeds tolerance (untied={untied})"
        );
        for row in 0..tokens.len() {
            let mut actual_best = 0;
            let mut expected_best = 0;
            for token in 1..vocab {
                if actual[row * vocab + token] > actual[row * vocab + actual_best] {
                    actual_best = token;
                }
                if expected[row * vocab + token] > expected[row * vocab + expected_best] {
                    expected_best = token;
                }
            }
            assert_eq!(
                actual_best, expected_best,
                "top-1 row {row}, untied={untied}"
            );
        }
    }
}

#[test]
fn qwen35_logits_reject_bad_output_head() {
    let geometry = geometry();
    let tokens = [1];
    let valid = [true];
    let mut weights = dense_weights();
    weights.output_head = Some(crate::llm::qwen35::ProjectionWeight::from(vec![
        0.0;
        weights
            .embedding
            .len()
            - 1
    ]));
    let error = logits(&tokens, &valid, &geometry, &weights).expect_err("bad head shape");
    assert!(error.to_string().contains("output_head"));

    weights.output_head = Some(crate::llm::qwen35::ProjectionWeight::from(values(
        weights.embedding.len(),
        72,
    )));
    match weights.output_head.as_mut().unwrap() {
        crate::llm::qwen35::ProjectionWeight::F32(v) => v[0] = f32::NAN,
        crate::llm::qwen35::ProjectionWeight::Q8_0 { .. }
        | crate::llm::qwen35::ProjectionWeight::KQuant { .. } => panic!("expected f32"),
    }
    let error = logits(&tokens, &valid, &geometry, &weights).expect_err("non-finite head");
    assert!(error.to_string().contains("output_head"));
}

#[test]
fn qwen35_prefill_shape_and_finite() {
    let geometry = geometry();
    let rows = prefill(&[1, 2, 3], &[true; 3], &geometry, &dense_weights()).unwrap();
    assert_eq!(rows.len(), 3 * geometry.hidden);
    assert!(rows.iter().all(|value| value.is_finite()));
}

#[test]
fn qwen35_prefill_is_causal() {
    let geometry = geometry();
    let full = prefill(&[1, 2, 3, 4], &[true; 4], &geometry, &dense_weights()).unwrap();
    let prefix = prefill(&[1, 2], &[true; 2], &geometry, &dense_weights()).unwrap();
    for (index, value) in prefix.iter().enumerate() {
        assert!((value - full[index]).abs() < 1e-4);
    }
}

#[test]
fn qwen35_prefill_mask_blocks_padding() {
    let geometry = geometry();
    let base = prefill(&[1, 2, 3, 4], &[true; 4], &geometry, &dense_weights()).unwrap();
    let masked = prefill(
        &[1, 2, 5, 6],
        &[true, true, false, false],
        &geometry,
        &dense_weights(),
    )
    .unwrap();
    for index in 0..2 * geometry.hidden {
        assert!((masked[index] - base[index]).abs() < 1e-4);
    }
}

#[test]
fn qwen35_prefill_rejects_bad_inputs() {
    let geometry = geometry();
    assert!(prefill(&[], &[], &geometry, &dense_weights()).is_err());
    let too_many: Vec<u32> = (1..=9).collect();
    assert!(prefill(&too_many, &[true; 9], &geometry, &dense_weights()).is_err());
    assert!(prefill(&[99], &[true], &geometry, &dense_weights()).is_err());
    let mut weights = dense_weights();
    weights.layers[0].attention = Some(attention_weights());
    assert!(prefill(&[1], &[true], &geometry, &weights).is_err());
}

#[test]
fn qwen35_dense_full_chunk_and_token_decode_match() {
    for untied in [false, true] {
        let geometry = geometry();
        let mut weights = dense_weights();
        if untied {
            weights.output_head = Some(crate::llm::qwen35::ProjectionWeight::from(values(
                weights.embedding.len(),
                73,
            )));
        }
        let tokens = [1, 2, 3, 4];
        let valid = [true; 4];
        let full_hidden = prefill(&tokens, &valid, &geometry, &weights).expect("full hidden");
        let full_logits = logits(&tokens, &valid, &geometry, &weights).expect("full logits");
        let cancel = RequestCancel::new();

        let mut token_state = Qwen35DenseState::new(&geometry, &weights).expect("token state");
        let mut token_hidden = Vec::new();
        for &token in &tokens {
            token_hidden.extend(
                token_state
                    .decode_token(token, &geometry, &weights, &cancel)
                    .expect("token decode"),
            );
        }

        let mut chunk_state = Qwen35DenseState::new(&geometry, &weights).expect("chunk state");
        let mut chunk_hidden = chunk_state
            .decode_chunk(&tokens[..2], &valid[..2], &geometry, &weights, &cancel)
            .expect("first chunk");
        chunk_hidden.extend(
            chunk_state
                .decode_chunk(&tokens[2..], &valid[2..], &geometry, &weights, &cancel)
                .expect("second chunk"),
        );

        assert_eq!(token_hidden, full_hidden, "untied={untied}");
        assert_eq!(chunk_hidden, full_hidden, "untied={untied}");
        assert_eq!(token_state.len(), tokens.len());
        assert_eq!(chunk_state.len(), tokens.len());
        assert_eq!(
            project_logits(&token_hidden, &geometry, &weights).expect("token logits"),
            full_logits,
            "untied={untied}"
        );
        assert_eq!(
            project_logits(&chunk_hidden, &geometry, &weights).expect("chunk logits"),
            full_logits,
            "untied={untied}"
        );
    }
}

#[test]
fn qwen35_dense_state_copy_rewind_clear_and_isolation() {
    let geometry = geometry();
    let weights = dense_weights();
    let cancel = RequestCancel::new();
    let mut state = Qwen35DenseState::new(&geometry, &weights).expect("state");
    let first = state
        .decode_token(1, &geometry, &weights, &cancel)
        .expect("first");
    let snapshot = state.copy();
    let second = state
        .decode_token(2, &geometry, &weights, &cancel)
        .expect("second");
    let mut sibling = Qwen35DenseState::new(&geometry, &weights).expect("sibling");
    sibling
        .decode_token(5, &geometry, &weights, &cancel)
        .expect("sibling token");
    assert_eq!(snapshot.len(), 1);
    assert_eq!(sibling.len(), 1);

    state = snapshot.clone();
    assert_eq!(state.len(), 1);
    assert_eq!(
        state
            .decode_token(2, &geometry, &weights, &cancel)
            .expect("restored second"),
        second
    );
    state
        .decode_token(3, &geometry, &weights, &cancel)
        .expect("third");
    assert_eq!(snapshot.len(), 1);
    assert_eq!(sibling.len(), 1);

    state.rewind(1).expect("rewind");
    let alternate = state
        .decode_token(2, &geometry, &weights, &cancel)
        .expect("alternate");
    let mut reference = snapshot.clone();
    assert_eq!(
        reference
            .decode_token(2, &geometry, &weights, &cancel)
            .expect("reference"),
        alternate
    );
    state.clear();
    assert_eq!(state.len(), 0);
    assert_eq!(
        state
            .decode_token(1, &geometry, &weights, &cancel)
            .expect("cleared first"),
        first
    );
    assert_eq!(snapshot.len(), 1);
    assert_eq!(sibling.len(), 1);
}

#[test]
fn qwen35_dense_decode_validation_cancel_and_context_are_atomic() {
    let mut geometry = geometry();
    geometry.max_tokens = 3;
    let weights = dense_weights();
    let cancel = RequestCancel::new();
    let mut state = Qwen35DenseState::new(&geometry, &weights).expect("state");
    state
        .decode_token(1, &geometry, &weights, &cancel)
        .expect("first");
    let mut checkpoint = state.copy();

    let cancelled = RequestCancel::new();
    cancelled.cancel();
    assert!(
        state
            .decode_token(2, &geometry, &weights, &cancelled)
            .is_err()
    );
    assert_eq!(state.len(), 1);
    assert!(
        state
            .decode_chunk(&[2, 99], &[true, true], &geometry, &weights, &cancel)
            .is_err()
    );
    assert_eq!(state.len(), 1);
    assert!(
        state
            .decode_chunk(&[2], &[], &geometry, &weights, &cancel)
            .is_err()
    );
    assert_eq!(state.len(), 1);

    let mut mismatched = dense_weights();
    mismatched.layers[3].attention = None;
    mismatched.layers[3].gdn = Some(gdn_weights());
    assert!(
        state
            .decode_chunk(&[2, 3], &[true, true], &geometry, &mismatched, &cancel)
            .is_err()
    );
    assert_eq!(state.len(), 1);

    let mut nonfinite = dense_weights();
    match &mut nonfinite.layers[3].attention.as_mut().unwrap().out {
        crate::llm::qwen35::ProjectionWeight::F32(v) => v[0] = f32::NAN,
        crate::llm::qwen35::ProjectionWeight::Q8_0 { .. }
        | crate::llm::qwen35::ProjectionWeight::KQuant { .. } => panic!("expected f32"),
    }
    assert!(
        state
            .decode_token(2, &geometry, &nonfinite, &cancel)
            .is_err()
    );
    assert_eq!(state.len(), 1);

    let expected = checkpoint
        .decode_token(2, &geometry, &weights, &cancel)
        .expect("reference second");
    assert_eq!(
        state
            .decode_token(2, &geometry, &weights, &cancel)
            .expect("second"),
        expected
    );
    state
        .decode_token(3, &geometry, &weights, &cancel)
        .expect("third");
    assert_eq!(state.len(), geometry.max_tokens);
    assert!(state.decode_token(4, &geometry, &weights, &cancel).is_err());
    assert_eq!(state.len(), geometry.max_tokens);
}
#[test]
fn qwen35_grouped_kv_head_mapping_matches_repeat_order() {
    assert_eq!(kv_head_for(32, 8, 0), 0);
    assert_eq!(kv_head_for(32, 8, 3), 0);
    assert_eq!(kv_head_for(32, 8, 7), 1);
    assert_eq!(kv_head_for(32, 8, 8), 2);
    assert_eq!(kv_head_for(32, 8, 31), 7);
}

#[test]
fn qwen35_gdn_one_step_update_matches_hand_computation() {
    // One head, head_dim 1: S = decay * S; delta = beta * (v - S * k);
    // S' = S + k * delta; read = S' * q * silu(gate) / sqrt(head_dim).
    let q = [0.5_f32];
    let k = [-1.5_f32];
    let v = [2.0_f32];
    let gate = [0.25_f32];
    let beta = [0.75_f32];
    let alpha = [0.5_f32];
    let a = [-2.0_f32];
    let dt = [0.1_f32];
    let mut states = vec![vec![3.0_f32]];
    let mut read = vec![0.0_f32];
    update_gdn(
        &q,
        &k,
        &v,
        &beta,
        &alpha,
        &a,
        &dt,
        &mut states,
        &mut read,
        &GdnDims {
            key_heads: 1,
            value_heads: 1,
            key_head_dim: 1,
            value_head_dim: 1,
        },
    );
    gate_read_with(&mut read, &gate, &[], 1, 1, 1, 1e-6);
    let decay = (a[0] * softplus(alpha[0] + dt[0])).exp();
    let scaled = decay * 3.0;
    let delta = (v[0] - scaled * k[0]) * beta[0];
    let expected_state = scaled + k[0] * delta;
    let gated = gate[0] / (1.0 + (-gate[0]).exp());
    assert!((states[0][0] - expected_state).abs() < 1e-6);
    assert!((read[0] - expected_state * q[0] * gated).abs() < 1e-6);
}

#[test]
fn qwen35_gdn_decay_is_applied_per_head() {
    // k = 0 isolates the decay term: each head's state is scaled independently.
    let q = [1.0_f32, 1.0_f32];
    let k = [0.0_f32, 0.0_f32];
    let v = [0.0_f32, 0.0_f32];
    let beta = [1.0_f32, 1.0_f32];
    let alpha = [0.0_f32, 0.0_f32];
    let a = [-1.0_f32, -3.0_f32];
    let dt = [0.0_f32, 0.0_f32];
    let mut states = vec![vec![1.0_f32], vec![1.0_f32]];
    let mut read = vec![0.0_f32; 2];
    update_gdn(
        &q,
        &k,
        &v,
        &beta,
        &alpha,
        &a,
        &dt,
        &mut states,
        &mut read,
        &GdnDims {
            key_heads: 2,
            value_heads: 2,
            key_head_dim: 1,
            value_head_dim: 1,
        },
    );
    let step = softplus(0.0);
    assert!((states[0][0] - (-step).exp()).abs() < 1e-6);
    assert!((states[1][0] - (-3.0 * step).exp()).abs() < 1e-6);
    assert_ne!(states[0][0], states[1][0]);
}

#[test]
fn qwen35_gdn_dt_bias_shifts_step_size() {
    let run = |dt: f32| {
        let mut states = vec![vec![1.0_f32]];
        let mut read = vec![0.0_f32];
        update_gdn(
            &[0.0],
            &[0.0],
            &[0.0],
            &[1.0],
            &[1.0],
            &[-1.0],
            &[dt],
            &mut states,
            &mut read,
            &GdnDims {
                key_heads: 1,
                value_heads: 1,
                key_head_dim: 1,
                value_head_dim: 1,
            },
        );
        states[0][0]
    };
    assert!((run(0.0) - (-softplus(1.0)).exp()).abs() < 1e-6);
    assert!((run(2.0) - (-softplus(3.0)).exp()).abs() < 1e-6);
    assert!(run(2.0) < run(0.0));
}

#[test]
fn qwen35_gdn_grouped_value_heads_match_prefill() {
    // One key head feeds two value heads; the read-out norm and gate apply
    // per value head. Prefill and per-token decode must agree.
    let geometry = Qwen35Geometry {
        hidden: 16,
        heads: 2,
        kv_heads: 1,
        head_dim: 8,
        rotary_dim: 2,
        theta: 10_000.0,
        eps: 1e-5,
        gdn_kernel: 4,
        gdn_key_heads: 0,
        gdn_value_heads: 0,
        gdn_head_dim: 0,
        ffn_width: 8,
        max_tokens: 4,
    };
    let dims = GdnDims {
        key_heads: 1,
        value_heads: 2,
        key_head_dim: 8,
        value_head_dim: 8,
    };
    let weights = Qwen35GdnWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::from(values(16 * 32, 1)),
        conv: values(32 * 4, 2),
        conv_bias: values(32, 7),
        gate: crate::llm::qwen35::ProjectionWeight::from(values(16 * 16, 3)),
        beta: crate::llm::qwen35::ProjectionWeight::from(values(16 * 2, 4)),
        alpha: crate::llm::qwen35::ProjectionWeight::from(values(16 * 2, 5)),
        a: vec![-1.0, -2.0],
        dt: values(2, 8),
        out: crate::llm::qwen35::ProjectionWeight::from(values(16 * 16, 6)),
        norm: values(8, 9),
    };
    let x = values(3 * geometry.hidden, 17);
    let valid = [true; 3];
    let cancel = RequestCancel::new();
    let (full, expected) =
        gdn_prefill_device_dims(&x, &valid, &geometry, &weights, dims, &DecoderOps::cpu())
            .expect("prefill");
    let mut state = Qwen35GdnState::new_dims(&geometry, &dims).expect("state");
    for token in 0..valid.len() {
        let start = token * geometry.hidden;
        let row = gdn_decode_device_dims(
            &mut state,
            &x[start..start + geometry.hidden],
            true,
            &geometry,
            &weights,
            dims,
            &DecoderOps::cpu(),
            &cancel,
        )
        .expect("decode");
        assert_eq!(row, full[start..start + geometry.hidden], "token {token}");
    }
    assert_gdn_state_eq(&state, &expected);
    assert_eq!(state.matrix_states().len(), 2);
    assert!(
        state
            .matrix_states()
            .iter()
            .all(|matrix| matrix.len() == 64)
    );
}

#[test]
fn qwen35_gdn_conv_window_uses_kernel_taps_in_order() {
    // Taps [1, 10, 100] are applied causally: out[t] = sum_k w[k] * x[t + k - 2].
    let taps = [1.0_f32, 10.0, 100.0];
    let input = [0.0_f32, 1.0, 2.0, 3.0];
    let mut out = [0.0_f32; 4];
    short_conv(&input, &mut out, &taps, 1, 1, 4, 3).expect("conv");
    assert_eq!(out, [0.0, 100.0, 210.0, 321.0]);
}

struct GpuPipelines {
    matmul: MatMul,
    rms_norm: RmsNorm,
    rope: Rope,
    swiglu: SwiGlu,
    short_conv: ShortConv,
}

impl GpuPipelines {
    fn new(device: &Arc<VulkanDevice>) -> Self {
        Self {
            matmul: MatMul::new(Arc::clone(device)).expect("matmul pipeline"),
            rms_norm: RmsNorm::new(Arc::clone(device)).expect("rms pipeline"),
            rope: Rope::new(Arc::clone(device)).expect("rope pipeline"),
            swiglu: SwiGlu::new(Arc::clone(device)).expect("swiglu pipeline"),
            short_conv: ShortConv::new(Arc::clone(device)).expect("short conv pipeline"),
        }
    }

    fn ops(&self) -> DecoderOps<'_> {
        DecoderOps::device(
            &self.matmul,
            &self.rms_norm,
            &self.rope,
            &self.swiglu,
            &self.short_conv,
        )
    }
}

fn gpu_pipelines() -> Option<GpuPipelines> {
    match VulkanDevice::headless() {
        Ok(device) => Some(GpuPipelines::new(&Arc::new(device))),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => None,
        Err(error) => panic!("vulkan api failed: {error:?}"),
    }
}

fn gpu_device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(device) => Some(Arc::new(device)),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => None,
        Err(error) => panic!("vulkan api failed: {error:?}"),
    }
}

fn gpu_matmul() -> Option<MatMul> {
    gpu_device().map(|device| MatMul::new(device).expect("matmul pipeline"))
}

fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 1e-4 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "{what}[{index}]: {actual} vs {expected}"
        );
    }
}

#[test]
fn qwen35_gpu_prefill_matches_cpu_reference() {
    let Some(matmul) = gpu_matmul() else { return };
    let geometry = geometry();
    let weights = dense_weights();
    let tokens = [1, 2, 3];
    let valid = [true; 3];
    let cpu = prefill(&tokens, &valid, &geometry, &weights).expect("cpu prefill");
    let gpu = prefill_gpu(&tokens, &valid, &geometry, &weights, &matmul).expect("gpu prefill");
    assert_close(&gpu, &cpu, "prefill");
}

#[test]
fn qwen35_gpu_prepared_body_matches_cpu_reference() {
    let Some(device) = gpu_device() else { return };
    let matmul = MatMul::new(Arc::clone(&device)).expect("matmul pipeline");
    let geometry = geometry();
    let weights = dense_weights();
    let prepared = ResidentWeights::prepare(Arc::clone(&device), &geometry, &weights)
        .expect("prepared weights");
    assert!(prepared.contains(&weights.layers[0].gate_up));
    let tokens = [1, 2, 3];
    let valid = [true; 3];
    let cpu = prefill(&tokens, &valid, &geometry, &weights).expect("cpu prefill");
    let unprepared = prefill_with(
        &tokens,
        &valid,
        &geometry,
        &weights,
        &DecoderOps::matmul(&matmul),
    )
    .expect("unprepared prefill");
    let actual = prefill_with(
        &tokens,
        &valid,
        &geometry,
        &weights,
        &DecoderOps::matmul_prepared(&matmul, &prepared),
    )
    .expect("prepared prefill");
    assert_close(&actual, &cpu, "prepared prefill");
    assert_close(&actual, &unprepared, "prepared vs unprepared");
}

#[test]
fn qwen35_gpu_gdn_decode_matches_cpu_reference() {
    let Some(matmul) = gpu_matmul() else { return };
    let geometry = geometry();
    let weights = gdn_weights();
    let x = values(3 * geometry.hidden, 12);
    let valid = [true; 3];
    let (_, mut cpu_state) = gdn_prefill(&x, &valid, &geometry, &weights).expect("prefill");
    let (_, mut gpu_state) = gdn_prefill(&x, &valid, &geometry, &weights).expect("prefill");
    let row = values(geometry.hidden, 13);
    let cancel = RequestCancel::new();
    let cpu = gdn_decode(&mut cpu_state, &row, true, &geometry, &weights, &cancel).expect("cpu");
    let gpu = gdn_decode_gpu(
        &mut gpu_state,
        &row,
        true,
        &geometry,
        &weights,
        &matmul,
        &cancel,
    )
    .expect("gpu");
    assert_close(&gpu, &cpu, "gdn decode");
    assert_eq!(gpu_state.tokens(), cpu_state.tokens());
    assert_close(
        &gpu_state
            .matrix_states()
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
        &cpu_state
            .matrix_states()
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
        "gdn state",
    );
    assert_close(
        gpu_state.convolution_history(),
        cpu_state.convolution_history(),
        "gdn convolution",
    );
}

#[test]
fn qwen35_gpu_gated_attention_matches_cpu_reference() {
    let Some(matmul) = gpu_matmul() else { return };
    let geometry = geometry();
    let weights = attention_weights();
    let x = values(3 * geometry.hidden, 21);
    let valid = [true; 3];
    let cpu = gated_attention(&x, &valid, &geometry, &weights).expect("cpu attention");
    let gpu = gated_attention_gpu(&x, &valid, &geometry, &weights, &matmul).expect("gpu attention");
    assert_close(&gpu, &cpu, "gated attention");
}

#[test]
fn qwen35_gpu_ffn_matches_cpu_reference() {
    let Some(matmul) = gpu_matmul() else { return };
    let geometry = geometry();
    let weights = dense_weights();
    let layer = &weights.layers[0];
    let rows = 2;
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let source = values(rows * hidden, 22);
    let run = |projection: &DecoderOps<'_>| {
        let mut x = source.clone();
        let mut normed = vec![0.0; rows * hidden];
        let mut gate_up = vec![0.0; rows * 2 * ffn];
        let mut activated = vec![0.0; rows * ffn];
        let mut down = vec![0.0; rows * hidden];
        apply_ffn_with(
            &mut x,
            &mut normed,
            &mut gate_up,
            &mut activated,
            &mut down,
            rows,
            &geometry,
            layer,
            projection,
        )
        .expect("ffn");
        x
    };
    let cpu = run(&DecoderOps::cpu());
    let gpu = run(&DecoderOps::matmul(&matmul));
    assert_close(&gpu, &cpu, "ffn");
}

#[test]
fn qwen35_gpu_dense_decode_matches_cpu_reference() {
    let Some(matmul) = gpu_matmul() else { return };
    let geometry = geometry();
    let weights = dense_weights();
    let cancel = RequestCancel::new();
    let mut cpu = Qwen35DenseState::new(&geometry, &weights).expect("state");
    let mut gpu = Qwen35DenseState::new(&geometry, &weights).expect("state");
    let tokens = [1, 2, 3];
    let valid = [true; 3];
    let expected = cpu
        .decode_chunk(&tokens, &valid, &geometry, &weights, &cancel)
        .expect("cpu chunk");
    let actual = gpu
        .decode_chunk_gpu(&tokens, &valid, &geometry, &weights, &matmul, &cancel)
        .expect("gpu chunk");
    assert_close(&actual, &expected, "dense decode chunk");
    let expected = cpu
        .decode_token(4, &geometry, &weights, &cancel)
        .expect("cpu token");
    let actual = gpu
        .decode_token_gpu(4, &geometry, &weights, &matmul, &cancel)
        .expect("gpu token");
    assert_close(&actual, &expected, "dense decode token");
    assert_eq!(gpu.len(), cpu.len());
}

#[test]
fn qwen35_gpu_decoder_ops_match_cpu_reference() {
    let Some(gpu) = gpu_pipelines() else { return };
    let ops = gpu.ops();
    let geometry = geometry();
    let weights = dense_weights();
    let tokens = [1, 2, 3];
    let valid = [true; 3];
    let expected = prefill(&tokens, &valid, &geometry, &weights).expect("cpu prefill");
    let actual = prefill_with(&tokens, &valid, &geometry, &weights, &ops).expect("device prefill");
    assert_close(&actual, &expected, "prefill decoder ops");

    let cancel = RequestCancel::new();
    let mut cpu = Qwen35DenseState::new(&geometry, &weights).expect("state");
    let mut device = Qwen35DenseState::new(&geometry, &weights).expect("state");
    let expected = cpu
        .decode_chunk(&tokens, &valid, &geometry, &weights, &cancel)
        .expect("cpu chunk");
    let actual = device
        .decode_chunk_device(&tokens, &valid, &geometry, &weights, &ops, &cancel)
        .expect("device chunk");
    assert_close(&actual, &expected, "decode chunk decoder ops");
}

#[test]
fn masked_attention_rows_tiled_matches_reference_for_gqa_long_prefix() {
    // GQA-like shape: 4 query heads, head_dim 8, key rows expanded to 4 heads.
    // key_rows > KEY_TILE (64) exercises the tiled path.
    let heads = 4;
    let head_dim = 8;
    let query_rows = 1;
    let key_rows = 80;
    let per_row = heads * head_dim;
    let mut q = vec![0.0_f32; query_rows * per_row];
    let mut k = vec![0.0_f32; key_rows * per_row];
    let mut v = vec![0.0_f32; key_rows * per_row];
    for i in 0..q.len() {
        q[i] = ((i % 11) as f32 - 5.0) * 0.03;
    }
    for i in 0..k.len() {
        k[i] = ((i % 13) as f32 - 6.0) * 0.02;
    }
    for i in 0..v.len() {
        v[i] = ((i % 7) as f32 - 3.0) * 0.05;
    }
    // Causal-like mask: allow a prefix, mask last few.
    let mut mask = vec![0.0_f32; query_rows * key_rows];
    for col in 72..key_rows {
        mask[col] = -1e30;
    }

    let mut actual = vec![0.0_f32; query_rows * per_row];
    super::masked_attention_rows(
        &q,
        &k,
        &v,
        &mask,
        &mut actual,
        query_rows,
        key_rows,
        heads,
        head_dim,
        "test",
    )
    .expect("tiled attention");

    // Naive reference (old two-pass algorithm).
    let mut expected = vec![0.0_f32; query_rows * per_row];
    let scale = (head_dim as f32).sqrt();
    let mut scores = vec![0.0_f32; key_rows];
    for row in 0..query_rows {
        for head in 0..heads {
            let base = head * head_dim;
            for col in 0..key_rows {
                let mut dot = 0.0_f32;
                for dim in 0..head_dim {
                    dot += q[row * per_row + base + dim] * k[col * per_row + base + dim];
                }
                scores[col] = dot / scale + mask[row * key_rows + col];
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for score in &mut scores {
                *score = (*score - max).exp();
            }
            let total: f32 = scores.iter().sum();
            for dim in 0..head_dim {
                let mut value = 0.0_f32;
                for (col, score) in scores.iter().enumerate() {
                    value += *score / total * v[col * per_row + base + dim];
                }
                expected[row * per_row + base + dim] = value;
            }
        }
    }

    for (idx, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= 1e-5,
            "mismatch at {idx}: actual={a} expected={e} diff={diff}"
        );
    }
}

#[test]
fn masked_attention_gpu_matches_host_reference() {
    let Some(device) = gpu_device() else { return };
    let kernel = crate::attention::MaskedAttention::new(device).expect("attention pipeline");
    let (query_rows, key_rows, heads, kv_heads, head_dim) =
        (2_usize, 9_usize, 4_usize, 2_usize, 8_usize);
    let q = values(query_rows * heads * head_dim, 3);
    let k = values(key_rows * kv_heads * head_dim, 5);
    let v = values(key_rows * kv_heads * head_dim, 7);
    // Causal mask over the trailing query rows: row r sits at position
    // key_rows - query_rows + r and blocks every later key.
    let mut mask = vec![0.0_f32; query_rows * key_rows];
    for row in 0..query_rows {
        let position = key_rows - query_rows + row;
        for key in (position + 1)..key_rows {
            mask[row * key_rows + key] = f32::NEG_INFINITY;
        }
    }
    // The host reference consumes head-expanded K/V, so the GQA kernel is
    // compared through the same expansion the decode path performs.
    let (k_expanded, v_expanded) =
        expand_attention_kv(&k, &v, key_rows, heads, kv_heads, head_dim).expect("expanded kv");
    let mut expected = vec![0.0_f32; query_rows * heads * head_dim];
    masked_attention_rows(
        &q,
        &k_expanded,
        &v_expanded,
        &mask,
        &mut expected,
        query_rows,
        key_rows,
        heads,
        head_dim,
        "test",
    )
    .expect("host attention");
    let actual = kernel
        .run(
            &q,
            &k,
            &v,
            &mask,
            crate::attention::MaskedAttentionShape {
                query_rows,
                key_rows,
                heads,
                kv_heads,
                head_dim,
            },
        )
        .expect("gpu attention");
    assert_eq!(actual.len(), expected.len());
    let mut error = 0.0_f32;
    let mut reference = 0.0_f32;
    for (actual, expected) in actual.iter().zip(&expected) {
        error += (actual - expected).powi(2);
        reference += expected * expected;
    }
    let relative_l2 = (error / reference).sqrt();
    assert!(relative_l2 <= 1e-4, "relative L2 {relative_l2}");
}

#[test]
fn qwen35_gpu_attention_matches_host_reference() {
    let Some(device) = gpu_device() else { return };
    let attention = crate::attention::MaskedAttention::new(device).expect("attention pipeline");
    // Only the attention core moves to the device; every projection still
    // runs on the host oracle, so the comparison isolates the kernel.
    let ops = DecoderOps::cpu().with_attention(&attention);
    let geometry = geometry();
    let weights = dense_weights();
    let tokens = [1, 2, 3];
    let valid = [true; 3];
    let expected = prefill(&tokens, &valid, &geometry, &weights).expect("cpu prefill");
    let actual =
        prefill_with(&tokens, &valid, &geometry, &weights, &ops).expect("gpu attention prefill");
    assert_close(&actual, &expected, "gpu attention prefill");

    let cancel = RequestCancel::new();
    let mut cpu = Qwen35DenseState::new(&geometry, &weights).expect("state");
    let mut gpu = Qwen35DenseState::new(&geometry, &weights).expect("state");
    let expected = cpu
        .decode_chunk(&tokens, &valid, &geometry, &weights, &cancel)
        .expect("cpu chunk");
    let actual = gpu
        .decode_chunk_device(&tokens, &valid, &geometry, &weights, &ops, &cancel)
        .expect("gpu attention chunk");
    assert_close(&actual, &expected, "gpu attention decode chunk");
}

#[test]
fn qwen35_gpu_attention_f16_kv_matches_host_reference() {
    let Some(device) = gpu_device() else { return };
    let attention = crate::attention::MaskedAttention::new(device).expect("attention pipeline");
    let ops = DecoderOps::cpu().with_attention(&attention);
    let geometry = geometry();
    let weights = dense_weights();
    let tokens = [1, 2, 3];
    let valid = [true; 3];
    let cancel = RequestCancel::new();
    let expected = prefill(&tokens, &valid, &geometry, &weights).expect("f32 host prefill");
    let mut state = Qwen35DenseState::new_with_kv_dtype(&geometry, &weights, Qwen35KvDtype::F16)
        .expect("f16 state");
    let actual = state
        .decode_chunk_device(&tokens, &valid, &geometry, &weights, &ops, &cancel)
        .expect("f16 gpu attention");
    assert_eq!(actual.len(), expected.len());
    let mut error = 0.0_f32;
    let mut reference = 0.0_f32;
    for (actual, expected) in actual.iter().zip(&expected) {
        error += (actual - expected).powi(2);
        reference += expected * expected;
    }
    let relative_l2 = (error / reference).sqrt();
    assert!(relative_l2 <= 1e-4, "relative L2 {relative_l2}");
}

#[test]
fn qwen35_gpu_attention_q8_0_kv_matches_host_reference_within_tolerance() {
    let Some(device) = gpu_device() else { return };
    let attention = crate::attention::MaskedAttention::new(device).expect("attention pipeline");
    let ops = DecoderOps::cpu().with_attention(&attention);
    let geometry = geometry();
    let weights = dense_weights();
    let tokens = [1, 2, 3];
    let valid = [true; 3];
    let cancel = RequestCancel::new();
    let expected = prefill(&tokens, &valid, &geometry, &weights).expect("f32 host prefill");
    let mut state = Qwen35DenseState::new_with_kv_dtype(&geometry, &weights, Qwen35KvDtype::Q8_0)
        .expect("q8_0 state");
    let actual = state
        .decode_chunk_device(&tokens, &valid, &geometry, &weights, &ops, &cancel)
        .expect("q8_0 gpu attention");
    assert_eq!(actual.len(), expected.len());
    let mut error = 0.0_f32;
    let mut reference = 0.0_f32;
    for (actual, expected) in actual.iter().zip(&expected) {
        error += (actual - expected).powi(2);
        reference += expected * expected;
    }
    let relative_l2 = (error / reference).sqrt();
    // Q8_0 KV quantization error dominates; this is not an F16-parity bound.
    assert!(relative_l2 <= 0.05, "relative L2 {relative_l2}");
}
