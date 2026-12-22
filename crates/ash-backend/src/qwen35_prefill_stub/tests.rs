// Small synthetic widths cast to f32 for a unit-gain RMS estimate.
#![allow(clippy::cast_precision_loss)]

use super::*;
use crate::llm::qwen35::{
    Qwen35AttentionState, Qwen35AttentionWeights, Qwen35DenseState, Qwen35GdnWeights,
    Qwen35LayerWeights,
};
use honkbox_llm_worker::RequestCancel;

fn geometry() -> Qwen35Geometry {
    Qwen35Geometry {
        hidden: 4,
        heads: 1,
        kv_heads: 1,
        head_dim: 4,
        rotary_dim: 2,
        theta: 10_000.0,
        eps: 1e-5,
        gdn_kernel: 2,
        gdn_key_heads: 0,
        gdn_value_heads: 0,
        gdn_head_dim: 0,
        ffn_width: 8,
        max_tokens: 4,
    }
}

fn values(len: usize, seed: usize) -> Vec<f32> {
    const PATTERN: [f32; 7] = [0.1, -0.2, 0.3, -0.4, 0.05, -0.06, 0.07];
    (0..len)
        .map(|index| PATTERN[(index + seed) % PATTERN.len()])
        .collect()
}

fn gdn_weights() -> Qwen35GdnWeights {
    Qwen35GdnWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::from(values(4 * 12, 1)),
        conv: values(12 * 2, 2),
        conv_bias: values(12, 7),
        gate: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 3)),
        beta: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 4)),
        alpha: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 5)),
        a: vec![-1.0],
        dt: values(1, 8),
        out: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 6)),
        norm: Vec::new(),
    }
}

fn attention_weights() -> Qwen35AttentionWeights {
    Qwen35AttentionWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::from(values(4 * 12, 7)),
        gate: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 8)),
        q_norm: values(4, 9),
        k_norm: values(4, 10),
        out: crate::llm::qwen35::ProjectionWeight::from(values(4 * 4, 11)),
    }
}

fn dense_weights() -> Qwen35DenseWeights {
    let layers = [true, false]
        .into_iter()
        .enumerate()
        .map(|(index, is_attention)| Qwen35LayerWeights {
            pre_norm: values(4, 20 + index),
            ffn_norm: values(4, 30 + index),
            gdn: (!is_attention).then(gdn_weights),
            attention: is_attention.then(attention_weights),
            gate_up: crate::llm::qwen35::ProjectionWeight::from(values(4 * 16, 40 + index)),
            down: crate::llm::qwen35::ProjectionWeight::from(values(8 * 4, 50 + index)),
        })
        .collect();
    Qwen35DenseWeights {
        embedding: values(5 * 4, 60),
        layers,
        final_norm: vec![1.0; 4],
        output_head: None,
    }
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-5,
            "row element {index}: {actual} != {expected}"
        );
    }
}

fn assert_error(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
    message: &str,
) {
    assert_eq!(
        produce(tokens, valid, geometry, weights).expect_err("named refusal"),
        VkError::Device(format!("qwen35: {message}"))
    );
}

#[test]
fn producer_returns_final_normed_hidden_rows_without_request_state() {
    let geometry = geometry();
    let weights = dense_weights();
    let tokens = [1, 2, 3];
    let valid = [true; 3];
    let first = produce(&tokens, &valid, &geometry, &weights).expect("first prefill");
    let second = produce(&tokens, &valid, &geometry, &weights).expect("second prefill");
    assert_eq!(first, second);
    assert_eq!(first.len(), tokens.len() * geometry.hidden);
    for row in first.chunks_exact(geometry.hidden) {
        let square_sum: f32 = row.iter().map(|value| value * value).sum();
        let rms = (square_sum / geometry.hidden as f32).sqrt();
        // With unit final_norm weights and eps = 1e-5 over small synthetic
        // activations (mean square ~0.07), RMSNorm yields sqrt(m / (m + eps))
        // (~0.99993), strictly <= 1.0 and within 1e-3 of unity.
        assert!(
            rms <= 1.0 + 1e-5 && (1.0 - rms) <= 1e-3,
            "final RMSNorm RMS was {rms}"
        );
    }
}

#[test]
fn producer_is_causal_and_masked_padding_cannot_change_valid_rows() {
    let geometry = geometry();
    let weights = dense_weights();
    let full = produce(&[1, 2, 3, 4], &[true; 4], &geometry, &weights).expect("full");
    let prefix = produce(&[1, 2], &[true; 2], &geometry, &weights).expect("prefix");
    assert_close(&prefix, &full[..2 * geometry.hidden]);

    let masked = produce(
        &[1, 2, 4, 3],
        &[true, true, false, false],
        &geometry,
        &weights,
    )
    .expect("masked");
    assert_close(&masked[..2 * geometry.hidden], &full[..2 * geometry.hidden]);
}

#[test]
fn producer_matches_request_local_attention_and_recurrent_decode() {
    let geometry = geometry();
    let weights = dense_weights();
    let tokens = [1, 2, 3];
    let full = produce(&tokens, &[true; 3], &geometry, &weights).expect("full prefill");
    let cancel = RequestCancel::new();
    let mut state = Qwen35DenseState::new(&geometry, &weights).expect("dense state");
    let attention = Qwen35AttentionState::new(&geometry).expect("attention state");
    assert_eq!(attention.len(), 0);

    let mut decoded = Vec::new();
    for &token in &tokens {
        decoded.extend(
            state
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("token decode"),
        );
    }
    assert_eq!(state.len(), tokens.len());
    assert_eq!(attention.len(), 0);
    assert_close(&decoded, &full);
}

#[test]
fn producer_reuses_exact_prefill_validation_errors() {
    let geometry = geometry();
    let weights = dense_weights();
    assert_error(&[], &[], &geometry, &weights, "tokens must be non-empty");
    assert_error(
        &[1],
        &[],
        &geometry,
        &weights,
        "valid must match tokens length",
    );
    assert_error(
        &[1, 2, 3, 4, 0],
        &[true; 5],
        &geometry,
        &weights,
        "tokens exceeds geometry.max_tokens",
    );
    assert_error(
        &[9],
        &[true],
        &geometry,
        &weights,
        "token out of embedding range",
    );

    let mut bad_geometry = geometry;
    bad_geometry.heads = 3;
    bad_geometry.kv_heads = 2;
    assert_error(
        &[1],
        &[true],
        &bad_geometry,
        &weights,
        "kv_heads must divide heads",
    );

    let mut bad_weights = dense_weights();
    bad_weights.layers.clear();
    assert_error(
        &[1],
        &[true],
        &geometry,
        &bad_weights,
        "layers must be non-empty",
    );

    let mut bad_weights = dense_weights();
    bad_weights.layers[0]
        .attention
        .as_mut()
        .unwrap()
        .q_norm
        .pop();
    assert_error(
        &[1],
        &[true],
        &geometry,
        &bad_weights,
        "q_norm length 3 must be 4",
    );

    let mut bad_weights = dense_weights();
    bad_weights.final_norm[0] = f32::NAN;
    assert_error(
        &[1],
        &[true],
        &geometry,
        &bad_weights,
        "final_norm must be finite",
    );
}
