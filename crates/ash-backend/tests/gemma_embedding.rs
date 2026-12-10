//! Consumer-level proof of the synthetic `gemma_embed` encoder (G1).
//!
//! The inline module tests compare reduced geometries with a hand reference.
//! This harness drives the public API at the admitted embeddinggemma-2 shape —
//! 24 layers, width 512, four query heads over two local / one global KV
//! heads, 5:1 plus final global — against an independent f64 CPU reference,
//! then pins the head properties that must hold at any geometry: padding
//! exclusion, order invariance of a non-causal mean-pooled encoder, unit-norm
//! MRL prefixes and the zero-vector policy. Everything is synthetic f32/f64
//! host math: no device, checkpoint, tokenizer or network.

#![cfg(feature = "ash-compute")]
// Reference and fixture loops convert exact small dimensions to floats.
#![allow(clippy::cast_precision_loss)]

use honkbox_ash_backend::VkError;
use honkbox_ash_backend::gemma_embed::{
    DType, GEMMA_EMBEDDING2, Geometry, LayerWeights, MRL_DIMS, PROJECTED_WIDTH, embed_head, encode,
    synthetic_layer, synthetic_projection, validate_spec,
};

/// Absolute-plus-relative tolerance between the f32 encoder and f64 reference.
const TOL: f64 = 1e-4;
/// RMS epsilon of the synthetic encoder.
const EPS: f64 = 1e-5;

fn assert_close(label: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(*got) - want).abs();
        assert!(
            error <= TOL * (1.0 + want.abs()),
            "{label}[{index}]: got {got}, expected {want}, error {error}"
        );
    }
}

/// Two f32 runs of the same synthetic math agree far inside the f64 tolerance.
fn assert_same(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        let error = (got - want).abs();
        assert!(
            error <= 1e-5 * (1.0 + want.abs()),
            "{label}[{index}]: got {got}, expected {want}"
        );
    }
}

/// Deterministic token states in `[-0.5, 0.5)`, distinct per token and channel.
fn tokens(count: usize, width: usize) -> Vec<f32> {
    (0..count)
        .flat_map(|token| {
            (0..width).map(move |dim| ((token * 31 + dim * 17) % 101) as f32 / 101.0 - 0.5)
        })
        .collect()
}

/// f64 RMS norm of every `width`-wide row: `x / sqrt(mean(x^2) + eps) * gain`.
fn ref_rms(values: &[f64], width: usize, gain: &[f32]) -> Vec<f64> {
    let mut out = vec![0.0; values.len()];
    for (row, dst) in out.chunks_exact_mut(width).enumerate() {
        let source = &values[row * width..(row + 1) * width];
        let mut energy = 0.0;
        for &value in source {
            energy += value * value;
        }
        let inverse = 1.0 / (energy / width as f64 + EPS).sqrt();
        for ((target, &value), &scale) in dst.iter_mut().zip(source).zip(gain) {
            *target = value * inverse * f64::from(scale);
        }
    }
    out
}

/// f64 `[rows, inner]` by f32 `[inner, cols]` row-major product.
fn ref_matmul(values: &[f64], weights: &[f32], inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; values.len() / inner * cols];
    for (row, dst) in out.chunks_exact_mut(cols).enumerate() {
        for (column, target) in dst.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in 0..inner {
                sum += values[row * inner + k] * f64::from(weights[k * cols + column]);
            }
            *target = sum;
        }
    }
    out
}

/// Non-causal block-window GQA attention over f64 rows. A local query sees the
/// valid keys of its own window block on either side; a global query sees all.
fn ref_attention(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    geometry: Geometry,
    layer: usize,
    valid: &[bool],
) -> Vec<f64> {
    let head_dim = geometry.head_dim();
    let local = geometry.is_local(layer).expect("admitted layer");
    let kv_heads = if local {
        geometry.local_kv_heads
    } else {
        geometry.global_kv_heads
    };
    let group = geometry.q_heads / kv_heads;
    let q_stride = geometry.q_heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    let count = valid.len();
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0; count * q_stride];
    for query in 0..count {
        let keys: Vec<usize> = (0..count)
            .filter(|&key| {
                valid[key] && (!local || key / geometry.window == query / geometry.window)
            })
            .collect();
        for head in 0..geometry.q_heads {
            let kv = head / group;
            let q_base = query * q_stride + head * head_dim;
            let scores: Vec<f64> = keys
                .iter()
                .map(|&key| {
                    let k_base = key * kv_stride + kv * head_dim;
                    let mut dot = 0.0;
                    for d in 0..head_dim {
                        dot += q[q_base + d] * k[k_base + d];
                    }
                    dot * scale
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|score| (score - peak).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..head_dim {
                let mut mixed = 0.0;
                for (&key, &weight) in keys.iter().zip(&weights) {
                    mixed += weight * v[key * kv_stride + kv * head_dim + d];
                }
                out[q_base + d] = mixed / total;
            }
        }
    }
    out
}

/// One f64 encoder layer: RMS norm, Q/K/V, windowed GQA, `wo`, residual, then
/// RMS norm, `SwiGLU`, `wd` and residual.
fn ref_layer(
    x: &[f64],
    weights: &LayerWeights,
    geometry: Geometry,
    layer: usize,
    valid: &[bool],
) -> Vec<f64> {
    let width = geometry.width;
    let kv_dim = geometry.kv_heads(layer).expect("admitted layer") * geometry.head_dim();
    let normed = ref_rms(x, width, &weights.gain);
    let q = ref_matmul(&normed, &weights.wq, width, width);
    let k = ref_matmul(&normed, &weights.wk, width, kv_dim);
    let v = ref_matmul(&normed, &weights.wv, width, kv_dim);
    let attended = ref_attention(&q, &k, &v, geometry, layer, valid);
    let projected = ref_matmul(&attended, &weights.wo, width, width);
    let mut hidden: Vec<f64> = x.iter().zip(&projected).map(|(a, b)| a + b).collect();

    let normed = ref_rms(&hidden, width, &weights.ffn_gain);
    let gate = ref_matmul(&normed, &weights.wg, width, width);
    let up = ref_matmul(&normed, &weights.wu, width, width);
    let gated: Vec<f64> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let ffn = ref_matmul(&gated, &weights.wd, width, width);
    for (value, delta) in hidden.iter_mut().zip(ffn) {
        *value += delta;
    }
    hidden
}

/// f64 state after every layer, in layer order; only the synthetic weight
/// *data* is shared with the implementation.
fn reference_states(input: &[f32], valid: &[bool], geometry: Geometry) -> Vec<Vec<f64>> {
    let mut states: Vec<f64> = input.iter().map(|&value| f64::from(value)).collect();
    (0..geometry.layers)
        .map(|layer| {
            let weights = synthetic_layer(layer, geometry).expect("admitted layer");
            states = ref_layer(&states, &weights, geometry, layer, valid);
            states.clone()
        })
        .collect()
}

/// f64 head: mean-pool valid rows, project to 768, L2-normalize.
fn reference_native(
    final_states: &[f32],
    valid: &[bool],
    projection: &[f32],
    geometry: Geometry,
) -> Vec<f64> {
    let width = geometry.width;
    let selected: Vec<usize> = (0..valid.len()).filter(|&token| valid[token]).collect();
    assert!(!selected.is_empty(), "reference needs a valid token");
    let mut pooled = vec![0.0; width];
    for &token in &selected {
        for dim in 0..width {
            pooled[dim] += f64::from(final_states[token * width + dim]);
        }
    }
    for value in &mut pooled {
        *value /= selected.len() as f64;
    }
    let native = ref_matmul(&pooled, projection, width, PROJECTED_WIDTH);
    let norm = native.iter().map(|value| value * value).sum::<f64>().sqrt();
    native.iter().map(|value| value / norm).collect()
}

fn refusal<T>(result: Result<T, VkError>) -> String {
    match result {
        Err(error) => error.to_string(),
        Ok(_) => panic!("expected a refusal"),
    }
}

#[test]
fn gemma_embedding_canonical_stack_matches_independent_f64_reference() {
    let geometry = GEMMA_EMBEDDING2;
    validate_spec(geometry, DType::Bf16).expect("canonical geometry is admitted");
    assert_eq!(geometry.head_dim(), 128);
    assert_eq!(geometry.kv_heads(0), Ok(2), "local KV heads");
    assert_eq!(geometry.kv_heads(5), Ok(1), "global KV heads");

    let valid = [true, true, true, false];
    let input = tokens(valid.len(), geometry.width);
    let states = encode(&input, &valid, geometry, DType::Bf16).expect("canonical encode");
    let expected = reference_states(&input, &valid, geometry);
    assert_eq!(states.len(), geometry.layers);
    for (layer, (got, want)) in states.iter().zip(&expected).enumerate() {
        assert_eq!(
            got.len(),
            input.len(),
            "layer {layer} keeps every token row"
        );
        assert_close(&format!("canonical layer {layer}"), got, want);
    }
}

#[test]
fn gemma_embedding_canonical_head_pools_projects_and_truncates_mrl() {
    let geometry = GEMMA_EMBEDDING2;
    let width = geometry.width;
    let valid = [true, true, true, false];
    let input = tokens(valid.len(), width);
    let final_states = encode(&input, &valid, geometry, DType::F32)
        .expect("encode")
        .pop()
        .expect("final state");
    let projection = synthetic_projection(width).expect("512x768 projection");
    assert_eq!(projection.len(), width * PROJECTED_WIDTH);
    let embedding = embed_head(&final_states, &valid, &projection, geometry).expect("head");
    let native = reference_native(&final_states, &valid, &projection, geometry);

    assert_eq!(embedding.dims, MRL_DIMS);
    assert_eq!(embedding.native().len(), PROJECTED_WIDTH);
    assert_close("native 768", embedding.native(), &native);
    for (index, &dim) in MRL_DIMS.iter().enumerate() {
        let prefix = &embedding.prefixes[index];
        assert_eq!(prefix.len(), dim);
        let norm = native[..dim]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let expected: Vec<f64> = native[..dim].iter().map(|value| value / norm).collect();
        assert_close(&format!("MRL {dim}"), prefix, &expected);
        let unit: f32 = prefix.iter().map(|value| value * value).sum();
        assert!((unit - 1.0).abs() < 1e-5, "MRL {dim} norm {unit}");
    }

    // Padding rows never reach the embedding, end to end through 24 layers.
    let mut noisy = input.clone();
    for dim in 0..width {
        noisy[3 * width + dim] = ((dim % 7) as f32) * 3.0 - 9.0;
    }
    let noisy_states = encode(&noisy, &valid, geometry, DType::F32)
        .expect("noisy encode")
        .pop()
        .expect("noisy final state");
    let noisy_embedding =
        embed_head(&noisy_states, &valid, &projection, geometry).expect("noisy head");
    assert_same(
        "padding excluded",
        noisy_embedding.native(),
        embedding.native(),
    );

    // Non-causal attention is order-equivariant and mean pooling is order
    // invariant: permuting the valid tokens cannot move the embedding.
    let order = [2_usize, 0, 1, 3];
    let permuted: Vec<f32> = order
        .iter()
        .flat_map(|&token| input[token * width..(token + 1) * width].iter().copied())
        .collect();
    let permuted_valid: Vec<bool> = order.iter().map(|&token| valid[token]).collect();
    let permuted_states = encode(&permuted, &permuted_valid, geometry, DType::F32)
        .expect("permuted encode")
        .pop()
        .expect("permuted final state");
    let permuted_embedding = embed_head(&permuted_states, &permuted_valid, &projection, geometry)
        .expect("permuted head");
    assert_same(
        "order invariant",
        permuted_embedding.native(),
        embedding.native(),
    );

    // The token count is part of the input: repeating a token moves it.
    let mut counted_input = input[..3 * width].to_vec();
    counted_input.extend_from_slice(&input[..width]);
    let counted_valid = [true; 4];
    let counted_states = encode(&counted_input, &counted_valid, geometry, DType::F32)
        .expect("counted encode")
        .pop()
        .expect("counted final state");
    let counted =
        embed_head(&counted_states, &counted_valid, &projection, geometry).expect("counted head");
    let drift = counted
        .native()
        .iter()
        .zip(embedding.native())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        drift > 1e-3,
        "repeating a token must move the embedding (max drift {drift})"
    );
}

#[test]
fn gemma_embedding_zero_vector_takes_the_first_basis_at_every_mrl_dim() {
    let geometry = GEMMA_EMBEDDING2;
    let projection = synthetic_projection(geometry.width).expect("projection");
    let zeros = vec![0.0_f32; 2 * geometry.width];
    let embedding = embed_head(&zeros, &[true, true], &projection, geometry).expect("zero head");
    for (index, &dim) in MRL_DIMS.iter().enumerate() {
        let prefix = &embedding.prefixes[index];
        assert_eq!(prefix.len(), dim);
        assert!((prefix[0] - 1.0).abs() <= 1e-6, "prefix[0] = {}", prefix[0]);
        assert!(prefix[1..].iter().all(|&value| value == 0.0));
        assert!(prefix.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn gemma_embedding_five_to_one_schedule_hides_cross_window_keys_from_local_layers() {
    const WINDOW: usize = 256;
    const TOKENS: usize = WINDOW + 1;
    let geometry = Geometry {
        layers: 12,
        width: 8,
        q_heads: 4,
        local_kv_heads: 2,
        global_kv_heads: 1,
        local_per_global: 5,
        window: WINDOW,
    };
    geometry.check().expect("reduced 5:1 geometry");
    let globals: Vec<usize> = (0..geometry.layers)
        .filter(|&layer| !geometry.is_local(layer).expect("admitted layer"))
        .collect();
    assert_eq!(globals, [5, 11], "5:1 plus final global at twelve layers");

    let valid = vec![true; TOKENS];
    let base = tokens(TOKENS, geometry.width);
    let mut moved = base.clone();
    for dim in 0..geometry.width {
        moved[WINDOW * geometry.width + dim] += 0.5;
    }
    let plain = encode(&base, &valid, geometry, DType::F32).expect("encode");
    let shifted = encode(&moved, &valid, geometry, DType::F32).expect("encode");
    let expected = reference_states(&base, &valid, geometry);
    let before = WINDOW * geometry.width;
    for (layer, ((got, want), other)) in plain.iter().zip(&expected).zip(&shifted).enumerate() {
        assert_close(&format!("5:1 layer {layer}"), got, want);
        if geometry.is_local(layer).expect("admitted layer") {
            assert_same(
                &format!("local layer {layer} must not see the next window"),
                &got[..before],
                &other[..before],
            );
            assert_ne!(
                &got[before..],
                &other[before..],
                "the moved token changes in its own row at layer {layer}"
            );
        } else {
            assert_ne!(
                &got[..before],
                &other[..before],
                "global layer {layer} must see the next window"
            );
        }
    }
}

#[test]
fn gemma_embedding_public_api_names_every_refusal() {
    let geometry = GEMMA_EMBEDDING2;
    let valid = [true, true, true];
    let input = tokens(3, geometry.width);
    let projection = synthetic_projection(geometry.width).expect("projection");

    let error = refusal(validate_spec(geometry, DType::F16));
    assert!(error.contains("F16"), "{error}");
    let short = Geometry {
        layers: 23,
        ..geometry
    };
    let error = refusal(validate_spec(short, DType::F32));
    assert!(error.contains("layers"), "{error}");
    let narrow = Geometry {
        window: 512,
        ..geometry
    };
    let error = refusal(validate_spec(narrow, DType::F32));
    assert!(error.contains("window"), "{error}");

    let error = refusal(encode(&input, &valid, geometry, DType::F16));
    assert!(error.contains("F16"), "{error}");
    let error = refusal(encode(&input[..10], &valid, geometry, DType::F32));
    assert!(error.contains("input length"), "{error}");
    let error = refusal(encode(&input, &[], geometry, DType::F32));
    assert!(error.contains("tokens must be non-zero"), "{error}");
    let mut non_finite = input.clone();
    non_finite[0] = f32::NAN;
    let error = refusal(encode(&non_finite, &valid, geometry, DType::F32));
    assert!(error.contains("finite"), "{error}");

    let error = refusal(embed_head(&input, &valid[..2], &projection, geometry));
    assert!(error.contains("final states length"), "{error}");
    let error = refusal(embed_head(&input, &[false; 3], &projection, geometry));
    assert!(error.contains("no valid tokens"), "{error}");
    let error = refusal(embed_head(&input, &valid, &projection[..100], geometry));
    assert!(error.contains("matmul weights"), "{error}");
}
