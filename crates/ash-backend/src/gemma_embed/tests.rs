//! Independent CPU reference checks for the synthetic `gemma_embed` encoder.
//!
//! The reference below re-implements the arithmetic by hand; only the
//! deterministic weight *data* is shared with the implementation.

#![allow(
    clippy::cast_precision_loss,
    reason = "reference fixture dimensions are small and exact"
)]

use super::*;

const EPS: f32 = 2e-4;

fn assert_close(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let tolerance = EPS * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "{label}[{index}]: got {got}, expected {want}"
        );
    }
}

fn reduced_geometry(window: usize) -> Geometry {
    Geometry {
        layers: 3,
        width: 8,
        q_heads: 4,
        local_kv_heads: 2,
        global_kv_heads: 1,
        local_per_global: 2,
        window,
    }
}

fn fixture_input(tokens: usize, width: usize) -> Vec<f32> {
    (0..tokens)
        .flat_map(|token| (0..width).map(move |dim| token as f32 * 0.07 + dim as f32 * 0.11 - 0.5))
        .collect()
}

fn ref_rms(values: &[f32], width: usize, gain: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; values.len()];
    for row in 0..values.len() / width {
        let squared = values[row * width..(row + 1) * width]
            .iter()
            .fold(0.0_f32, |sum, &value| sum + value * value);
        let inverse = (squared / width as f32 + 1e-5_f32).sqrt().recip();
        for dim in 0..width {
            out[row * width + dim] = values[row * width + dim] * inverse * gain[dim];
        }
    }
    out
}

fn ref_matmul(values: &[f32], cols: usize, weights: &[f32], out_cols: usize) -> Vec<f32> {
    let rows = values.len() / cols;
    let mut out = vec![0.0_f32; rows * out_cols];
    for row in 0..rows {
        for column in 0..out_cols {
            let mut sum = 0.0_f32;
            for depth in 0..cols {
                sum += values[row * cols + depth] * weights[depth * out_cols + column];
            }
            out[row * out_cols + column] = sum;
        }
    }
    out
}

fn ref_swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&gate, &up)| (gate / (1.0 + (-gate).exp())) * up)
        .collect()
}

fn ref_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    geometry: Geometry,
    layer: usize,
    valid: &[bool],
) -> Vec<f32> {
    let head_dim = geometry.width / geometry.q_heads;
    let local = geometry.is_local(layer).expect("local flag");
    let kv_heads = if local {
        geometry.local_kv_heads
    } else {
        geometry.global_kv_heads
    };
    let group = geometry.q_heads / kv_heads;
    let tokens = valid.len();
    let mut out = vec![0.0_f32; tokens * geometry.q_heads * head_dim];
    let root = (head_dim as f32).sqrt();

    for query in 0..tokens {
        for head in 0..geometry.q_heads {
            let kv = head / group;
            let mut visible = Vec::new();
            for (key, &is_valid) in valid.iter().enumerate() {
                let in_window = !local || key / geometry.window == query / geometry.window;
                if is_valid && in_window {
                    visible.push(key);
                }
            }
            if visible.is_empty() {
                continue;
            }
            let mut scores = Vec::new();
            for &key in &visible {
                let mut dot = 0.0_f32;
                for dim in 0..head_dim {
                    dot += q[(query * geometry.q_heads + head) * head_dim + dim]
                        * k[(key * kv_heads + kv) * head_dim + dim];
                }
                scores.push(dot / root);
            }
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&score| (score - peak).exp()).collect();
            let denominator: f32 = exps.iter().sum();
            for dim in 0..head_dim {
                let mut value = 0.0_f32;
                for (index, &key) in visible.iter().enumerate() {
                    value +=
                        (exps[index] / denominator) * v[(key * kv_heads + kv) * head_dim + dim];
                }
                out[(query * geometry.q_heads + head) * head_dim + dim] = value;
            }
        }
    }
    out
}

fn ref_layer(x: &[f32], valid: &[bool], geometry: Geometry, layer: usize) -> Vec<f32> {
    let weights = synthetic_layer(layer, geometry).expect("weights");
    let width = geometry.width;
    let normalized = ref_rms(x, width, &weights.gain);
    let q = ref_matmul(&normalized, width, &weights.wq, width);
    let local = geometry.is_local(layer).expect("local flag");
    let kv_heads = if local {
        geometry.local_kv_heads
    } else {
        geometry.global_kv_heads
    };
    let kv_dim = kv_heads * (width / geometry.q_heads);
    let k = ref_matmul(&normalized, width, &weights.wk, kv_dim);
    let v = ref_matmul(&normalized, width, &weights.wv, kv_dim);
    let attended = ref_attention(&q, &k, &v, geometry, layer, valid);
    let output = ref_matmul(&attended, width, &weights.wo, width);

    let mut residual = vec![0.0_f32; x.len()];
    for (index, (&value, &delta)) in x.iter().zip(&output).enumerate() {
        residual[index] = value + delta;
    }
    let normalized_ffn = ref_rms(&residual, width, &weights.ffn_gain);
    let gate = ref_matmul(&normalized_ffn, width, &weights.wg, width);
    let up = ref_matmul(&normalized_ffn, width, &weights.wu, width);
    let gated = ref_swiglu(&gate, &up);
    let ffn = ref_matmul(&gated, width, &weights.wd, width);
    for (value, delta) in residual.iter_mut().zip(ffn) {
        *value += delta;
    }
    residual
}

fn reference_states(input: &[f32], valid: &[bool], geometry: Geometry) -> Vec<Vec<f32>> {
    let mut states = input.to_vec();
    let mut all = Vec::with_capacity(geometry.layers);
    for layer in 0..geometry.layers {
        states = ref_layer(&states, valid, geometry, layer);
        all.push(states.clone());
    }
    all
}

fn reference_embedding(
    final_states: &[f32],
    valid: &[bool],
    projection: &[f32],
    geometry: Geometry,
) -> Vec<f32> {
    let width = geometry.width;
    let count = valid.iter().filter(|&&flag| flag).count();
    assert!(count > 0, "reference needs a valid token");
    let mut pooled = vec![0.0_f32; width];
    for (token, &flag) in valid.iter().enumerate() {
        if flag {
            for dim in 0..width {
                pooled[dim] += final_states[token * width + dim];
            }
        }
    }
    for value in &mut pooled {
        *value /= count as f32;
    }
    let native = ref_matmul(&pooled, width, projection, PROJECTED_WIDTH);
    let norm = native.iter().map(|value| value * value).sum::<f32>().sqrt();
    native.iter().map(|value| value / norm).collect()
}

#[test]
fn canonical_geometry_and_dtypes_are_admitted() {
    validate_spec(GEMMA_EMBEDDING2, DType::F32).expect("F32 admission");
    validate_spec(GEMMA_EMBEDDING2, DType::Bf16).expect("BF16 admission");
    assert_eq!(GEMMA_EMBEDDING2.head_dim(), 128);
    let locals = (0..LAYERS)
        .filter(|&layer| GEMMA_EMBEDDING2.is_local(layer).expect("schedule"))
        .count();
    assert_eq!(locals, 20);
    assert!(!GEMMA_EMBEDDING2.is_local(LAYERS - 1).expect("final layer"));
    for layer in [5, 11, 17, 23] {
        assert!(!GEMMA_EMBEDDING2.is_local(layer).expect("global layer"));
    }
    for layer in [0, 4, 6, 10, 12, 16, 18, 22] {
        assert!(GEMMA_EMBEDDING2.is_local(layer).expect("local layer"));
    }
}

#[test]
fn named_metadata_refusals_include_shape_schedule_and_f16() {
    let cases: [(Geometry, DType, &str); 8] = [
        (
            Geometry {
                layers: 23,
                ..GEMMA_EMBEDDING2
            },
            DType::F32,
            "layers",
        ),
        (
            Geometry {
                width: 511,
                ..GEMMA_EMBEDDING2
            },
            DType::F32,
            "width",
        ),
        (
            Geometry {
                q_heads: 5,
                ..GEMMA_EMBEDDING2
            },
            DType::F32,
            "q_heads",
        ),
        (
            Geometry {
                local_kv_heads: 3,
                ..GEMMA_EMBEDDING2
            },
            DType::F32,
            "local_kv_heads",
        ),
        (
            Geometry {
                global_kv_heads: 2,
                ..GEMMA_EMBEDDING2
            },
            DType::F32,
            "global_kv_heads",
        ),
        (
            Geometry {
                window: 512,
                ..GEMMA_EMBEDDING2
            },
            DType::F32,
            "window",
        ),
        (
            Geometry {
                local_per_global: 4,
                ..GEMMA_EMBEDDING2
            },
            DType::F32,
            "local_per_global",
        ),
        (GEMMA_EMBEDDING2, DType::F16, "F16"),
    ];
    for (geometry, dtype, name) in cases {
        let error = validate_spec(geometry, dtype).expect_err(name);
        let text = format!("{error:?}");
        assert!(text.contains(name), "{name} missing from {text}");
    }

    let malformed = Geometry {
        layers: 23,
        ..GEMMA_EMBEDDING2
    };
    let error = malformed.check().expect_err("schedule");
    assert!(format!("{error:?}").contains("schedule"));
}

#[test]
fn non_causal_window_mask_has_exact_block_boundaries() {
    for (window, boundary) in [(256_usize, 255_usize), (512, 511), (1024, 1023)] {
        assert!(
            attends(window, false, boundary, boundary - 1),
            "past key inside window {window}"
        );
        assert!(
            attends(window, false, boundary - 1, boundary),
            "future key inside window {window} must be visible"
        );
        assert!(
            !attends(window, false, boundary + 1, boundary),
            "cross-block key must be hidden by window {window}"
        );
        assert!(
            attends(window, true, boundary + 1, boundary),
            "global layer sees past key"
        );
        assert!(
            attends(window, true, boundary, boundary + 1),
            "global layer sees future key"
        );
    }
}

#[test]
fn every_layer_matches_reference_at_window_boundaries() {
    for (window, tokens) in [(256_usize, 257_usize), (512, 513), (1024, 1025)] {
        let geometry = reduced_geometry(window);
        assert_ne!(geometry.q_heads, geometry.local_kv_heads);
        let input = fixture_input(tokens, geometry.width);
        let valid: Vec<bool> = (0..tokens)
            .map(|token| token != tokens / 2 && token != tokens - 1)
            .collect();
        let got = encode(&input, &valid, geometry, DType::Bf16).expect("encode");
        let expected = reference_states(&input, &valid, geometry);
        assert_eq!(got.len(), geometry.layers);
        for (layer, (states, reference)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(states.len(), input.len(), "token count at layer {layer}");
            assert_close(&format!("layer {layer} window {window}"), states, reference);
        }
    }
}

#[test]
fn unequal_q_kv_heads_match_reference_gqa_grouping() {
    let geometry = reduced_geometry(8);
    assert_eq!(geometry.q_heads, 4);
    assert_eq!(geometry.local_kv_heads, 2);
    assert_eq!(geometry.global_kv_heads, 1);
    let input = fixture_input(12, geometry.width);
    let valid = vec![true; 12];
    let got = encode(&input, &valid, geometry, DType::F32).expect("encode");
    let expected = reference_states(&input, &valid, geometry);
    for (layer, (states, reference)) in got.iter().zip(&expected).enumerate() {
        assert_close(&format!("gqa layer {layer}"), states, reference);
    }
}

#[test]
fn pooling_padding_projection_norm_and_mrl_prefixes_match_reference() {
    let geometry = reduced_geometry(8);
    let valid = [true, false, true, true, false, true];
    let input = fixture_input(valid.len(), geometry.width);
    let states = encode(&input, &valid, geometry, DType::F32)
        .expect("encode")
        .pop()
        .expect("final state");
    let projection = synthetic_projection(geometry.width).expect("projection");
    let embedding = embed_head(&states, &valid, &projection, geometry).expect("head");
    let expected_native = reference_embedding(&states, &valid, &projection, geometry);

    assert_eq!(embedding.dims, MRL_DIMS);
    assert_eq!(embedding.native().len(), PROJECTED_WIDTH);
    assert_close("native 768", embedding.native(), &expected_native);
    for (index, &dim) in MRL_DIMS.iter().enumerate() {
        let prefix = &embedding.prefixes[index];
        assert_eq!(prefix.len(), dim);
        let mut expected = expected_native[..dim].to_vec();
        let norm = expected
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        for value in &mut expected {
            *value /= norm;
        }
        assert_close(&format!("MRL {dim}"), prefix, &expected);
        let unit = prefix.iter().map(|value| value * value).sum::<f32>();
        assert!((unit - 1.0).abs() < 1e-4, "MRL {dim} norm {unit}");
        assert!(prefix.iter().all(|value| value.is_finite()));
    }

    let mut noisy = states.clone();
    for token in [1_usize, 4] {
        for dim in 0..geometry.width {
            noisy[token * geometry.width + dim] = 1e6;
        }
    }
    let excluded = embed_head(&noisy, &valid, &projection, geometry).expect("head");
    assert_close("padding excluded", excluded.native(), embedding.native());
}

#[test]
fn zero_vector_uses_first_basis_without_nan() {
    let geometry = reduced_geometry(8);
    let projection = synthetic_projection(geometry.width).expect("projection");
    let zeros = vec![0.0_f32; 3 * geometry.width];
    let embedding = embed_head(&zeros, &[true, true, true], &projection, geometry).expect("head");
    for (index, &dim) in MRL_DIMS.iter().enumerate() {
        let prefix = &embedding.prefixes[index];
        assert_eq!(prefix.len(), dim);
        assert!((prefix[0] - 1.0).abs() <= EPS, "prefix[0] = {}", prefix[0]);
        assert!(prefix[1..].iter().all(|&value| value == 0.0));
        assert!(prefix.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn named_input_shape_and_dtype_refusals() {
    let geometry = reduced_geometry(8);
    let input = fixture_input(3, geometry.width);
    let valid = [true, true, true];

    let error = encode(&input[..8], &valid, geometry, DType::F32).expect_err("input length");
    assert!(format!("{error:?}").contains("input length"));
    let error = encode(&input, &valid, geometry, DType::F16).expect_err("F16");
    assert!(format!("{error:?}").contains("F16"));
    let mut nonfinite = input.clone();
    nonfinite[0] = f32::NAN;
    let error = encode(&nonfinite, &valid, geometry, DType::F32).expect_err("finite");
    assert!(format!("{error:?}").contains("finite"));
    let error = embed_head(&input, &valid, &[], geometry).expect_err("projection");
    assert!(format!("{error:?}").contains("matmul weights"));
}
