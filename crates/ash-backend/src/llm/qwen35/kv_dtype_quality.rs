//! Synthetic KV-dtype quality evidence for the Qwen3.5 dense decode path.
//!
//! One tiny synthetic model decodes the same token sequence with f32, f16 and
//! Q8_0 KV storage. Hidden rows and logits are compared against the f32 run and
//! the measured deviations plus KV bytes are printed.
//!
//! This is synthetic-weight evidence only: no real checkpoint is available
//! here, so long-context perplexity and task-quality gates remain unmeasured.
//! f16 parity against f32 says nothing about Q8_0 quality; Q8_0 gets its own,
//! separately reported bound and is never asserted to match f16.

use super::*;

const TOKENS: [u32; 7] = [1, 2, 3, 4, 5, 6, 7];

fn geometry() -> Qwen35Geometry {
    Qwen35Geometry {
        // head_dim is one Q8_0 block so Q8_0 storage is smaller than f16/f32.
        hidden: 64,
        heads: 2,
        kv_heads: 1,
        head_dim: 32,
        rotary_dim: 8,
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

fn gdn_weights(geometry: &Qwen35Geometry) -> Qwen35GdnWeights {
    let dims = GdnDims::from_geometry(geometry);
    let channels = 3 * dims.key_width().expect("key width");
    let value = dims.value_width().expect("value width");
    Qwen35GdnWeights {
        qkv: ProjectionWeight::from(values(geometry.hidden * channels, 1)),
        conv: values(channels * geometry.gdn_kernel, 2),
        conv_bias: values(channels, 7),
        gate: ProjectionWeight::from(values(geometry.hidden * value, 3)),
        beta: ProjectionWeight::from(values(geometry.hidden * value, 4)),
        alpha: ProjectionWeight::from(values(geometry.hidden * value, 5)),
        a: vec![-1.0; dims.value_heads],
        dt: values(dims.value_heads, 8),
        out: ProjectionWeight::from(values(value * geometry.hidden, 6)),
        norm: Vec::new(),
    }
}

fn attention_weights(geometry: &Qwen35Geometry) -> Qwen35AttentionWeights {
    let hidden = geometry.hidden;
    let q_width = geometry.q_width();
    let kv_width = geometry.kv_width();
    Qwen35AttentionWeights {
        qkv: ProjectionWeight::from(values(hidden * (q_width + 2 * kv_width), 7)),
        gate: ProjectionWeight::from(values(hidden * q_width, 8)),
        q_norm: values(geometry.head_dim, 9),
        k_norm: values(geometry.head_dim, 10),
        out: ProjectionWeight::from(values(q_width * hidden, 11)),
    }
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
            gate_up: ProjectionWeight::from(values(hidden * 2 * ffn, 40 + index)),
            down: ProjectionWeight::from(values(ffn * hidden, 50 + index)),
        };
        if index == 3 {
            layer.attention = Some(attention_weights(&geometry));
        } else {
            layer.gdn = Some(gdn_weights(&geometry));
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

struct Run {
    hidden: Vec<f32>,
    logits: Vec<f32>,
    kv_bytes: u64,
}

fn run(dtype: Qwen35KvDtype) -> Run {
    let geometry = geometry();
    let weights = dense_weights();
    let cancel = RequestCancel::new();
    let mut state = Qwen35DenseState::new_with_kv_dtype(&geometry, &weights, dtype).expect("state");
    let mut hidden = Vec::new();
    for token in TOKENS {
        hidden.extend(
            state
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode token"),
        );
    }
    let logits = project_logits(&hidden, &geometry, &weights).expect("logits");
    Run {
        hidden,
        logits,
        kv_bytes: state.kv_bytes().expect("kv bytes"),
    }
}

/// Relative L2 error and maximum absolute error against `reference`.
fn deviation(actual: &[f32], reference: &[f32]) -> (f64, f64) {
    assert_eq!(actual.len(), reference.len());
    let mut squared_error = 0.0_f64;
    let mut squared_reference = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for (&actual, &reference) in actual.iter().zip(reference) {
        let delta = f64::from(actual) - f64::from(reference);
        squared_error += delta * delta;
        squared_reference += f64::from(reference) * f64::from(reference);
        max_abs = max_abs.max(delta.abs());
    }
    ((squared_error / squared_reference).sqrt(), max_abs)
}

fn max_abs(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|value| f64::from(value.abs()))
        .fold(0.0, f64::max)
}

#[test]
fn qwen35_kv_dtype_decode_quality_and_bytes() {
    let f32_run = run(Qwen35KvDtype::F32);
    let f16_run = run(Qwen35KvDtype::F16);
    let q8_run = run(Qwen35KvDtype::Q8_0);

    let (f16_hidden_l2, f16_hidden_max) = deviation(&f16_run.hidden, &f32_run.hidden);
    let (f16_logits_l2, f16_logits_max) = deviation(&f16_run.logits, &f32_run.logits);
    let (q8_hidden_l2, q8_hidden_max) = deviation(&q8_run.hidden, &f32_run.hidden);
    let (q8_logits_l2, q8_logits_max) = deviation(&q8_run.logits, &f32_run.logits);
    let hidden_scale = max_abs(&f32_run.hidden);
    let logits_scale = max_abs(&f32_run.logits);

    println!(
        "KV dtype decode quality (synthetic weights, {} tokens)",
        TOKENS.len()
    );
    println!(
        "  f32 scale: hidden max |x| = {hidden_scale:.6e}, logits max |x| = {logits_scale:.6e}"
    );
    println!("  f16  hidden rel L2 = {f16_hidden_l2:.6e}, max abs = {f16_hidden_max:.6e}");
    println!("  f16  logits rel L2 = {f16_logits_l2:.6e}, max abs = {f16_logits_max:.6e}");
    println!("  q8_0 hidden rel L2 = {q8_hidden_l2:.6e}, max abs = {q8_hidden_max:.6e}");
    println!("  q8_0 logits rel L2 = {q8_logits_l2:.6e}, max abs = {q8_logits_max:.6e}");
    println!(
        "  KV bytes: f32 = {}, f16 = {}, q8_0 = {}",
        f32_run.kv_bytes, f16_run.kv_bytes, q8_run.kv_bytes
    );

    // f16 is the tight reference: IEEE half rounding only, so it must stay
    // within 1% relative L2 and 2% of the f32 scale per element.
    assert!(
        f16_hidden_l2 <= 1e-2,
        "f16 hidden relative L2 {f16_hidden_l2} exceeds 1e-2"
    );
    assert!(
        f16_logits_l2 <= 1e-2,
        "f16 logits relative L2 {f16_logits_l2} exceeds 1e-2"
    );
    assert!(
        f16_hidden_max <= 2e-2 * hidden_scale,
        "f16 hidden max abs {f16_hidden_max} exceeds 2e-2 of scale {hidden_scale}"
    );
    assert!(
        f16_logits_max <= 2e-2 * logits_scale,
        "f16 logits max abs {f16_logits_max} exceeds 2e-2 of scale {logits_scale}"
    );

    // Q8_0 is reported separately with a looser bound; it is not f16 quality.
    assert!(
        q8_hidden_l2 <= 0.05,
        "q8_0 hidden relative L2 {q8_hidden_l2} exceeds 5e-2"
    );
    assert!(
        q8_logits_l2 <= 0.05,
        "q8_0 logits relative L2 {q8_logits_l2} exceeds 5e-2"
    );

    assert!(
        f32_run.kv_bytes > f16_run.kv_bytes && f16_run.kv_bytes > q8_run.kv_bytes,
        "KV bytes must decrease f32 > f16 > q8_0, got {} / {} / {}",
        f32_run.kv_bytes,
        f16_run.kv_bytes,
        q8_run.kv_bytes
    );

    assert_eq!(
        f16_run.kv_bytes * 2,
        f32_run.kv_bytes,
        "f16 KV storage must be exactly half of f32 for the same shape"
    );
}

#[test]
fn qwen35_kv_dtype_widths_are_explicit_and_refuse_unknown() {
    assert_eq!(
        Qwen35KvDtype::default(),
        Qwen35KvDtype::F32,
        "f16 KV storage is opt-in; f32 stays the default"
    );
    for dtype in [Qwen35KvDtype::F32, Qwen35KvDtype::F16, Qwen35KvDtype::Q8_0] {
        assert_eq!(
            Qwen35KvDtype::from_element_bytes(dtype.element_bytes()).expect("known width"),
            dtype
        );
    }
    for width in [1, 3, 5, 8, usize::MAX] {
        assert!(
            Qwen35KvDtype::from_element_bytes(width).is_err(),
            "unsupported width {width} must be refused, never defaulted"
        );
    }
}
