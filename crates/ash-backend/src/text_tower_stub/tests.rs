use super::*;

fn identity(size: usize) -> Vec<f32> {
    let mut values = vec![0.0; size * size];
    for index in 0..size {
        values[index * size + index] = 1.0;
    }
    values
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-5,
            "index {index}: actual {actual}, expected {expected}"
        );
    }
}

struct T5Fixture {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    w1: Vec<f32>,
    w2: Vec<f32>,
    norm1_gamma: Vec<f32>,
    norm1_beta: Vec<f32>,
    norm2_gamma: Vec<f32>,
    norm2_beta: Vec<f32>,
    bv: Vec<f32>,
    bo: Vec<f32>,
    b2: Vec<f32>,
}

impl T5Fixture {
    fn new() -> Self {
        let zero = vec![0.0; 4];
        let one = vec![1.0; 2];
        let zero_norm = vec![0.0; 2];
        Self {
            wq: zero.clone(),
            wk: zero.clone(),
            wv: zero,
            wo: identity(2),
            w1: identity(2),
            w2: identity(2),
            norm1_gamma: one.clone(),
            norm1_beta: zero_norm.clone(),
            norm2_gamma: zero_norm,
            norm2_beta: one,
            bv: vec![2.0, 4.0],
            bo: vec![0.5, -0.5],
            b2: vec![0.25, -0.25],
        }
    }

    fn weights(&self) -> TransformerWeights<'_> {
        TransformerWeights {
            wq: &self.wq,
            wk: &self.wk,
            wv: &self.wv,
            wo: &self.wo,
            w1: &self.w1,
            w2: &self.w2,
            norm1_gamma: &self.norm1_gamma,
            norm1_beta: &self.norm1_beta,
            norm2_gamma: &self.norm2_gamma,
            norm2_beta: &self.norm2_beta,
            eps: 1e-5,
        }
    }

    fn bias(&self) -> TransformerBias<'_> {
        TransformerBias {
            bv: Some(&self.bv),
            bo: Some(&self.bo),
            b2: Some(&self.b2),
            ..TransformerBias::default()
        }
    }
}

#[test]
fn t5_block_matches_hand_computed_residual_and_new_gelu() {
    let fixture = T5Fixture::new();
    let output = run_t5_block(
        &[1.0, 2.0],
        &fixture.weights(),
        &fixture.bias(),
        T5BlockShape {
            tokens: 1,
            dim: 2,
            ffn_dim: 2,
            heads: 1,
        },
        None,
        &[7.0],
    )
    .expect("T5 block");
    // Attention yields [2.5, 3.5], residual [3.5, 5.5], norm2 [1, 1],
    // NewGELU(1) = 0.841192, then the contraction bias is applied.
    assert_close(&output, &[4.591_192, 6.091_192]);
}

#[test]
fn t5_relative_bias_is_applied_per_head() {
    let shape = AttentionShape {
        seq_q: 2,
        seq_k: 2,
        head_dim: 1,
        value_dim: 1,
        heads: 2,
    };
    let output = attention(
        &[0.0; 4],
        &[0.0, 1.0, 0.0, 1.0],
        &[2.0, 10.0, 4.0, 20.0],
        shape,
        None,
        Some(&[0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 100.0, 0.0]),
    )
    .expect("attention");
    assert_close(&output, &[3.0, 10.0, 3.0, 10.0]);
}

#[test]
fn qwen3_vl_block_matches_rms_gqa_residual_and_swiglu() {
    let zero = vec![0.0; 16];
    let one4 = vec![1.0; 4];
    let one2 = vec![1.0; 2];
    let mut gate_up = vec![0.0; 32];
    for index in 0..4 {
        gate_up[index * 8 + index] = 1.0;
        gate_up[index * 8 + 4 + index] = 1.0;
    }
    let down = identity(4);
    let value_projection = identity(4);
    let weights = Qwen3VlBlockWeights {
        wq: &zero,
        wk: &zero[..8],
        wv: &value_projection[..8],
        wo: &identity(4),
        q_norm: &one2,
        k_norm: &one2,
        input_norm: &one4,
        post_norm: &one4,
        gate_up: &gate_up,
        down: &down,
    };
    let shape = Qwen3VlBlockShape {
        tokens: 1,
        dim: 4,
        ffn_dim: 4,
        heads: 2,
        kv_heads: 1,
        head_dim: 2,
        rotary_dim: 2,
        mrope_section: [1, 0, 0],
        rope_theta: 10_000.0,
        eps: 1e-6,
    };
    let output = run_qwen3_vl_block(&[1.0; 4], &weights, shape, &[[0, 0, 0]], &[0.0])
        .expect("Qwen3-VL block");
    // Identity V/O doubles the input. RMSNorm gives ~1, and
    // silu(1) * 1 = 0.731059 is added to every output channel.
    assert_close(&output, &[2.731_059; 4]);
}

#[test]
fn qwen3_vl_mrope_and_grouped_kv_follow_explicit_layouts() {
    let shape = Qwen3VlBlockShape {
        tokens: 1,
        dim: 16,
        ffn_dim: 2,
        heads: 2,
        kv_heads: 1,
        head_dim: 8,
        rotary_dim: 8,
        mrope_section: [2, 2, 0],
        rope_theta: 1.0,
        eps: 1e-6,
    };
    let rotated = mrope(
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ],
        shape,
        &[[1, 1, 0]],
    )
    .expect("mRoPE");
    assert_close(
        &rotated,
        &[
            -3.667_052_6,
            -3.968_221_3,
            -4.269_39,
            -4.570_558_7,
            3.542_982_5,
            4.924_755_8,
            6.306_529,
            7.688_302_4,
            -6.076_402,
            -6.377_570_7,
            -6.678_739_4,
            -6.979_908,
            14.597_169,
            15.978_942,
            17.360_716,
            18.742_489,
        ],
    );
    let (keys, values) = repeat_kv(&[1.0, 2.0], &[3.0, 4.0], 1, 4, 1, 2).expect("grouped KV");
    assert_eq!(keys, [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    assert_eq!(values, [3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0]);
}

#[test]
fn malformed_geometry_weights_masks_and_non_finite_values_are_refused() {
    assert!(
        T5BlockShape {
            tokens: 1,
            dim: 3,
            ffn_dim: 2,
            heads: 2,
        }
        .validate()
        .is_err()
    );
    let fixture = T5Fixture::new();
    let t5_shape = T5BlockShape {
        tokens: 1,
        dim: 2,
        ffn_dim: 2,
        heads: 1,
    };
    assert!(
        run_t5_block(
            &[1.0],
            &fixture.weights(),
            &fixture.bias(),
            t5_shape,
            None,
            &[0.0],
        )
        .is_err()
    );
    assert!(
        run_t5_block(
            &[1.0, 2.0],
            &fixture.weights(),
            &fixture.bias(),
            t5_shape,
            Some(&[0.0; 2]),
            &[0.0],
        )
        .is_err()
    );
    assert!(
        run_t5_block(
            &[1.0, 2.0],
            &fixture.weights(),
            &fixture.bias(),
            t5_shape,
            Some(&[f32::NAN]),
            &[0.0],
        )
        .is_err()
    );

    let qwen_shape = Qwen3VlBlockShape {
        tokens: 1,
        dim: 4,
        ffn_dim: 2,
        heads: 2,
        kv_heads: 1,
        head_dim: 2,
        rotary_dim: 2,
        mrope_section: [1, 0, 0],
        rope_theta: 10_000.0,
        eps: 1e-6,
    };
    let mut bad_shape = qwen_shape;
    bad_shape.kv_heads = 3;
    assert!(bad_shape.validate().is_err());
    let mut bad_shape = qwen_shape;
    bad_shape.mrope_section = [0, 0, 0];
    assert!(bad_shape.validate().is_err());
    assert!(qwen_shape.validate().is_ok());

    let attention_shape = qwen_shape.validate().expect("attention shape");
    assert!(
        attention(
            &[0.0; 4],
            &[0.0; 4],
            &[0.0; 4],
            attention_shape,
            Some(&[f32::NEG_INFINITY]),
            None,
        )
        .is_err()
    );
    assert!(
        attention(
            &[0.0; 4],
            &[0.0; 4],
            &[0.0; 4],
            attention_shape,
            Some(&[f32::INFINITY]),
            None,
        )
        .is_err()
    );
}
