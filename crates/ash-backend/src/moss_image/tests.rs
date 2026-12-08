use super::*;
use crate::dit::block::{DitBlockWeights, attention_rows};
use crate::model::decoder_ops::swiglu;

const TOL: f32 = 1e-4;

fn spec() -> MossTinyConfig {
    MossTinyConfig {
        width: 64,
        heads: 4,
        head_dim: 16,
        ffn_width: 128,
        freq_dim: 16,
        height: 2,
        width_sites: 2,
        latent_channels: 4,
    }
}

fn vec_of(len: usize, value: f32) -> Vec<f32> {
    vec![value; len]
}

fn text_weights() -> MossTextWeights {
    MossTextWeights {
        qkv: vec_of(64 * 192, 0.01),
        out: vec_of(64 * 64, 0.01),
        ffn: vec_of(64 * 256, 0.01),
        ffn_down: vec_of(128 * 64, 0.01),
    }
}

fn weights() -> MossTinyWeights {
    MossTinyWeights {
        time0: vec_of(16 * 64, 0.02),
        time2: vec_of(64 * 64, 0.02),
        head: vec_of(64 * 128, 0.01),
        text: [text_weights(), text_weights()],
        block: DitBlockWeights {
            ada: vec_of(64 * 384, 0.01),
            qkv: vec_of(64 * 192, 0.02),
            qk_gain: vec_of(16, 1.0),
            out: vec_of(64 * 64, 0.02),
            ffn: vec_of(64 * 256, 0.01),
            ffn_down: vec_of(128 * 64, 0.01),
        },
        final_linear: vec_of(64 * 4, 0.01),
    }
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!((got - want).abs() <= TOL, "element {i}: {got} != {want}");
    }
}

#[test]
fn moss_single_block_finite_skip_and_zero_velocity() {
    let cfg = spec();
    let w = weights();
    let image = vec_of(4 * 64, 0.5);
    let text = vec_of(3 * 64, -0.25);
    let full = single_block(&image, &text, 0.7, &[], &cfg, &w).expect("full block");
    assert!(full.iter().all(|value| value.is_finite()));
    let skipped = single_block(&image, &text, 0.7, &[0], &cfg, &w).expect("skip block");
    let features = time_features(0.7, cfg.freq_dim).expect("features");
    let mut hidden = vec![0.0; cfg.width];
    matmul_rows(&features, &w.time0, &mut hidden, 1, cfg.freq_dim, cfg.width).expect("time0");
    for value in &mut hidden {
        *value /= 1.0 + (-*value).exp();
    }
    let mut cond = vec![0.0; cfg.width];
    matmul_rows(&hidden, &w.time2, &mut cond, 1, cfg.width, cfg.width).expect("time2");
    let mut head_cond = vec![0.0; 2 * cfg.width];
    matmul_rows(&cond, &w.head, &mut head_cond, 1, cfg.width, 2 * cfg.width)
        .expect("head projection");
    let mut joined = image.clone();
    joined.extend_from_slice(&text);
    let head_only = final_head(&joined, &head_cond, 4, &cfg, &w.final_linear).expect("head only");
    assert_eq!(skipped, head_only);
    assert_ne!(full, skipped);
    let next = flow_step(&full, &vec_of(full.len(), 0.0), 1.0, 0.2).expect("zero velocity");
    assert_close(&next, &full);
}

#[test]
fn moss_production_skip_policy_is_negative_only_layer_22() {
    assert_eq!(negative_skip_layers(), vec![22]);
    assert_ne!(negative_skip_layers().len(), 0);
}

#[test]
fn moss_time_features_are_half_cos_sin() {
    let features = time_features(0.0, 16).expect("features");
    assert_eq!(features.len(), 16);
    assert!(
        features[..8]
            .iter()
            .all(|value| (*value - 1.0).abs() <= TOL)
    );
    assert!(features[8..].iter().all(|value| value.abs() <= TOL));
}

#[test]
fn moss_rope_4d_isolates_axes_and_situ_is_not_swiglu() {
    let cfg = spec();
    let q = vec_of(cfg.heads * cfg.head_dim, 1.0);
    let short = rope_4d(&q, &[[0.0, 1.0, 2.0, 3.0]], &mut [0.0; 1], 1, 4, 16);
    assert!(short.is_err()); // pre-dispatch output length validation
    let mut out = vec![0.0; q.len()];
    rope_4d(&q, &[[0.0, 1.0, 2.0, 3.0]], &mut out, 1, 4, 16).expect("rope");
    let mut shifted = vec![0.0; q.len()];
    rope_4d(&q, &[[0.0, 1.0, 5.0, 3.0]], &mut shifted, 1, 4, 16).expect("rope");
    assert_eq!(out[..8], shifted[..8]);
    assert_ne!(out[8..], shifted[8..]);
    let tiny = [2.0; 4];
    let mut tiny_out = [0.0; 4];
    rope_4d(&tiny, &[[1.0; 4]], &mut tiny_out, 1, 1, 4).expect("tiny rope");
    assert_close(&tiny_out, &tiny);
    let wide = [2.0; 12];
    let mut wide_out = [0.0; 12];
    rope_4d(&wide, &[[1.0; 4]], &mut wide_out, 1, 1, 12).expect("wide rope");
    for tail in [2, 5, 8, 11] {
        assert!((wide_out[tail] - 2.0).abs() <= TOL);
    }

    let pair = [0.4, 0.7, -0.2, 1.3];
    let mut got = vec![0.0; 2];
    situ(&pair, &mut got).expect("situ");
    let mut other = vec![0.0; 2];
    swiglu(&pair[..2], &pair[2..], &mut other).expect("swiglu");
    assert_ne!(got, other);
}

#[test]
fn moss_zero_qk_gives_uniform_attention() {
    let cfg = spec();
    let rows = 5;
    let q = vec![0.0; rows * cfg.heads * cfg.head_dim];
    let k = q.clone();
    let v = vec_of(rows * cfg.heads * cfg.head_dim, 2.0);
    let mut out = vec![0.0; v.len()];
    attention_rows(&q, &k, &v, None, &mut out, rows, cfg.heads, cfg.head_dim).expect("attention");
    assert!(out.iter().all(|value| (*value - 2.0).abs() <= TOL));
}

#[test]
fn moss_sigma_is_descending_and_rejects_bad_shift() {
    let start = moss_sigma(1.0, 5.0).expect("sigma");
    let end = moss_sigma(0.0, 5.0).expect("sigma");
    assert!((start - 1.0).abs() <= TOL);
    assert!(end.abs() <= TOL);
    assert!(moss_sigma(0.5, 5.0).expect("mid") < start);
    assert!(moss_sigma(0.5, 0.0).is_err());
}

#[test]
fn moss_malformed_geometry_fails_before_dispatch() {
    let mut bad = spec();
    bad.width = 63;
    assert!(bad.validate().is_err());
    let mut bad = spec();
    bad.head_dim = 12;
    assert!(bad.validate().is_err());
    let mut bad = spec();
    bad.freq_dim = 15;
    assert!(bad.validate().is_err());
    assert!(time_features(f32::NAN, 16).is_err());
    let mut w = weights();
    w.head.truncate(2);
    assert!(
        single_block(
            &vec_of(4 * 64, 0.5),
            &vec_of(3 * 64, 0.5),
            0.5,
            &[],
            &spec(),
            &w
        )
        .is_err()
    );
}

#[test]
fn moss_text_states_are_supplied_directly() {
    // The module has no encoder/VAE/checkpoint parameter or import; this
    // test pins that contract by exercising a complete tiny forward.
    let cfg = spec();
    let w = weights();
    let out = single_block(
        &vec_of(4 * cfg.width, 0.25),
        &vec_of(3 * cfg.width, -0.5),
        0.3,
        &[],
        &cfg,
        &w,
    )
    .expect("caller-supplied states");
    assert_eq!(out.len(), 4 * cfg.latent_channels);
    assert!(out.iter().all(|value| value.is_finite()));
}
