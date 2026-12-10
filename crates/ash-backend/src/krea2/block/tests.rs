// ponytail: synthetic fixtures use exact f32/f64 reference casts and long tests.
#![allow(
    clippy::too_many_lines,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::chunks_exact_to_as_chunks
)]

use super::*;

fn spec() -> Krea2BlockSpec {
    Krea2BlockSpec {
        height: 4,
        width: 4,
    }
}

fn initial_pixel(token: usize) -> usize {
    (token / 2) * 2 * spec().width + (token % 2) * 2
}

fn weights() -> Krea2BlockWeights {
    let mut weights = Krea2BlockWeights {
        patch_embed: vec![0.0; WIDTH * PATCH_INNER],
        patch_bias: vec![0.0; WIDTH],
        ada: vec![0.0; WIDTH * ADA_COLS],
        center_gain: vec![1.0; WIDTH],
        qkv: vec![0.0; WIDTH * QKV_COLS],
        qk_gain: vec![1.0; HEAD_DIM],
        out: vec![0.0; WIDTH * WIDTH],
        ffn: vec![0.0; WIDTH * 2 * FFN_WIDTH],
        ffn_down: vec![0.0; FFN_WIDTH * WIDTH],
        head: vec![0.0; WIDTH * LATENT_CHANNELS],
    };
    // sigma = 0 has cond[0] = 1, so these rows make both residual gates 1.
    weights.ada[3 * WIDTH] = 1.0;
    weights.ada[6 * WIDTH] = 1.0;
    weights
}

fn latent() -> Vec<f32> {
    (0..spec().latent_len().unwrap())
        .map(|index| (index as f32 - 8.0) / 16.0)
        .collect()
}

#[test]
fn krea2_synthetic_zero_weights_leave_latents_unchanged() {
    let mut empty = weights();
    empty.ada.fill(0.0);
    empty.center_gain.fill(0.0);
    empty.qk_gain.fill(0.0);
    let input = latent();
    let velocity = krea2_velocity(&input, 0.5, spec(), &empty).unwrap();
    assert!(velocity.iter().all(|value| *value == 0.0));
    let stepped = crate::dit::flow::euler_step(&input, &velocity, 0.5, 0.0).unwrap();
    assert_eq!(stepped, input);
}

#[test]
fn krea2_synthetic_zero_qk_gives_uniform_attention() {
    let mut weights = weights();
    // Keep the residual gate at 1; sigmoid(0) leaves the attention path at 0.5.
    weights.patch_embed[0] = 1.0; // x[token, 0] = latent[token pixel 0, ch 0]
    weights.qkv[(Q_HEADS + KV_HEADS) * HEAD_DIM] = 1.0; // v head 0 dim 0
    weights.out[0] = 1.0;
    weights.head[0] = 1.0;
    let input = latent();
    let velocity = krea2_velocity(&input, 0.0, spec(), &weights).unwrap();

    let tokens = spec().tokens().unwrap();
    let contribution = |token: usize| velocity[initial_pixel(token)] - input[initial_pixel(token)];
    let first = contribution(0);
    assert!(first != 0.0, "zero Q/K must still pass a non-zero V");
    for token in 1..tokens {
        assert!((contribution(token) - first).abs() < 1e-5, "token {token}");
    }
}

#[test]
fn krea2_synthetic_shape_and_value_failures_are_named() {
    let input = latent();
    let mut short = input.clone();
    short.pop();
    let mut bad_qkv = weights();
    bad_qkv.qkv.pop();
    let mut bad_ada = weights();
    bad_ada.ada.pop();
    let mut bad_gain = weights();
    bad_gain.qk_gain.clear();
    let cases = [
        ("latent", short, 0.0, weights()),
        ("sigma", input.clone(), f32::NAN, weights()),
        ("qkv", input.clone(), 0.0, bad_qkv),
        ("ada", input.clone(), 0.0, bad_ada),
        ("qk_gain", input.clone(), 0.0, bad_gain),
    ];
    for (field, values, sigma, bad) in cases {
        let error = krea2_velocity(&values, sigma, spec(), &bad)
            .unwrap_err()
            .to_string();
        assert!(error.contains(field), "{error}");
    }
    let mut grid = spec();
    grid.width = 3;
    let error = krea2_velocity(&input, 0.0, grid, &weights())
        .unwrap_err()
        .to_string();
    assert!(error.contains("grid"), "{error}");
}

#[test]
fn krea2_synthetic_block_matches_independent_cpu_reference() {
    let mut weights = weights();
    weights.patch_embed[0] = 0.8;
    weights.patch_embed[WIDTH + 1] = -0.4;
    weights.ada[WIDTH] = 0.1; // non-zero attn scale from sigma = 0
    weights.qkv[0] = 0.5; // q head 0 dim 0
    weights.qkv[64] = 0.3; // k head 0 dim 0
    weights.qkv[96] = 0.7; // v head 0 dim 0
    weights.out[0] = 0.9;
    weights.ffn[0] = 0.2;
    weights.ffn[FFN_WIDTH] = 0.3;
    weights.ffn_down[0] = 0.4;
    weights.head[0] = 0.6;
    let input = latent();
    let got = krea2_velocity(&input, 0.0, spec(), &weights).unwrap();

    // Independent reference: plain f64 loops over the stated equations.
    let tokens = 4_usize;
    let mut flat = vec![0.0_f64; tokens * PATCH_INNER];
    for token in 0..tokens {
        let (row, col) = (token / 2, token % 2);
        for channel in 0..LATENT_CHANNELS {
            for dy in 0..PATCH {
                for dx in 0..PATCH {
                    flat[token * PATCH_INNER + channel * 4 + dy * 2 + dx] =
                        input[channel * spec().height * spec().width
                            + (row * 2 + dy) * spec().width
                            + col * 2
                            + dx] as f64;
                }
            }
        }
    }
    let multiply = |lhs: &[f64], rhs: &[f64], rows: usize, inner: usize, outer: usize| {
        let mut result = vec![0.0_f64; rows * outer];
        for row in 0..rows {
            for col in 0..outer {
                for k in 0..inner {
                    result[row * outer + col] += lhs[row * inner + k] * rhs[k * outer + col];
                }
            }
        }
        result
    };
    let embed: Vec<f64> = weights
        .patch_embed
        .iter()
        .map(|value| *value as f64)
        .collect();
    let mut x = multiply(&flat, &embed, tokens, PATCH_INNER, WIDTH);
    for row in 0..tokens {
        for col in 0..WIDTH {
            x[row * WIDTH + col] += weights.patch_bias[col] as f64;
        }
    }
    let norm_rows = |values: &[f64]| {
        let mut normalized = vec![0.0_f64; values.len()];
        for (row, dst) in normalized.chunks_exact_mut(WIDTH).enumerate() {
            let mean_sq: f64 = values[row * WIDTH..(row + 1) * WIDTH]
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                / WIDTH as f64;
            let inv = 1.0 / (mean_sq + RMS_EPS as f64).sqrt();
            let centred: Vec<f64> = values[row * WIDTH..(row + 1) * WIDTH]
                .iter()
                .map(|value| value * inv)
                .collect();
            let mean = centred.iter().sum::<f64>() / WIDTH as f64;
            for (column, target) in dst.iter_mut().enumerate() {
                *target = (centred[column] - mean) * weights.center_gain[column] as f64;
            }
        }
        normalized
    };
    let norm = norm_rows(&x);
    let cond = (0..2 * WIDTH)
        .map(|i| if i < WIDTH { 1.0_f64 } else { 0.0 })
        .collect::<Vec<_>>();
    let ada_doc: Vec<f64> = weights.ada.iter().map(|value| *value as f64).collect();
    let ada = multiply(&cond, &ada_doc, 1, WIDTH, ADA_COLS);
    let modulated: Vec<f64> = norm
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let col = i % WIDTH;
            value * (1.0 + ada[WIDTH + col]) + ada[col]
        })
        .collect();
    let qkv_doc: Vec<f64> = weights.qkv.iter().map(|value| *value as f64).collect();
    let qkv = multiply(&modulated, &qkv_doc, tokens, WIDTH, QKV_COLS);
    let per = tokens * WIDTH;
    let kv_len = tokens * KV_HEADS * HEAD_DIM;
    // Per-token `[Q | K | V]` rows: gather the planar blocks (mirrors the
    // production layout contract, written independently here).
    let kv_per = KV_HEADS * HEAD_DIM;
    let mut q = vec![0.0_f64; per];
    let mut k = vec![0.0_f64; kv_len];
    let mut v = vec![0.0_f64; kv_len];
    for token in 0..tokens {
        let row = token * QKV_COLS;
        q[token * WIDTH..(token + 1) * WIDTH].copy_from_slice(&qkv[row..row + WIDTH]);
        k[token * kv_per..(token + 1) * kv_per]
            .copy_from_slice(&qkv[row + WIDTH..row + WIDTH + kv_per]);
        v[token * kv_per..(token + 1) * kv_per]
            .copy_from_slice(&qkv[row + WIDTH + kv_per..row + QKV_COLS]);
    }
    let norm_heads = |values: &[f64], heads: usize| {
        let mut result = vec![0.0_f64; values.len()];
        for row in 0..tokens {
            for head in 0..heads {
                let base = row * heads * HEAD_DIM + head * HEAD_DIM;
                let sum: f64 = (0..HEAD_DIM)
                    .map(|dim| values[base + dim] * values[base + dim])
                    .sum();
                let inv = 1.0 / (sum / HEAD_DIM as f64 + RMS_EPS as f64).sqrt();
                for dim in 0..HEAD_DIM {
                    result[base + dim] = values[base + dim] * inv * weights.qk_gain[dim] as f64;
                }
            }
        }
        result
    };
    let qn = norm_heads(&q, Q_HEADS);
    let kn = norm_heads(&k, KV_HEADS);
    let mut attended = vec![0.0_f64; per];
    for row in 0..tokens {
        for head in 0..Q_HEADS {
            let kv = head * KV_HEADS / Q_HEADS;
            let mut scores = vec![0.0_f64; tokens];
            for (column, score) in scores.iter_mut().enumerate() {
                let dot: f64 = (0..HEAD_DIM)
                    .map(|dim| {
                        qn[row * WIDTH + head * HEAD_DIM + dim]
                            * kn[column * KV_HEADS * HEAD_DIM + kv * HEAD_DIM + dim]
                    })
                    .sum();
                *score = dot / (HEAD_DIM as f64).sqrt();
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|score| (score - max).exp()).collect();
            let total: f64 = exps.iter().sum();
            for dim in 0..HEAD_DIM {
                let value: f64 = (0..tokens)
                    .map(|column| {
                        exps[column] / total * v[column * KV_HEADS * HEAD_DIM + kv * HEAD_DIM + dim]
                    })
                    .sum();
                attended[row * WIDTH + head * HEAD_DIM + dim] = value;
            }
        }
    }
    let gated: Vec<f64> = attended
        .iter()
        .enumerate()
        .map(|(i, value)| value / (1.0 + (-ada[2 * WIDTH + i % WIDTH]).exp()))
        .collect();
    let out_doc: Vec<f64> = weights.out.iter().map(|value| *value as f64).collect();
    let projected = multiply(&gated, &out_doc, tokens, WIDTH, WIDTH);
    let after_attn: Vec<f64> = projected
        .iter()
        .enumerate()
        .map(|(i, value)| x[i] + value * ada[3 * WIDTH + i % WIDTH])
        .collect();
    let ffn_norm = norm_rows(&after_attn);
    let ffn_in: Vec<f64> = ffn_norm
        .iter()
        .enumerate()
        .map(|(i, value)| value * (1.0 + ada[5 * WIDTH + i % WIDTH]) + ada[4 * WIDTH + i % WIDTH])
        .collect();
    let ffn_doc: Vec<f64> = weights.ffn.iter().map(|value| *value as f64).collect();
    let ffn_proj = multiply(&ffn_in, &ffn_doc, tokens, WIDTH, 2 * FFN_WIDTH);
    let mut activated = vec![0.0_f64; tokens * FFN_WIDTH];
    for token in 0..tokens {
        for dim in 0..FFN_WIDTH {
            let gate = ffn_proj[token * 2 * FFN_WIDTH + dim];
            activated[token * FFN_WIDTH + dim] =
                gate / (1.0 + (-gate).exp()) * ffn_proj[token * 2 * FFN_WIDTH + FFN_WIDTH + dim];
        }
    }
    let down_doc: Vec<f64> = weights.ffn_down.iter().map(|value| *value as f64).collect();
    let down = multiply(&activated, &down_doc, tokens, FFN_WIDTH, WIDTH);
    let final_x: Vec<f64> = down
        .iter()
        .enumerate()
        .map(|(i, value)| after_attn[i] + value * ada[6 * WIDTH + i % WIDTH])
        .collect();
    let head_doc: Vec<f64> = weights.head.iter().map(|value| *value as f64).collect();
    let velocity_head = multiply(&final_x, &head_doc, tokens, WIDTH, LATENT_CHANNELS);
    for token in 0..tokens {
        let (row, col) = (token / 2, token % 2);
        let channels = &velocity_head[token * LATENT_CHANNELS..(token + 1) * LATENT_CHANNELS];
        for channel in 0..LATENT_CHANNELS {
            for dy in 0..PATCH {
                for dx in 0..PATCH {
                    let spatial = (row * 2 + dy) * spec().width + col * 2 + dx;
                    let want = channels[channel] as f32;
                    let value = got[channel * spec().height * spec().width + spatial];
                    assert!(
                        (value - want).abs() < 1e-4,
                        "token {token} pixel ({dy},{dx}) channel {channel}: {value} vs {want}"
                    );
                }
            }
        }
    }
}
