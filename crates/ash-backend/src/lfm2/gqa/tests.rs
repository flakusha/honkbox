// f64 reference uses small fixture dimensions and mathematical short names.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
use super::*;
use crate::lfm2::test_support::{assert_close, values};

fn to_f64(source: &[f32]) -> Vec<f64> {
    source.iter().map(|&value| f64::from(value)).collect()
}

/// One-row dense reference; deliberately separate from `math::matmul`.
fn mm(lhs: &[f64], rhs: &[f64], inner: usize, out: usize) -> Vec<f64> {
    let mut result = vec![0.0_f64; out];
    for column in 0..out {
        let mut sum = 0.0_f64;
        for index in 0..inner {
            sum += lhs[index] * rhs[column * inner + index];
        }
        result[column] = sum;
    }
    result
}

fn ref_norm(values: &[f64], heads: usize, hd: usize, gain: &[f32]) -> Vec<f64> {
    let mut out = vec![0.0_f64; values.len()];
    for head in 0..heads {
        let from = head * hd;
        let sum: f64 = values[from..from + hd]
            .iter()
            .map(|value| value * value)
            .sum();
        let inv = (sum / hd as f64 + f64::from(RMS_EPS)).sqrt().recip();
        for d in 0..hd {
            out[from + d] = values[from + d] * inv * f64::from(gain[d]);
        }
    }
    out
}

fn ref_rope(values: &mut [f64], heads: usize, hd: usize, position: u64) {
    let half = hd / 2;
    for head in 0..heads {
        let base = head * hd;
        for i in 0..half {
            let frequency = f64::from(ROPE_BASE).powf(-2.0 * i as f64 / hd as f64);
            let angle = position as f64 * frequency;
            let (sin, cos) = angle.sin_cos();
            let first = values[base + i];
            let second = values[base + half + i];
            values[base + i] = first * cos - second * sin;
            values[base + half + i] = second * cos + first * sin;
        }
    }
}

/// Independent f64 transcription of one GQA block token.
#[allow(clippy::too_many_arguments)] // reference mirrors the full block
fn reference_token(
    token: &[f32],
    position: u64,
    w: &GqaWeights,
    keys: &mut [Vec<Vec<f64>>],
    values: &mut [Vec<Vec<f64>>],
) -> Vec<f32> {
    let (width, qh, kh, hd, ffn) = (w.width, w.q_heads, w.kv_heads, w.head_dim, w.ffn_width);
    let qw = qh * hd;
    let kw = kh * hd;
    let x = to_f64(token);
    let qkv = mm(&x, &to_f64(&w.wqkv), width, qw + kw + kw);
    let mut q = ref_norm(&qkv[..qw], qh, hd, &w.q_norm);
    let mut k = ref_norm(&qkv[qw..qw + kw], kh, hd, &w.k_norm);
    let v = &qkv[qw + kw..qw + kw + kw];
    ref_rope(&mut q, qh, hd, position);
    ref_rope(&mut k, kh, hd, position);
    for head in 0..kh {
        keys[head].push(k[head * hd..(head + 1) * hd].to_vec());
        values[head].push(v[head * hd..(head + 1) * hd].to_vec());
    }

    let scale = 1.0 / (hd as f64).sqrt();
    let len = keys[0].len();
    let mut attended = vec![0.0_f64; qw];
    for head in 0..qh {
        let group = head * kh / qh;
        let mut scores = vec![0.0_f64; len];
        for step in 0..len {
            let mut score = 0.0_f64;
            for d in 0..hd {
                score += q[head * hd + d] * keys[group][step][d];
            }
            scores[step] = score * scale;
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|score| (score - max).exp()).collect();
        let total: f64 = exps.iter().sum();
        for d in 0..hd {
            let mut acc = 0.0_f64;
            for step in 0..len {
                acc += exps[step] / total * values[group][step][d];
            }
            attended[head * hd + d] = acc;
        }
    }

    let projected = mm(&attended, &to_f64(&w.wo), qw, width);
    let mut residual: Vec<f64> = x.iter().zip(&projected).map(|(a, b)| a + b).collect();
    let normed = ref_norm(&residual, 1, width, &w.ffn_norm);
    let gate = mm(&normed, &to_f64(&w.ffn_gate), width, ffn);
    let up = mm(&normed, &to_f64(&w.ffn_up), width, ffn);
    let activated: Vec<f64> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let down = mm(&activated, &to_f64(&w.ffn_down), ffn, width);
    for d in 0..width {
        residual[d] += down[d];
    }
    residual.iter().map(|value| *value as f32).collect()
}

fn reference(tokens: &[f32], w: &GqaWeights) -> Vec<f32> {
    let mut keys: Vec<Vec<Vec<f64>>> = vec![Vec::new(); w.kv_heads];
    let mut values: Vec<Vec<Vec<f64>>> = vec![Vec::new(); w.kv_heads];
    let mut out = Vec::with_capacity(tokens.len());
    for (index, token) in tokens.chunks(w.width).enumerate() {
        out.extend_from_slice(&reference_token(
            token,
            index as u64,
            w,
            &mut keys,
            &mut values,
        ));
    }
    out
}

fn product(tokens: &[f32], w: &GqaWeights, chunks: &[usize]) -> (Vec<f32>, KvScratch) {
    let mut kv = KvScratch::new(w.kv_heads, w.head_dim);
    let mut out = Vec::with_capacity(tokens.len());
    let mut offset = 0;
    let mut position = 0_u64;
    for &chunk in chunks {
        let end = offset + chunk * w.width;
        let mut part = vec![0.0_f32; chunk * w.width];
        gqa_block(&tokens[offset..end], position, w, &mut kv, &mut part).expect("chunk");
        out.extend_from_slice(&part);
        position += chunk as u64;
        offset = end;
    }
    assert_eq!(offset, tokens.len());
    (out, kv)
}

fn weights() -> GqaWeights {
    GqaWeights::synthetic(8, 4, 2, 4, 16, 43)
}

#[test]
fn lfm2_synthetic_decoder_gqa_matches_hand_reference() {
    let w = weights();
    let tokens = values(5 * w.width, 53);
    let expected = reference(&tokens, &w);
    let (token_by_token, kv) = product(&tokens, &w, &[1, 1, 1, 1, 1]);
    assert_close("gqa token reference", &token_by_token, &expected);
    assert_eq!(kv.len(), 5);
}

#[test]
fn lfm2_synthetic_decoder_gqa_chunk_full_and_no_future_leak() {
    let w = weights();
    let tokens = values(5 * w.width, 59);
    let expected = reference(&tokens, &w);
    let (full, full_kv) = product(&tokens, &w, &[5]);
    let (chunked, chunked_kv) = product(&tokens, &w, &[2, 1, 2]);
    assert_close("gqa full reference", &full, &expected);
    assert_close("gqa chunked reference", &chunked, &expected);
    assert_eq!(full_kv, chunked_kv);

    let mut changed = tokens.clone();
    for value in &mut changed[3 * w.width..] {
        *value += 0.3;
    }
    let (extended, _) = product(&changed, &w, &[5]);
    assert_close(
        "gqa no future leakage",
        &extended[..3 * w.width],
        &expected[..3 * w.width],
    );
    assert_ne!(extended[3 * w.width..], expected[3 * w.width..]);
}

#[test]
fn lfm2_synthetic_decoder_gqa_reset_rollback_and_shape_refusals() {
    let w = weights();
    let tokens = values(5 * w.width, 67);
    let (full, _) = product(&tokens, &w, &[5]);
    let mut kv = KvScratch::new(w.kv_heads, w.head_dim);
    let mut first = vec![0.0_f32; 2 * w.width];
    gqa_block(&tokens[..2 * w.width], 0, &w, &mut kv, &mut first).expect("prefix");
    assert_close("gqa prefix", &first, &full[..2 * w.width]);
    let snapshot = kv.snapshot();
    let mut rest_a = vec![0.0_f32; 3 * w.width];
    gqa_block(&tokens[2 * w.width..], 2, &w, &mut kv, &mut rest_a).expect("rest a");
    let after_a = kv.clone();
    kv.restore(&snapshot).expect("rollback");
    assert_eq!(kv, snapshot);
    let mut rest_b = vec![0.0_f32; 3 * w.width];
    gqa_block(&tokens[2 * w.width..], 2, &w, &mut kv, &mut rest_b).expect("rest b");
    assert_close("gqa rollback replay", &rest_b, &rest_a);
    assert_eq!(kv, after_a);
    kv.truncate(1);
    assert_eq!(kv.len(), 1);
    kv.restore(&after_a).expect("restore after truncate");
    kv.clear();
    assert_eq!(kv.len(), 0);
    let mut replay = vec![0.0_f32; 5 * w.width];
    gqa_block(&tokens, 0, &w, &mut kv, &mut replay).expect("replay from zero");
    assert_close("gqa reset replay", &replay, &full);

    let mut bad = vec![0.0_f32; tokens.len()];
    let bad_len = bad.len() - 1;
    let mut sink = KvScratch::new(w.kv_heads, w.head_dim);
    assert!(gqa_block(&tokens[..=w.width], 0, &w, &mut sink, &mut bad).is_err());
    assert!(gqa_block(&tokens, 0, &w, &mut sink, &mut bad[..bad_len]).is_err());
    assert!(gqa_block(&tokens, 1, &w, &mut sink, &mut bad).is_err());
    let mut wrong_kv = KvScratch::new(w.kv_heads + 1, w.head_dim);
    assert!(gqa_block(&tokens, 0, &w, &mut wrong_kv, &mut bad).is_err());
}
