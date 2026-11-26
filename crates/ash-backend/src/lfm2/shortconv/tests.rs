use super::*;
use crate::lfm2::test_support::{assert_close, values};

/// Independent f64 transcription of the pinned short-convolution equation.
#[allow(
    clippy::cast_possible_truncation,
    reason = "reference outputs are deliberately rounded to f32 to match the kernel"
)]
fn reference(x: &[f32], weights: &ConvWeights, state: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let width = weights.width;
    let tokens = x.len() / width;
    let mut bcx = vec![0.0_f64; tokens * 3 * width];
    for token in 0..tokens {
        for row in 0..3 * width {
            let mut sum = 0.0_f64;
            for channel in 0..width {
                sum += f64::from(x[token * width + channel])
                    * f64::from(weights.in_proj[row * width + channel]);
            }
            bcx[token * 3 * width + row] = sum;
        }
    }
    let mut u = vec![0.0_f64; tokens * width];
    let mut gate = vec![0.0_f64; tokens * width];
    for token in 0..tokens {
        for channel in 0..width {
            let base = token * 3 * width + channel;
            u[token * width + channel] = bcx[base] * bcx[base + 2 * width];
            gate[token * width + channel] = bcx[base + width];
        }
    }
    let mut out = vec![0.0_f64; tokens * width];
    for token in 0..tokens {
        for channel in 0..width {
            // Sliding three-tap window: two state slots precede the new u.
            let at = |index: usize| -> f64 {
                if index < CONV_STATE_TOKENS {
                    f64::from(state[index * width + channel])
                } else {
                    u[(index - CONV_STATE_TOKENS) * width + channel]
                }
            };
            let mut conv = f64::from(weights.conv[channel * CONV_KERNEL]) * at(token);
            conv += f64::from(weights.conv[channel * CONV_KERNEL + 1]) * at(token + 1);
            conv += f64::from(weights.conv[channel * CONV_KERNEL + 2]) * at(token + 2);
            let gated = gate[token * width + channel] * conv;
            for row in 0..width {
                out[token * width + row] +=
                    gated * f64::from(weights.out_proj[row * width + channel]);
            }
        }
    }
    let mut next_state: Vec<f64> = state.iter().map(|&value| f64::from(value)).collect();
    if tokens >= CONV_STATE_TOKENS {
        let from = (tokens - CONV_STATE_TOKENS) * width;
        next_state.copy_from_slice(&u[from..from + CONV_STATE_TOKENS * width]);
    } else {
        next_state.copy_within(width..2 * width, 0);
        next_state[width..2 * width].copy_from_slice(&u[..width]);
    }
    (
        out.into_iter().map(|value| value as f32).collect(),
        next_state.into_iter().map(|value| value as f32).collect(),
    )
}

fn run(x: &[f32], weights: &ConvWeights, chunks: &[usize]) -> (Vec<f32>, ConvScratch) {
    let mut scratch = ConvScratch::new(weights.width);
    let mut out = Vec::with_capacity(x.len());
    let mut offset = 0;
    for &chunk in chunks {
        let end = offset + chunk * weights.width;
        let mut part = vec![0.0_f32; chunk * weights.width];
        scratch
            .forward(&x[offset..end], weights, &mut part)
            .expect("chunk");
        out.extend_from_slice(&part);
        offset = end;
    }
    assert_eq!(offset, x.len());
    (out, scratch)
}

#[test]
fn lfm2_synthetic_decoder_shortconv_matches_hand_reference() {
    let width = 8;
    let weights = ConvWeights::synthetic(width, 7);
    let x = values(6 * width, 11);
    let mut scratch = ConvScratch::new(width);
    let mut out = vec![0.0_f32; x.len()];
    let zeros = vec![0.0_f32; CONV_STATE_TOKENS * width];
    scratch
        .forward(&x, &weights, &mut out)
        .expect("full prompt");
    let (expected, state) = reference(&x, &weights, &zeros);
    assert_close("shortconv output", &out, &expected);
    assert_close("shortconv state", scratch.state(), &state);
    // Boundary tokens 0, 1 and 2 exercise zero state and its transition.
    assert!(out[..width].iter().any(|value| *value != 0.0));
    assert!(out[width..2 * width].iter().any(|value| *value != 0.0));
}

#[test]
fn lfm2_synthetic_decoder_shortconv_token_chunk_full_equivalence() {
    let width = 8;
    let weights = ConvWeights::synthetic(width, 19);
    let x = values(6 * width, 23);
    let (full, full_state) = run(&x, &weights, &[6]);
    let (token, token_state) = run(&x, &weights, &[1, 1, 1, 1, 1, 1]);
    let (chunked, chunked_state) = run(&x, &weights, &[2, 3, 1]);
    assert_close("token vs full", &token, &full);
    assert_close("chunked vs full", &chunked, &full);
    assert_eq!(token_state, full_state);
    assert_eq!(chunked_state, full_state);
}

#[test]
fn lfm2_synthetic_decoder_shortconv_reset_rollback_and_no_future_leak() {
    let width = 8;
    let weights = ConvWeights::synthetic(width, 31);
    let x = values(6 * width, 37);
    let (full, _) = run(&x, &weights, &[6]);

    // A different continuation must not change any earlier output.
    let mut changed = x.clone();
    for value in &mut changed[4 * width..] {
        *value += 0.25;
    }
    let (extended, _) = run(&changed, &weights, &[4, 2]);
    assert_close(
        "no future leakage",
        &extended[..4 * width],
        &full[..4 * width],
    );
    assert_ne!(extended[4 * width..], full[4 * width..]);

    let mut scratch = ConvScratch::new(width);
    let mut prefix = vec![0.0_f32; 4 * width];
    scratch
        .forward(&x[..4 * width], &weights, &mut prefix)
        .expect("prefix");
    assert_close("prefix vs full", &prefix, &full[..4 * width]);
    let snapshot = scratch.snapshot();
    let mut first = vec![0.0_f32; 2 * width];
    scratch
        .forward(&x[4 * width..], &weights, &mut first)
        .expect("first continuation");
    let after_first = scratch.state().to_vec();
    scratch.restore(&snapshot).expect("rollback");
    assert_eq!(scratch.state(), snapshot.state());
    let mut second = vec![0.0_f32; 2 * width];
    scratch
        .forward(&x[4 * width..], &weights, &mut second)
        .expect("replayed continuation");
    assert_close("rollback replay", &second, &first);
    assert_eq!(scratch.state().to_vec(), after_first);

    scratch.reset();
    assert!(scratch.state().iter().all(|value| *value == 0.0));
    let mut reset_out = vec![0.0_f32; 4 * width];
    scratch
        .forward(&x[..4 * width], &weights, &mut reset_out)
        .expect("reset prefix");
    assert_close("reset replays prefix", &reset_out, &prefix);

    scratch
        .forward(&x[..=width], &weights, &mut vec![0.0; width])
        .expect_err("shape");
    scratch
        .forward(&x[..width], &weights, &mut vec![0.0; width + 1])
        .expect_err("output");
}
