//! Consumer-level proof of the synthetic Krea 2 Turbo slice: the dense block
//! against an independent f64 transcription, named refusals, component
//! admission, and the pinned eight-step CFG-0 flow loop. No model file,
//! device or network is touched.

#![cfg(feature = "ash-compute")]
// ponytail: the fixture generator widens 24 random bits to f32.
#![allow(clippy::cast_precision_loss)]
// Exact zeros are the claim of the identity tests.
#![allow(clippy::float_cmp)]

use honkbox_ash_backend::VkError;
use honkbox_ash_backend::dit::flow::euler_step;
use honkbox_ash_backend::krea2::admission::{ComponentDigests, Krea2Admission, RevenueDecision};
use honkbox_ash_backend::krea2::block::{Krea2BlockSpec, Krea2BlockWeights, krea2_velocity};
use honkbox_ash_backend::krea2::turbo::{DISTILLED_MU, TurboConfig, denoise, turbo_sigmas};

/// Pinned synthetic geometry of the block. The public validator refuses any
/// disagreement, so these cannot silently drift from the crate constants.
const W: usize = 64;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 16;
const FFN: usize = 128;
const CHANNELS: usize = 16;
const QKV: usize = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM;
const ADA: usize = 7 * W;
const RMS_EPS: f64 = 1e-5;
const ROPE_THETA: f64 = 10_000.0;
const SIGMA_THETA: f64 = 1_000.0;
/// Scaled tolerance: `1e-4 * (1 + |reference|)`.
const TOL: f64 = 1e-4;

/// Deterministic signed fixture values in `[-1, 1)` from `splitmix64`.
struct Stream(u64);

impl Stream {
    fn draw(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / 8_388_608.0 - 1.0
    }

    fn vec(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.draw()).collect()
    }
}

fn f64s(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| f64::from(value)).collect()
}

/// Dense synthetic block: every projection carries signal. The norm gains sit
/// near one and every `ada` gate stays inside `[-0.5, 0.5)`.
fn dense_weights(seed: u64) -> Krea2BlockWeights {
    let mut stream = Stream(seed);
    let mut scaled = |len: usize, scale: f32| -> Vec<f32> {
        stream
            .vec(len)
            .into_iter()
            .map(|value| value * scale)
            .collect()
    };
    let unit =
        |values: Vec<f32>| -> Vec<f32> { values.into_iter().map(|value| 1.0 + value).collect() };
    Krea2BlockWeights {
        patch_embed: scaled(W * CHANNELS * 4, 0.1),
        patch_bias: scaled(W, 0.1),
        ada: scaled(W * ADA, 0.5),
        center_gain: unit(scaled(W, 0.1)),
        qkv: scaled(W * QKV, 0.5),
        qk_gain: unit(scaled(HEAD_DIM, 0.1)),
        out: scaled(W * W, 0.5),
        ffn: scaled(W * 2 * FFN, 0.3),
        ffn_down: scaled(FFN * W, 0.3),
        head: scaled(W * CHANNELS, 0.5),
    }
}

/// Every projection is zero, so only the gains of the two norms survive.
fn unit_gain_weights() -> Krea2BlockWeights {
    Krea2BlockWeights {
        patch_embed: vec![0.0; W * CHANNELS * 4],
        patch_bias: vec![0.0; W],
        ada: vec![0.0; W * ADA],
        center_gain: vec![1.0; W],
        qkv: vec![0.0; W * QKV],
        qk_gain: vec![1.0; HEAD_DIM],
        out: vec![0.0; W * W],
        ffn: vec![0.0; W * 2 * FFN],
        ffn_down: vec![0.0; FFN * W],
        head: vec![0.0; W * CHANNELS],
    }
}

fn assert_close(label: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (value, want)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(*value) - want).abs();
        assert!(
            error <= TOL * (1.0 + want.abs()),
            "{label}[{index}]: {value} vs {want} (error {error})"
        );
    }
}

fn assert_refused<T: std::fmt::Debug>(result: Result<T, VkError>, field: &str) {
    let error = result.unwrap_err().to_string();
    assert!(error.contains(field), "wanted {field}: {error}");
}

/// f64 `[rows, inner]` by `[inner, cols]` product in the layout the block
/// consumes (`rhs[k * cols + c]`); deliberately not the shared `matmul_rows`.
fn mat(lhs: &[f64], rhs: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let sum: f64 = (0..inner)
                .map(|k| lhs[row * inner + k] * rhs[k * cols + col])
                .sum();
            out[row * cols + col] = sum;
        }
    }
    out
}

/// `RMSNorm`, row-mean subtraction and per-channel gain in f64.
fn zero_center(values: &[f64], gain: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; values.len()];
    for (row, target) in values
        .as_chunks::<W>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<W>().0.iter_mut())
    {
        let energy: f64 = row.iter().map(|value| value * value).sum::<f64>() / (W as f64);
        let inverse = 1.0 / (energy + RMS_EPS).sqrt();
        let scaled: Vec<f64> = row.iter().map(|value| value * inverse).collect();
        let mean = scaled.iter().sum::<f64>() / (W as f64);
        for ((slot, value), &scale) in target.iter_mut().zip(&scaled).zip(gain) {
            *slot = (value - mean) * scale;
        }
    }
    out
}

/// Independent f64 transcription of one block forward on a `[16, h, w]`
/// latent, written from the pinned operators and not from the crate helpers.
#[allow(clippy::too_many_lines)] // one forward pass, kept in dataflow order
fn reference_velocity(
    latent: &[f64],
    sigma: f64,
    spec: Krea2BlockSpec,
    weights: &Krea2BlockWeights,
) -> Vec<f64> {
    let (height, width) = (spec.height, spec.width);
    let (rows, cols) = (height / 2, width / 2);
    let tokens = rows * cols;
    let patch_embed = f64s(&weights.patch_embed);
    let patch_bias = f64s(&weights.patch_bias);
    let ada_w = f64s(&weights.ada);
    let center_gain = f64s(&weights.center_gain);
    let qkv_w = f64s(&weights.qkv);
    let qk_gain = f64s(&weights.qk_gain);
    let out_w = f64s(&weights.out);
    let ffn_w = f64s(&weights.ffn);
    let ffn_down_w = f64s(&weights.ffn_down);
    let head_w = f64s(&weights.head);

    // Patch-2 gather: token rows hold 16 channels of 2x2 pixels, channel-major.
    let mut flat = vec![0.0; tokens * CHANNELS * 4];
    for token in 0..tokens {
        let (row, col) = (token / cols, token % cols);
        for channel in 0..CHANNELS {
            for dy in 0..2 {
                for dx in 0..2 {
                    flat[token * CHANNELS * 4 + channel * 4 + dy * 2 + dx] =
                        latent[channel * height * width + (row * 2 + dy) * width + col * 2 + dx];
                }
            }
        }
    }
    let mut x = mat(&flat, &patch_embed, tokens, CHANNELS * 4, W);
    for values in x.as_chunks_mut::<W>().0.iter_mut() {
        for (value, &bias) in values.iter_mut().zip(&patch_bias) {
            *value += bias;
        }
    }

    // Time conditioning: half-cosine / half-sine embedding, one projection row.
    let half = W / 2;
    let cond: Vec<f64> = (0..W)
        .map(|index| {
            let angle = sigma * SIGMA_THETA.powf(-2.0 * ((index % half) as f64) / (half as f64));
            if index < half {
                angle.cos()
            } else {
                angle.sin()
            }
        })
        .collect();
    let ada = mat(&cond, &ada_w, 1, W, ADA);
    let (attn_shift, attn_scale) = (&ada[..W], &ada[W..2 * W]);
    let (sigmoid_gate, attn_gate) = (&ada[2 * W..3 * W], &ada[3 * W..4 * W]);
    let (ffn_shift, ffn_scale) = (&ada[4 * W..5 * W], &ada[5 * W..6 * W]);
    let ffn_gate = &ada[6 * W..];

    // Attention branch: zero-centre norm, time modulation, fused Q/K/V.
    let norm = zero_center(&x, &center_gain);
    let modulated: Vec<f64> = norm
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let column = index % W;
            value * (1.0 + attn_scale[column]) + attn_shift[column]
        })
        .collect();
    let qkv = mat(&modulated, &qkv_w, tokens, W, QKV);
    let norm_head = |values: &[f64]| -> Vec<f64> {
        let energy: f64 = values.iter().map(|value| value * value).sum::<f64>() / (HEAD_DIM as f64);
        let inverse = 1.0 / (energy + RMS_EPS).sqrt();
        values
            .iter()
            .zip(&qk_gain)
            .map(|(&value, &gain)| value * inverse * gain)
            .collect()
    };
    let mut q = vec![0.0; tokens * Q_HEADS * HEAD_DIM];
    let mut k = vec![0.0; tokens * KV_HEADS * HEAD_DIM];
    for token in 0..tokens {
        for head in 0..Q_HEADS {
            let from = token * QKV + head * HEAD_DIM;
            let to = (token * Q_HEADS + head) * HEAD_DIM;
            q[to..to + HEAD_DIM].copy_from_slice(&norm_head(&qkv[from..from + HEAD_DIM]));
        }
        for head in 0..KV_HEADS {
            let from = token * QKV + Q_HEADS * HEAD_DIM + head * HEAD_DIM;
            let to = (token * KV_HEADS + head) * HEAD_DIM;
            k[to..to + HEAD_DIM].copy_from_slice(&norm_head(&qkv[from..from + HEAD_DIM]));
        }
    }

    // Axial `RoPE`: pair `i` cycles frames/height/width; the single frame is
    // centred at zero and both grid axes are centred half-integers.
    let rope = |values: &mut [f64], heads: usize| {
        for token in 0..tokens {
            let position = [
                0.0,
                ((token / cols) as f64) - ((rows - 1) as f64) / 2.0,
                ((token % cols) as f64) - ((cols - 1) as f64) / 2.0,
            ];
            for head in 0..heads {
                let base = (token * heads + head) * HEAD_DIM;
                for i in 0..HEAD_DIM / 2 {
                    let frequency = ROPE_THETA.powf(-2.0 * (i as f64) / (HEAD_DIM as f64));
                    let (sine, cosine) = (position[i % 3] * frequency).sin_cos();
                    let first = values[base + i];
                    let second = values[base + HEAD_DIM / 2 + i];
                    values[base + i] = first * cosine - second * sine;
                    values[base + HEAD_DIM / 2 + i] = second * cosine + first * sine;
                }
            }
        }
    };
    rope(&mut q, Q_HEADS);
    rope(&mut k, KV_HEADS);

    // Gated `GQA`: query head `h` reads KV head `h * KV_HEADS / Q_HEADS`.
    let mut attended = vec![0.0; tokens * Q_HEADS * HEAD_DIM];
    for token in 0..tokens {
        for head in 0..Q_HEADS {
            let kv = head * KV_HEADS / Q_HEADS;
            let query = &q[(token * Q_HEADS + head) * HEAD_DIM..][..HEAD_DIM];
            let scores: Vec<f64> = (0..tokens)
                .map(|column| {
                    let key = &k[(column * KV_HEADS + kv) * HEAD_DIM..][..HEAD_DIM];
                    query.iter().zip(key).map(|(&a, &b)| a * b).sum::<f64>()
                        / (HEAD_DIM as f64).sqrt()
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mixture: Vec<f64> = scores.iter().map(|score| (score - peak).exp()).collect();
            let total: f64 = mixture.iter().sum();
            for (dim, slot) in attended[(token * Q_HEADS + head) * HEAD_DIM..][..HEAD_DIM]
                .iter_mut()
                .enumerate()
            {
                *slot = (0..tokens)
                    .map(|column| {
                        mixture[column] / total
                            * qkv[column * QKV + (Q_HEADS + KV_HEADS + kv) * HEAD_DIM + dim]
                    })
                    .sum();
            }
        }
    }

    // Sigmoid gate, output projection, residual with the attention gate.
    let gated: Vec<f64> = attended
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let column = index % W;
            value / (1.0 + (-sigmoid_gate[column]).exp())
        })
        .collect();
    let projected = mat(&gated, &out_w, tokens, W, W);
    let after_attn: Vec<f64> = (0..tokens * W)
        .map(|index| {
            let column = index % W;
            x[index] + projected[index] * attn_gate[column]
        })
        .collect();

    // Feed-forward branch.
    let ffn_norm = zero_center(&after_attn, &center_gain);
    let ffn_in: Vec<f64> = ffn_norm
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let column = index % W;
            value * (1.0 + ffn_scale[column]) + ffn_shift[column]
        })
        .collect();
    let proj = mat(&ffn_in, &ffn_w, tokens, W, 2 * FFN);
    let activated: Vec<f64> = (0..tokens * FFN)
        .map(|index| {
            let token = index / FFN;
            let dim = index % FFN;
            let gate = proj[token * 2 * FFN + dim];
            gate / (1.0 + (-gate).exp()) * proj[token * 2 * FFN + FFN + dim]
        })
        .collect();
    let down = mat(&activated, &ffn_down_w, tokens, FFN, W);
    let residual: Vec<f64> = (0..tokens * W)
        .map(|index| {
            let column = index % W;
            after_attn[index] + down[index] * ffn_gate[column]
        })
        .collect();
    let head = mat(&residual, &head_w, tokens, W, CHANNELS);

    // Scatter: every pixel of a token takes that token's 16-channel value.
    let mut out = vec![0.0; CHANNELS * height * width];
    for token in 0..tokens {
        let (row, col) = (token / cols, token % cols);
        for channel in 0..CHANNELS {
            for dy in 0..2 {
                for dx in 0..2 {
                    out[channel * height * width + (row * 2 + dy) * width + col * 2 + dx] =
                        head[token * CHANNELS + channel];
                }
            }
        }
    }
    out
}

#[test]
fn krea2_turbo_public_block_matches_independent_f64_reference() {
    let spec = Krea2BlockSpec {
        height: 6,
        width: 8,
    };
    let weights = dense_weights(11);
    let start: Vec<f32> = Stream(5).vec(spec.latent_len().unwrap());
    let latent: Vec<f32> = start.iter().map(|value| value * 0.5).collect();
    let mut previous: Option<Vec<f32>> = None;
    for sigma in [0.0_f32, 0.37, 1.0] {
        let got = krea2_velocity(&latent, sigma, spec, &weights).unwrap();
        assert_eq!(got.len(), latent.len());
        let want = reference_velocity(&f64s(&latent), f64::from(sigma), spec, &weights);
        assert_close(&format!("sigma {sigma}"), &got, &want);
        // The time conditioning is live: every sigma yields another velocity.
        if let Some(previous) = &previous {
            assert!(got.iter().zip(previous).any(|(a, b)| (a - b).abs() > 1e-6));
        }
        previous = Some(got);
    }
    // The velocity is a function of the latent, not a constant.
    let other: Vec<f32> = start.iter().map(|value| value * 0.75).collect();
    let a = krea2_velocity(&latent, 0.5, spec, &weights).unwrap();
    let b = krea2_velocity(&other, 0.5, spec, &weights).unwrap();
    assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-6));
    assert_close(
        "other latent",
        &b,
        &reference_velocity(&f64s(&other), 0.5, spec, &weights),
    );
}

#[test]
fn krea2_turbo_public_zero_block_is_the_identity_flow() {
    let spec = Krea2BlockSpec {
        height: 4,
        width: 6,
    };
    let weights = unit_gain_weights();
    let start: Vec<f32> = Stream(9).vec(spec.latent_len().unwrap());
    for (sigma, sigma_next) in [(1.0_f32, 0.5_f32), (0.310_901, 0.0)] {
        let velocity = krea2_velocity(&start, sigma, spec, &weights).unwrap();
        assert!(velocity.iter().all(|&value| value == 0.0));
        let next = euler_step(&start, &velocity, sigma, sigma_next).unwrap();
        assert_eq!(next, start);
    }
    let got = denoise(&start, &TurboConfig::default(), |current, sigma| {
        krea2_velocity(current, sigma, spec, &weights)
    })
    .unwrap();
    assert_eq!(got, start);
}

#[test]
fn krea2_turbo_public_zero_qk_spreads_one_value_over_every_token() {
    let spec = Krea2BlockSpec {
        height: 4,
        width: 4,
    };
    let mut weights = unit_gain_weights();
    weights.patch_embed[0] = 1.0;
    weights.qkv[(Q_HEADS + KV_HEADS) * HEAD_DIM] = 1.0;
    weights.out[0] = 1.0;
    weights.head[0] = 1.0;
    // Flow time zero embeds as `cond[0] = 1`: both residual gates become one.
    weights.ada[3 * W] = 1.0;
    weights.ada[6 * W] = 1.0;
    let latent: Vec<f32> = (0..spec.latent_len().unwrap())
        .map(|index| (index as f32 - 8.0) / 16.0)
        .collect();
    let velocity = krea2_velocity(&latent, 0.0, spec, &weights).unwrap();

    // Zero Q/K is uniform attention: every token receives the same mixture of
    // the zero-centred first column, in channel 0 of each patch pixel.
    let cols = spec.width / 2;
    let spatial = spec.width * spec.height;
    let pixel = |token: usize| (token / cols) * 2 * spec.width + (token % 2) * 2;
    let first = velocity[pixel(0)] - latent[pixel(0)];
    assert!(first != 0.0, "zero Q/K must still pass a non-zero V");
    let tokens = spec.tokens().unwrap();
    let expected: f64 = (0..tokens)
        .map(|token| {
            let x0 = f64::from(latent[pixel(token)]);
            let scaled = x0 / (x0 * x0 / (W as f64) + RMS_EPS).sqrt();
            scaled * ((W - 1) as f64) / (W as f64)
        })
        .sum::<f64>()
        / (tokens as f64)
        * 0.5;
    assert!(
        (f64::from(first) - expected).abs() < 1e-5,
        "{first} vs {expected}"
    );
    for (index, &actual) in velocity.iter().enumerate().take(latent.len()) {
        let token = (index % spatial / spec.width / 2) * cols + index % spatial % spec.width / 2;
        // Only `head[0]` is non-zero: channel 0 repeats its token value over
        // the patch and every other channel is exactly zero.
        let want = if index < spatial {
            latent[pixel(token)] + first
        } else {
            0.0
        };
        assert!(
            (actual - want).abs() < 1e-5,
            "index {index}: {actual} vs {want}"
        );
    }
}

#[test]
fn krea2_turbo_public_refusals_name_the_offending_field() {
    let spec = Krea2BlockSpec {
        height: 4,
        width: 6,
    };
    let weights = dense_weights(3);
    let full = vec![0.25; spec.latent_len().unwrap()];
    let refusal =
        |latent: &[f32], sigma: f32, spec: Krea2BlockSpec, weights: &Krea2BlockWeights| {
            krea2_velocity(latent, sigma, spec, weights)
        };
    assert_refused(
        refusal(&full, 0.0, Krea2BlockSpec { width: 5, ..spec }, &weights),
        "grid",
    );
    for sigma in [f32::NAN, 1.5, -0.1] {
        assert_refused(refusal(&full, sigma, spec, &weights), "sigma");
    }
    let mut short = full.clone();
    short.pop();
    assert_refused(refusal(&short, 0.0, spec, &weights), "latent");
    short[3] = f32::NAN;
    assert_refused(refusal(&short, 0.0, spec, &weights), "latent");
    let mut clipped = dense_weights(3);
    clipped.qkv.pop();
    assert_refused(refusal(&full, 0.0, spec, &clipped), "qkv");
    let mut infinite = dense_weights(3);
    infinite.ffn[7] = f32::INFINITY;
    assert_refused(refusal(&full, 0.0, spec, &infinite), "ffn must be finite");
}

#[test]
fn krea2_turbo_public_denoise_loop_matches_independent_reference() {
    let spec = Krea2BlockSpec {
        height: 6,
        width: 8,
    };
    let weights = dense_weights(23);
    let config = TurboConfig::default();
    let start: Vec<f32> = Stream(17).vec(spec.latent_len().unwrap());

    // Implementation path, recording every `(state, sigma)` the predictor sees.
    let mut seen = Vec::new();
    let got = denoise(&start, &config, |current, sigma| {
        seen.push((current.to_vec(), sigma));
        krea2_velocity(current, sigma, spec, &weights)
    })
    .unwrap();

    // Literal anchors evaluated outside the crate from `e^1.15 = 3.158192909690`.
    let anchors = [
        1.0_f64,
        0.956_723_727_122,
        0.904_530_766_739,
        0.840_348_802_092,
        0.759_510_916_949,
        0.654_566_803_388,
        0.512_844_101_509,
        0.310_901_056_691,
        0.0,
    ];
    let sigmas = turbo_sigmas(&config).unwrap();
    assert_eq!(sigmas.len(), anchors.len());
    assert_eq!(seen.len(), anchors.len() - 1);
    for (index, (sigma, anchor)) in sigmas.iter().zip(anchors).enumerate() {
        assert!((f64::from(*sigma) - anchor).abs() < 1e-6, "sigma {index}");
    }
    for (index, (_, sigma)) in seen.iter().enumerate() {
        assert_eq!(sigma, &sigmas[index], "recorded sigma {index}");
    }
    assert!((f64::from(DISTILLED_MU) - 1.15).abs() < 1e-6);
    for (index, (state, sigma)) in seen.iter().enumerate() {
        let want = reference_velocity(&f64s(state), f64::from(*sigma), spec, &weights);
        let predicted = krea2_velocity(state, *sigma, spec, &weights).unwrap();
        assert_close(&format!("step {index} velocity"), &predicted, &want);
    }

    // Independent f64 trajectory: its own states, its own Euler accumulation.
    let mut expected = f64s(&start);
    for pair in sigmas.windows(2) {
        let velocity = reference_velocity(&expected, f64::from(pair[0]), spec, &weights);
        for (value, speed) in expected.iter_mut().zip(velocity) {
            *value += f64::from(pair[1] - pair[0]) * speed;
        }
    }
    assert_close("final latent", &got, &expected);
    assert_ne!(got, start);

    // The Raw base recipe is refused before any prediction.
    let mut calls = 0;
    for (recipe, field) in [
        (
            TurboConfig {
                steps: 28,
                cfg: 4.5,
            },
            "steps",
        ),
        (
            TurboConfig {
                cfg: 4.5,
                ..TurboConfig::default()
            },
            "cfg",
        ),
    ] {
        let error = denoise(&start, &recipe, |current, _| {
            calls += 1;
            Ok(vec![0.0; current.len()])
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains(field), "{error}");
    }
    assert_eq!(calls, 0);
}

#[test]
fn krea2_turbo_public_admission_names_the_first_missing_term() {
    let digest = "a".repeat(64);
    let mut declaration = Krea2Admission {
        revenue: Some(RevenueDecision::CommunityUnder1M),
        filters_configured: true,
        notice_acknowledged: true,
        digests: ComponentDigests {
            dit: digest.clone(),
            qwen: digest.clone(),
            vae: digest.clone(),
            tokenizer: digest,
        },
    };
    declaration.admit().unwrap();
    declaration.revenue = None;
    assert_refused(declaration.admit(), "revenue_decision");
    declaration.revenue = Some(RevenueDecision::Enterprise);
    declaration.filters_configured = false;
    assert_refused(declaration.admit(), "filters");
    declaration.filters_configured = true;
    declaration.notice_acknowledged = false;
    assert_refused(declaration.admit(), "notice");
    declaration.notice_acknowledged = true;
    declaration.digests.tokenizer = "not-a-digest".into();
    assert_refused(declaration.admit(), "tokenizer_hash");
}
