//! Consumer-level proof of the synthetic Inkling-2 relative-bias attention:
//! tiny 4-query / 2-KV head `GQA` with a clipped-distance bias table, a sink
//! logit, `Q`/`K`/`R` `L2` clipping, `V` `RMSNorm` and causal or sliding masks,
//! against an independent f64 transcription. No model file, device or network
//! is touched.

#![cfg(feature = "ash-compute")]
// ponytail: the fixture generator widens 24 random bits to f32.
#![allow(clippy::cast_precision_loss)]
// An unread head is exactly zero; that equality is the claim.
#![allow(clippy::float_cmp)]

use honkbox_ash_backend::VkError;
use honkbox_ash_backend::inkling2::{AttentionGeometry, AttentionInput, AttentionMask, attention};

/// Pinned fixture geometry of the tiny operator.
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 3;
const REL_SLOTS: usize = 2;
const EPS: f32 = 1e-5;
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

fn scaled(stream: &mut Stream, len: usize, scale: f32) -> Vec<f32> {
    stream
        .vec(len)
        .into_iter()
        .map(|value| value * scale)
        .collect()
}

fn f64s(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| f64::from(value)).collect()
}

#[derive(Clone)]
struct Fixture {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    r: Vec<f32>,
    q_scale: Vec<f32>,
    r_scale: Vec<f32>,
    v_gain: Vec<f32>,
    rel_bias: Vec<f32>,
    sink: Vec<f32>,
}

struct Fixture64 {
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    r: Vec<f64>,
    q_scale: Vec<f64>,
    r_scale: Vec<f64>,
    v_gain: Vec<f64>,
    rel_bias: Vec<f64>,
    sink: Vec<f64>,
}

/// Dense synthetic tensors. `Q`/`K`/`R` are wide enough to exceed the usual
/// clip thresholds, so the clipping path carries signal.
fn fixture(seed: u64, tokens: usize, keys: usize) -> Fixture {
    let mut stream = Stream(seed);
    let unit =
        |values: Vec<f32>| -> Vec<f32> { values.into_iter().map(|value| 1.0 + value).collect() };
    Fixture {
        q: scaled(&mut stream, tokens * Q_HEADS * HEAD_DIM, 2.0),
        k: scaled(&mut stream, keys * KV_HEADS * HEAD_DIM, 2.0),
        v: scaled(&mut stream, keys * KV_HEADS * HEAD_DIM, 1.0),
        r: scaled(&mut stream, tokens * Q_HEADS * HEAD_DIM, 1.5),
        q_scale: unit(scaled(&mut stream, Q_HEADS * HEAD_DIM, 0.5)),
        r_scale: unit(scaled(&mut stream, Q_HEADS * HEAD_DIM, 0.5)),
        v_gain: unit(scaled(&mut stream, KV_HEADS * HEAD_DIM, 0.3)),
        rel_bias: scaled(&mut stream, REL_SLOTS * HEAD_DIM, 0.8),
        sink: scaled(&mut stream, tokens * Q_HEADS, 0.5),
    }
}

fn geometry(qk_clip: f32, rel_clip: f32) -> AttentionGeometry {
    AttentionGeometry {
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rel_slots: REL_SLOTS,
        qk_clip,
        rel_clip,
        eps: EPS,
    }
}

impl Fixture {
    fn input(
        &self,
        tokens: usize,
        keys: usize,
        geometry: AttentionGeometry,
        mask: AttentionMask,
    ) -> AttentionInput<'_> {
        AttentionInput {
            q: &self.q,
            k: &self.k,
            v: &self.v,
            r: &self.r,
            q_scale: &self.q_scale,
            r_scale: &self.r_scale,
            v_gain: &self.v_gain,
            rel_bias: &self.rel_bias,
            sink: &self.sink,
            tokens,
            keys,
            geometry,
            mask,
        }
    }

    fn to64(&self) -> Fixture64 {
        Fixture64 {
            q: f64s(&self.q),
            k: f64s(&self.k),
            v: f64s(&self.v),
            r: f64s(&self.r),
            q_scale: f64s(&self.q_scale),
            r_scale: f64s(&self.r_scale),
            v_gain: f64s(&self.v_gain),
            rel_bias: f64s(&self.rel_bias),
            sink: f64s(&self.sink),
        }
    }
}

/// `L2` clipping: scale a row down when its norm passes the threshold.
fn clip(row: &[f64], threshold: f64) -> Vec<f64> {
    let norm = row.iter().map(|value| value * value).sum::<f64>().sqrt();
    let factor = (threshold / (norm + 1e-6)).min(1.0);
    row.iter()
        .map(|&value| if factor < 1.0 { value * factor } else { value })
        .collect()
}

/// Independent f64 transcription of the operator, written from the recipe and
/// not from the crate helpers: scaled and clipped `Q`, scaled and clipped `R`
/// against a clipped-distance bias table, clipped `K`, a sink logit that
/// always competes at zero, and `RMSNorm` of `V` per visible key.
fn reference(
    f: &Fixture64,
    tokens: usize,
    keys: usize,
    qk_clip: f64,
    rel_clip: f64,
    eps: f64,
    mask: AttentionMask,
) -> Vec<f64> {
    let group = Q_HEADS / KV_HEADS;
    let scale = (HEAD_DIM as f64).sqrt().recip();
    let mut out = vec![0.0_f64; tokens * Q_HEADS * HEAD_DIM];
    for token in 0..tokens {
        for head in 0..Q_HEADS {
            let kv_head = head / group;
            let at = (token * Q_HEADS + head) * HEAD_DIM;
            let query = clip(
                &(0..HEAD_DIM)
                    .map(|dim| f.q[at + dim] * f.q_scale[head * HEAD_DIM + dim])
                    .collect::<Vec<f64>>(),
                qk_clip,
            );
            let rel = clip(
                &(0..HEAD_DIM)
                    .map(|dim| f.r[at + dim] * f.r_scale[head * HEAD_DIM + dim])
                    .collect::<Vec<f64>>(),
                rel_clip,
            );
            let sink = f.sink[token * Q_HEADS + head];
            // The sink logit after subtraction is always zero.
            let mut scores = vec![0.0_f64];
            let mut visible = Vec::new();
            for key in 0..keys {
                let distance = token.abs_diff(key);
                let allowed = match mask {
                    AttentionMask::Causal => key <= token,
                    AttentionMask::Sliding { window } => key <= token && distance < window,
                };
                if !allowed {
                    continue;
                }
                let offset = (key * KV_HEADS + kv_head) * HEAD_DIM;
                let key_row = clip(&f.k[offset..offset + HEAD_DIM], qk_clip);
                let bucket = distance.min(REL_SLOTS - 1);
                let bias: f64 = rel
                    .iter()
                    .zip(&f.rel_bias[bucket * HEAD_DIM..bucket * HEAD_DIM + HEAD_DIM])
                    .map(|(&a, &b)| a * b)
                    .sum();
                let agreement: f64 = query.iter().zip(&key_row).map(|(&a, &b)| a * b).sum();
                scores.push(agreement * scale + bias - sink);
                visible.push(key);
            }
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|score| (score - peak).exp()).collect();
            let total: f64 = weights.iter().sum();
            for (key, &weight) in visible.iter().zip(&weights[1..]) {
                let offset = (key * KV_HEADS + kv_head) * HEAD_DIM;
                let row = &f.v[offset..offset + HEAD_DIM];
                let energy: f64 =
                    row.iter().map(|value| value * value).sum::<f64>() / (HEAD_DIM as f64);
                let inverse = 1.0 / (energy + eps).sqrt();
                for dim in 0..HEAD_DIM {
                    out[at + dim] +=
                        weight / total * (row[dim] * inverse * f.v_gain[kv_head * HEAD_DIM + dim]);
                }
            }
        }
    }
    out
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

/// Run the public operator and hold it to the transcription; returns the output.
fn assert_matches(
    label: &str,
    fixture: &Fixture,
    tokens: usize,
    keys: usize,
    qk_clip: f32,
    rel_clip: f32,
    mask: AttentionMask,
) -> Vec<f32> {
    let got = attention(&fixture.input(tokens, keys, geometry(qk_clip, rel_clip), mask)).unwrap();
    assert_eq!(got.len(), tokens * Q_HEADS * HEAD_DIM);
    let want = reference(
        &fixture.to64(),
        tokens,
        keys,
        f64::from(qk_clip),
        f64::from(rel_clip),
        f64::from(EPS),
        mask,
    );
    assert_close(label, &got, &want);
    got
}

fn head(output: &[f32], token: usize, head: usize) -> &[f32] {
    &output[(token * Q_HEADS + head) * HEAD_DIM..][..HEAD_DIM]
}

#[test]
fn inkling2_relative_attention_causal_matches_independent_reference() {
    let (tokens, keys) = (3, 5);
    let fixture = fixture(29, tokens, keys);
    let got = assert_matches(
        "causal",
        &fixture,
        tokens,
        keys,
        1.0,
        0.8,
        AttentionMask::Causal,
    );
    // No head is dropped and every head carries signal.
    for token in 0..tokens {
        for head_index in 0..Q_HEADS {
            assert!(
                head(&got, token, head_index)
                    .iter()
                    .any(|&value| value != 0.0),
                "token {token} head {head_index}"
            );
        }
    }
    // Keys at or after the query position are never read.
    let mut future = fixture.clone();
    let first_future = tokens * KV_HEADS * HEAD_DIM;
    future.k[first_future..].fill(0.0);
    future.v[first_future..].fill(0.0);
    let masked =
        attention(&future.input(tokens, keys, geometry(1.0, 0.8), AttentionMask::Causal)).unwrap();
    assert_eq!(masked, got);
}

#[test]
fn inkling2_relative_attention_sliding_matches_independent_reference() {
    let (tokens, keys) = (5, 5);
    let fixture = fixture(31, tokens, keys);
    let narrow = assert_matches(
        "sliding 2",
        &fixture,
        tokens,
        keys,
        1.0,
        0.8,
        AttentionMask::Sliding { window: 2 },
    );
    assert_matches(
        "sliding 1",
        &fixture,
        tokens,
        keys,
        0.6,
        1.2,
        AttentionMask::Sliding { window: 1 },
    );
    // A window that covers the whole causal history is causal, bit for bit.
    let causal = assert_matches(
        "causal 5x5",
        &fixture,
        tokens,
        keys,
        1.0,
        0.8,
        AttentionMask::Causal,
    );
    for window in [5, 12] {
        let wide = attention(&fixture.input(
            tokens,
            keys,
            geometry(1.0, 0.8),
            AttentionMask::Sliding { window },
        ))
        .unwrap();
        assert_eq!(wide, causal, "window {window}");
    }
    // The first row only ever sees itself, whatever the window.
    assert_eq!(head(&narrow, 0, 0), head(&causal, 0, 0));
    assert_ne!(head(&narrow, 4, 0), head(&causal, 4, 0));
}

#[test]
fn inkling2_relative_attention_clipping_sink_and_grouping_are_observable() {
    let (tokens, keys) = (3, 4);
    let fixture = fixture(37, tokens, keys);
    let clipped = assert_matches(
        "clipped",
        &fixture,
        tokens,
        keys,
        0.5,
        0.5,
        AttentionMask::Causal,
    );
    let loose = assert_matches(
        "loose",
        &fixture,
        tokens,
        keys,
        1.0e6,
        1.0e6,
        AttentionMask::Causal,
    );
    assert_ne!(clipped, loose);

    // Query heads 0 and 1 share KV head 0; heads 2 and 3 share KV head 1.
    let mut half = fixture.clone();
    for key in 0..keys {
        let offset = (key * KV_HEADS + 1) * HEAD_DIM;
        half.v[offset..offset + HEAD_DIM].fill(0.0);
    }
    let grouped = assert_matches(
        "grouped",
        &half,
        tokens,
        keys,
        1.0,
        0.8,
        AttentionMask::Causal,
    );
    for token in 0..tokens {
        for head_index in [0, 1] {
            assert!(
                head(&grouped, token, head_index)
                    .iter()
                    .any(|&value| value != 0.0)
            );
        }
        for head_index in [2, 3] {
            assert!(
                head(&grouped, token, head_index)
                    .iter()
                    .all(|&value| value == 0.0)
            );
        }
    }

    // A larger sink moves probability to the sink, so the row shrinks by a
    // common factor below one; every other row is untouched.
    let base = assert_matches(
        "sink base",
        &fixture,
        tokens,
        keys,
        1.0,
        0.8,
        AttentionMask::Causal,
    );
    let mut sunk = fixture.clone();
    sunk.sink[0] += 4.0;
    let lowered = assert_matches(
        "sink raised",
        &sunk,
        tokens,
        keys,
        1.0,
        0.8,
        AttentionMask::Causal,
    );
    let norm = |row: &[f32]| {
        row.iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let before = norm(head(&base, 0, 0));
    assert!(before > 0.0);
    assert!(norm(head(&lowered, 0, 0)) < before);
    for token in 0..tokens {
        for head_index in (0..Q_HEADS).filter(|&head_index| !(token == 0 && head_index == 0)) {
            assert_eq!(
                head(&base, token, head_index),
                head(&lowered, token, head_index)
            );
        }
    }
}

#[test]
fn inkling2_relative_attention_refusals_are_named() {
    let (tokens, keys) = (3, 4);
    let fixture = fixture(41, tokens, keys);
    let valid = geometry(1.0, 0.8);
    assert_refused(
        attention(&fixture.input(
            tokens,
            keys,
            AttentionGeometry {
                kv_heads: 3,
                ..valid
            },
            AttentionMask::Causal,
        )),
        "kv_heads 3 cannot group 4 query heads",
    );
    assert_refused(
        attention(&fixture.input(tokens, keys, valid, AttentionMask::Sliding { window: 0 })),
        "window must be non-zero",
    );
    for (broken, field) in [
        (
            AttentionGeometry {
                qk_clip: 0.0,
                ..valid
            },
            "qk_clip must be finite and positive",
        ),
        (
            AttentionGeometry {
                rel_clip: f32::NAN,
                ..valid
            },
            "rel_clip must be finite and positive",
        ),
        (
            AttentionGeometry { eps: -1.0, ..valid },
            "eps must be finite and positive",
        ),
    ] {
        assert_refused(
            attention(&fixture.input(tokens, keys, broken, AttentionMask::Causal)),
            field,
        );
    }
    assert_refused(
        attention(&fixture.input(0, keys, valid, AttentionMask::Causal)),
        "tokens must be non-zero",
    );
    let input = fixture.input(tokens, keys, valid, AttentionMask::Causal);
    let short_q = AttentionInput {
        q: &input.q[..input.q.len() - 1],
        ..input
    };
    assert_refused(attention(&short_q), "q length");
    let mut poisoned = fixture.clone();
    poisoned.v[5] = f32::NAN;
    assert_refused(
        attention(&poisoned.input(tokens, keys, valid, AttentionMask::Causal)),
        "v must be finite",
    );
    let input = fixture.input(tokens, keys, valid, AttentionMask::Causal);
    let short_bias = AttentionInput {
        rel_bias: &input.rel_bias[..input.rel_bias.len() - 1],
        ..input
    };
    assert_refused(attention(&short_bias), "rel_bias length");
    let input = fixture.input(tokens, keys, valid, AttentionMask::Causal);
    let short_sink = AttentionInput {
        sink: &input.sink[..2],
        ..input
    };
    assert_refused(attention(&short_sink), "sink length 2 must be 12");
}
