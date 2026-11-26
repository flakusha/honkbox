// Fixture values are small integers by construction; the casts are deliberate.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "fixture values are small and exact by construction"
)]

use super::*;

const TOL: f32 = 2e-4;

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
    geometry: AttentionGeometry,
    mask: AttentionMask,
}

impl Fixture {
    fn new(mask: AttentionMask) -> Self {
        const TOKENS: usize = 4;
        const KEYS: usize = 4;
        const Q_HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const DIM: usize = 4;
        const REL: usize = 4;
        Self {
            q: (0..TOKENS * Q_HEADS * DIM)
                .map(|i| ((i * 7 + 3) % 9) as f32 / 4.0 - 1.0)
                .collect(),
            k: (0..KEYS * KV_HEADS * DIM)
                .map(|i| ((i * 5 + 1) % 7) as f32 / 3.0 - 1.0)
                .collect(),
            v: (0..KEYS * KV_HEADS * DIM)
                .map(|i| ((i * 3 + 2) % 7) as f32 / 3.0 - 1.0)
                .collect(),
            r: (0..TOKENS * Q_HEADS * DIM)
                .map(|i| ((i * 11 + 4) % 6) as f32 / 3.0 - 0.75)
                .collect(),
            q_scale: (0..Q_HEADS * DIM)
                .map(|i| 0.7 + ((i * 3) % 5) as f32 / 10.0)
                .collect(),
            r_scale: vec![0.9; Q_HEADS * DIM],
            v_gain: (0..KV_HEADS * DIM)
                .map(|i| 0.8 + (i % 3) as f32 / 5.0)
                .collect(),
            rel_bias: (0..REL * DIM)
                .map(|i| ((i * 3 + 1) % 7) as f32 / 4.0 - 0.75)
                .collect(),
            sink: (0..TOKENS * Q_HEADS)
                .map(|i| i as f32 / 20.0 - 0.2)
                .collect(),
            geometry: AttentionGeometry {
                q_heads: Q_HEADS,
                kv_heads: KV_HEADS,
                head_dim: DIM,
                rel_slots: REL,
                qk_clip: 1.2,
                rel_clip: 0.8,
                eps: 1e-5,
            },
            mask,
        }
    }

    fn input(&self) -> AttentionInput<'_> {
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
            tokens: 4,
            keys: 4,
            geometry: self.geometry,
            mask: self.mask,
        }
    }
}

// Independent f64 reference: rebuilds every vector per (token, head, key)
// and uses plain summation, without sharing production helpers.
fn reference(input: &AttentionInput<'_>) -> Vec<f32> {
    let g = input.geometry;
    let group = g.q_heads / g.kv_heads;
    let mut result = Vec::with_capacity(input.tokens * g.q_heads * g.head_dim);
    for token in 0..input.tokens {
        for head in 0..g.q_heads {
            let kv_head = head / group;
            let q_off = (token * g.q_heads + head) * g.head_dim;
            let mut qv: Vec<f64> = (0..g.head_dim)
                .map(|d| {
                    f64::from(input.q[q_off + d]) * f64::from(input.q_scale[head * g.head_dim + d])
                })
                .collect();
            let qnorm = qv.iter().map(|x| x * x).sum::<f64>().sqrt();
            if qnorm + 1e-6 > f64::from(g.qk_clip) {
                let factor = f64::from(g.qk_clip) / (qnorm + 1e-6);
                for value in &mut qv {
                    *value *= factor;
                }
            }
            let mut rv: Vec<f64> = (0..g.head_dim)
                .map(|d| {
                    f64::from(input.r[q_off + d]) * f64::from(input.r_scale[head * g.head_dim + d])
                })
                .collect();
            let rnorm = rv.iter().map(|x| x * x).sum::<f64>().sqrt();
            if rnorm + 1e-6 > f64::from(g.rel_clip) {
                let factor = f64::from(g.rel_clip) / (rnorm + 1e-6);
                for value in &mut rv {
                    *value *= factor;
                }
            }
            let mut terms: Vec<(usize, f64)> = Vec::new();
            for key in 0..input.keys {
                let distance = token.abs_diff(key);
                let visible = match input.mask {
                    AttentionMask::Causal => key <= token,
                    AttentionMask::Sliding { window } => key <= token && distance < window,
                };
                if !visible {
                    continue;
                }
                let k_off = (key * g.kv_heads + kv_head) * g.head_dim;
                let mut kv: Vec<f64> = (0..g.head_dim)
                    .map(|d| f64::from(input.k[k_off + d]))
                    .collect();
                let knorm = kv.iter().map(|x| x * x).sum::<f64>().sqrt();
                if knorm + 1e-6 > f64::from(g.qk_clip) {
                    let factor = f64::from(g.qk_clip) / (knorm + 1e-6);
                    for value in &mut kv {
                        *value *= factor;
                    }
                }
                let bucket = distance.min(g.rel_slots - 1);
                let bias: f64 = (0..g.head_dim)
                    .map(|d| rv[d] * f64::from(input.rel_bias[bucket * g.head_dim + d]))
                    .sum();
                let logit: f64 = qv.iter().zip(&kv).map(|(x, y)| x * y).sum::<f64>()
                    / (g.head_dim as f64).sqrt()
                    + bias
                    - f64::from(input.sink[token * g.q_heads + head]);
                terms.push((key, logit));
            }
            let max = terms
                .iter()
                .map(|(_, logit)| *logit)
                .fold(0.0_f64, f64::max);
            let denominators: Vec<f64> =
                terms.iter().map(|(_, logit)| (logit - max).exp()).collect();
            let total: f64 = denominators.iter().sum::<f64>() + (-max).exp();
            for d in 0..g.head_dim {
                let mut value = 0.0_f64;
                for ((key, _), denominator) in terms.iter().zip(&denominators) {
                    let v_off = (key * g.kv_heads + kv_head) * g.head_dim;
                    let squares: f64 = (0..g.head_dim)
                        .map(|i| {
                            let x = f64::from(input.v[v_off + i]);
                            x * x
                        })
                        .sum();
                    let inv = (squares / g.head_dim as f64 + f64::from(g.eps))
                        .sqrt()
                        .recip();
                    value += denominator / total
                        * f64::from(input.v[v_off + d])
                        * inv
                        * f64::from(input.v_gain[kv_head * g.head_dim + d]);
                }
                result.push(value as f32);
            }
        }
    }
    result
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= TOL,
            "element {index}: got {got}, want {want}"
        );
    }
}

#[test]
fn global_causal_gqa_matches_independent_reference() {
    let fixture = Fixture::new(AttentionMask::Causal);
    let actual = attention(&fixture.input()).expect("causal attention");
    assert_close(&actual, &reference(&fixture.input()));
    for head in 0..fixture.geometry.q_heads {
        let offset = head * fixture.geometry.head_dim;
        let norm: f32 = actual[offset..offset + fixture.geometry.head_dim]
            .iter()
            .map(|value| value * value)
            .sum();
        assert!(norm > 1e-8, "head {head} was dropped");
    }
}

#[test]
fn sliding_gqa_matches_independent_reference() {
    let fixture = Fixture::new(AttentionMask::Sliding { window: 2 });
    let actual = attention(&fixture.input()).expect("sliding attention");
    assert_close(&actual, &reference(&fixture.input()));
    let causal = Fixture::new(AttentionMask::Causal);
    assert_ne!(
        actual,
        attention(&causal.input()).expect("causal attention")
    );
}

#[test]
fn clipping_and_sink_subtraction_are_observable() {
    let fixture = Fixture::new(AttentionMask::Causal);
    let baseline = attention(&fixture.input()).expect("baseline");
    let mut wider = fixture.input();
    let geometry = AttentionGeometry {
        qk_clip: 1e6,
        rel_clip: 1e6,
        ..fixture.geometry
    };
    wider.geometry = geometry;
    let unclipped = attention(&wider).expect("unclipped");
    assert_ne!(baseline, unclipped);
    let mut nosink = fixture.input();
    let zeros = vec![0.0; fixture.sink.len()];
    nosink.sink = &zeros;
    assert_ne!(baseline, attention(&nosink).expect("no sink"));
}

fn expect_named(result: Result<Vec<f32>, VkError>, field: &str) {
    match result {
        Err(VkError::Device(message)) => assert!(
            message.contains(field),
            "error {message:?} must name {field}"
        ),
        Ok(_) => panic!("expected named error for {field}"),
        other => panic!("unexpected VkError: {other:?}"),
    }
}

#[test]
fn malformed_geometry_is_refused_by_name() {
    let fixture = Fixture::new(AttentionMask::Causal);
    let mut input = fixture.input();
    input.geometry.q_heads = 3;
    expect_named(attention(&input), "kv_heads");
    let mut input = fixture.input();
    input.q = &fixture.q[..fixture.q.len() - 1];
    expect_named(attention(&input), "q length");
    let mut input = fixture.input();
    input.geometry.qk_clip = 0.0;
    expect_named(attention(&input), "qk_clip");
    let mut sliding = fixture.input();
    sliding.mask = AttentionMask::Sliding { window: 0 };
    expect_named(attention(&sliding), "window");
}
