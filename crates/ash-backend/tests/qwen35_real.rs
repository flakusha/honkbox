//! Opt-in real hidden-state fixture for the shared Qwen3.5 prefill.
//!
//! Set `HONKBOX_ASH_QWEN35_FIXTURE` to an operator-supplied JSON file with
//! geometry, weights, token IDs and expected final-normed rows. No artifact is
//! downloaded, bundled or guessed; an optional
//! `HONKBOX_ASH_QWEN35_FIXTURE_SHA256` pins the fixture identity.

#![cfg(feature = "ash-llm")]

use honkbox_ash_backend::llm::qwen35::{
    ProjectionWeight, Qwen35AttentionWeights, Qwen35DenseWeights, Qwen35GdnWeights, Qwen35Geometry,
    Qwen35LayerWeights, prefill,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
struct Geometry {
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    eps: f32,
    gdn_kernel: usize,
    ffn_width: usize,
    max_tokens: usize,
}

impl From<Geometry> for Qwen35Geometry {
    fn from(value: Geometry) -> Self {
        Self {
            hidden: value.hidden,
            heads: value.heads,
            kv_heads: value.kv_heads,
            head_dim: value.head_dim,
            rotary_dim: value.rotary_dim,
            theta: value.theta,
            eps: value.eps,
            gdn_kernel: value.gdn_kernel,
            gdn_key_heads: 0,
            gdn_value_heads: 0,
            gdn_head_dim: 0,
            ffn_width: value.ffn_width,
            max_tokens: value.max_tokens,
        }
    }
}

#[derive(Debug, Deserialize)]
struct Gdn {
    qkv: Vec<f32>,
    conv: Vec<f32>,
    conv_bias: Vec<f32>,
    gate: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
    a: Vec<f32>,
    dt: Vec<f32>,
    out: Vec<f32>,
}

impl From<Gdn> for Qwen35GdnWeights {
    fn from(value: Gdn) -> Self {
        Self {
            qkv: ProjectionWeight::from(value.qkv),
            conv: value.conv,
            conv_bias: value.conv_bias,
            gate: ProjectionWeight::from(value.gate),
            beta: ProjectionWeight::from(value.beta),
            alpha: ProjectionWeight::from(value.alpha),
            a: value.a,
            dt: value.dt,
            out: ProjectionWeight::from(value.out),
            norm: Vec::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct Attention {
    qkv: Vec<f32>,
    gate: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Vec<f32>,
}

impl From<Attention> for Qwen35AttentionWeights {
    fn from(value: Attention) -> Self {
        Self {
            qkv: ProjectionWeight::from(value.qkv),
            gate: ProjectionWeight::from(value.gate),
            q_norm: value.q_norm,
            k_norm: value.k_norm,
            out: ProjectionWeight::from(value.out),
        }
    }
}

#[derive(Debug, Deserialize)]
struct Layer {
    pre_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gdn: Option<Gdn>,
    attention: Option<Attention>,
    gate_up: Vec<f32>,
    down: Vec<f32>,
}

impl From<Layer> for Qwen35LayerWeights {
    fn from(value: Layer) -> Self {
        Self {
            pre_norm: value.pre_norm,
            ffn_norm: value.ffn_norm,
            gdn: value.gdn.map(Into::into),
            attention: value.attention.map(Into::into),
            gate_up: ProjectionWeight::from(value.gate_up),
            down: ProjectionWeight::from(value.down),
        }
    }
}

#[derive(Debug, Deserialize)]
struct Weights {
    embedding: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    #[serde(default)]
    output_head: Option<Vec<f32>>,
}

impl From<Weights> for Qwen35DenseWeights {
    fn from(value: Weights) -> Self {
        Self {
            embedding: value.embedding,
            layers: value.layers.into_iter().map(Into::into).collect(),
            final_norm: value.final_norm,
            output_head: value.output_head.map(ProjectionWeight::from),
        }
    }
}

#[derive(Debug, Deserialize)]
struct Fixture {
    geometry: Geometry,
    weights: Weights,
    token_ids: Vec<u32>,
    expected: Vec<f32>,
    #[serde(default = "default_tolerance")]
    tolerance: f32,
}

fn default_tolerance() -> f32 {
    1e-4
}

#[test]
#[ignore = "opt-in: needs HONKBOX_ASH_QWEN35_FIXTURE with operator weights and expected rows"]
fn qwen35_real_hidden_state_fixture() {
    let path = std::env::var_os("HONKBOX_ASH_QWEN35_FIXTURE")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .expect("real fixture requires HONKBOX_ASH_QWEN35_FIXTURE");
    let bytes = fs::read(&path).expect("read Qwen35 fixture");
    let digest = Sha256::digest(&bytes)
        .iter()
        .fold(String::with_capacity(64), |mut acc, byte| {
            write!(acc, "{byte:02x}").expect("write digest hex");
            acc
        });
    if let Ok(expected) = std::env::var("HONKBOX_ASH_QWEN35_FIXTURE_SHA256") {
        assert_eq!(
            digest,
            expected.trim().to_ascii_lowercase(),
            "fixture digest mismatch"
        );
    }
    let fixture: Fixture = serde_json::from_slice(&bytes).expect("parse Qwen35 fixture");
    let geometry: Qwen35Geometry = fixture.geometry.into();
    let weights: Qwen35DenseWeights = fixture.weights.into();
    let valid = vec![true; fixture.token_ids.len()];
    let actual = prefill(&fixture.token_ids, &valid, &geometry, &weights).expect("prefill");
    assert_eq!(actual.len(), fixture.expected.len());
    let max_abs = actual
        .iter()
        .zip(&fixture.expected)
        .fold(0.0_f32, |max, (value, expected)| {
            max.max((value - expected).abs())
        });
    println!(
        "qwen35 real fixture: digest={digest} tokens={} max_abs={max_abs:e} tolerance={:e}",
        fixture.token_ids.len(),
        fixture.tolerance
    );
    assert!(
        max_abs <= fixture.tolerance,
        "hidden rows differ from reference (digest={digest}, max_abs={max_abs:e})"
    );
}
