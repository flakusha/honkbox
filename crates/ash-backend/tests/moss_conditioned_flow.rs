//! Composition proof: bound MOSS conditioning feeds the stacked flow loop.
//!
//! Resource contract: every test builds its own in-memory tokenizer, hidden
//! vectors and synthetic weights. No device, file, port, global or shared
//! fixture is used; tests are order-independent under the default runner.
#![cfg(feature = "ash-compute")]

use honkbox_ash_backend::VkError;
use honkbox_ash_backend::dit::DitBlockWeights;
#[cfg(feature = "ash-llm")]
use honkbox_ash_backend::llm::qwen35::{
    ProjectionWeight, Qwen35DenseWeights, Qwen35GdnWeights, Qwen35Geometry, Qwen35LayerWeights,
};
#[cfg(feature = "ash-llm")]
use honkbox_ash_backend::moss_conditioning::condition_with_qwen_prefill;
use honkbox_ash_backend::moss_conditioning::{MossConditioningSpec, condition};
use honkbox_ash_backend::moss_flow::{MossFlowConfig, run_conditioned_stacked_flow};
use honkbox_ash_backend::moss_image::{MossStackWeights, MossTextWeights, MossTinyConfig};
use honkbox_ash_backend::tokenizer::{
    SpecialTokenMeta, Tokenizer, TokenizerMetadata, UnigramAsset, UnigramToken,
};

fn tok(text: &str, score: f64) -> UnigramToken {
    UnigramToken {
        token: text.to_owned(),
        score,
    }
}

fn meta(name: &str, id: u32) -> SpecialTokenMeta {
    SpecialTokenMeta {
        name: name.to_owned(),
        id,
    }
}

fn tokenizer() -> Tokenizer {
    let asset = UnigramAsset {
        tokens: vec![
            tok("<bos>", 0.0),
            tok("<eos>", 0.0),
            tok("<unk>", 0.0),
            tok("<user_start>", 0.0),
            tok("<user_end>", 0.0),
            tok("a", -0.5),
        ],
    };
    let metadata = TokenizerMetadata {
        specials: vec![
            meta("bos", 0),
            meta("eos", 1),
            meta("unk", 2),
            meta("user_start", 3),
            meta("user_end", 4),
        ],
        ..TokenizerMetadata::default()
    };
    Tokenizer::qwen35(asset, metadata).expect("qwen35 profile")
}

fn vec_of(len: usize, value: f32) -> Vec<f32> {
    vec![value; len]
}

fn pattern(len: usize, modulo: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let offset = u8::try_from(index % modulo).expect("modulo fits u8");
            scale * (1.0 + f32::from(offset))
        })
        .collect()
}

fn select_weights(len: usize, cols: usize, modulo: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let row = index / cols;
            let col = index % cols;
            if col % modulo == row { 0.5 } else { 0.0 }
        })
        .collect()
}

fn tiny() -> (MossTinyConfig, MossStackWeights) {
    let spec = MossTinyConfig {
        width: 4,
        heads: 1,
        head_dim: 4,
        ffn_width: 8,
        freq_dim: 4,
        height: 1,
        width_sites: 1,
        latent_channels: 4,
    };
    let text = || MossTextWeights {
        qkv: select_weights(48, 12, 4),
        out: select_weights(16, 4, 4),
        ffn: select_weights(64, 16, 8),
        ffn_down: select_weights(32, 4, 4),
    };
    let block = || DitBlockWeights {
        ada: vec_of(96, 0.01),
        qkv: vec_of(48, 0.02),
        qk_gain: vec_of(4, 1.0),
        out: vec_of(16, 0.02),
        ffn: vec_of(64, 0.01),
        ffn_down: vec_of(32, 0.01),
    };
    let weights = MossStackWeights {
        time0: vec_of(16, 0.02),
        time2: vec_of(16, 0.02),
        head: vec_of(32, 0.01),
        text: [text(), text()],
        blocks: vec![block(), block()],
        latent_in: vec_of(16, 0.01),
        final_linear: vec_of(16, 0.01),
    };
    (spec, weights)
}

fn run(
    positive: &[f32],
    negative: &[f32],
    config: &MossFlowConfig,
) -> Result<(Vec<f32>, honkbox_ash_backend::moss_flow::FlowTrace), VkError> {
    let tokenizer = tokenizer();
    let spec = MossConditioningSpec {
        text_width: 4,
        max_tokens: 16,
    };
    let bound = condition(&tokenizer, "a", positive, spec).expect("conditioning");
    let (tiny_spec, weights) = tiny();
    run_conditioned_stacked_flow(
        &[0.1_f32, 0.2, -0.1, 0.3],
        &bound,
        negative,
        &tiny_spec,
        &weights,
        config,
        &[1],
        |_| false,
    )
}

#[test]
fn conditioned_flow_runs_and_uses_unconditional_hidden() {
    let tokenizer = tokenizer();
    let positive = pattern(20, 3, 0.05);
    let bound = condition(
        &tokenizer,
        "a",
        &positive,
        MossConditioningSpec {
            text_width: 4,
            max_tokens: 16,
        },
    )
    .expect("conditioning");
    assert!(bound.valid_tokens() > 1);
    let (tiny_spec, weights) = tiny();
    let config = MossFlowConfig {
        steps: 2,
        ..MossFlowConfig::default()
    };

    let (first, trace) = run_conditioned_stacked_flow(
        &[0.1_f32, 0.2, -0.1, 0.3],
        &bound,
        &pattern(20, 4, 0.1),
        &tiny_spec,
        &weights,
        &config,
        &[1],
        |_| false,
    )
    .expect("CFG run");
    assert!(first.iter().all(|value| value.is_finite()));
    assert_eq!(trace.steps, 1);
    assert_eq!(trace.positive_calls, 1);
    assert_eq!(trace.negative_calls, 1);
    assert_eq!(trace.layers_positive, 2);
    assert_eq!(trace.layers_negative, 1);

    let (second, _) = run_conditioned_stacked_flow(
        &[0.1_f32, 0.2, -0.1, 0.3],
        &bound,
        &pattern(20, 5, 0.9),
        &tiny_spec,
        &weights,
        &config,
        &[1],
        |_| false,
    )
    .expect("second CFG run");
    assert_ne!(
        first, second,
        "negative hidden states must affect CFG output"
    );
}

#[test]
fn conditioned_flow_cfg_one_ignores_negative_hidden() {
    let config = MossFlowConfig {
        steps: 2,
        cfg: 1.0,
        ..MossFlowConfig::default()
    };
    let first = run(&pattern(20, 3, 0.05), &pattern(20, 4, 0.1), &config).expect("first");
    let second = run(&pattern(20, 3, 0.05), &pattern(20, 5, 0.9), &config).expect("second");
    assert_eq!(first.0, second.0);
    assert_eq!(first.1.negative_calls, 0);
}

#[test]
fn conditioned_flow_refuses_geometry_mismatches() {
    let tokenizer = tokenizer();
    let wide_hidden = vec_of(40, 0.05);
    let bound = condition(
        &tokenizer,
        "a",
        &wide_hidden,
        MossConditioningSpec {
            text_width: 8,
            max_tokens: 16,
        },
    )
    .expect("wide conditioning");
    let (tiny_spec, weights) = tiny();
    let config = MossFlowConfig {
        steps: 2,
        ..MossFlowConfig::default()
    };

    let width_error = run_conditioned_stacked_flow(
        &[0.1_f32, 0.2, -0.1, 0.3],
        &bound,
        &vec_of(40, 0.1),
        &tiny_spec,
        &weights,
        &config,
        &[1],
        |_| false,
    )
    .expect_err("width mismatch");
    assert!(width_error.to_string().contains("conditioning"));

    let positive = vec_of(20, 0.05);
    let bound = condition(
        &tokenizer,
        "a",
        &positive,
        MossConditioningSpec {
            text_width: 4,
            max_tokens: 16,
        },
    )
    .expect("conditioning");
    let (image, trace) = run_conditioned_stacked_flow(
        &[0.1_f32, 0.2, -0.1, 0.3],
        &bound,
        &vec_of(16, 0.1),
        &tiny_spec,
        &weights,
        &config,
        &[1],
        |_| false,
    )
    .expect("unequal negative rows");
    assert_eq!(image.len(), 4);
    assert_eq!(trace.negative_calls, 1);
}

#[cfg(feature = "ash-llm")]
fn qwen_geometry() -> Qwen35Geometry {
    Qwen35Geometry {
        hidden: 4,
        heads: 1,
        kv_heads: 1,
        head_dim: 4,
        rotary_dim: 4,
        theta: 10_000.0,
        eps: 1e-5,
        gdn_kernel: 3,
        gdn_key_heads: 0,
        gdn_value_heads: 0,
        gdn_head_dim: 0,
        ffn_width: 8,
        max_tokens: 16,
    }
}

#[cfg(feature = "ash-llm")]
fn qwen_weights() -> Qwen35DenseWeights {
    Qwen35DenseWeights {
        embedding: pattern(16 * 4, 5, 0.01),
        layers: vec![Qwen35LayerWeights {
            pre_norm: vec_of(4, 1.0),
            ffn_norm: vec_of(4, 1.0),
            gdn: Some(Qwen35GdnWeights {
                qkv: ProjectionWeight::from(pattern(4 * 12, 3, 0.02)),
                conv: pattern(12 * 3, 3, 0.02),
                conv_bias: pattern(12, 5, 0.02),
                gate: ProjectionWeight::from(pattern(4 * 4, 3, 0.02)),
                beta: ProjectionWeight::from(pattern(4 * 4, 3, 0.02)),
                alpha: ProjectionWeight::from(pattern(4 * 4, 3, 0.02)),
                a: vec![-1.0],
                dt: pattern(1, 7, 0.02),
                out: ProjectionWeight::from(pattern(4 * 4, 3, 0.02)),
                norm: Vec::new(),
            }),
            attention: None,
            gate_up: ProjectionWeight::from(pattern(4 * 16, 5, 0.02)),
            down: ProjectionWeight::from(pattern(8 * 4, 5, 0.02)),
        }],
        final_norm: vec_of(4, 1.0),
        output_head: None,
    }
}

#[cfg(feature = "ash-llm")]
#[test]
fn conditioned_flow_consumes_shared_qwen_prefill() {
    let tokenizer = tokenizer();
    let bound = condition_with_qwen_prefill(
        &tokenizer,
        "a",
        &qwen_geometry(),
        &qwen_weights(),
        MossConditioningSpec {
            text_width: 4,
            max_tokens: 16,
        },
    )
    .expect("prefill conditioning");
    let (tiny_spec, weights) = tiny();
    let (out, trace) = run_conditioned_stacked_flow(
        &[0.1_f32, 0.2, -0.1, 0.3],
        &bound,
        &pattern(bound.hidden.len(), 4, 0.1),
        &tiny_spec,
        &weights,
        &MossFlowConfig {
            steps: 2,
            ..MossFlowConfig::default()
        },
        &[1],
        |_| false,
    )
    .expect("CFG run");
    assert_eq!(out.len(), 4);
    assert!(out.iter().all(|value| value.is_finite()));
    assert_eq!(trace.steps, 1);
    assert_eq!(trace.positive_calls, 1);
}
