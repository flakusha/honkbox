//! Deterministic tests for MOSS conditioning binding.
//!
//! Resource contract: every test builds its own in-memory tokenizer and hidden
//! buffer. No device, port, file, global state or shared fixture is used, so
//! tests are order-independent and safe under the default parallel runner.
#![cfg(feature = "ash-compute")]
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "small hand-computed embedding fixtures use exact f32 values"
)]

#[cfg(feature = "ash-llm")]
use honkbox_ash_backend::llm::qwen35::{
    ProjectionWeight, Qwen35DenseWeights, Qwen35GdnWeights, Qwen35Geometry, Qwen35LayerWeights,
};
#[cfg(feature = "ash-llm")]
use honkbox_ash_backend::moss_conditioning::condition_with_qwen_prefill;
use honkbox_ash_backend::moss_conditioning::{
    MOSS_MAX_TOKENS, MOSS_TEXT_WIDTH, MossConditioningError, MossConditioningSpec, condition,
};
use honkbox_ash_backend::moss_manifest::{Component, MossFlavor, MossGeometry, MossManifest};
use honkbox_ash_backend::tokenizer::{
    SpecialTokenMeta, Tokenizer, TokenizerError, TokenizerMetadata, UnigramAsset, UnigramToken,
};
use std::path::PathBuf;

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

fn qwen_tokenizer() -> Tokenizer {
    let asset = UnigramAsset {
        tokens: vec![
            tok("<bos>", 0.0),
            tok("<eos>", 0.0),
            tok("<unk>", 0.0),
            tok("<user_start>", 0.0),
            tok("<user_end>", 0.0),
            tok("{", -1.0),
            tok("}", -1.0),
            tok("\"", -1.0),
            tok("b", -1.0),
            tok(":", -1.0),
            tok("1", -1.0),
            tok("a", -1.0),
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

fn spec() -> MossConditioningSpec {
    MossConditioningSpec {
        text_width: 4,
        max_tokens: 16,
    }
}

#[test]
fn conditioning_preserves_json_prompt_and_masks_padding() {
    let tokenizer = qwen_tokenizer();
    let prompt = r#"{"b":1}"#;
    let direct = tokenizer.encode(prompt, 16).expect("direct").ids;
    assert!(
        direct.len() > 1,
        "fixture must produce several prompt tokens"
    );

    let rows = direct.len() + 3;
    let hidden: Vec<f32> = (0..rows * 4).map(|i| i as f32 * 0.01).collect();
    let bound = condition(&tokenizer, prompt, &hidden, spec()).expect("conditioning");

    assert_eq!(bound.rows, rows);
    assert_eq!(bound.width, 4);
    assert_eq!(bound.valid_tokens(), bound.token_ids.len());
    assert_eq!(bound.mask.len(), rows * rows);
    let position = bound
        .token_ids
        .windows(direct.len())
        .position(|window| window == direct.as_slice())
        .expect("raw JSON must survive the template");
    assert!(position > 0, "template control token must precede prompt");

    for query in 0..rows {
        for key in 0..rows {
            let expected =
                query < bound.valid_tokens() && key <= query && key < bound.valid_tokens();
            assert_eq!(bound.visible(query, key), expected);
        }
    }
    assert!(!bound.visible(rows, 0), "out-of-range query is invisible");
}

#[test]
fn conditioning_refuses_wrong_rows_width_and_nonfinite_states() {
    let tokenizer = qwen_tokenizer();
    let prompt = r#"{"b":1}"#;

    assert!(matches!(
        condition(&tokenizer, prompt, &[], spec()),
        Err(MossConditioningError::ZeroRows)
    ));
    assert!(matches!(
        condition(&tokenizer, prompt, &[0.0; 5], spec()),
        Err(MossConditioningError::WidthMismatch {
            width: 4,
            remainder: 1,
        })
    ));
    assert!(matches!(
        condition(&tokenizer, "", &[0.0; 4], spec()),
        Err(MossConditioningError::EmptyPrompt)
    ));
    let mut nonfinite = vec![0.0; 8];
    nonfinite[3] = f32::NAN;
    assert!(matches!(
        condition(&tokenizer, prompt, &nonfinite, spec()),
        Err(MossConditioningError::NonFinite { index: 3 })
    ));
    assert!(matches!(
        condition(
            &tokenizer,
            prompt,
            &[0.0; 4],
            MossConditioningSpec {
                text_width: 0,
                ..spec()
            }
        ),
        Err(MossConditioningError::InvalidSpec(_))
    ));
}

#[test]
fn conditioning_refuses_short_hidden_state_and_overlimit_inputs() {
    let tokenizer = qwen_tokenizer();
    let prompt = r#"{"b":1}"#;

    assert!(matches!(
        condition(&tokenizer, prompt, &[0.0; 4], spec()),
        Err(MossConditioningError::RowMismatch { .. })
    ));
    assert!(matches!(
        condition(
            &tokenizer,
            prompt,
            &[0.0; 16],
            MossConditioningSpec {
                max_tokens: 3,
                ..spec()
            }
        ),
        Err(MossConditioningError::TooManyRows { .. })
    ));
    assert!(matches!(
        condition(
            &tokenizer,
            prompt,
            &[0.0; 8],
            MossConditioningSpec {
                max_tokens: 2,
                ..spec()
            }
        ),
        Err(MossConditioningError::Tokenizer(
            TokenizerError::TooLong { .. }
        ))
    ));
}

#[test]
fn conditioning_binding_is_owned_and_does_not_alias_caller_ids() {
    let tokenizer = qwen_tokenizer();
    let prompt = "a";
    let hidden = [0.0_f32; 16];
    let first = condition(&tokenizer, prompt, &hidden, spec()).expect("first");
    let second = condition(&tokenizer, prompt, &hidden, spec()).expect("second");
    assert_eq!(first.token_ids, second.token_ids);
    assert_eq!(first.mask, second.mask);
    assert_eq!(first.hidden.as_ptr(), hidden.as_ptr());
}

#[cfg(feature = "ash-llm")]
fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let phase = ((index + seed * 5) % 13) as f32 / 13.0;
            (phase - 0.5) * 0.2
        })
        .collect()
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
        embedding: values(16 * 4, 1),
        layers: vec![Qwen35LayerWeights {
            pre_norm: vec![1.0; 4],
            ffn_norm: vec![1.0; 4],
            gdn: Some(Qwen35GdnWeights {
                qkv: ProjectionWeight::from(values(4 * 12, 2)),
                conv: values(12 * 3, 3),
                conv_bias: values(12, 10),
                gate: ProjectionWeight::from(values(4 * 4, 4)),
                beta: ProjectionWeight::from(values(4 * 4, 5)),
                alpha: ProjectionWeight::from(values(4 * 4, 6)),
                a: vec![-1.0],
                dt: values(1, 11),
                out: ProjectionWeight::from(values(4 * 4, 7)),
                norm: Vec::new(),
            }),
            attention: None,
            gate_up: ProjectionWeight::from(values(4 * 16, 8)),
            down: ProjectionWeight::from(values(8 * 4, 9)),
        }],
        final_norm: vec![1.0; 4],
        output_head: None,
    }
}

#[cfg(feature = "ash-llm")]
#[test]
fn condition_with_prefill_owns_rows_and_keeps_template_mask() {
    let tokenizer = qwen_tokenizer();
    let bound = condition_with_qwen_prefill(
        &tokenizer,
        r#"{"b":1}"#,
        &qwen_geometry(),
        &qwen_weights(),
        spec(),
    )
    .expect("prefill conditioning");
    assert!(bound.token_ids.len() > 1);
    assert_eq!(bound.rows, bound.token_ids.len());
    assert_eq!(bound.hidden.len(), bound.rows * bound.width);
    assert!(bound.hidden.iter().all(|value| value.is_finite()));
    assert!(bound.visible(0, 0));
    assert!(bound.visible(1, 0));
    assert!(!bound.visible(0, 1));
    assert!(!bound.visible(bound.rows, 0));
}

#[cfg(feature = "ash-llm")]
#[test]
fn condition_with_prefill_refuses_geometry_and_weight_mismatch() {
    let tokenizer = qwen_tokenizer();
    let wrong_width = MossConditioningSpec {
        text_width: 8,
        ..spec()
    };
    assert!(matches!(
        condition_with_qwen_prefill(
            &tokenizer,
            "a",
            &qwen_geometry(),
            &qwen_weights(),
            wrong_width,
        ),
        Err(MossConditioningError::InvalidSpec(_))
    ));
    let mut weights = qwen_weights();
    weights.layers[0].pre_norm.clear();
    assert!(matches!(
        condition_with_qwen_prefill(&tokenizer, "a", &qwen_geometry(), &weights, spec(),),
        Err(MossConditioningError::Prefill(_))
    ));
}

fn manifest(text_width: usize) -> MossManifest {
    let component = || Component {
        path: PathBuf::from("component.safetensors"),
        sha256: "00".repeat(32),
        license: "MIT".to_owned(),
    };
    MossManifest {
        flavor: MossFlavor::Base,
        geometry: MossGeometry {
            width: 64,
            depth: 2,
            text_width,
            latent_channels: 4,
        },
        dit: component(),
        qwen: component(),
        vae: component(),
        tokenizer: component(),
    }
}

#[test]
fn conditioning_spec_from_manifest_binds_real_text_width() {
    let spec = MossConditioningSpec::from_manifest(&manifest(MOSS_TEXT_WIDTH)).expect("spec");
    assert_eq!(spec.text_width, MOSS_TEXT_WIDTH);
    assert_eq!(spec.max_tokens, MOSS_MAX_TOKENS);
    assert!(MossConditioningSpec::from_manifest(&manifest(4095)).is_err());
}

#[test]
fn conditioning_projects_hidden_to_flow_width() {
    let tokenizer = qwen_tokenizer();
    let hidden: Vec<f32> = (0..16).map(|index| (index + 1) as f32).collect();
    let bound = condition(&tokenizer, "a", &hidden, spec()).expect("conditioning");
    let projection = [1.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let projected = bound.project_hidden(2, &projection).expect("projection");
    assert_eq!(projected.len(), bound.rows * 2);
    for row in 0..bound.rows {
        assert_eq!(projected[row * 2], hidden[row * 4]);
        assert_eq!(projected[row * 2 + 1], hidden[row * 4 + 1]);
    }
    assert!(bound.project_hidden(0, &projection).is_err());
    assert!(bound.project_hidden(2, &projection[..7]).is_err());
}
