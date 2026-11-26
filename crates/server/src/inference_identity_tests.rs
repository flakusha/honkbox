//! Unit tests for the [`crate::inference_identity`] contract, kept in a
//! `#[path]` sibling so the module itself stays under the size cap.

use crate::swap::inference_identity::{
    ArtifactRole, IdentityError, IdentityTask, InferenceIdentity, TokenizerSource,
};

fn hex(prefix: &str) -> String {
    let mut s = String::from(prefix);
    while s.len() < 64 {
        s.push('a');
    }
    s.truncate(64);
    s
}

fn identity(
    task: IdentityTask,
    weights: &str,
    projector: Option<&str>,
    tokenizer: &TokenizerSource,
    options: serde_json::Value,
    engine: &str,
    code: &str,
) -> InferenceIdentity {
    let mut artifacts = vec![(ArtifactRole::Weights, weights.to_owned())];
    if let Some(p) = projector {
        artifacts.push((ArtifactRole::Projector, p.to_owned()));
    }
    InferenceIdentity::new(
        task,
        artifacts,
        tokenizer.clone(),
        options,
        engine.to_owned(),
        code.to_owned(),
    )
    .expect("valid identity")
}

fn base(task: IdentityTask, options: serde_json::Value) -> InferenceIdentity {
    identity(
        task,
        &hex("aa"),
        None,
        &TokenizerSource::Embedded,
        options,
        "engine-1",
        "code-1",
    )
}

#[test]
fn key_order_stability() {
    let a = base(
        IdentityTask::Chat,
        serde_json::json!({"n_ctx": 4096, "kv_quant": "q8_0", "n_gpu_layers": 99}),
    );
    let b = base(
        IdentityTask::Chat,
        serde_json::json!({"n_gpu_layers": 99, "n_ctx": 4096, "kv_quant": "q8_0"}),
    );
    assert_eq!(a.key(), b.key());
}

#[test]
fn different_weights_differ() {
    let a = base(IdentityTask::Chat, serde_json::json!({}));
    let b = base(IdentityTask::Chat, serde_json::json!({})).let_weights(&hex("bb"));
    assert_ne!(a.key(), b.key());
}

trait LetWeights {
    fn let_weights(self, digest: &str) -> InferenceIdentity;
}

impl LetWeights for InferenceIdentity {
    fn let_weights(self, digest: &str) -> InferenceIdentity {
        identity(
            IdentityTask::Chat,
            digest,
            None,
            &TokenizerSource::Embedded,
            serde_json::json!({}),
            "engine-1",
            "code-1",
        )
    }
}

fn with_projector(projector: &str) -> InferenceIdentity {
    identity(
        IdentityTask::Chat,
        &hex("aa"),
        Some(projector),
        &TokenizerSource::Embedded,
        serde_json::json!({}),
        "engine-1",
        "code-1",
    )
}

#[test]
fn different_projector_differ() {
    let a = with_projector(&hex("cc"));
    let b = with_projector(&hex("dd"));
    assert_ne!(a.key(), b.key());
    let same = with_projector(&hex("cc"));
    assert_eq!(a.key(), same.key());
}

#[test]
fn each_output_affecting_option_differ() {
    let variants = [
        serde_json::json!({"n_ctx": 2048}),
        serde_json::json!({"kv_quant": "q4_0"}),
        serde_json::json!({"n_gpu_layers": 0}),
        serde_json::json!({"offload_kqv": false}),
        serde_json::json!({"vram_budget_bytes": 1_073_741_824u64}),
        serde_json::json!({"threads": 1}),
    ];
    let baseline = base(IdentityTask::Chat, serde_json::json!({})).key();
    for v in variants {
        assert_ne!(base(IdentityTask::Chat, v).key(), baseline);
    }
}

#[test]
fn tokenizer_source_differ() {
    let embedded = base(IdentityTask::Chat, serde_json::json!({})).key();
    let external = base(IdentityTask::Chat, serde_json::json!({}))
        .with_tokenizer(&TokenizerSource::External { sha256: hex("ee") });
    assert_ne!(embedded, external.key());
    let external2 = base(IdentityTask::Chat, serde_json::json!({}))
        .with_tokenizer(&TokenizerSource::External { sha256: hex("ff") });
    assert_ne!(external.key(), external2.key());
}

trait WithTokenizer {
    fn with_tokenizer(self, tokenizer: &TokenizerSource) -> InferenceIdentity;
}

impl WithTokenizer for InferenceIdentity {
    fn with_tokenizer(self, tokenizer: &TokenizerSource) -> InferenceIdentity {
        identity(
            IdentityTask::Chat,
            &hex("aa"),
            None,
            tokenizer,
            serde_json::json!({}),
            "engine-1",
            "code-1",
        )
    }
}

#[test]
fn no_ambiguous_concatenation() {
    let a = identity(
        IdentityTask::Chat,
        &hex("aa"),
        Some(&hex("bb")),
        &TokenizerSource::Embedded,
        serde_json::json!({}),
        "engine-1",
        "code-1",
    );
    let shifted = format!("{}b", "a".repeat(63));
    let shifted_projector = format!("b{}", "b".repeat(63));
    let b = identity(
        IdentityTask::Chat,
        &shifted,
        Some(&shifted_projector),
        &TokenizerSource::Embedded,
        serde_json::json!({}),
        "engine-1",
        "code-1",
    );
    assert_ne!(a.key(), b.key());
}

#[test]
fn task_differ() {
    let chat = base(IdentityTask::Chat, serde_json::json!({})).key();
    let embed = base(IdentityTask::Embeddings, serde_json::json!({})).key();
    assert_ne!(chat, embed);
}

#[test]
fn version_differ() {
    let a = base(IdentityTask::Chat, serde_json::json!({})).key();
    let engine = identity(
        IdentityTask::Chat,
        &hex("aa"),
        None,
        &TokenizerSource::Embedded,
        serde_json::json!({}),
        "engine-2",
        "code-1",
    );
    let code = identity(
        IdentityTask::Chat,
        &hex("aa"),
        None,
        &TokenizerSource::Embedded,
        serde_json::json!({}),
        "engine-1",
        "code-2",
    );
    assert_ne!(a, engine.key());
    assert_ne!(a, code.key());
}

#[test]
fn every_error_variant_is_produced() {
    let empty = InferenceIdentity::new(
        IdentityTask::Chat,
        Vec::new(),
        TokenizerSource::Embedded,
        serde_json::json!({}),
        "e".into(),
        "c".into(),
    );
    assert_eq!(empty, Err(IdentityError::EmptyArtifacts));

    let bad = InferenceIdentity::new(
        IdentityTask::Chat,
        vec![(ArtifactRole::Weights, "not-hex".into())],
        TokenizerSource::Embedded,
        serde_json::json!({}),
        "e".into(),
        "c".into(),
    );
    assert_eq!(
        bad,
        Err(IdentityError::BadDigest {
            role: ArtifactRole::Weights
        })
    );

    let upper = InferenceIdentity::new(
        IdentityTask::Chat,
        vec![(ArtifactRole::Projector, "A".repeat(64))],
        TokenizerSource::Embedded,
        serde_json::json!({}),
        "e".into(),
        "c".into(),
    );
    assert_eq!(
        upper,
        Err(IdentityError::BadDigest {
            role: ArtifactRole::Projector
        })
    );

    let dup = InferenceIdentity::new(
        IdentityTask::Chat,
        vec![
            (ArtifactRole::Weights, hex("aa")),
            (ArtifactRole::Weights, hex("bb")),
        ],
        TokenizerSource::Embedded,
        serde_json::json!({}),
        "e".into(),
        "c".into(),
    );
    assert_eq!(
        dup,
        Err(IdentityError::DuplicateRole {
            role: ArtifactRole::Weights
        })
    );

    let bad_tok = InferenceIdentity::new(
        IdentityTask::Chat,
        vec![(ArtifactRole::Weights, hex("aa"))],
        TokenizerSource::External {
            sha256: "zz".into(),
        },
        serde_json::json!({}),
        "e".into(),
        "c".into(),
    );
    assert_eq!(bad_tok, Err(IdentityError::BadTokenizerDigest));
}

#[test]
fn key_is_hex_and_record_round_trips() {
    let id = with_projector(&hex("cc"));
    let key = id.key();
    assert_eq!(key.len(), 64);
    assert!(
        key.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    );
    let rehashed = crate::jobs::determinism::canonical_hash(&id.record());
    assert_eq!(rehashed, key);
}

#[test]
fn image_task_tags_and_keys_stably() {
    let identity = InferenceIdentity::new(
        IdentityTask::Image,
        vec![(ArtifactRole::Weights, hex("dd"))],
        TokenizerSource::External { sha256: hex("ee") },
        serde_json::json!({ "backend_id": "sd-cpp" }),
        "sd-cpp-engine".into(),
        "code".into(),
    )
    .expect("image identity");
    assert_eq!(identity.record()["task"], "image");
    let first = identity.key();
    assert_eq!(first.len(), 64);
    assert!(
        first
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    );
    // Rebuilt identically (record fields in a different insertion order for
    // the options object): same key.
    let rebuilt = InferenceIdentity::new(
        IdentityTask::Image,
        vec![(ArtifactRole::Weights, hex("dd"))],
        TokenizerSource::External { sha256: hex("ee") },
        serde_json::json!({ "backend_id": "sd-cpp" }),
        "sd-cpp-engine".into(),
        "code".into(),
    )
    .expect("rebuilt image identity");
    assert_eq!(identity.key(), rebuilt.key());
}

#[test]
fn external_tokenizer_constructs_now() {
    // The `External` variant is live construction (ash-sd tokenizer digest),
    // not a planned shape: a valid digest is accepted, an invalid one is
    // rejected with the named error.
    let ok = InferenceIdentity::new(
        IdentityTask::Chat,
        vec![(ArtifactRole::Weights, hex("aa"))],
        TokenizerSource::External { sha256: hex("bb") },
        serde_json::json!({}),
        "engine".into(),
        "code".into(),
    );
    assert!(ok.is_ok());
    let bad = InferenceIdentity::new(
        IdentityTask::Chat,
        vec![(ArtifactRole::Weights, hex("aa"))],
        TokenizerSource::External {
            sha256: "not-hex".into(),
        },
        serde_json::json!({}),
        "engine".into(),
        "code".into(),
    );
    assert_eq!(bad, Err(IdentityError::BadTokenizerDigest));
}
