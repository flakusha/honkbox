use super::*;

#[test]
fn file_sha256_tracks_content_with_a_bounded_buffer() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-cache-digest-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let a = dir.join("a.json");
    let b = dir.join("b.json");
    std::fs::write(&a, b"vocab-a").expect("write a");
    std::fs::write(&b, b"vocab-b").expect("write b");
    let digest_a = file_sha256(&a).expect("digest a");
    let digest_b = file_sha256(&b).expect("digest b");
    assert_eq!(digest_a.len(), 64);
    assert_ne!(digest_a, digest_b);
    assert!(file_sha256(&dir.join("missing")).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn resolver_maps_digest_outcomes() {
    // Stub backend never reads a file or tokenizer assets.
    assert!(matches!(
        startup_checkpoint_identity("stub", None, None),
        StartupCheckpointIdentity::Stub
    ));
    // A missing entry (no digest attempt) and any digest failure bypass.
    assert!(matches!(
        startup_checkpoint_identity("sd-cpp", None, None),
        StartupCheckpointIdentity::Unverifiable
    ));
    assert!(matches!(
        startup_checkpoint_identity(
            "sd-cpp",
            None,
            Some(Err(
                crate::downloads::ArtifactDigestError::ChangedDuringHash
            ))
        ),
        StartupCheckpointIdentity::Unverifiable
    ));
    assert!(matches!(
        startup_checkpoint_identity(
            "sd-cpp",
            None,
            Some(Err(crate::downloads::ArtifactDigestError::Io(
                "gone".to_owned()
            )))
        ),
        StartupCheckpointIdentity::Unverifiable
    ));
    // A verified digest yields a usable image identity with an `image`
    // task tag. Non-ash backends carry an embedded tokenizer.
    let digest = "a".repeat(64);
    match startup_checkpoint_identity("sd-cpp", None, Some(Ok(digest.clone()))) {
        StartupCheckpointIdentity::Verified(identity) => {
            assert_eq!(identity.key().len(), 64);
            let record = identity.record();
            assert_eq!(record["task"], "image");
            assert_eq!(record["tokenizer"], serde_json::json!("embedded"));
        }
        other => panic!("expected Verified, got {other:?}"),
    }
    // ash-sd requires real tokenizer content: missing is not "none".
    assert!(matches!(
        startup_checkpoint_identity("ash-sd", None, Some(Ok(digest.clone()))),
        StartupCheckpointIdentity::Unverifiable
    ));
    match startup_checkpoint_identity("ash-sd", Some("vocab:merges"), Some(Ok(digest))) {
        StartupCheckpointIdentity::Verified(identity) => {
            assert!(identity.record()["tokenizer"]["external"]["sha256"].is_string());
        }
        other => panic!("expected Verified, got {other:?}"),
    }
}

#[test]
fn cache_key_separates_model_identity_lora_and_tokenizer() {
    let req: ImagesGenerationRequest =
        serde_json::from_value(serde_json::json!({ "prompt": "x" })).expect("request");
    let base = generation_cache_key(
        "ash-sd",
        "model-a",
        &req,
        "identity-a",
        "tokenizer-a",
        "lora-a",
    );
    assert_eq!(
        base,
        generation_cache_key(
            "ash-sd",
            "model-a",
            &req,
            "identity-a",
            "tokenizer-a",
            "lora-a"
        )
    );
    assert_ne!(
        base,
        generation_cache_key(
            "ash-sd",
            "model-b",
            &req,
            "identity-a",
            "tokenizer-a",
            "lora-a"
        )
    );
    assert_ne!(
        base,
        generation_cache_key(
            "ash-sd",
            "model-a",
            &req,
            "identity-b",
            "tokenizer-a",
            "lora-a"
        )
    );
    assert_ne!(
        base,
        generation_cache_key(
            "ash-sd",
            "model-a",
            &req,
            "identity-a",
            "tokenizer-b",
            "lora-a"
        )
    );
    assert_ne!(
        base,
        generation_cache_key(
            "ash-sd",
            "model-a",
            &req,
            "identity-a",
            "tokenizer-a",
            "lora-b"
        )
    );
}
