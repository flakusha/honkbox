//! Verbatim test bodies extracted from `swap_tests_identity.rs`.

use super::*;

#[test]
fn weight_replacement_changes_identity() {
    let (dir, cat, slug) = fixture("weights-change");
    let resolver = catalog_identity_resolver(Arc::clone(&cat), CachePolicy::default());
    let before = resolver(&slug, None).expect("identity resolved").key;
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"v2");
    bump_mtime(&weights);
    let after = resolver(&slug, None).expect("identity resolved").key;
    assert_ne!(before, after);
}

#[test]
fn mmproj_replacement_changes_identity() {
    let (dir, cat, slug) = fixture("mmproj-change");
    write_file(&dir.join("mmproj-proj.gguf"), b"mm1");
    let resolver = catalog_identity_resolver(Arc::clone(&cat), CachePolicy::default());
    let before = resolver(&slug, None).expect("identity resolved").key;
    let mmproj = dir.join("mmproj-proj.gguf");
    write_file(&mmproj, b"mm2");
    bump_mtime(&mmproj);
    let after = resolver(&slug, None).expect("identity resolved").key;
    if honkbox_llm_worker::VISION_COMPILED {
        assert_ne!(before, after);
    } else {
        assert_eq!(
            before, after,
            "without the `vision` feature no mmproj is discovered or loaded, so projector bytes cannot affect identity (build config: VISION_COMPILED = false)"
        );
    }
}
#[test]
fn n_ctx_change_changes_identity() {
    let (_dir, cat, slug) = fixture("n-ctx-change");
    let before = {
        let resolver = catalog_identity_resolver(Arc::clone(&cat), knobs(&slug, Some(4096), None));
        resolver(&slug, None).expect("identity resolved").key
    };
    let after = {
        let resolver = catalog_identity_resolver(Arc::clone(&cat), knobs(&slug, Some(8192), None));
        resolver(&slug, None).expect("identity resolved").key
    };
    assert_ne!(before, after);
}

#[test]
fn kv_quant_change_changes_identity() {
    let (_dir, cat, slug) = fixture("kv-quant-change");
    let before = {
        let resolver = catalog_identity_resolver(Arc::clone(&cat), knobs(&slug, None, None));
        resolver(&slug, None).expect("identity resolved").key
    };
    let after = {
        let resolver = catalog_identity_resolver(
            Arc::clone(&cat),
            knobs(&slug, None, Some(crate::config::KvQuantConfig::Q8_0)),
        );
        resolver(&slug, None).expect("identity resolved").key
    };
    assert_ne!(before, after);
}
#[test]
fn identity_options_has_exactly_six_keys_and_includes_threads() {
    let quiet = identity_options(&honkbox_llm_worker::LlmOptions {
        threads: 1,
        ..honkbox_llm_worker::LlmOptions::default()
    });
    let loud = identity_options(&honkbox_llm_worker::LlmOptions {
        threads: 99,
        ..honkbox_llm_worker::LlmOptions::default()
    });
    assert_ne!(quiet, loud, "thread count can affect CPU numerical output");
    let obj = quiet.as_object().expect("options are an object");
    assert_eq!(obj.len(), 6);
    for key in [
        "n_ctx",
        "kv_quant",
        "offload_kqv",
        "vram_budget_bytes",
        "n_gpu_layers",
        "threads",
    ] {
        assert!(obj.contains_key(key), "missing {key}");
    }
}

#[test]
fn alias_and_slug_resolve_to_one_identity() {
    let (_dir, cat, slug) = fixture("alias");
    let resolver = catalog_identity_resolver(Arc::clone(&cat), CachePolicy::default());
    let by_alias = resolver("my-model", None).expect("identity resolved");
    let by_slug = resolver(&slug, None).expect("identity resolved");
    assert_eq!(by_alias.key, by_slug.key);
    assert_eq!(by_alias.slug, slug);
    assert_eq!(by_slug.slug, slug);
}

#[test]
fn missing_weights_fail_by_name() {
    let dir = scratch("missing");
    let e = entry(
        "my-model",
        "llm:weights.gguf",
        &dir.join("absent.gguf"),
        honkbox_api_types::ModelKind::Llm,
    );
    let resolver = catalog_identity_resolver(catalog(e), CachePolicy::default());
    let err = resolver("my-model", None).expect_err("unverifiable identity is an error");
    let text = err.to_string();
    assert!(text.contains("cannot verify identity"), "got: {text}");
}

#[test]
fn stub_resolvers_key_by_slug_alone() {
    let chat = stub_identity_resolver();
    assert_ne!(
        chat("a", None).expect("ok").key,
        chat("b", None).expect("ok").key
    );
    assert_eq!(
        chat("a", None).expect("ok").key,
        chat("a", None).expect("ok").key
    );
    let embed = stub_embed_identity_resolver();
    let mk = |slug: &str| {
        entry(
            slug,
            slug,
            &PathBuf::from("/dev/null"),
            honkbox_api_types::ModelKind::Embedding,
        )
    };
    assert_ne!(
        embed(&mk("e:a")).expect("ok").key,
        embed(&mk("e:b")).expect("ok").key
    );
    assert_eq!(
        embed(&mk("e:a")).expect("ok").key,
        embed(&mk("e:a")).expect("ok").key
    );
}
#[test]
fn unknown_slug_passes_through_as_unknown() {
    let dir = scratch("unknown-slug");
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"v1");
    let e = entry(
        "my-model",
        "llm:weights.gguf",
        &weights,
        honkbox_api_types::ModelKind::Llm,
    );
    let resolver = catalog_identity_resolver(catalog(e), CachePolicy::default());
    let err = resolver("llm:nope.gguf", None).expect_err("unknown slug");
    assert!(
        matches!(err, SwapError::UnknownSlug(_)),
        "unknown slugs keep the loader's 400 contract: {err}"
    );
}
#[test]
fn memo_serves_repeated_resolutions_without_sidecar_writes() {
    let dir = scratch("memo-readonly");
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"v1");
    let e = entry(
        "my-model",
        "llm:weights.gguf",
        &weights,
        honkbox_api_types::ModelKind::Llm,
    );
    let resolver = catalog_identity_resolver(catalog(e), CachePolicy::default());
    let first = resolver("my-model", None).expect("first resolution").key;
    // Drop the sidecar and make the directory read-only: a second
    // resolution must come from the in-process memo (same key), and no
    // sidecar may reappear.
    let sidecar = dir.join("weights.gguf.sha256.json");
    fs::remove_file(&sidecar).expect("sidecar removed");
    let mut perms = fs::metadata(&dir).expect("dir metadata").permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o500);
    fs::set_permissions(&dir, perms.clone()).expect("dir made read-only");
    let _guard = RestorePerms(dir.clone());
    let second = resolver("my-model", None).expect("memo resolution").key;
    assert_eq!(first, second);
    assert!(
        !sidecar.exists(),
        "no sidecar may reappear under a read-only dir"
    );
}
