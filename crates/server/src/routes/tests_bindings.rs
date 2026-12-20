//! Tests for model entry binding: slug/file-match resolution and conflict
//! detection.

use super::*;
use crate::config::{ModelCapabilitiesOverride, ModelEntryConfig};
use honkbox_registry::RootKind;
use std::path::PathBuf;

/// One scan hit for a synthetic file path.
pub(super) fn scan_hit(slug: &str, path: &str) -> honkbox_registry::FoundModel {
    honkbox_registry::FoundModel {
        root: RootKind::Llm,
        category: "root".to_owned(),
        path: PathBuf::from(path),
        slug: slug.to_owned(),
        bytes: 1,
        components: Vec::new(),
    }
}

/// One `[[models.entry]]` declaration.
pub(super) fn model_entry(
    slug: Option<&str>,
    file_match: Option<&str>,
    aliases: &[&str],
    capabilities: ModelCapabilitiesOverride,
) -> ModelEntryConfig {
    ModelEntryConfig {
        advertise_as: None,
        slug: slug.map(str::to_owned),
        file_match: file_match.map(str::to_owned),
        aliases: aliases.iter().map(|alias| (*alias).to_owned()).collect(),
        capabilities,
    }
}

#[test]
fn bind_binds_slug_and_match_targets() {
    // Real files: unreadable/missing paths classify as Unknown, so
    // synthetic paths would not derive the Llm kind this test asserts.
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-bind-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("a/snap/sha1")).expect("test dir");
    std::fs::create_dir_all(base.join("b")).expect("test dir");
    let m_path = base.join("a/snap/sha1/m.gguf");
    std::fs::write(&m_path, b"m").expect("write model file");
    let w_path = base.join("b/w.bin");
    std::fs::write(&w_path, b"w").expect("write model file");
    let found = vec![
        scan_hit("llm:a/snap/sha1/m.gguf", &m_path.display().to_string()),
        scan_hit("llm:b/w.bin", &w_path.display().to_string()),
    ];
    let entries = vec![
        model_entry(
            Some("llm:a/snap/sha1/m.gguf"),
            None,
            &["alpha"],
            ModelCapabilitiesOverride::default(),
        ),
        model_entry(
            None,
            Some("w.bin"),
            &["whisper"],
            ModelCapabilitiesOverride::default(),
        ),
    ];
    let bindings = bind_entries(&entries, &found).expect("bind");
    let catalog = build_catalog(&found, &bindings);
    assert_eq!(catalog.data.len(), 2);
    assert_eq!(catalog.data[0].id, "alpha");
    assert_eq!(catalog.data[0].slug, "llm:a/snap/sha1/m.gguf");
    assert_eq!(catalog.data[1].id, "whisper");
    // The flat loop-lore fields mirror the capabilities object.
    assert_eq!(catalog.data[0].modalities, vec!["text"]);
    assert!(catalog.data[0].capabilities.chat);
    assert!(!catalog.data[0].tool_calling);
    assert_eq!(catalog.data[0].owned_by, "local");
    assert_eq!(catalog.data[0].context_length, None);
    assert_eq!(catalog.data[0].max_output, None);
    assert!(!catalog.data[0].thinking);
    std::fs::remove_dir_all(&base).ok();
}

/// Alias conflicts are hard errors naming both paths (binding owner
/// decision: never a silent first-wins).
#[test]
fn bind_conflicts_are_errors() {
    let found = vec![
        scan_hit("llm:a/m1.gguf", "/r/a/m1.gguf"),
        scan_hit("llm:b/m2.gguf", "/r/b/m2.gguf"),
    ];

    // The same alias for two files.
    let entries = vec![
        model_entry(
            Some("llm:a/m1.gguf"),
            None,
            &["same"],
            ModelCapabilitiesOverride::default(),
        ),
        model_entry(
            Some("llm:b/m2.gguf"),
            None,
            &["same"],
            ModelCapabilitiesOverride::default(),
        ),
    ];
    let err = bind_entries(&entries, &found).expect_err("duplicate alias");
    assert!(err.contains("m1.gguf") && err.contains("m2.gguf"), "{err}");

    // An alias that collides with another model's registry slug.
    let entries = vec![model_entry(
        Some("llm:a/m1.gguf"),
        None,
        &["llm:b/m2.gguf"],
        ModelCapabilitiesOverride::default(),
    )];
    let err = bind_entries(&entries, &found).expect_err("slug collision");
    assert!(err.contains("collides"), "{err}");

    // Two entries binding the same file.
    let entries = vec![
        model_entry(
            Some("llm:a/m1.gguf"),
            None,
            &[],
            ModelCapabilitiesOverride::default(),
        ),
        model_entry(
            None,
            Some("m1.gguf"),
            &[],
            ModelCapabilitiesOverride::default(),
        ),
    ];
    let err = bind_entries(&entries, &found).expect_err("double bind");
    assert!(err.contains("two [[models.entry]] entries bind"), "{err}");

    // An alias-bearing match hitting several files.
    let multi = vec![
        scan_hit("llm:a/m1.gguf", "/r/a/m1.gguf"),
        scan_hit("llm:b/m1.gguf", "/r/b/m1.gguf"),
    ];
    let entries = vec![model_entry(
        None,
        Some("m1.gguf"),
        &["x"],
        ModelCapabilitiesOverride::default(),
    )];
    let err = bind_entries(&entries, &multi).expect_err("ambiguous match");
    assert!(err.contains("binds 2 files"), "{err}");
}

/// The explicit `advertise_as` marker selects the served `id`; every
/// declared name (and the raw slug) resolves to the same bound entry, and an
/// unknown name resolves to nothing. Without the marker the first alias
/// keeps the served `id`, exactly as before.
#[test]
fn advertise_as_selects_the_served_id() {
    let found = vec![scan_hit("llm:a/m.gguf", "/r/a/m.gguf")];
    let entries = vec![ModelEntryConfig {
        advertise_as: Some("qwen4-35b".to_owned()),
        ..model_entry(
            Some("llm:a/m.gguf"),
            None,
            &["qwen4-35b-q4_0", "qwen4-35b"],
            ModelCapabilitiesOverride::default(),
        )
    }];
    let bindings = bind_entries(&entries, &found).expect("bind");
    let catalog = build_catalog(&found, &bindings);
    let entry = &catalog.data[0];
    assert_eq!(entry.id, "qwen4-35b");
    assert_eq!(entry.slug, "llm:a/m.gguf");
    assert_eq!(entry.aliases, vec!["qwen4-35b-q4_0", "qwen4-35b"]);
    for name in ["qwen4-35b", "qwen4-35b-q4_0", "llm:a/m.gguf"] {
        assert_eq!(
            super::resolve_model_slug(name, &catalog),
            Some("llm:a/m.gguf"),
            "{name} must resolve to the bound entry"
        );
    }
    assert_eq!(super::resolve_model_slug("nope", &catalog), None);

    // No marker: the first alias keeps the served `id`.
    let entries = vec![model_entry(
        Some("llm:a/m.gguf"),
        None,
        &["first", "second"],
        ModelCapabilitiesOverride::default(),
    )];
    let catalog = build_catalog(&found, &bind_entries(&entries, &found).expect("bind"));
    assert_eq!(catalog.data[0].id, "first");

    // A default-bearing `match` hitting several files is ambiguous too.
    let multi = vec![
        scan_hit("llm:a/m1.gguf", "/r/a/m1.gguf"),
        scan_hit("llm:b/m1.gguf", "/r/b/m1.gguf"),
    ];
    let entries = vec![ModelEntryConfig {
        advertise_as: Some("x".to_owned()),
        ..model_entry(
            None,
            Some("m1.gguf"),
            &["x"],
            ModelCapabilitiesOverride::default(),
        )
    }];
    let err = bind_entries(&entries, &multi).expect_err("ambiguous default");
    assert!(err.contains("binds 2 files"), "{err}");
}

#[test]
fn checksum_mismatch_refuses_inference_path_and_keeps_bytes() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-cksum-refuse-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let model_path = base.join("model.gguf");
    std::fs::write(&model_path, b"real-bytes").unwrap();
    let meta = std::fs::metadata(&model_path).unwrap();
    let age = meta
        .modified()
        .unwrap()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    // Stale-stamp source sidecar with a publisher-declared digest that does
    // NOT match the bytes -> admission marks mismatch (fail closed).
    let sidecar = model_path.with_file_name("model.gguf.sha256.json");
    let declared = "a".repeat(64);
    std::fs::write(
        &sidecar,
        format!(
            "{{\"sha256\":\"{declared}\",\"origin\":\"source\",\"bytes\":{},\"mtime_secs\":{},\"mtime_nanos\":{}}}",
            meta.len() + 999,
            age.as_secs(),
            age.subsec_nanos()
        ),
    )
    .unwrap();

    let err = honkbox_registry::artifact_meta::admit(&model_path).unwrap_err();
    assert!(matches!(
        err,
        honkbox_registry::artifact_meta::AdmissionError::PublisherDigestMismatch { .. }
    ));

    let found = vec![scan_hit("llm:model.gguf", model_path.to_str().unwrap())];
    let bindings = bind_entries(&[], &found).expect("bind");
    let catalog = build_catalog(&found, &bindings);
    let entry = &catalog.data[0];

    // Real inference refusal path: openai_chat refuses before load/inference.
    let resp =
        super::openai_chat::refuse_checksum_mismatch(entry).expect("mismatch must be refused");
    assert_eq!(resp.status_code, Some(salvo::http::StatusCode::CONFLICT));

    // Bytes kept, never auto-repaired.
    assert_eq!(std::fs::read(&model_path).unwrap(), b"real-bytes");
    assert_eq!(
        honkbox_registry::artifact_meta::checksum_state(&model_path),
        honkbox_registry::artifact_meta::ChecksumState::Mismatch
    );
    let sidecar_raw = std::fs::read_to_string(&sidecar).unwrap();
    assert!(sidecar_raw.contains("\"checksum_state\":\"mismatch\""));

    std::fs::remove_dir_all(&base).unwrap();
}
