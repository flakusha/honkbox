//! Unit coverage for the option vocabulary (pure fns; no IO).

use super::*;
use honkbox_api_types::DownloadKind;

fn request(provider: Option<DownloadProvider>) -> DownloadRequest {
    DownloadRequest {
        hf_kind: None,
        repo: None,
        file: None,
        url: None,
        kind: DownloadKind::Llm,
        provider,
        revision: None,
        path: None,
        allow_patterns: Vec::new(),
        ignore_patterns: Vec::new(),
        destination_root: None,
        token_env: None,
        token: None,
        expected_sha256: None,
        dry_run: None,
        resume: None,
        profile: None,
    }
}

#[test]
fn adapter_providers_fail_closed_on_unsupported_options() {
    // `llama_server` honors the direct subset (its parsed spec maps onto
    // the hf/direct plan shapes); `comfyui_node` additionally takes the
    // manifest `path`. Everything else is a named rejection.
    for (provider, option) in [
        (DownloadProvider::LlamaServer, "revision"),
        (DownloadProvider::LlamaServer, "allow_patterns"),
        (DownloadProvider::ComfyuiNode, "revision"),
        (DownloadProvider::ComfyuiNode, "expected_sha256"),
        (DownloadProvider::Polyhaven, "revision"),
        (DownloadProvider::Polyhaven, "allow_patterns"),
        (DownloadProvider::GithubRelease, "path"),
        (DownloadProvider::GithubRelease, "allow_patterns"),
        (DownloadProvider::GithubRelease, "ignore_patterns"),
        (DownloadProvider::ModelScope, "path"),
        (DownloadProvider::ModelScope, "allow_patterns"),
        (DownloadProvider::ModelScope, "ignore_patterns"),
        (DownloadProvider::Zenodo, "revision"),
        (DownloadProvider::Zenodo, "path"),
        (DownloadProvider::Zenodo, "allow_patterns"),
        (DownloadProvider::Zenodo, "ignore_patterns"),
        (DownloadProvider::AmbientCg, "revision"),
        (DownloadProvider::AmbientCg, "path"),
        (DownloadProvider::AmbientCg, "allow_patterns"),
        (DownloadProvider::AmbientCg, "ignore_patterns"),
        (DownloadProvider::AmbientCg, "token"),
        (DownloadProvider::AmbientCg, "token_env"),
    ] {
        let err = provider_supports(provider, option).expect_err("refused");
        assert!(err.to_string().contains(option), "{provider:?} {option}");
    }
    assert!(provider_supports(DownloadProvider::Hf, "revision").is_ok());
    assert!(provider_supports(DownloadProvider::LlamaServer, "expected_sha256").is_ok());
    assert!(provider_supports(DownloadProvider::ComfyuiNode, "path").is_ok());
    assert!(provider_supports(DownloadProvider::Direct, "token_env").is_ok());
    assert!(provider_supports(DownloadProvider::Polyhaven, "token").is_ok());
    assert!(provider_supports(DownloadProvider::Polyhaven, "token_env").is_ok());
    assert!(provider_supports(DownloadProvider::Polyhaven, "path").is_ok());
    assert!(provider_supports(DownloadProvider::Polyhaven, "expected_sha256").is_ok());
    // `github_release`: `revision` is the release tag; credential/digest
    // options ride the shared vocabulary.
    assert!(provider_supports(DownloadProvider::GithubRelease, "revision").is_ok());
    assert!(provider_supports(DownloadProvider::GithubRelease, "token_env").is_ok());
    assert!(provider_supports(DownloadProvider::GithubRelease, "token").is_ok());
    assert!(provider_supports(DownloadProvider::GithubRelease, "expected_sha256").is_ok());
    // `modelscope`: `revision` is a branch/tag/commit name; credential
    // and digest options ride the shared vocabulary.
    assert!(provider_supports(DownloadProvider::ModelScope, "revision").is_ok());
    assert!(provider_supports(DownloadProvider::ModelScope, "token_env").is_ok());
    assert!(provider_supports(DownloadProvider::ModelScope, "token").is_ok());
    assert!(provider_supports(DownloadProvider::ModelScope, "expected_sha256").is_ok());
    // `zenodo`: the record id/DOI in `repo` is the version pin, so
    // `revision` refuses; credential/digest options ride the shared
    // vocabulary (the published md5 is NOT enforced).
    assert!(provider_supports(DownloadProvider::Zenodo, "token_env").is_ok());
    assert!(provider_supports(DownloadProvider::Zenodo, "token").is_ok());
    assert!(provider_supports(DownloadProvider::Zenodo, "expected_sha256").is_ok());
    assert!(provider_supports(DownloadProvider::Zenodo, "dry_run").is_ok());
    assert!(provider_supports(DownloadProvider::Zenodo, "resume").is_ok());
    // `ambient_cg`: anonymous public API — no credential surface at
    // all (`token`/`token_env` refused above); a caller digest over
    // the ZIP bytes rides the shared vocabulary.
    assert!(provider_supports(DownloadProvider::AmbientCg, "expected_sha256").is_ok());
    assert!(provider_supports(DownloadProvider::AmbientCg, "destination_root").is_ok());
    assert!(provider_supports(DownloadProvider::AmbientCg, "dry_run").is_ok());
    assert!(provider_supports(DownloadProvider::AmbientCg, "resume").is_ok());
}

#[test]
fn ambientcg_asset_shape_only() {
    for ok in ["Facade021A", "MetalPlates001", "a", "Asset-1_B"] {
        assert_eq!(
            validate_ambientcg_asset(Some(ok)).expect("ok"),
            ok,
            "{ok:?}"
        );
    }
    for bad in ["", "../evil", "a/b", "a\\b", "with space", "dot.name"] {
        assert!(
            validate_ambientcg_asset(Some(bad)).is_err(),
            "{bad:?} refused"
        );
    }
    assert!(validate_ambientcg_asset(None).is_err(), "missing refused");
}

#[test]
fn hf_kind_discriminator_vocab() {
    // Omitted and explicit "model" are the legacy namespace; "dataset"
    // selects the dataset namespace. Anything else is refused by name
    // with no echo of the supplied value.
    assert_eq!(validate_hf_kind(None).expect("ok"), HfKind::Model);
    assert_eq!(validate_hf_kind(Some("model")).expect("ok"), HfKind::Model);
    assert_eq!(
        validate_hf_kind(Some("dataset")).expect("ok"),
        HfKind::Dataset
    );
    for bad in ["", "MODEL", "Dataset", "models", "data-set", " dataset"] {
        let err = validate_hf_kind(Some(bad)).expect_err("refused");
        assert_eq!(err, EnqueueError::BadHfKind);
        if !bad.is_empty() {
            assert!(
                !err.to_string().contains(bad),
                "value never echoed: {bad:?}"
            );
        }
    }
    // The matrix refuses `hf_kind` on every non-`hf` provider by name
    // and accepts it on `hf`.
    assert!(provider_supports(DownloadProvider::Hf, "hf_kind").is_ok());
    for provider in [
        DownloadProvider::Direct,
        DownloadProvider::ComfyuiNode,
        DownloadProvider::LlamaServer,
        DownloadProvider::Polyhaven,
        DownloadProvider::GithubRelease,
        DownloadProvider::ModelScope,
        DownloadProvider::Zenodo,
    ] {
        let err = provider_supports(provider, "hf_kind").expect_err("refused");
        assert!(
            err.to_string().contains("hf_kind"),
            "{provider:?} refusal names the option"
        );
    }
    // End-to-end through validate_options: a dataset request on `hf`
    // passes; the same request on `direct` refuses by name.
    let mut req = request(Some(DownloadProvider::Hf));
    req.repo = Some("owner/data".to_owned());
    req.file = Some("train.parquet".to_owned());
    req.hf_kind = Some("dataset".to_owned());
    assert!(validate_options(&req, DownloadProvider::Hf).is_ok());
    let err = validate_options(&req, DownloadProvider::Direct).expect_err("refused");
    assert!(err.to_string().contains("hf_kind"), "{err}");
}
#[test]
fn zenodo_record_shape_only() {
    // Numeric record id and DOI forms resolve to the bare record id.
    for (input, want) in [
        ("1234567", "1234567"),
        ("10.5281/zenodo.1234567", "1234567"),
        ("https://doi.org/10.5281/zenodo.1234567", "1234567"),
        ("http://doi.org/10.5281/zenodo.7654321", "7654321"),
    ] {
        assert_eq!(
            validate_zenodo_record(Some(input)).expect("ok"),
            want,
            "{input:?}"
        );
    }
    // Ambiguous or junk shapes refuse (payload-free error).
    for bad in [
        "",
        "zenodo.1234567",
        "10.5281/zenodo.",
        "10.5281/zenodo.abc",
        "10.1234/zenodo.1234567",
        "1234567?x=1",
        "abc",
        "12 34",
    ] {
        assert_eq!(
            validate_zenodo_record(Some(bad)),
            Err(EnqueueError::InvalidSource),
            "{bad:?} must be refused"
        );
    }
    assert_eq!(
        validate_zenodo_record(None),
        Err(EnqueueError::InvalidSource)
    );
}
#[test]
fn modelscope_revision_shape_only() {
    // Default branch, a slash branch, a tag, and a full commit sha pass.
    for rev in ["master", "feature/qwen3", "v1.2.3", &"a".repeat(40)] {
        assert_eq!(
            validate_modelscope_revision(Some(rev)).expect("ok"),
            Some((*rev).to_owned())
        );
    }
    assert_eq!(validate_modelscope_revision(None).expect("ok"), None);
    for bad in [
        "",
        "/abs",
        "trailing/",
        "a//b",
        "a/../b",
        "..",
        "a?b",
        "a#b",
        "a b",
        ".hidden",
        "-dash",
    ] {
        assert!(
            validate_modelscope_revision(Some(bad)).is_err(),
            "{bad:?} must be refused"
        );
    }
}
#[test]
fn release_tag_shape_only() {
    for tag in ["v1.2.3", "release-2026_12", "1.0+build"] {
        assert_eq!(
            validate_release_tag(Some(tag)).expect("ok"),
            Some(tag.to_owned())
        );
    }
    assert_eq!(validate_release_tag(None).expect("ok"), None);
    for bad in ["", "a/b", "a b", ".hidden", "-dash", "..", "a?b", "a#b"] {
        assert!(
            validate_release_tag(Some(bad)).is_err(),
            "{bad:?} must be refused"
        );
    }
}
#[test]
fn revision_requires_40_lowercase_hex() {
    let sha = "a".repeat(40);
    assert_eq!(validate_revision(Some(&sha)).expect("ok"), Some(sha));
    assert_eq!(validate_revision(None).expect("ok"), None);
    for bad in [
        "main".to_owned(),
        "a".repeat(39),
        "A".repeat(40),
        "a".repeat(41),
        " abcdefabc ".to_owned(),
    ] {
        assert!(matches!(
            validate_revision(Some(bad.as_str())),
            Err(EnqueueError::BadRevision(_))
        ));
    }
}

#[test]
fn sha256_requires_64_lowercase_hex() {
    let sha = "b".repeat(64);
    assert_eq!(validate_sha256(Some(&sha)).expect("ok"), Some(sha));
    for bad in [
        "c".repeat(63),
        "C".repeat(64),
        "z".repeat(64),
        String::new(),
    ] {
        assert!(matches!(
            validate_sha256(Some(bad.as_str())),
            Err(EnqueueError::BadSha256(_))
        ));
    }
}

#[test]
fn per_request_token_shape_and_no_echo() {
    assert_eq!(validate_token(None).expect("ok"), None);
    assert_eq!(
        validate_token(Some("hf_sentinel-token.123")).expect("ok"),
        Some("hf_sentinel-token.123".to_owned())
    );
    for bad in ["", "   ", "has space", "tab\there", "nl\nhere", "cr\rhere"] {
        let err = validate_token(Some(bad)).expect_err("refused");
        assert_eq!(err, EnqueueError::BadToken);
        assert!(
            bad.is_empty() || !err.to_string().contains(bad),
            "value echoed: {err}"
        );
    }
}

#[test]
fn token_env_name_shape_only() {
    assert_eq!(
        validate_token_env(Some("HF_TOKEN")).expect("ok"),
        Some("HF_TOKEN".to_owned())
    );
    assert_eq!(
        validate_token_env(Some("_X")).expect("ok"),
        Some("_X".to_owned())
    );
    for bad in ["hf-token", "1TOKEN", "HF TOKEN", "", "HF-TOKEN"] {
        assert!(matches!(
            validate_token_env(Some(bad)),
            Err(EnqueueError::BadTokenEnv(_))
        ));
    }
}

#[test]
fn relative_paths_are_confined() {
    for good in ["model.gguf", "sub/dir/model.gguf", "deep/a/b/c.safetensors"] {
        assert!(validate_relative(good, "path").is_ok());
    }
    for bad in [
        "",
        ".",
        "..",
        "/etc/passwd",
        "a/../b",
        "a/../../b",
        "a\\b",
        "a/\u{0}b",
        "a//b",
    ] {
        assert!(matches!(
            validate_relative(bad, "path"),
            Err(EnqueueError::PathEscape(_))
        ));
    }
}

#[test]
fn credential_urls_are_refused_by_name() {
    assert!(matches!(
        check_url_credentials("https://user:pw@example.com/f.gguf"),
        Err(EnqueueError::CredentialUrl("url_userinfo"))
    ));
    assert!(matches!(
        check_url_credentials("https://example.com/f.gguf#frag"),
        Err(EnqueueError::CredentialUrl("url_fragment"))
    ));
    assert!(matches!(
        check_url_credentials("https://example.com/f.gguf?X-Amz-Signature=abc"),
        Err(EnqueueError::CredentialUrl("url_query_param"))
    ));
    assert!(matches!(
        check_url_credentials("https://example.com/f.gguf?API_KEY=abc"),
        Err(EnqueueError::CredentialUrl("url_query_param"))
    ));
    // An ordinary query passes the credential gate (stripped from state).
    assert!(check_url_credentials("https://example.com/f.gguf?dl=1").is_ok());
    assert_eq!(
        strip_query("https://example.com/f.gguf?dl=1"),
        "https://example.com/f.gguf"
    );
    assert_eq!(
        strip_query("https://example.com/f.gguf"),
        "https://example.com/f.gguf"
    );
}

#[test]
fn transport_errors_are_redacted() {
    let url = "https://example.com/dir/f.gguf?dl=1";
    let error = format!("transfer failed for {url}: eof");
    assert_eq!(
        redact_error(error, url),
        "transfer failed for https://example.com/dir/f.gguf: eof"
    );
    let plain = "transfer failed: eof";
    assert_eq!(redact_error(plain.to_owned(), url), plain);
}

#[test]
fn option_matrix_rejects_unsupported() {
    let mut direct = request(Some(DownloadProvider::Direct));
    direct.revision = Some("a".repeat(40));
    assert!(matches!(
        validate_options(&direct, DownloadProvider::Direct),
        Err(EnqueueError::UnsupportedOption {
            option: "revision",
            provider: DownloadProvider::Direct
        })
    ));
    let mut hf = request(Some(DownloadProvider::Hf));
    hf.file = Some("a.gguf".to_owned());
    hf.path = Some("b.gguf".to_owned());
    assert!(matches!(
        validate_options(&hf, DownloadProvider::Hf),
        Err(EnqueueError::ConflictingFiles)
    ));
    let mut plain = request(None);
    plain.destination_root = Some("sub".to_owned());
    assert!(validate_options(&plain, DownloadProvider::Direct).is_ok());
    assert!(validate_options(&plain, DownloadProvider::Hf).is_ok());
}

#[test]
fn enospc_classifies_as_disk_full_with_actionable_message() {
    // Raw errno 28 and the mapped ErrorKind both classify; other IO is not
    // classified here.
    let enospc = std::io::Error::from_raw_os_error(28);
    assert_eq!(classify_io(&enospc), DownloadFailureClass::DiskFull);
    let storage_full = std::io::Error::from(std::io::ErrorKind::StorageFull);
    assert_eq!(classify_io(&storage_full), DownloadFailureClass::DiskFull);
    let other = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
    assert_eq!(classify_io(&other), DownloadFailureClass::Unknown);
    let message = disk_full_message();
    assert!(message.contains("ENOSPC"));
    assert!(
        message.contains("resume"),
        "message points at the resume path"
    );
}
