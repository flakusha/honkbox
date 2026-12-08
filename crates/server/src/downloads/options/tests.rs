//! Unit coverage for the option vocabulary (pure fns; no IO).

use super::*;
use honkbox_api_types::DownloadKind;

fn request(provider: Option<DownloadProvider>) -> DownloadRequest {
    DownloadRequest {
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
        expected_sha256: None,
        dry_run: None,
        resume: None,
    }
}

#[test]
fn reserved_providers_are_named_rejections() {
    for provider in [DownloadProvider::ComfyuiNode, DownloadProvider::LlamaServer] {
        let err = validate_provider(provider).expect_err("reserved");
        assert!(err.to_string().contains("download_provider_reserved"));
    }
    assert!(validate_provider(DownloadProvider::Hf).is_ok());
    assert!(validate_provider(DownloadProvider::Direct).is_ok());
}

#[test]
fn revision_requires_40_lowercase_hex() {
    let sha = "a".repeat(40);
    assert_eq!(validate_revision(Some(&sha)).expect("ok"), Some(sha));
    assert_eq!(validate_revision(None).expect("ok"), None);
    for bad in [
        "main",
        "a".repeat(39),
        "A".repeat(40),
        "a".repeat(41),
        " abcdefabc ",
    ] {
        assert!(matches!(
            validate_revision(Some(bad)),
            Err(EnqueueError::BadRevision(_))
        ));
    }
}

#[test]
fn sha256_requires_64_lowercase_hex() {
    let sha = "b".repeat(64);
    assert_eq!(validate_sha256(Some(&sha)).expect("ok"), Some(sha));
    for bad in ["c".repeat(63), "C".repeat(64), "z".repeat(64), ""] {
        assert!(matches!(
            validate_sha256(Some(bad)),
            Err(EnqueueError::BadSha256(_))
        ));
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
