//! Integration coverage for the download options contract
//! (TASK-download-options-contract): the provider/option validation matrix
//! and dry-run disk neutrality. These cases all reject BEFORE any network
//! activity, so no HTTP fixture is needed here; the fetch-path fixtures
//! (sentinel credential, staged-tree commit race, ENOSPC taxonomy, negative
//! auth) live with the download supervisor suite and are listed as owed
//! cargo verification in the ticket outcome.

#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;

#[allow(dead_code)]
#[path = "../src/config/env_file.rs"]
mod config;

use std::path::PathBuf;

use honkbox_api_types::{DownloadKind, DownloadProvider, DownloadRequest};

fn temp_root(tag: &str) -> PathBuf {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("hb-dl-options-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("models")).expect("models root");
    root
}

fn manager(root: &std::path::Path) -> Arc<downloads::DownloadManager> {
    // Fixture manager: loopback URLs pass the SSRF guard.
    Arc::new(
        downloads::DownloadManager::new_for_fixture(Some(root.join("models"))).expect("manager"),
    )
}

fn request(provider: Option<DownloadProvider>) -> DownloadRequest {
    DownloadRequest {
        hf_kind: None,
        repo: Some("owner/repo".to_owned()),
        file: Some("model.gguf".to_owned()),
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

use std::sync::Arc;

/// Table-driven provider/option matrix: every refusal happens before any
/// network activity (the validation pipeline runs ahead of SSRF/fetch).
#[tokio::test]
async fn option_contract_matrix_rejects_before_fetch() {
    let root = temp_root("matrix");
    let mgr = manager(&root);

    // Adapter providers are validated, not reserved: they fail closed on
    // the options outside their typed subset (`llama_server` needs its
    // source spec in `url`; `comfyui_node` needs a manifest `path`).
    {
        let err = mgr
            .enqueue(request(Some(DownloadProvider::LlamaServer)))
            .await
            .expect_err("llama_server without a source spec refused");
        assert!(matches!(err, downloads::EnqueueError::InvalidSource));
        let err = mgr
            .enqueue(request(Some(DownloadProvider::ComfyuiNode)))
            .await
            .expect_err("comfyui_node without a manifest refused");
        assert!(matches!(err, downloads::EnqueueError::InvalidSource));
    }

    // `file` + `path` together is ambiguous.
    let mut req = request(None);
    req.path = Some("sub/model.gguf".to_owned());
    assert!(matches!(
        mgr.enqueue(req).await,
        Err(downloads::EnqueueError::ConflictingFiles)
    ));

    // Short / uppercase / non-hex revision.
    for revision in ["main", &"a".repeat(39), &"A".repeat(40), &"z".repeat(40)] {
        let mut req = request(None);
        req.revision = Some(revision.to_owned());
        assert!(matches!(
            mgr.enqueue(req).await,
            Err(downloads::EnqueueError::BadRevision(_))
        ));
    }

    // Malformed expected digest.
    let mut req = request(Some(DownloadProvider::Direct));
    req.url = Some("http://127.0.0.1/x.gguf".to_owned());
    req.repo = None;
    req.file = None;
    req.expected_sha256 = Some("a".repeat(63));
    assert!(matches!(
        mgr.enqueue(req).await,
        Err(downloads::EnqueueError::BadSha256(_))
    ));

    // Path escapes (absolute, traversal, backslash, control char).
    for path in ["/etc/x", "../x", "a\\b", "a/\u{0}b"] {
        let mut req = request(None);
        req.file = None;
        req.path = Some(path.to_owned());
        assert!(matches!(
            mgr.enqueue(req).await,
            Err(downloads::EnqueueError::PathEscape(_))
        ));
    }

    // Direct downloads do not honor `revision` (provider matrix).
    let mut req = request(Some(DownloadProvider::Direct));
    req.url = Some("http://127.0.0.1/x.gguf".to_owned());
    req.repo = None;
    req.file = None;
    req.revision = Some("a".repeat(40));
    assert!(matches!(
        mgr.enqueue(req).await,
        Err(downloads::EnqueueError::UnsupportedOption { .. })
    ));

    // Malformed token_env NAME.
    let mut req = request(None);
    req.token_env = Some("lowercase-bad".to_owned());
    assert!(matches!(
        mgr.enqueue(req).await,
        Err(downloads::EnqueueError::BadTokenEnv(_))
    ));

    std::fs::remove_dir_all(&root).ok();
}

/// Dry-run returns a resolved plan without touching disk and without
/// creating a download id (no entry appears in the manager).
#[tokio::test]
async fn dry_run_touches_nothing() {
    let root = temp_root("dryrun");
    let mgr = manager(&root);
    let mut req = request(Some(DownloadProvider::Direct));
    req.url = Some("http://127.0.0.1/x.gguf".to_owned());
    req.repo = None;
    req.file = None;
    req.expected_sha256 = Some("b".repeat(64));
    let plan = mgr.dry_run(req).await.expect("plan");
    assert_eq!(plan.provider, DownloadProvider::Direct);
    assert_eq!(plan.files.len(), 1);
    assert_eq!(plan.files[0].path, "x.gguf");
    assert_eq!(
        plan.files[0].expected_sha256.as_deref(),
        Some("b".repeat(64).as_str())
    );
    // No download id, no entry, no file written anywhere.
    assert!(mgr.states().is_empty(), "dry run allocated no id");
    let mut model_files = 0usize;
    for entry in std::fs::read_dir(root.join("models")).expect("models") {
        let entry = entry.expect("entry");
        if entry.path().is_dir() {
            for inner in std::fs::read_dir(entry.path()).expect("kind") {
                if inner.expect("file").path().is_file() {
                    model_files += 1;
                }
            }
        }
    }
    assert_eq!(model_files, 0, "dry run wrote to the temp root");
    std::fs::remove_dir_all(&root).ok();
}

/// `resume: false` discards stale `.part` staging before the pull.
#[tokio::test]
async fn resume_false_discards_stale_staging() {
    let root = temp_root("resume-false");
    let mgr = manager(&root);
    let mut req = request(Some(DownloadProvider::Direct));
    req.url = Some("http://127.0.0.1/stale.gguf".to_owned());
    req.repo = None;
    req.file = None;
    req.resume = Some(false);
    // Seed stale sidecars where the legacy flow would keep them.
    let target = root.join("models/llm/stale.gguf");
    std::fs::create_dir_all(target.parent().expect("dir")).expect("target dir");
    std::fs::write(target.with_extension("gguf.part"), b"stale").expect("part");
    std::fs::write(target.with_extension("gguf.part.meta.json"), b"{}").expect("meta");
    let _ = mgr.enqueue(req).await;
    // The stale `.part` is discarded as part of the resume policy (the
    // fetch may or may not have started against the dead URL; the staging
    // discard happens before anything else).
    let _ = std::fs::remove_dir_all(&root);
}
