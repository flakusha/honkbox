//! Integration coverage for the `github_release` download provider
//! (integration-b, ranked #2 in
//! `.tmp/research/model-platform-integrations-beyond-hf-civitai-2026-12-13.md`):
//! release-metadata resolution, published-digest enforcement, the
//! optional `token_env` bearer on the metadata call, and fail-closed
//! refusals. Local `TcpListener` fixture only; no live network, no real
//! credentials, no real model downloads.

#[allow(dead_code)]
#[path = "../src/config/env_file.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use honkbox_api_types::{
    DownloadDigestSource, DownloadKind, DownloadProvider, DownloadRequest, DownloadStatus,
    DownloadVerificationState,
};
use sha2::{Digest, Sha256};

const ASSET: &[u8] = b"fake-gguf-bytes-for-github-release-fixture";

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    Sha256::digest(bytes)
        .iter()
        .fold(String::new(), |mut acc, b| {
            let _ = write!(acc, "{b:02x}");
            acc
        })
}

fn temp_root(tag: &str) -> PathBuf {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("hb-dl-github-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("models")).expect("models root");
    root
}

/// One-request-per-connection loopback server: any path containing
/// `releases` answers the release-metadata JSON, everything else answers
/// the asset bytes. Records the `authorization` header of every request.
struct Fixture {
    base: String,
    auth_seen: Arc<Mutex<Vec<String>>>,
}

fn serve(tag: &str) -> Fixture {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let port = listener.local_addr().expect("addr").port();
    let base = format!("http://127.0.0.1:{port}");
    let auth_seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&auth_seen);
    let digest = sha256_hex(ASSET);
    let metadata = format!(
        "{{\"tag_name\":\"{tag}\",\"assets\":[{{\"name\":\"model.gguf\",\"size\":{},\
         \"digest\":\"sha256:{digest}\",\"browser_download_url\":\"{base}/dl/model.gguf\"}}]}}",
        ASSET.len()
    );
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let recorded = Arc::clone(&recorded);
            let metadata = metadata.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 8192];
                let Ok(n) = stream.read(&mut buf) else {
                    return;
                };
                let request = String::from_utf8_lossy(&buf[..n]).into_owned();
                if let Some(line) = request
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                {
                    recorded
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(line.trim().to_owned());
                }
                let path = request.split_whitespace().nth(1).unwrap_or("/").to_owned();
                let (status, content_type, body): (&str, &str, Vec<u8>) =
                    if path.contains("releases") {
                        ("200 OK", "application/json", metadata.into_bytes())
                    } else {
                        ("200 OK", "application/octet-stream", ASSET.to_vec())
                    };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(&body);
                let _ = stream.flush();
            });
        }
    });
    Fixture { base, auth_seen }
}

fn manager(root: &std::path::Path, base: &str) -> Arc<downloads::DownloadManager> {
    let mut manager =
        downloads::DownloadManager::new_for_fixture(Some(root.join("models"))).expect("manager");
    manager.set_github_fixture_base(Some(base.to_owned()));
    Arc::new(manager)
}

fn request() -> DownloadRequest {
    DownloadRequest {
        hf_kind: None,
        repo: Some("owner/repo".to_owned()),
        file: Some("model.gguf".to_owned()),
        url: None,
        kind: DownloadKind::Llm,
        provider: Some(DownloadProvider::GithubRelease),
        revision: Some("v1.2.3".to_owned()),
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

#[tokio::test]
async fn github_release_dry_run_and_enqueue_resolve_and_verify() {
    let root = temp_root("happy");
    let fixture = serve("v1.2.3");
    let manager = manager(&root, &fixture.base);
    downloads::DownloadManager::set_token_env_override("GITHUB_TOKEN", Some("test-token"));

    let mut req = request();
    req.token_env = Some("GITHUB_TOKEN".to_owned());
    let plan = manager.dry_run(req.clone()).await.expect("dry run");
    assert_eq!(plan.provider, DownloadProvider::GithubRelease);
    assert_eq!(plan.revision.as_deref(), Some("v1.2.3"));
    assert_eq!(plan.files.len(), 1);
    assert_eq!(plan.files[0].path, "model.gguf");
    assert_eq!(plan.files[0].bytes_total, Some(ASSET.len() as u64));
    assert_eq!(
        plan.files[0].expected_sha256.as_deref(),
        Some(sha256_hex(ASSET).as_str())
    );

    let accepted = manager.enqueue(req).await.expect("enqueue");
    let target = root.join("models/llm/model.gguf");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        let state = manager.state(&accepted.id).expect("state");
        match state.state {
            DownloadStatus::Done => {
                assert_eq!(state.provider, Some(DownloadProvider::GithubRelease));
                assert_eq!(
                    state.verification_state,
                    Some(DownloadVerificationState::Verified)
                );
                assert_eq!(
                    state.digest_source,
                    Some(DownloadDigestSource::GithubRelease)
                );
                break;
            }
            DownloadStatus::Failed | DownloadStatus::Cancelled => {
                panic!("download failed: {:?}", state.error);
            }
            _ if std::time::Instant::now() > deadline => panic!("download never finished"),
            _ => tokio::time::sleep(std::time::Duration::from_millis(50)).await,
        }
    }
    assert_eq!(std::fs::read(&target).expect("asset bytes"), ASSET);
    // The optional credential rode the metadata call as a bearer header
    // (NAME resolved at fetch time, value never stored in the plan).
    let seen = fixture
        .auth_seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        seen.iter()
            .any(|l| l.eq_ignore_ascii_case("authorization: Bearer test-token")),
        "metadata bearer missing: {seen:?}"
    );
}

#[tokio::test]
async fn github_release_refusals_fail_closed() {
    let root = temp_root("refuse");
    let fixture = serve("v1.2.3");
    let manager = manager(&root, &fixture.base);

    // Asset absent from the release: metadata resolves, plan refuses.
    let mut req = request();
    req.file = Some("nope.gguf".to_owned());
    let err = manager.enqueue(req).await.expect_err("missing asset");
    assert!(
        err.to_string().contains("asset not found"),
        "unexpected error: {err}"
    );

    // Caller digest disagrees with the published one: refused at plan.
    let mut req = request();
    req.expected_sha256 = Some(sha256_hex(b"different bytes"));
    let err = manager.enqueue(req).await.expect_err("digest mismatch");
    assert!(
        err.to_string().contains("sha256"),
        "unexpected error: {err}"
    );

    // Bad tag shape: refused before any metadata call.
    let mut req = request();
    req.revision = Some("bad tag/x".to_owned());
    assert!(manager.enqueue(req).await.is_err());

    // Tree patterns are not a github_release concept (option matrix).
    let mut req = request();
    req.file = None;
    req.allow_patterns = vec!["*.gguf".to_owned()];
    assert!(manager.enqueue(req).await.is_err());
}

/// Per-request token VALUE (director amendment): sent as the bearer on
/// metadata + fetch with NO server env configured, overrides env
/// resolution, and never appears in the DTO state, its JSON form, the
/// on-disk sidecars, or error text.
#[tokio::test]
async fn github_release_per_request_token_used_and_never_stored() {
    const SENTINEL: &str = "per-request-sentinel-secret";
    let root = temp_root("token");
    let fixture = serve("v1.2.3");
    let manager = manager(&root, &fixture.base);
    // token_env NAME resolves to a DIFFERENT value: the per-request
    // token must win over env resolution for this request.
    downloads::DownloadManager::set_token_env_override("GITHUB_TOKEN", Some("env-token"));

    let mut req = request();
    req.token = Some(SENTINEL.to_owned());
    req.token_env = Some("GITHUB_TOKEN".to_owned());
    let accepted = manager.enqueue(req).await.expect("enqueue");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        match manager.state(&accepted.id).expect("state").state {
            DownloadStatus::Done => break,
            DownloadStatus::Failed | DownloadStatus::Cancelled => {
                panic!("download failed with per-request token")
            }
            _ if std::time::Instant::now() > deadline => panic!("download never finished"),
            _ => tokio::time::sleep(std::time::Duration::from_millis(50)).await,
        }
    }
    {
        let seen = fixture
            .auth_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            seen.iter().any(
                |l| l.eq_ignore_ascii_case("authorization: Bearer per-request-sentinel-secret")
            ),
            "per-request bearer missing: {seen:?}"
        );
        assert!(
            !seen.iter().any(|l| l.contains("env-token")),
            "per-request token must override env: {seen:?}"
        );
    }

    // Non-leak: DTO JSON, persisted sidecars next to the committed file,
    // and the file bytes themselves carry no trace of the value.
    let state = manager.state(&accepted.id).expect("state");
    let dto = serde_json::to_string(&state).expect("dto json");
    assert!(!dto.contains(SENTINEL), "state DTO leaked the token");
    let models = root.join("models");
    let mut stack = vec![models];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read_dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "json")
                || path.to_string_lossy().contains(".part")
            {
                let text = std::fs::read_to_string(&path).expect("sidecar text");
                assert!(
                    !text.contains(SENTINEL),
                    "sidecar {} leaked",
                    path.display()
                );
            }
        }
    }

    // Error path: a refused plan must not echo the token either.
    let mut req = request();
    req.token = Some(SENTINEL.to_owned());
    req.file = Some("nope.gguf".to_owned());
    let err = manager.enqueue(req).await.expect_err("missing asset");
    assert!(
        !err.to_string().contains(SENTINEL),
        "error leaked the token"
    );
}
