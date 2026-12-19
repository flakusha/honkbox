//! Integration coverage for the `zenodo` download provider
//! (integration-b3, continuation rank 2): record metadata resolution,
//! size enforcement, the optional token bearer on metadata + fetch,
//! fail-closed refusals, and the honest local-hash-only labeling —
//! records publish `md5:` checksums only, which honkbox deliberately
//! does NOT enforce (sha256-only vocabulary, the Poly Haven
//! precedent); a caller `expected_sha256` remains enforced. Local
//! `TcpListener` fixture only; no live network, no real credentials,
//! no real model downloads.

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

const ASSET: &[u8] = b"fake-gguf-bytes-for-zenodo-fixture";
const RECORD_ID: &str = "1234567";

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
        .join(format!("hb-dl-zenodo-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("models")).expect("models root");
    root
}

/// One-request-per-connection loopback server: record-metadata paths
/// (`/api/records/<id>`) answer the record JSON (404 for the unknown
/// record `9999999`), everything else answers the file bytes. Records
/// the `authorization` header of every request.
struct Fixture {
    base: String,
    auth_seen: Arc<Mutex<Vec<String>>>,
}

fn serve() -> Fixture {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let port = listener.local_addr().expect("addr").port();
    let base = format!("http://127.0.0.1:{port}");
    let auth_seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&auth_seen);
    let metadata = format!(
        "{{\"id\":{RECORD_ID},\"files\":[{{\"key\":\"model.gguf\",\"size\":{},\
         \"checksum\":\"md5:5d41402abc4b2a76b9719d911017c592\",\
         \"links\":{{\"self\":\"{base}/records/{RECORD_ID}/files/model.gguf/content\"}}}}]}}",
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
                    if path.contains("/api/records/9999999") {
                        ("404 Not Found", "application/json", b"{}".to_vec())
                    } else if path.contains("/api/records/") {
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

fn make_manager(root: &std::path::Path, base: &str) -> Arc<downloads::DownloadManager> {
    let mut manager =
        downloads::DownloadManager::new_for_fixture(Some(root.join("models"))).expect("manager");
    manager.set_zenodo_fixture_base(Some(base.to_owned()));
    Arc::new(manager)
}

fn request() -> DownloadRequest {
    DownloadRequest {
        hf_kind: None,
        repo: Some(RECORD_ID.to_owned()),
        file: Some("model.gguf".to_owned()),
        url: None,
        kind: DownloadKind::Llm,
        provider: Some(DownloadProvider::Zenodo),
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

async fn wait_done(manager: &downloads::DownloadManager, id: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        match manager.state(id).expect("state").state {
            DownloadStatus::Done => break,
            DownloadStatus::Failed | DownloadStatus::Cancelled => {
                panic!("download reached a terminal failure state")
            }
            _ if std::time::Instant::now() > deadline => panic!("download never finished"),
            _ => tokio::time::sleep(std::time::Duration::from_millis(50)).await,
        }
    }
}

async fn wait_failed(manager: &downloads::DownloadManager, id: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        match manager.state(id).expect("state").state {
            DownloadStatus::Failed => break,
            DownloadStatus::Done | DownloadStatus::Cancelled => {
                panic!("download reached an unexpected terminal state")
            }
            _ if std::time::Instant::now() > deadline => panic!("download never finished"),
            _ => tokio::time::sleep(std::time::Duration::from_millis(50)).await,
        }
    }
}

#[tokio::test]
async fn zenodo_dry_run_and_enqueue_resolve_with_local_hash_only_labeling() {
    let root = temp_root("happy");
    let fixture = serve();
    let manager = make_manager(&root, &fixture.base);
    // Same env sentinel as the per-request test below: the override
    // map is process-global and tests run in parallel, so the value
    // must be identical whichever test writes last.
    downloads::DownloadManager::set_token_env_override("ZENODO_TOKEN", Some("env-token"));

    let mut req = request();
    req.token_env = Some("ZENODO_TOKEN".to_owned());
    let plan = manager.dry_run(req.clone()).await.expect("dry run");
    assert_eq!(plan.provider, DownloadProvider::Zenodo);
    assert_eq!(plan.files.len(), 1);
    assert_eq!(plan.files[0].path, "model.gguf");
    assert_eq!(plan.files[0].bytes_total, Some(ASSET.len() as u64));
    assert_eq!(plan.files[0].expected_sha256, None);

    let accepted = manager.enqueue(req).await.expect("enqueue");
    wait_done(&manager, &accepted.id).await;
    let state = manager.state(&accepted.id).expect("state");
    assert_eq!(state.state, DownloadStatus::Done);
    assert_eq!(state.provider, Some(DownloadProvider::Zenodo));
    // Records publish md5 only — no source digest is adopted or
    // enforced (Poly Haven precedent). The DTO must say so honestly:
    // nothing was verified, and no digest source is claimed. The
    // record's md5 must never appear as (or be equated with) sha256.
    assert_eq!(
        state.verification_state, None,
        "md5-only source must not claim verification"
    );
    assert_eq!(state.digest_source, None);
    assert_eq!(state.expected_sha256, None);
    let landed = root.join("models/llm/model.gguf");
    assert_eq!(std::fs::read(&landed).expect("landed bytes"), ASSET);
    {
        let seen = fixture
            .auth_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            seen.iter()
                .any(|l| l.eq_ignore_ascii_case("authorization: Bearer env-token")),
            "token_env bearer missing on metadata/fetch: {seen:?}"
        );
    }
}

#[tokio::test]
async fn zenodo_caller_expected_sha256_enforced() {
    let root = temp_root("expected");
    let fixture = serve();
    let manager = make_manager(&root, &fixture.base);

    // Correct caller digest: enforced, verified, source = request.
    let mut req = request();
    req.expected_sha256 = Some(sha256_hex(ASSET));
    let accepted = manager.enqueue(req.clone()).await.expect("enqueue");
    wait_done(&manager, &accepted.id).await;
    let state = manager.state(&accepted.id).expect("state");
    assert_eq!(
        state.verification_state,
        Some(DownloadVerificationState::Verified)
    );
    assert_eq!(state.digest_source, Some(DownloadDigestSource::Request));

    // Wrong caller digest: no published sha256 exists to pre-check, so
    // the mismatch surfaces at verification — the download fails and
    // nothing is committed.
    let root = temp_root("expected-mismatch");
    let manager = make_manager(&root, &fixture.base);
    req.expected_sha256 = Some("0".repeat(64));
    let accepted = manager.enqueue(req).await.expect("enqueue");
    wait_failed(&manager, &accepted.id).await;
    assert!(
        !root.join("models/llm/model.gguf").exists(),
        "checksum mismatch must never commit"
    );
}

#[tokio::test]
async fn zenodo_refusals_fail_closed() {
    let root = temp_root("refuse");
    let fixture = serve();
    let manager = make_manager(&root, &fixture.base);

    // Unknown file key: the record metadata has no such entry.
    let mut req = request();
    req.file = Some("nope.gguf".to_owned());
    assert!(manager.enqueue(req).await.is_err(), "missing file refused");

    // Unknown record id: metadata lookup fails (HTTP 404).
    let mut req = request();
    req.repo = Some("9999999".to_owned());
    assert!(
        manager.enqueue(req).await.is_err(),
        "unknown record refused"
    );

    // Bad repo shapes: only numeric ids and Zenodo DOIs are accepted.
    for bad in ["zenodo.1234567", "owner/name", "10.5281/zenodo.abc", ""] {
        let mut req = request();
        req.repo = Some(bad.to_owned());
        assert!(manager.enqueue(req).await.is_err(), "repo {bad:?} refused");
    }

    // `revision` is refused by name (the record id/DOI is the pin).
    let mut req = request();
    req.revision = Some("v1".to_owned());
    let err = manager.enqueue(req).await.expect_err("revision refused");
    assert!(err.to_string().contains("revision"), "named refusal: {err}");

    // Tree patterns / `path` are not Zenodo concepts (option matrix).
    let mut req = request();
    req.file = None;
    req.allow_patterns = vec!["*.gguf".to_owned()];
    assert!(manager.enqueue(req).await.is_err(), "patterns refused");
    let mut req = request();
    req.path = Some("model.gguf".to_owned());
    assert!(manager.enqueue(req).await.is_err(), "path refused");
}

/// Per-request token VALUE: sent as the bearer on metadata + fetch with
/// NO server env configured, overrides env resolution, and never
/// appears in the DTO state, its JSON form, on-disk sidecars, or
/// error text.
#[tokio::test]
async fn zenodo_per_request_token_used_and_never_stored() {
    const SENTINEL: &str = "per-request-sentinel-secret";
    let root = temp_root("token");
    let fixture = serve();
    let manager = make_manager(&root, &fixture.base);
    downloads::DownloadManager::set_token_env_override("ZENODO_TOKEN", Some("env-token"));

    let mut req = request();
    req.token = Some(SENTINEL.to_owned());
    req.token_env = Some("ZENODO_TOKEN".to_owned());
    let accepted = manager.enqueue(req).await.expect("enqueue");
    wait_done(&manager, &accepted.id).await;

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
    let err = manager.enqueue(req).await.expect_err("missing file");
    assert!(
        !err.to_string().contains(SENTINEL),
        "error leaked the token"
    );
}
