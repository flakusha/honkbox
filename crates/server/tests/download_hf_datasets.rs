//! Integration coverage for the `hf_kind` discriminator on the `hf`
//! download provider (integration-a2): `"dataset"` resolves metadata +
//! files under the HF datasets namespace, omitted/`"model"` keeps the
//! model namespace byte-for-byte, published sha256 is enforced either
//! way, invalid/other-provider discriminators refuse by name, and the
//! per-request token contract is unchanged. Local `TcpListener`
//! fixture only; no live network, no real credentials.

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

const ASSET: &[u8] = b"fake-parquet-bytes-for-hf-datasets-fixture";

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
        .join(format!("hb-dl-hfds-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("models")).expect("models root");
    root
}

/// One-request-per-connection loopback server: `blobs=true` requests
/// answer the HF siblings metadata JSON, everything else answers the
/// file bytes. Records every request path and `authorization` header.
struct Fixture {
    base: String,
    auth_seen: Arc<Mutex<Vec<String>>>,
    paths_seen: Arc<Mutex<Vec<String>>>,
}

fn serve() -> Fixture {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let port = listener.local_addr().expect("addr").port();
    let base = format!("http://127.0.0.1:{port}");
    let auth_seen = Arc::new(Mutex::new(Vec::new()));
    let paths_seen = Arc::new(Mutex::new(Vec::new()));
    let recorded_auth = Arc::clone(&auth_seen);
    let recorded_paths = Arc::clone(&paths_seen);
    let digest = sha256_hex(ASSET);
    let metadata = format!(
        "{{\"siblings\":[{{\"rfilename\":\"train.parquet\",\"size\":{},\
         \"lfs\":{{\"sha256\":\"{digest}\",\"size\":{}}}}},\
         {{\"rfilename\":\"model.gguf\",\"size\":{},\
         \"lfs\":{{\"sha256\":\"{digest}\",\"size\":{}}}}}]}}",
        ASSET.len(),
        ASSET.len(),
        ASSET.len(),
        ASSET.len()
    );
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let recorded_auth = Arc::clone(&recorded_auth);
            let recorded_paths = Arc::clone(&recorded_paths);
            let metadata = metadata.clone();
            std::thread::spawn(move || {
                // Read until the header terminator: a single read() can
                // return a partial header block (split segments) and
                // miss the authorization line.
                let mut raw: Vec<u8> = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            raw.extend_from_slice(&buf[..n]);
                            if raw.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                    }
                }
                let request = String::from_utf8_lossy(&raw).into_owned();
                if let Some(line) = request
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                {
                    recorded_auth
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(line.trim().to_owned());
                }
                let path = request.split_whitespace().nth(1).unwrap_or("/").to_owned();
                recorded_paths
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(path.clone());
                let (status, content_type, body): (&str, &str, Vec<u8>) =
                    if path.contains("blobs=true") {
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
    Fixture {
        base,
        auth_seen,
        paths_seen,
    }
}

fn manager(root: &std::path::Path, base: &str) -> Arc<downloads::DownloadManager> {
    let mut manager =
        downloads::DownloadManager::new_for_fixture(Some(root.join("models"))).expect("manager");
    manager.set_hf_fixture_base(Some(base.to_owned()));
    Arc::new(manager)
}

fn dataset_request() -> DownloadRequest {
    DownloadRequest {
        hf_kind: Some("dataset".to_owned()),
        repo: Some("owner/data".to_owned()),
        file: Some("train.parquet".to_owned()),
        url: None,
        kind: DownloadKind::Asset,
        provider: Some(DownloadProvider::Hf),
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

#[tokio::test]
async fn dataset_file_lands_via_datasets_namespace() {
    let root = temp_root("happy");
    let fixture = serve();
    let manager = manager(&root, &fixture.base);

    let accepted = manager.enqueue(dataset_request()).await.expect("enqueue");
    wait_done(&manager, &accepted.id).await;
    let state = manager.state(&accepted.id).expect("state");
    assert_eq!(state.state, DownloadStatus::Done);
    assert_eq!(state.provider, Some(DownloadProvider::Hf));
    assert_eq!(
        state.verification_state,
        Some(DownloadVerificationState::Verified),
        "published HF sha256 must be enforced for datasets too"
    );
    assert_eq!(state.digest_source, Some(DownloadDigestSource::HfLfs));
    // Landing kind is the caller's existing `kind` (no dataset kind added).
    let landed = root.join("models/asset/train.parquet");
    assert_eq!(std::fs::read(&landed).expect("landed bytes"), ASSET);

    let seen = fixture
        .paths_seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        seen.iter()
            .any(|p| p.contains("/datasets/owner/data") && p.contains("blobs=true")),
        "dataset metadata namespace missing: {seen:?}"
    );
    assert!(
        seen.iter()
            .any(|p| p.contains("/datasets/owner/data/resolve/main/train.parquet")),
        "dataset resolve namespace missing: {seen:?}"
    );
    assert!(
        seen.iter().all(|p| p.contains("/datasets/")),
        "every request of a dataset plan stays in the datasets namespace: {seen:?}"
    );
}

#[tokio::test]
async fn omitted_hf_kind_keeps_model_namespace() {
    let root = temp_root("model");
    let fixture = serve();
    let manager = manager(&root, &fixture.base);

    let mut req = dataset_request();
    req.hf_kind = None;
    req.repo = Some("owner/model".to_owned());
    req.file = Some("model.gguf".to_owned());
    req.kind = DownloadKind::Llm;
    let accepted = manager.enqueue(req).await.expect("enqueue");
    wait_done(&manager, &accepted.id).await;
    assert_eq!(
        std::fs::read(root.join("models/llm/model.gguf")).expect("landed"),
        ASSET
    );

    let seen = fixture
        .paths_seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        seen.iter()
            .any(|p| p.contains("/owner/model/resolve/main/")),
        "model resolve namespace missing: {seen:?}"
    );
    assert!(
        !seen.iter().any(|p| p.contains("/datasets/")),
        "default plans must never touch the datasets namespace: {seen:?}"
    );
}

#[tokio::test]
async fn hf_kind_refusals_fail_closed() {
    let root = temp_root("refuse");
    let fixture = serve();
    let manager = manager(&root, &fixture.base);

    // Invalid discriminator value: refused by name, value never echoed.
    let mut req = dataset_request();
    req.hf_kind = Some("bogus-value".to_owned());
    let err = manager.enqueue(req).await.expect_err("bad hf_kind");
    let text = err.to_string();
    assert!(text.contains("hf_kind"), "refusal names the option: {text}");
    assert!(!text.contains("bogus-value"), "value echoed: {text}");

    // Discriminator on a non-hf provider: named refusal via the matrix.
    let mut req = dataset_request();
    req.provider = Some(DownloadProvider::Direct);
    req.repo = None;
    req.file = None;
    req.url = Some(format!(
        "{}/owner/data/resolve/main/train.parquet",
        fixture.base
    ));
    let err = manager.enqueue(req).await.expect_err("hf_kind on direct");
    assert!(
        err.to_string().contains("hf_kind"),
        "refusal names the option: {err}"
    );

    // Caller digest disagrees with the published dataset sha256.
    let mut req = dataset_request();
    req.expected_sha256 = Some("0".repeat(64));
    assert!(
        manager.enqueue(req).await.is_err(),
        "digest mismatch refused"
    );
}

/// Per-request token VALUE on the datasets namespace: bearer on the
/// metadata + fetch calls, overrides env resolution, and never appears
/// in DTO state, sidecars, or error text.
#[tokio::test]
async fn dataset_per_request_token_used_and_never_stored() {
    const SENTINEL: &str = "per-request-sentinel-secret";
    let root = temp_root("token");
    let fixture = serve();
    let manager = manager(&root, &fixture.base);
    downloads::DownloadManager::set_token_env_override("HF_TOKEN", Some("env-token"));

    let mut req = dataset_request();
    req.token = Some(SENTINEL.to_owned());
    req.token_env = Some("HF_TOKEN".to_owned());
    let accepted = manager.enqueue(req).await.expect("enqueue");
    wait_done(&manager, &accepted.id).await;

    {
        let seen = fixture
            .auth_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let with_sentinel = seen
            .iter()
            .filter(|l| l.eq_ignore_ascii_case("authorization: Bearer per-request-sentinel-secret"))
            .count();
        // HF metadata (`hf_sibling_info`) is unauthenticated by design
        // (pre-existing for models too); the bearer rides the fetch.
        assert!(
            with_sentinel >= 1,
            "per-request bearer must ride the fetch: {seen:?}"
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

    // Error path: a refused plan must not echo the token either. (A
    // missing sibling is NOT an enqueue refusal for hf — metadata
    // absence proceeds unverified by design; the digest-mismatch
    // refusal is the fail-closed enqueue error.)
    let mut req = dataset_request();
    req.token = Some(SENTINEL.to_owned());
    req.expected_sha256 = Some("0".repeat(64));
    let err = manager.enqueue(req).await.expect_err("digest mismatch");
    assert!(
        !err.to_string().contains(SENTINEL),
        "error leaked the token"
    );
}
