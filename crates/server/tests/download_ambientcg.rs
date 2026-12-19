//! Integration coverage for the `ambient_cg` download provider
//! (integration-b5): asset-listing resolution, verify-then-extract
//! landing under `models/asset/<asset-id>/`, caller `expected_sha256`
//! enforcement over the ZIP bytes, fail-closed refusals, and the
//! honest no-source-digest labeling — the API publishes no digest, so
//! without a caller digest nothing claims verification. Local
//! `TcpListener` fixture only; no live network, no real credentials
//! (none exist for this provider), no real asset downloads.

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

const ASSET_ID: &str = "Facade021A";
const ZIP_NAME: &str = "Facade021A_4K.zip";
const PAYLOAD_A: &[u8] = b"fake-basecolor-bytes-for-ambientcg-fixture";
const PAYLOAD_B: &[u8] = b"fake-normal-bytes-for-ambientcg-fixture";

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
        .join(format!("hb-dl-ambient-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("models")).expect("models root");
    root
}

fn build_zip() -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(&mut buf));
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        writer
            .start_file("Facade021A_4K_BaseColor.png", options)
            .expect("entry a");
        writer.write_all(PAYLOAD_A).expect("data a");
        writer
            .start_file("maps/Facade021A_4K_Normal.png", options)
            .expect("entry b");
        writer.write_all(PAYLOAD_B).expect("data b");
        writer.finish().expect("finish zip");
    }
    buf
}

/// One-request-per-connection loopback server: the `full_json`
/// listing path answers the asset JSON (404 for the unknown asset
/// `Unknown021A`), everything else answers the ZIP bytes. Records
/// the `authorization` header of every request (must stay empty:
/// this provider has no credential).
struct Fixture {
    base: String,
    auth_seen: Arc<Mutex<Vec<String>>>,
    zip_bytes: Vec<u8>,
}

fn serve() -> Fixture {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let port = listener.local_addr().expect("addr").port();
    let base = format!("http://127.0.0.1:{port}");
    let auth_seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&auth_seen);
    let zip_bytes = build_zip();
    let listing = serde_json::json!({
        "foundAssets": [{
            "id": ASSET_ID,
            "downloadFolders": {"default": {"downloadFiletypeCategories": {
                "zip": {"downloads": [{
                    "fileName": ZIP_NAME,
                    "fullDownloadPath": format!("{base}/get?file={ZIP_NAME}"),
                    "size": zip_bytes.len()
                }]}
            }}}
        }]
    })
    .to_string();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let recorded = Arc::clone(&recorded);
            let listing = listing.clone();
            let zip_bytes = zip_bytes.clone();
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
                    if path.contains("id=Unknown021A") {
                        ("404 Not Found", "application/json", b"{}".to_vec())
                    } else if path.contains("/api/v2/full_json") {
                        ("200 OK", "application/json", listing.into_bytes())
                    } else {
                        ("200 OK", "application/zip", zip_bytes)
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
        zip_bytes: build_zip(),
    }
}

fn make_manager(root: &std::path::Path, base: &str) -> Arc<downloads::DownloadManager> {
    let mut manager =
        downloads::DownloadManager::new_for_fixture(Some(root.join("models"))).expect("manager");
    manager.set_ambientcg_fixture_base(Some(base.to_owned()));
    Arc::new(manager)
}

fn request() -> DownloadRequest {
    DownloadRequest {
        repo: Some(ASSET_ID.to_owned()),
        file: Some(ZIP_NAME.to_owned()),
        url: None,
        kind: DownloadKind::Asset,
        provider: Some(DownloadProvider::AmbientCg),
        revision: None,
        path: None,
        allow_patterns: Vec::new(),
        ignore_patterns: Vec::new(),
        destination_root: None,
        token_env: None,
        token: None,
        expected_sha256: None,
        hf_kind: None,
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
async fn ambientcg_dry_run_and_enqueue_extract_after_verify() {
    let root = temp_root("happy");
    let fixture = serve();
    let manager = make_manager(&root, &fixture.base);

    let req = request();
    let plan = manager.dry_run(req.clone()).await.expect("dry run");
    assert_eq!(plan.provider, DownloadProvider::AmbientCg);
    assert_eq!(plan.files.len(), 1);
    assert_eq!(plan.files[0].path, ZIP_NAME);
    assert_eq!(
        plan.files[0].bytes_total,
        Some(fixture.zip_bytes.len() as u64)
    );
    assert_eq!(plan.files[0].expected_sha256, None);

    let accepted = manager.enqueue(req).await.expect("enqueue");
    wait_done(&manager, &accepted.id).await;
    let state = manager.state(&accepted.id).expect("state");
    assert_eq!(state.state, DownloadStatus::Done);
    assert_eq!(state.provider, Some(DownloadProvider::AmbientCg));
    // The API publishes no digest: without a caller digest nothing
    // was verified against a source digest (honest labeling).
    assert_ne!(
        state.verification_state,
        Some(DownloadVerificationState::Verified)
    );
    assert_eq!(state.digest_source, None);
    assert_eq!(state.expected_sha256, None);

    // The ZIP was verified, then extracted under the asset dir; the
    // ZIP itself never lands in the models tree.
    let landed_a = root.join("models/asset/Facade021A/Facade021A_4K_BaseColor.png");
    assert_eq!(std::fs::read(&landed_a).expect("payload a"), PAYLOAD_A);
    let landed_b = root.join("models/asset/Facade021A/maps/Facade021A_4K_Normal.png");
    assert_eq!(std::fs::read(&landed_b).expect("payload b"), PAYLOAD_B);
    assert!(
        !root
            .join("models/asset/Facade021A/Facade021A_4K.zip")
            .exists(),
        "the ZIP is discarded after verified extraction"
    );
    // No credential exists for this provider: nothing was sent.
    let seen = fixture
        .auth_seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        seen.is_empty(),
        "no authorization header expected: {seen:?}"
    );
}

#[tokio::test]
async fn ambientcg_caller_expected_sha256_enforced_over_zip() {
    let root = temp_root("expected");
    let fixture = serve();
    let manager = make_manager(&root, &fixture.base);

    // Correct caller digest over the ZIP bytes: enforced + verified.
    let mut req = request();
    req.expected_sha256 = Some(sha256_hex(&fixture.zip_bytes));
    let accepted = manager.enqueue(req.clone()).await.expect("enqueue");
    wait_done(&manager, &accepted.id).await;
    let state = manager.state(&accepted.id).expect("state");
    assert_eq!(
        state.verification_state,
        Some(DownloadVerificationState::Verified)
    );
    assert_eq!(state.digest_source, Some(DownloadDigestSource::Request));

    // Wrong caller digest: verification fails inside staging, so
    // nothing is extracted or committed.
    let root = temp_root("expected-mismatch");
    let manager = make_manager(&root, &fixture.base);
    req.expected_sha256 = Some("0".repeat(64));
    let accepted = manager.enqueue(req).await.expect("enqueue");
    wait_failed(&manager, &accepted.id).await;
    assert!(
        !root
            .join("models/asset/Facade021A/Facade021A_4K_BaseColor.png")
            .exists(),
        "checksum mismatch must never extract or commit"
    );
}

#[tokio::test]
async fn ambientcg_refusals_fail_closed() {
    let root = temp_root("refuse");
    let fixture = serve();
    let manager = make_manager(&root, &fixture.base);

    // Unknown ZIP file name: the listing publishes no such entry.
    let mut req = request();
    req.file = Some("nope.zip".to_owned());
    assert!(manager.enqueue(req).await.is_err(), "missing zip refused");

    // Unknown asset id: the listing lookup fails (HTTP 404).
    let mut req = request();
    req.repo = Some("Unknown021A".to_owned());
    assert!(manager.enqueue(req).await.is_err(), "unknown asset refused");

    // Bad asset shapes: a single path-safe token only.
    for bad in ["../evil", "a/b", "with space", ""] {
        let mut req = request();
        req.repo = Some(bad.to_owned());
        assert!(manager.enqueue(req).await.is_err(), "repo {bad:?} refused");
    }

    // Non-flat ZIP names refuse.
    let mut req = request();
    req.file = Some("sub/dir.zip".to_owned());
    assert!(manager.enqueue(req).await.is_err(), "nested zip refused");

    // `revision` is refused by name (there is no revision concept).
    let mut req = request();
    req.revision = Some("v1".to_owned());
    let err = manager.enqueue(req).await.expect_err("revision refused");
    assert!(err.to_string().contains("revision"), "named refusal: {err}");

    // Credentials refuse by name: the public API is anonymous, so
    // there is no token surface to honor or silently drop.
    let mut req = request();
    req.token_env = Some("AMBIENTCG_TOKEN".to_owned());
    let err = manager.enqueue(req).await.expect_err("token_env refused");
    assert!(
        err.to_string().contains("token_env"),
        "named refusal: {err}"
    );
    let mut req = request();
    req.token = Some("secret".to_owned());
    assert!(manager.enqueue(req).await.is_err(), "token refused");

    // Tree patterns / `path` are not ambientCG concepts (option matrix).
    let mut req = request();
    req.file = None;
    req.allow_patterns = vec!["*.zip".to_owned()];
    assert!(manager.enqueue(req).await.is_err(), "patterns refused");
    let mut req = request();
    req.path = Some(ZIP_NAME.to_owned());
    assert!(manager.enqueue(req).await.is_err(), "path refused");
}
