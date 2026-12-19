//! Named curated bootstrap profiles over the existing `/v1/downloads`
//! enqueue path. Offline loopback fixtures only: no live Hugging Face calls,
//! no tokens, no model download, no GPU and no clock dependence.

// Minimal harness: the downloads module plus config (only for token-env
// resolution). The jobs constants are the only `crate::jobs` items config
// needs (test-gated); keeping this harness free of routes/metrics avoids
// running unrelated route/metrics golden tests in this integration binary.
#[allow(dead_code)]
mod jobs {
    use std::time::Duration;

    pub const DEFAULT_GC_TTL: Duration = Duration::from_hours(7 * 24);
    pub const DEFAULT_GC_MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024;
}
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
// Minimal harness includes `downloads` (and its production `bootstrap`
// submodule) without the routes/catalog/metrics callers; helpers used only
// by those production modules are unseen here. Harness-scoped only.
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;

// Minimal route wiring for HTTP-level tests: the production download route
// handler and its OpenAI error envelope, mounted on a Salvo router.
#[derive(Clone)]
struct AppConfig {
    downloads: Arc<downloads::DownloadManager>,
}
#[allow(dead_code, clippy::unused_async)]
#[path = "../src/routes/downloads.rs"]
mod downloads_routes;
#[path = "support/listener.rs"]
mod listener;
#[allow(dead_code)]
#[path = "../src/routes/openai_constraints.rs"]
mod openai_constraints;

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use honkbox_api_types::{DownloadKind, DownloadProvider, DownloadRequest, DownloadStatus};
use reqwest::StatusCode;
use salvo::prelude::*;
use sha2::{Digest, Sha256};

use downloads::bootstrap::{
    self, BootstrapError, BootstrapItem, BootstrapItemState, BootstrapUnknownSize,
};

// Curated table constants (mirrored so the fixture proves expansion).
const CHAT_SHA: &str = "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d";
const KOKORO_SHA: &str = "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4";
const VOICE_SHA: &str = "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff";

const REV_A: &str = "1111111111111111111111111111111111111111";
const REV_B: &str = "2222222222222222222222222222222222222222";
const REV_TREE: &str = "3333333333333333333333333333333333333333";

/// Test-only pinned single-file item builder backed by the production pin
/// validator, so a real pin-validation regression fails this suite.
fn pinned_item(
    role: &str,
    repo: &str,
    file: &str,
    kind: DownloadKind,
    revision: &str,
    sha256: &str,
) -> Result<BootstrapItem, BootstrapError> {
    Ok(BootstrapItem {
        role: role.to_owned(),
        request: bootstrap::pinned_request(role, repo, file, kind, revision, sha256, false)?,
    })
}

// ---------------------------------------------------------------- fixture

/// One parsed fixture request (path component of the request line).
struct MockRequest {
    /// Path component including query when present.
    path: String,
}

/// Canned response for one request (body optionally dripped).
struct MockResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    chunk_bytes: usize,
    gap_ms: u64,
}

impl MockResponse {
    fn once(status: u16, headers: Vec<(String, String)>, body: Vec<u8>) -> Self {
        let chunk_bytes = body.len().max(1);
        Self {
            status,
            headers,
            body,
            chunk_bytes,
            gap_ms: 0,
        }
    }

    fn drip(
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        chunk_bytes: usize,
        gap_ms: u64,
    ) -> Self {
        Self {
            status,
            headers,
            body,
            chunk_bytes,
            gap_ms,
        }
    }
}

/// Local HTTP server answering every connection from `handler`.
struct MockServer {
    base: String,
}

impl MockServer {
    fn new(handler: impl Fn(&MockRequest) -> MockResponse + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let base = format!("http://{}", listener.local_addr().expect("mock addr"));
        let handler: Arc<dyn Fn(&MockRequest) -> MockResponse + Send + Sync> = Arc::new(handler);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let handler = Arc::clone(&handler);
                std::thread::spawn(move || serve_connection(stream, &handler));
            }
        });
        Self { base }
    }
}

fn serve_connection(
    mut stream: TcpStream,
    handler: &Arc<dyn Fn(&MockRequest) -> MockResponse + Send + Sync>,
) {
    let Some(request) = read_request(&mut stream) else {
        return;
    };
    let response = handler(&request);
    let mut head = format!(
        "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n",
        response.status,
        response.body.len()
    );
    for (name, value) in &response.headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    if stream.write_all(head.as_bytes()).is_err() {
        return;
    }
    for piece in response.body.chunks(response.chunk_bytes.max(1)) {
        if stream.write_all(piece).is_err() {
            return;
        }
        if response.gap_ms > 0 {
            std::thread::sleep(Duration::from_millis(response.gap_ms));
        }
    }
}

fn read_request(stream: &mut TcpStream) -> Option<MockRequest> {
    let mut raw = Vec::new();
    let mut byte = [0_u8; 1];
    loop {
        match stream.read(&mut byte) {
            Ok(0) | Err(_) => return None,
            Ok(_) => {
                raw.push(byte[0]);
                if raw.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
        }
        if raw.len() > 64 * 1024 {
            return None;
        }
    }
    let text = String::from_utf8_lossy(&raw);
    let request_line = text.lines().next()?;
    let path = request_line.split_whitespace().nth(1)?.to_owned();
    Some(MockRequest { path })
}

fn metadata_body(entries: &[(&str, Option<u64>, &str)]) -> Vec<u8> {
    let siblings: Vec<serde_json::Value> = entries
        .iter()
        .map(|(file, size, sha)| {
            let mut sibling = serde_json::json!({
                "rfilename": file,
                "lfs": {"sha256": sha},
            });
            if let Some(size) = size {
                sibling["size"] = serde_json::json!(size);
            }
            sibling
        })
        .collect();
    serde_json::to_vec(&serde_json::json!({"siblings": siblings})).expect("metadata json")
}

// ---------------------------------------------------------------- helpers

fn temp_root(tag: &str) -> PathBuf {
    let root = honkbox_residency::scratch_dir(&format!("bootstrap-{tag}")).expect("temp root");
    std::fs::remove_dir_all(&root).ok();
    root
}

fn hf_manager(root: &Path, base: &str) -> Arc<downloads::DownloadManager> {
    let mut manager =
        downloads::DownloadManager::new_for_fixture(Some(root.join("models"))).expect("manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut manager, Some(base.to_owned()));
    Arc::new(manager)
}

fn http_app(root: &Path, base: &str) -> Arc<AppConfig> {
    let manager = hf_manager(root, base);
    Arc::new(AppConfig {
        downloads: Arc::clone(&manager),
    })
}

struct PostDownloadHandler {
    config: Arc<AppConfig>,
}

#[async_trait]
impl Handler for PostDownloadHandler {
    async fn handle(
        &self,
        req: &mut Request,
        _depot: &mut Depot,
        res: &mut Response,
        _ctrl: &mut FlowCtrl,
    ) {
        let body = match req.payload_with_max_size(1024 * 1024).await {
            Ok(bytes) => bytes.to_vec(),
            Err(_) => Vec::new(),
        };
        let config = (*self.config).clone();
        *res = downloads_routes::post_download(config, body).await;
    }
}

fn downloads_router(config: &Arc<AppConfig>) -> Router {
    Router::new().push(
        Router::with_path("/v1/downloads").post(PostDownloadHandler {
            config: Arc::clone(config),
        }),
    )
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

// The bootstrap submit loop is driven directly against the same
// `DownloadManager::enqueue` path the route handler uses.

async fn wait_state(
    manager: &downloads::DownloadManager,
    id: &str,
    want: impl Fn(&DownloadStatus) -> bool,
) -> honkbox_api_types::DownloadState {
    for _ in 0..1000 {
        if let Some(state) = manager.state(id)
            && want(&state.state)
        {
            return state;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "download {id} never reached expected state; last = {:?}",
        manager.state(id)
    );
}

async fn wait_progress(
    manager: &downloads::DownloadManager,
    id: &str,
    want: impl Fn(&honkbox_api_types::DownloadState) -> bool,
) -> honkbox_api_types::DownloadState {
    for _ in 0..1000 {
        if let Some(state) = manager.state(id)
            && want(&state)
        {
            return state;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "download {id} never reached expected progress; last = {:?}",
        manager.state(id)
    );
}

async fn wait_all_done(
    manager: &downloads::DownloadManager,
    expected: usize,
) -> Vec<honkbox_api_types::DownloadState> {
    for _ in 0..1000 {
        let states = manager.states();
        if states.len() == expected
            && states
                .iter()
                .all(|state| state.state == DownloadStatus::Done)
        {
            return states;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "downloads never all reached done ({expected}); last = {:?}",
        manager.states()
    );
}

// ---------------------------------------------------------------- tests

#[test]
fn named_profile_expands_to_exact_artifacts() {
    let items = bootstrap::expand_profile("starter").expect("starter expands");
    let roles: Vec<&str> = items.iter().map(|item| item.role.as_str()).collect();
    assert_eq!(
        roles,
        vec!["chat-tiny", "tts-kokoro-weights", "tts-kokoro-voice"]
    );

    let chat = &items[0].request;
    assert_eq!(chat.repo.as_deref(), Some("ggml-org/models"));
    assert_eq!(chat.file.as_deref(), Some("tinyllamas/stories260K.gguf"));
    assert_eq!(chat.path, None);
    assert_eq!(chat.kind, DownloadKind::Llm);
    assert_eq!(chat.provider, Some(DownloadProvider::Hf));
    assert_eq!(
        chat.revision.as_deref(),
        Some("499bc8821c6b12b4e53c5bffcb21ec206f212d81")
    );
    assert_eq!(chat.expected_sha256.as_deref(), Some(CHAT_SHA));

    let weights = &items[1].request;
    assert_eq!(weights.repo.as_deref(), Some("hexgrad/Kokoro-82M"));
    assert_eq!(weights.file.as_deref(), Some("kokoro-v1_0.pth"));
    assert_eq!(weights.path, None);
    assert_eq!(weights.kind, DownloadKind::Tts);
    assert_eq!(
        weights.revision.as_deref(),
        Some("f3ff3571791e39611d31c381e3a41a3af07b4987")
    );
    assert_eq!(weights.expected_sha256.as_deref(), Some(KOKORO_SHA));

    let voice = &items[2].request;
    assert_eq!(voice.repo.as_deref(), Some("hexgrad/Kokoro-82M"));
    assert_eq!(voice.file, None);
    assert_eq!(voice.path.as_deref(), Some("voices/af_heart.pt"));
    assert_eq!(voice.kind, DownloadKind::Tts);
    assert_eq!(
        voice.revision.as_deref(),
        Some("f3ff3571791e39611d31c381e3a41a3af07b4987")
    );
    assert_eq!(voice.expected_sha256.as_deref(), Some(VOICE_SHA));

    let err = bootstrap::expand_profile("no-such-profile").expect_err("unknown profile");
    assert_eq!(err.code(), bootstrap::ERROR_CODE_UNKNOWN_PROFILE);
}

#[test]
fn curated_roles_and_profiles_are_pinned_and_resolve() {
    assert_ne!(bootstrap::CURATED_ROLES.len(), 0);
    for role in bootstrap::CURATED_ROLES {
        assert_eq!(role.revision.len(), 40, "{} revision length", role.role);
        assert!(
            role.revision
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
            "{} revision must be lowercase hex",
            role.role
        );
        assert_eq!(role.sha256.len(), 64, "{} sha256 length", role.role);
        assert!(
            role.sha256
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
            "{} sha256 must be lowercase hex",
            role.role
        );
    }
    for profile in bootstrap::PROFILES {
        let items = bootstrap::expand_profile(profile.name).expect("profile expands");
        assert_eq!(items.len(), profile.roles.len());
        assert!(items.iter().all(|item| item.request.revision.is_some()));
        assert!(
            items
                .iter()
                .all(|item| item.request.expected_sha256.is_some())
        );
    }

    let err = bootstrap::pinned_request(
        "mutable",
        "owner/repo",
        "model.bin",
        DownloadKind::Llm,
        "main",
        CHAT_SHA,
        false,
    )
    .expect_err("mutable revision refused");
    assert_eq!(err.code(), bootstrap::ERROR_CODE_UNPINNED_ARTIFACT);
    let err = bootstrap::pinned_request(
        "unpinned",
        "owner/repo",
        "model.bin",
        DownloadKind::Llm,
        REV_A,
        "deadbeef",
        false,
    )
    .expect_err("short digest refused");
    assert_eq!(err.code(), bootstrap::ERROR_CODE_UNPINNED_ARTIFACT);
}

#[tokio::test]
async fn named_profile_aggregate_dry_run_reports_unknown_size() {
    let server = MockServer::new(|req| {
        if req.path.contains("blobs=true") && req.path.contains("ggml-org/models") {
            MockResponse::once(
                200,
                Vec::new(),
                metadata_body(&[("tinyllamas/stories260K.gguf", Some(120), CHAT_SHA)]),
            )
        } else if req.path.contains("blobs=true") && req.path.contains("hexgrad/Kokoro-82M") {
            MockResponse::once(
                200,
                Vec::new(),
                metadata_body(&[
                    ("kokoro-v1_0.pth", Some(300), KOKORO_SHA),
                    ("voices/af_heart.pt", None, VOICE_SHA),
                ]),
            )
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let root = temp_root("named-plan");
    let manager = hf_manager(&root, &server.base);
    let report = bootstrap::dry_run_profile(&manager, "starter")
        .await
        .expect("dry run");
    assert_eq!(report.profile, "starter");
    assert_eq!(report.items.len(), 3);
    assert!(
        report
            .items
            .iter()
            .all(|item| item.state == BootstrapItemState::Transfer)
    );
    assert_eq!(report.bytes_to_transfer, 420);
    assert_eq!(report.bytes_already_present, 0);
    assert_eq!(report.unknown_sizes.len(), 1);
    assert_eq!(report.unknown_sizes[0].role, "tts-kokoro-voice");
    assert!(report.unknown_sizes[0].path.ends_with("af_heart.pt"));
    // Unknown size is never silently coerced to zero in the per-item plan.
    let voice = report
        .items
        .iter()
        .find(|item| item.role == "tts-kokoro-voice")
        .expect("voice item");
    assert_eq!(voice.dry_run.files[0].bytes_total, None);
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn aggregate_dry_run_reports_transfer_present_and_unknown_bytes() {
    let alpha = b"alpha".to_vec();
    let alpha_len = alpha.len() as u64;
    let beta = b"beta".to_vec();
    let gamma = b"gamma".to_vec();
    let sha_a = sha256_hex(&alpha);
    let sha_b = sha256_hex(&beta);
    let sha_c = sha256_hex(&gamma);
    let meta_a = sha_a.clone();
    let meta_b = sha_b.clone();
    let meta_c = sha_c.clone();
    let server = MockServer::new(move |req| {
        if req.path.contains("blobs=true") && req.path.contains("fixture/multi") {
            MockResponse::once(
                200,
                Vec::new(),
                metadata_body(&[
                    ("a.bin", Some(alpha_len), &meta_a),
                    ("b.bin", Some(200), &meta_b),
                    ("c.bin", None, &meta_c),
                ]),
            )
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let root = temp_root("aggregate-bytes");
    let manager = hf_manager(&root, &server.base);
    // Seed A as already present with matching bytes.
    let a_dest = root.join("models/tts/a.bin");
    std::fs::create_dir_all(a_dest.parent().expect("parent")).expect("mkdir");
    std::fs::write(&a_dest, &alpha).expect("seed a");

    let items = vec![
        pinned_item(
            "a",
            "fixture/multi",
            "a.bin",
            DownloadKind::Tts,
            REV_A,
            &sha_a,
        )
        .expect("item a"),
        pinned_item(
            "b",
            "fixture/multi",
            "b.bin",
            DownloadKind::Tts,
            REV_A,
            &sha_b,
        )
        .expect("item b"),
        pinned_item(
            "c",
            "fixture/multi",
            "c.bin",
            DownloadKind::Tts,
            REV_A,
            &sha_c,
        )
        .expect("item c"),
    ];
    let report = bootstrap::dry_run_items(&manager, "aggregate", &items)
        .await
        .expect("aggregate dry run");
    let states: Vec<BootstrapItemState> = report.items.iter().map(|item| item.state).collect();
    assert_eq!(
        states,
        vec![
            BootstrapItemState::AlreadyPresent,
            BootstrapItemState::Transfer,
            BootstrapItemState::Transfer,
        ]
    );
    assert_eq!(report.bytes_to_transfer, 200);
    assert_eq!(report.bytes_already_present, alpha.len() as u64);
    assert_eq!(
        report.unknown_sizes,
        vec![BootstrapUnknownSize {
            role: "c".to_owned(),
            path: "c.bin".to_owned(),
        }]
    );
    assert_eq!(report.items[1].dry_run.files[0].bytes_total, Some(200));
    assert_eq!(report.items[2].dry_run.files[0].bytes_total, None);
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn aggregate_dry_run_dedupes_by_verified_identity() {
    let sha_a = sha256_hex(b"alpha");
    let sha_b = sha256_hex(b"beta");
    let meta_a = sha_a.clone();
    let meta_b = sha_b.clone();
    let server = MockServer::new(move |req| {
        if req.path.contains("blobs=true") && req.path.contains("fixture/dedupe") {
            MockResponse::once(
                200,
                Vec::new(),
                metadata_body(&[("a.bin", Some(5), &meta_a), ("b.bin", Some(4), &meta_b)]),
            )
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let root = temp_root("dedupe");
    let manager = hf_manager(&root, &server.base);
    let item_a = pinned_item(
        "a",
        "fixture/dedupe",
        "a.bin",
        DownloadKind::Tts,
        REV_A,
        &sha_a,
    )
    .expect("item a");
    let item_b = pinned_item(
        "b",
        "fixture/dedupe",
        "b.bin",
        DownloadKind::Tts,
        REV_A,
        &sha_b,
    )
    .expect("item b");
    let mut duplicate = item_a.clone();
    duplicate.role = "a-dup".to_owned();
    let report = bootstrap::dry_run_items(&manager, "dedupe", &[item_a, item_b, duplicate])
        .await
        .expect("aggregate dry run");
    assert_eq!(report.items.len(), 3);
    assert_eq!(report.items[0].state, BootstrapItemState::Transfer);
    assert_eq!(report.items[1].state, BootstrapItemState::Transfer);
    assert_eq!(report.items[2].state, BootstrapItemState::Duplicate);
    assert_eq!(report.items[2].duplicate_of.as_deref(), Some("a"));
    assert_eq!(report.bytes_to_transfer, 9);
    assert_eq!(report.unknown_sizes.len(), 0);
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn destination_conflict_refuses_before_enqueue() {
    let resolve_hits = Arc::new(AtomicUsize::new(0));
    let hits = Arc::clone(&resolve_hits);
    let server = MockServer::new(move |req| {
        if req.path.contains("blobs=true") && req.path.contains("hexgrad/Kokoro-82M") {
            MockResponse::once(
                200,
                Vec::new(),
                metadata_body(&[
                    ("kokoro-v1_0.pth", Some(300), KOKORO_SHA),
                    ("voices/af_heart.pt", None, VOICE_SHA),
                ]),
            )
        } else if req.path.contains("/resolve/") {
            hits.fetch_add(1, Ordering::Relaxed);
            MockResponse::once(200, Vec::new(), b"should-not-fetch".to_vec())
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let root = temp_root("conflict");
    let conflict = root.join("models/tts/kokoro-v1_0.pth");
    std::fs::create_dir_all(conflict.parent().expect("parent")).expect("mkdir");
    std::fs::write(&conflict, b"tampered-existing-bytes").expect("seed conflict");
    let manager = hf_manager(&root, &server.base);
    let err = bootstrap::submit_profile(&manager, "tts-kokoro")
        .await
        .expect_err("destination conflict");
    assert_eq!(err.code(), bootstrap::ERROR_CODE_DESTINATION_CONFLICT);
    assert!(
        err.to_string().contains("kokoro-v1_0.pth"),
        "conflict names destination: {err}"
    );
    assert!(matches!(err, BootstrapError::DestinationConflict { .. }));
    assert!(manager.states().is_empty(), "nothing enqueued");
    assert_eq!(resolve_hits.load(Ordering::Relaxed), 0, "nothing fetched");
    std::fs::remove_dir_all(&root).ok();
}

#[allow(clippy::too_many_lines)] // end-to-end fixture test keeps setup + assertions together
#[tokio::test]
async fn submit_enqueues_each_artifact_once_through_existing_path() {
    let alpha = b"submit-alpha".to_vec();
    let beta = b"submit-beta".to_vec();
    let delta = b"submit-delta".to_vec();
    let sha_a = sha256_hex(&alpha);
    let sha_b = sha256_hex(&beta);
    let sha_d = sha256_hex(&delta);
    let hits_a = Arc::new(AtomicUsize::new(0));
    let hits_b = Arc::new(AtomicUsize::new(0));
    let hits_d = Arc::new(AtomicUsize::new(0));
    let resolve_hits = Arc::new(AtomicUsize::new(0));
    let (h_a, h_b, h_d, h_all) = (
        Arc::clone(&hits_a),
        Arc::clone(&hits_b),
        Arc::clone(&hits_d),
        Arc::clone(&resolve_hits),
    );
    let meta_a = sha_a.clone();
    let meta_b = sha_b.clone();
    let meta_d = sha_d.clone();
    let (body_a, body_b, body_d) = (alpha.clone(), beta.clone(), delta.clone());
    let server = MockServer::new(move |req| {
        if req.path.contains("blobs=true") && req.path.contains("fixture/submit") {
            MockResponse::once(
                200,
                Vec::new(),
                metadata_body(&[
                    ("a.bin", Some(body_a.len() as u64), &meta_a),
                    ("b.bin", Some(body_b.len() as u64), &meta_b),
                    ("d.bin", Some(body_d.len() as u64), &meta_d),
                ]),
            )
        } else if req.path.contains("/resolve/") {
            h_all.fetch_add(1, Ordering::Relaxed);
            if req.path.ends_with("/a.bin") {
                h_a.fetch_add(1, Ordering::Relaxed);
                MockResponse::once(200, Vec::new(), body_a.clone())
            } else if req.path.ends_with("/b.bin") {
                h_b.fetch_add(1, Ordering::Relaxed);
                MockResponse::once(200, Vec::new(), body_b.clone())
            } else if req.path.ends_with("/d.bin") {
                h_d.fetch_add(1, Ordering::Relaxed);
                MockResponse::once(200, Vec::new(), body_d.clone())
            } else {
                MockResponse::once(404, Vec::new(), Vec::new())
            }
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let root = temp_root("submit");
    let manager = hf_manager(&root, &server.base);
    let item_a = pinned_item(
        "a",
        "fixture/submit",
        "a.bin",
        DownloadKind::Tts,
        REV_B,
        &sha_a,
    )
    .expect("item a");
    let item_b = pinned_item(
        "b",
        "fixture/submit",
        "b.bin",
        DownloadKind::Tts,
        REV_B,
        &sha_b,
    )
    .expect("item b");
    let mut duplicate = item_a.clone();
    duplicate.role = "a-dup".to_owned();

    let submission =
        bootstrap::submit_items(&manager, "fixture-submit", &[item_a, item_b, duplicate])
            .await
            .expect("submit");
    assert_eq!(submission.profile, "fixture-submit");
    assert_eq!(submission.accepted.len(), 2, "duplicate collapsed");
    assert_eq!(submission.accepted[0].role, "a");
    assert_eq!(submission.accepted[1].role, "b");
    assert_ne!(
        submission.accepted[0].accepted.id,
        submission.accepted[1].accepted.id
    );
    for accepted in &submission.accepted {
        wait_state(&manager, &accepted.accepted.id, |state| {
            *state == DownloadStatus::Done
        })
        .await;
    }
    assert_eq!(
        std::fs::read(root.join("models/tts/a.bin")).expect("a"),
        alpha
    );
    assert_eq!(
        std::fs::read(root.join("models/tts/b.bin")).expect("b"),
        beta
    );
    assert_eq!(hits_a.load(Ordering::Relaxed), 1, "a fetched once");
    assert_eq!(hits_b.load(Ordering::Relaxed), 1, "b fetched once");

    // The existing `POST /v1/downloads` handler calls
    // `config.downloads.enqueue(request)` directly: one more artifact registers
    // in the same supervisor and is fetched once, with no second downloader.
    let item_d = pinned_item(
        "d",
        "fixture/submit",
        "d.bin",
        DownloadKind::Tts,
        REV_B,
        &sha_d,
    )
    .expect("item d");
    let direct = manager
        .enqueue(item_d.request)
        .await
        .expect("existing enqueue");
    let states = wait_all_done(&manager, 3).await;
    assert_eq!(states.len(), 3, "matching ids share one downloader table");
    assert!(
        states
            .iter()
            .any(|state| state.id == submission.accepted[0].accepted.id)
    );
    assert!(
        states
            .iter()
            .any(|state| state.id == submission.accepted[1].accepted.id)
    );
    assert!(states.iter().any(|state| state.id == direct.id));
    assert_eq!(
        std::fs::read(root.join("models/tts/d.bin")).expect("d"),
        delta
    );
    assert_eq!(
        resolve_hits.load(Ordering::Relaxed),
        3,
        "one fetch per artifact"
    );
    assert_eq!(hits_d.load(Ordering::Relaxed), 1);
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn cancelling_submit_leaves_no_published_partial_tree() {
    const FIRST: &[u8] = b"ONE";
    const SECOND_LEN: usize = 240;
    let sha_one = sha256_hex(FIRST);
    let second = vec![b'X'; SECOND_LEN];
    let sha_two = sha256_hex(&second);
    let meta_one = sha_one.clone();
    let meta_two = sha_two.clone();
    let server = MockServer::new(move |req| {
        if req.path.contains("blobs=true") && req.path.contains("fixture/tree") {
            MockResponse::once(
                200,
                Vec::new(),
                metadata_body(&[
                    ("one.bin", Some(FIRST.len() as u64), &meta_one),
                    ("two.bin", Some(SECOND_LEN as u64), &meta_two),
                ]),
            )
        } else if req.path.ends_with("/one.bin") {
            MockResponse::once(200, Vec::new(), FIRST.to_vec())
        } else if req.path.ends_with("/two.bin") {
            MockResponse::drip(200, Vec::new(), second.clone(), 1, 20)
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let root = temp_root("cancel-tree");
    let manager = hf_manager(&root, &server.base);
    let item = BootstrapItem {
        role: "tree".to_owned(),
        request: DownloadRequest {
            hf_kind: None,
            repo: Some("fixture/tree".to_owned()),
            file: None,
            url: None,
            kind: DownloadKind::Tts,
            provider: Some(DownloadProvider::Hf),
            revision: Some(REV_TREE.to_owned()),
            path: None,
            allow_patterns: vec!["*.bin".to_owned()],
            ignore_patterns: Vec::new(),
            destination_root: Some("cancel-tree".to_owned()),
            token_env: None,
            token: None,
            expected_sha256: None,
            dry_run: None,
            resume: None,
            profile: None,
        },
    };
    let submission = bootstrap::submit_items(&manager, "fixture-tree", std::slice::from_ref(&item))
        .await
        .expect("submit");
    assert_eq!(submission.accepted.len(), 1);
    let id = submission.accepted[0].accepted.id.clone();
    // First component committed into staging; second still streaming.
    wait_progress(&manager, &id, |state| {
        state.bytes_done >= FIRST.len() as u64 && state.state == DownloadStatus::Running
    })
    .await;
    manager.cancel(&id).expect("cancel mid-run");
    let _cancelled = wait_state(&manager, &id, |state| *state == DownloadStatus::Cancelled).await;

    let tree = root.join("models/tts/cancel-tree");
    assert!(
        !tree.join("one.bin").exists(),
        "no published first component"
    );
    assert!(
        !tree.join("two.bin").exists(),
        "no published second component"
    );
    let leftovers: Vec<PathBuf> = if tree.exists() {
        std::fs::read_dir(&tree)
            .expect("read tree root")
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .collect()
    } else {
        Vec::new()
    };
    assert!(
        leftovers.is_empty(),
        "cancelled staged tree left entries behind: {leftovers:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn http_profile_dry_run_returns_aggregate_plan_and_writes_nothing() {
    let server = MockServer::new(|req| {
        if req.path.contains("blobs=true") && req.path.contains("ggml-org/models") {
            MockResponse::once(
                200,
                Vec::new(),
                metadata_body(&[("tinyllamas/stories260K.gguf", Some(120), CHAT_SHA)]),
            )
        } else if req.path.contains("blobs=true") && req.path.contains("hexgrad/Kokoro-82M") {
            MockResponse::once(
                200,
                Vec::new(),
                metadata_body(&[
                    ("kokoro-v1_0.pth", Some(300), KOKORO_SHA),
                    ("voices/af_heart.pt", None, VOICE_SHA),
                ]),
            )
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let root = temp_root("http-dry");
    let app = http_app(&root, &server.base);
    let http = listener::TestServer::start(downloads_router(&app)).await;
    let response = http
        .post_json(
            "/v1/downloads",
            &serde_json::json!({"profile": "starter", "dry_run": true}),
        )
        .await;
    assert_eq!(response.status, StatusCode::OK, "{}", response.text());
    let body: serde_json::Value = response.json().expect("aggregate plan json");
    assert_eq!(body["profile"], "starter");
    assert_eq!(body["items"].as_array().map(Vec::len), Some(3));
    assert_eq!(body["bytes_to_transfer"], 420);
    assert_eq!(body["bytes_already_present"], 0);
    assert_eq!(body["unknown_sizes"][0]["role"], "tts-kokoro-voice");
    assert!(
        app.downloads.states().is_empty(),
        "dry run creates no download"
    );
    assert!(!root.join("models").exists(), "dry run wrote nothing");
    http.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn http_profile_submit_enqueues_through_existing_path() {
    let payload = b"tiny-gguf".to_vec();
    let body_payload = payload.clone();
    let metadata = serde_json::to_vec(&serde_json::json!({
        "siblings": [{"rfilename": "tinyllamas/stories260K.gguf", "size": 9}]
    }))
    .expect("metadata json");
    let server = MockServer::new(move |req| {
        if req.path.contains("blobs=true") && req.path.contains("ggml-org/models") {
            MockResponse::once(200, Vec::new(), metadata.clone())
        } else if req.path.ends_with("/stories260K.gguf") {
            MockResponse::once(200, Vec::new(), body_payload.clone())
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let root = temp_root("http-submit");
    let app = http_app(&root, &server.base);
    let http = listener::TestServer::start(downloads_router(&app)).await;
    let response = http
        .post_json(
            "/v1/downloads",
            &serde_json::json!({"profile": "chat-tiny"}),
        )
        .await;
    assert_eq!(response.status, StatusCode::ACCEPTED, "{}", response.text());
    let body: serde_json::Value = response.json().expect("acceptance json");
    assert_eq!(body["profile"], "chat-tiny");
    assert_eq!(body["downloads"].as_array().map(Vec::len), Some(1));
    assert_eq!(body["downloads"][0]["role"], "chat-tiny");
    let id = body["downloads"][0]["id"]
        .as_str()
        .expect("accepted id")
        .to_owned();
    assert_eq!(body["id"], id);
    assert_eq!(
        app.downloads.states().len(),
        1,
        "one enqueue in the manager"
    );
    // The fixture bytes disagree with the pinned curated digest, so the
    // accepted download must fail verification and publish no target file.
    let terminal = wait_state(&app.downloads, &id, |state| {
        matches!(state, DownloadStatus::Done | DownloadStatus::Failed)
    })
    .await;
    assert_eq!(terminal.state, DownloadStatus::Failed);
    assert!(!root.join("models/llm/stories260K.gguf").exists());
    assert_eq!(app.downloads.states().len(), 1);
    http.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn http_profile_unknown_and_mixed_requests_are_refused_by_name() {
    let server = MockServer::new(|_req| MockResponse::once(404, Vec::new(), Vec::new()));
    let root = temp_root("http-refuse");
    let app = http_app(&root, &server.base);
    let http = listener::TestServer::start(downloads_router(&app)).await;

    let unknown = http
        .post_json(
            "/v1/downloads",
            &serde_json::json!({"profile": "no-such-profile", "dry_run": true}),
        )
        .await;
    assert_eq!(
        unknown.status,
        StatusCode::BAD_REQUEST,
        "{}",
        unknown.text()
    );
    assert!(
        unknown
            .text()
            .contains(bootstrap::ERROR_CODE_UNKNOWN_PROFILE),
        "named unknown-profile code: {}",
        unknown.text()
    );

    let mixed = http
        .post_json(
            "/v1/downloads",
            &serde_json::json!({
                "profile": "chat-tiny",
                "repo": "ggml-org/models",
                "file": "tinyllamas/stories260K.gguf",
                "kind": "llm"
            }),
        )
        .await;
    assert_eq!(mixed.status, StatusCode::BAD_REQUEST, "{}", mixed.text());
    assert!(
        mixed.text().contains(bootstrap::ERROR_CODE_MIXED_REQUEST),
        "named mixed-request code: {}",
        mixed.text()
    );
    assert!(
        app.downloads.states().is_empty(),
        "refusals enqueue nothing"
    );
    http.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn enqueue_error_carries_partial_accepts() {
    let err = BootstrapError::Enqueue {
        role: "b".to_owned(),
        source: downloads::EnqueueError::NoModelsRoot,
        accepted: vec![bootstrap::BootstrapAccepted {
            role: "a".to_owned(),
            accepted: honkbox_api_types::DownloadAccepted {
                id: "dl_test".to_owned(),
                state: DownloadStatus::Queued,
                profile: None,
                downloads: Vec::new(),
            },
        }],
    };
    assert_eq!(err.code(), bootstrap::ERROR_CODE_ENQUEUE_FAILED);
    assert!(
        err.to_string()
            .contains("bootstrap enqueue failed for \"b\"")
    );
    let BootstrapError::Enqueue { accepted, .. } = err else {
        panic!("enqueue variant");
    };
    assert_eq!(accepted.len(), 1);
    assert_eq!(accepted[0].role, "a");
    assert_eq!(accepted[0].accepted.id, "dl_test");
}
