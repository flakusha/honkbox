//! Managed downloads (NEW-4 phase A): supervisor state machine over a local
//! HTTP fixture (std `TcpListener`; no external network in tests), resume
//! 206/200 branches, checksum enforcement, cancel, single-flight join,
//! `already_present`, the 2-slot cap, and the `/v1/downloads` route flow.

// No lib target on this binary crate, so include the modules directly.
#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/artifacts.rs"]
mod artifacts;
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/container.rs"]
mod container;
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/job_journal.rs"]
mod job_journal;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[path = "../src/routes.rs"]
mod routes;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

#[allow(dead_code)]
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;

#[path = "support/listener.rs"]
mod listener;

// Included only so `routes.rs`'s `crate::swap` paths resolve in this test
// binary; the swap module itself is not exercised here.
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use honkbox_api_types::{
    DownloadFailureClass, DownloadKind, DownloadProvider, DownloadRefreshOutcome, DownloadRequest,
    DownloadStatus, DownloadVerificationState,
};
use listener::{ResponseEnvelope, TestServer};
use reqwest::StatusCode;
use routes::{AppConfig, AuthConfig};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------- fixture

/// One parsed request (request path + lowercased-name headers).
struct MockRequest {
    /// Path component of the request line (query included when present).
    path: String,
    /// Header `(name, value)` pairs, names lowercased.
    headers: Vec<(String, String)>,
}

impl MockRequest {
    /// First header value matching `name` (names stored lowercased).
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

/// Canned response for one request; the body is written in `chunk_bytes`
/// pieces with `gap_ms` between pieces (a drip keeps a download in-flight
/// long enough to observe queued/running/cancelled states).
struct MockResponse {
    /// HTTP status line code.
    status: u16,
    /// Extra headers (e.g. `ETag`, `Accept-Ranges`, `Content-Range`).
    headers: Vec<(String, String)>,
    /// Body bytes (Content-Length declared up front, close after).
    body: Vec<u8>,
    /// Piece size for the drip writer.
    chunk_bytes: usize,
    /// Sleep between pieces.
    gap_ms: u64,
}

impl MockResponse {
    /// Whole body in one write.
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

    /// Body dripped in `chunk_bytes` pieces, `gap_ms` apart.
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
    /// Base URL (`http://127.0.0.1:PORT`).
    base: String,
}

impl MockServer {
    /// Bind an ephemeral port on loopback and spawn per-connection threads.
    fn new(handler: impl Fn(&MockRequest) -> MockResponse + Send + Sync + 'static) -> Self {
        Self::new_on("127.0.0.1:0", handler)
    }

    /// Bind a specific address (a second loopback host for scoping tests).
    fn new_on(
        addr: &str,
        handler: impl Fn(&MockRequest) -> MockResponse + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind(addr).expect("bind mock server");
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

    /// `base/path` convenience for source URLs.
    fn url(&self, path: &str) -> String {
        format!("{}/{}", self.base, path.trim_start_matches('/'))
    }
}

/// Read one request, answer, close (`Connection: close` keeps the fixture
/// single-request-per-connection; reqwest reconnects transparently).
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
            return; // client gone (cancel path)
        }
        if response.gap_ms > 0 {
            std::thread::sleep(Duration::from_millis(response.gap_ms));
        }
    }
}

/// Accumulate bytes until the blank line; parse request line + headers
/// (fixture GETs/DELETEs carry no body). `None` on a closed/short read.
fn read_request(stream: &mut TcpStream) -> Option<MockRequest> {
    let mut raw = Vec::new();
    let mut byte = [0u8; 1];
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
    let mut lines = raw.split(|b| *b == b'\n');
    let request_line = String::from_utf8_lossy(lines.next()?);
    if request_line.split_whitespace().count() < 2 {
        return None;
    }
    let path = request_line.split_whitespace().nth(1)?.to_owned();
    let headers = lines
        .map(|line| String::from_utf8_lossy(line).trim().to_owned())
        .filter(|line| !line.is_empty())
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            Some((name.trim().to_ascii_lowercase(), value.trim().to_owned()))
        })
        .collect();
    Some(MockRequest { path, headers })
}

// ---------------------------------------------------------------- helpers

/// Unique per-test temp dir under the honkbox temp root.
fn temp_root(tag: &str) -> PathBuf {
    honkbox_residency::scratch_dir(&format!("dl-{tag}")).expect("temp root")
}

/// Supervisor rooted at `root/models`.
fn manager(root: &Path) -> Arc<downloads::DownloadManager> {
    Arc::new(
        downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
            .expect("download manager"),
    )
}

/// sha256 of `data` as lowercase hex (mirrors the checksum format).
fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Seed a `.part` + `.part.meta.json` pair for a resume test.
fn seed_part(target: &Path, prefix: &[u8], url: &str, etag: Option<&str>) {
    use std::fmt::Write as _;
    std::fs::create_dir_all(target.parent().expect("parent")).expect("seed dir");
    std::fs::write(with_part(target), prefix).expect("seed .part");
    let mut meta = String::new();
    let _ = write!(meta, "{{\"url\":{url:?}");
    if let Some(etag) = etag {
        let _ = write!(meta, ",\"etag\":{etag:?}");
    }
    let _ = write!(meta, ",\"bytes_total\":{}", prefix.len() + 8);
    meta.push('}');
    std::fs::write(with_meta(target), meta).expect("seed meta");
}

/// `<target>.part` sibling path.
fn with_part(target: &Path) -> PathBuf {
    sibling(target, ".part")
}

/// `<target>.part.meta.json` sibling path.
fn with_meta(target: &Path) -> PathBuf {
    sibling(target, ".part.meta.json")
}

/// `<target><suffix>` sibling (mirrors the module's discipline).
fn sibling(target: &Path, suffix: &str) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Poll until the download reaches a `want`ed status (20 ms steps).
async fn wait_state(
    manager: &downloads::DownloadManager,
    id: &str,
    want: impl Fn(&DownloadStatus) -> bool,
) -> honkbox_api_types::DownloadState {
    for _ in 0..500 {
        if let Some(state) = manager.state(id)
            && want(&state.state)
        {
            return state;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "download {id} never reached the expected state; last = {:?}",
        manager.state(id)
    );
}

/// Poll until `want` holds on the state snapshot (progress assertions on
/// non-terminal states).
async fn wait_progress(
    manager: &downloads::DownloadManager,
    id: &str,
    want: impl Fn(&honkbox_api_types::DownloadState) -> bool,
) -> honkbox_api_types::DownloadState {
    for _ in 0..500 {
        if let Some(state) = manager.state(id)
            && want(&state)
        {
            return state;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "download {id} never showed the expected progress; last = {:?}",
        manager.state(id)
    );
}

/// Direct-URL request for `url`, kind `llm`.
fn llm_request(url: String) -> DownloadRequest {
    DownloadRequest {
        hf_kind: None,
        repo: None,
        file: None,
        url: Some(url),
        kind: DownloadKind::Llm,
        provider: None,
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

/// Target path the supervisor derives for a kind + file name.
fn target_for(root: &Path, kind: DownloadKind, name: &str) -> PathBuf {
    let models = root.join("models");
    match kind {
        DownloadKind::Llm => models.join("llm").join(name),
        DownloadKind::Sd => models.join("sd").join("checkpoints").join(name),
        DownloadKind::Stt => models.join("stt").join(name),
        DownloadKind::Tts => models.join("tts").join(name),
        DownloadKind::Ocr => models.join("ocr").join(name),
        DownloadKind::Upscaler => models.join("sd").join("upscale_models").join(name),
        DownloadKind::Asset => models.join("asset").join(name),
    }
}

// ------------------------------------------------------------ unit tests

/// Cold download: accepted queued → done, bytes on disk, sidecars gone,
/// rescan signal fired, bytes metric counted.
#[tokio::test]
async fn cold_download_completes_and_fires_rescan() {
    let root = temp_root("cold");
    let body = b"cold-download-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |_| {
        MockResponse::once(
            200,
            vec![
                ("ETag".to_owned(), "\"etag-cold\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
            ],
            payload.clone(),
        )
    });
    let mgr = manager(&root);
    let rescan = mgr.rescan_signal();
    let accepted = mgr
        .enqueue(llm_request(server.url("cold.gguf")))
        .await
        .expect("enqueue");
    assert_eq!(accepted.state, DownloadStatus::Queued);
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.bytes_done, body.len() as u64);
    assert_eq!(state.bytes_total, Some(body.len() as u64));
    assert!(state.resumable, "etag + accept-ranges ⇒ resumable");
    assert!(!state.already_present);
    let target = target_for(&root, DownloadKind::Llm, "cold.gguf");
    assert_eq!(std::fs::read(&target).expect("final file"), body);
    assert!(!with_part(&target).exists(), "part consumed by rename");
    assert!(!with_meta(&target).exists(), "meta removed on commit");
    // Rescan signal stored a permit for the (already fired) commit.
    tokio::time::timeout(Duration::from_secs(1), rescan.notified())
        .await
        .expect("rescan signal fired");
    let expo = downloads::exposition();
    assert!(expo.contains("honkbox_download_bytes_total{kind=\"llm\"}"));
    std::fs::remove_dir_all(&root).ok();
}

/// Upscaler download lands in the scanned `sd/upscale_models` slot, not a
/// generic root: bytes on disk under the registry `upscale_models`
/// category, nothing at the unscanned `models/upscale_models` path, and the
/// `upscaler` metrics series present (TASK-upscale-download-kind).
#[tokio::test]
async fn upscaler_download_lands_in_scanned_upscale_models_slot() {
    let root = temp_root("upscaler");
    let body = b"upscaler-weights-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |_| {
        MockResponse::once(
            200,
            vec![
                ("ETag".to_owned(), "\"etag-upscaler\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
            ],
            payload.clone(),
        )
    });
    let mgr = manager(&root);
    let request = DownloadRequest {
        hf_kind: None,
        repo: None,
        file: None,
        url: Some(server.url("RealESRGAN_x4plus.pth")),
        kind: DownloadKind::Upscaler,
        provider: None,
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
    };
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    assert_eq!(accepted.state, DownloadStatus::Queued);
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.bytes_done, body.len() as u64);
    let target = target_for(&root, DownloadKind::Upscaler, "RealESRGAN_x4plus.pth");
    assert_eq!(
        target,
        root.join("models")
            .join("sd")
            .join("upscale_models")
            .join("RealESRGAN_x4plus.pth"),
        "upscaler target must sit under the scanned sd/upscale_models category dir"
    );
    assert_eq!(std::fs::read(&target).expect("final file"), body);
    assert!(
        !root.join("models").join("upscale_models").exists(),
        "no generic models/upscale_models root may be created"
    );
    let expo = downloads::exposition();
    assert!(expo.contains("honkbox_download_bytes_total{kind=\"upscaler\"}"));
    std::fs::remove_dir_all(&root).ok();
}

/// OCR download lands in the scanned `models/ocr` root beside the other
/// `text-detection*`/`text-rec*` weights the ocrs backend discovers, not
/// a generic or unscanned root, and the `ocr` metrics series is present.
#[tokio::test]
async fn ocr_download_lands_in_scanned_ocr_root() {
    let root = temp_root("ocr");
    let body = b"ocr-detection-weights-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |_| {
        MockResponse::once(
            200,
            vec![
                ("ETag".to_owned(), "\"etag-ocr\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
            ],
            payload.clone(),
        )
    });
    let mgr = manager(&root);
    let request = DownloadRequest {
        hf_kind: None,
        repo: None,
        file: None,
        url: Some(server.url("text-detection.rten")),
        kind: DownloadKind::Ocr,
        provider: None,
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
    };
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    assert_eq!(accepted.state, DownloadStatus::Queued);
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.bytes_done, body.len() as u64);
    let target = target_for(&root, DownloadKind::Ocr, "text-detection.rten");
    assert_eq!(
        target,
        root.join("models").join("ocr").join("text-detection.rten"),
        "ocr target must sit under the scanned models/ocr root"
    );
    assert_eq!(std::fs::read(&target).expect("final file"), body);
    let expo = downloads::exposition();
    assert!(expo.contains("honkbox_download_bytes_total{kind=\"ocr\"}"));
    std::fs::remove_dir_all(&root).ok();
}

/// A staged single-file plan (`destination_root` set) fetches the request
/// URL itself: the tree runner must not rebuild an `HF` resolve URL from a
/// direct source (regression: it used to fetch `huggingface.co/<file>/...`).
#[tokio::test]
async fn staged_direct_download_fetches_the_request_url() {
    let root = temp_root("staged-direct");
    let body = b"staged-direct-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |request| {
        if request.path == "/direct.bin" {
            MockResponse::once(
                200,
                vec![
                    ("ETag".to_owned(), "\"etag-staged\"".to_owned()),
                    ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                ],
                payload.clone(),
            )
        } else {
            MockResponse::once(401, Vec::new(), b"wrong source".to_vec())
        }
    });
    let mut fixture = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    // Even the buggy HF-derived URL stays on the fixture: no live network.
    fixture.set_hf_fixture_base(Some(server.base.clone()));
    let mgr = Arc::new(fixture);
    let mut request = llm_request(server.url("direct.bin"));
    request.destination_root = Some("staged".to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.bytes_done, body.len() as u64);
    let target = root
        .join("models")
        .join("llm")
        .join("staged")
        .join("direct.bin");
    assert_eq!(std::fs::read(&target).expect("final file"), body);
    std::fs::remove_dir_all(&root).ok();
}

/// Rescan visibility (TASK-upscale-rescan-assert): a committed upscaler
/// download fires the rescan signal, and the registry classifies the file as
/// an `Upscaler` under the scanned `sd/upscale_models` category so the
/// refreshed `/v1/models` catalog exposes it to `resolve_upscaler`.
#[tokio::test]
async fn upscaler_download_fires_rescan_and_registry_sees_it() {
    honkbox_registry::db::set_db_override(None);
    let root = temp_root("upscaler-rescan");
    let body = b"upscaler-rescan-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |_| {
        MockResponse::once(
            200,
            vec![
                ("ETag".to_owned(), "\"etag-upscaler-rescan\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
            ],
            payload.clone(),
        )
    });
    let mgr = manager(&root);
    let rescan = mgr.rescan_signal();
    let mut request = llm_request(server.url("RealESRGAN_x4plus_anime_6B.pth"));
    request.kind = DownloadKind::Upscaler;
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let _ = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    // The commit notified the loop `rescan_on_downloads` drives; a stored
    // permit satisfies this even after the notify.
    tokio::time::timeout(Duration::from_secs(1), rescan.notified())
        .await
        .expect("rescan signal fired on upscaler commit");
    let target = target_for(
        &root,
        DownloadKind::Upscaler,
        "RealESRGAN_x4plus_anime_6B.pth",
    );
    let roots = honkbox_registry::ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: vec![root.join("models").join("sd")],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let found = honkbox_registry::scan_roots(&roots);
    let hit = found
        .iter()
        .find(|m| m.path == target)
        .expect("downloaded upscaler visible to the registry scan");
    assert_eq!(hit.category, "upscale_models");
    assert_eq!(
        hit.slug,
        "comfy:upscale_models/RealESRGAN_x4plus_anime_6B.pth"
    );
    let catalog = routes::refresh_catalog(&found, Some(&root), &[]).expect("refresh catalog");
    let entry = catalog
        .data
        .iter()
        .find(|e| e.path == target.to_string_lossy())
        .expect("upscaler in the refreshed /v1/models catalog");
    assert_eq!(entry.kind, honkbox_api_types::ModelKind::Upscaler);
    std::fs::remove_dir_all(&root).ok();
}

/// Per-request `token` value: sent as the bearer header at fetch time
/// and overrides the (unset) `token_env` name — the server env need not
/// hold the value. The sentinel never reaches the DTO or sidecars.
#[tokio::test]
async fn per_request_token_overrides_unset_env_and_never_persists() {
    const TOKEN_ENV: &str = "HONKBOX_DL_PERREQ_NEVER_SET_9F3";
    const SENTINEL: &str = "perreq-sentinel-credential";
    let root = temp_root("perreq-token");
    let body = b"perreq-token-body".to_vec();
    let payload = body.clone();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_out = Arc::clone(&seen);
    let server = MockServer::new(move |req| {
        if let Some(auth) = req.header("authorization") {
            seen_out.lock().expect("seen").push(auth.to_owned());
        }
        MockResponse::once(200, Vec::new(), payload.clone())
    });
    let mgr = manager(&root);
    let mut request = llm_request(server.url("perreq.bin"));
    request.token_env = Some(TOKEN_ENV.to_owned());
    request.token = Some(SENTINEL.to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let json = serde_json::to_string(&state).expect("state json");
    assert!(!json.contains(SENTINEL), "sentinel leaked in DTO: {json}");
    let target = target_for(&root, DownloadKind::Llm, "perreq.bin");
    assert_eq!(std::fs::read(&target).expect("final file"), body);
    for sidecar in [with_meta(&target), sibling(&target, ".sha256.json")] {
        if let Ok(raw) = std::fs::read_to_string(&sidecar) {
            assert!(!raw.contains(SENTINEL), "sentinel leaked in sidecar: {raw}");
        }
    }
    let seen = seen.lock().expect("seen").clone();
    assert_eq!(seen, vec![format!("Bearer {SENTINEL}")]);
    std::fs::remove_dir_all(&root).ok();
}

/// Poly Haven provider end-to-end over loopback fixtures only: the
/// files listing resolves the named file, dry-run reports its size, and
/// enqueue lands the bytes under `models/asset/`.
#[tokio::test]
async fn polyhaven_asset_resolves_listing_and_downloads() {
    let root = temp_root("polyhaven-asset");
    let body = b"polyhaven-chair-bytes".to_vec();
    let payload = body.clone();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_out = Arc::clone(&seen);
    let server = MockServer::new(move |request| {
        if request.path == "/chair.gltf"
            && let Some(auth) = request.header("authorization")
        {
            seen_out.lock().expect("seen").push(auth.to_owned());
        }
        if request.path.starts_with("/files/") {
            let host = request.header("host").unwrap_or("127.0.0.1");
            let listing = format!(
                "{{\"gltf\":{{\"1k\":{{\"chair.gltf\":{{\"url\":\"http://{host}/chair.gltf\",\"size\":{},\"md5\":\"0123456789abcdef0123456789abcdef\"}}}}}}}}",
                payload.len()
            );
            MockResponse::once(200, Vec::new(), listing.into_bytes())
        } else if request.path == "/chair.gltf" {
            MockResponse::once(
                200,
                vec![
                    ("ETag".to_owned(), "\"etag-polyhaven\"".to_owned()),
                    ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                ],
                payload.clone(),
            )
        } else {
            MockResponse::once(404, Vec::new(), b"unknown fixture path".to_vec())
        }
    });
    let mut fixture = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    fixture.set_polyhaven_fixture_base(Some(server.base.clone()));
    let mgr = Arc::new(fixture);
    let mut request = llm_request(server.url("test_asset_01"));
    request.provider = Some(DownloadProvider::Polyhaven);
    request.kind = DownloadKind::Asset;
    request.url = Some("test_asset_01".to_owned());
    request.path = Some("chair.gltf".to_owned());
    request.token = Some("polyhaven-sentinel".to_owned());
    let plan = mgr.dry_run(request.clone()).await.expect("dry run");
    assert_eq!(plan.provider, DownloadProvider::Polyhaven);
    assert_eq!(plan.files.len(), 1);
    assert_eq!(plan.files[0].path, "chair.gltf");
    assert_eq!(plan.files[0].bytes_total, Some(body.len() as u64));
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let _ = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let target = target_for(&root, DownloadKind::Asset, "chair.gltf");
    assert_eq!(std::fs::read(&target).expect("final file"), body);
    // The per-request token rode the fetch (and only the fetch).
    let seen = seen.lock().expect("seen").clone();
    assert_eq!(seen, vec!["Bearer polyhaven-sentinel".to_owned()]);
    if let Ok(raw) = std::fs::read_to_string(with_meta(&target)) {
        assert!(
            !raw.contains("polyhaven-sentinel"),
            "sentinel in meta: {raw}"
        );
    }
    std::fs::remove_dir_all(&root).ok();
}
/// `token_env` rides an upscaler download too (TASK-upscale-hf-token-knob):
/// the bearer header is attached exactly once to the outbound fetch, and the
/// sentinel value never appears in the DTO or the surviving sidecars.
#[tokio::test]
async fn upscaler_download_sends_token_env_bearer_without_leaking() {
    const TOKEN_ENV: &str = "HONKBOX_DL_UPSCALER_TOKEN";
    const SENTINEL: &str = "upscaler-sentinel-credential";
    let root = temp_root("upscaler-token");
    let body = b"upscaler-token-body".to_vec();
    let payload = body.clone();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_out = Arc::clone(&seen);
    let server = MockServer::new(move |req| {
        if let Some(auth) = req.header("authorization") {
            seen_out.lock().expect("seen").push(auth.to_owned());
        }
        MockResponse::once(200, Vec::new(), payload.clone())
    });
    downloads::DownloadManager::set_token_env_override(TOKEN_ENV, Some(SENTINEL));
    let mgr = manager(&root);
    let mut request = llm_request(server.url("RealESRGAN_x4plus.pth"));
    request.kind = DownloadKind::Upscaler;
    request.token_env = Some(TOKEN_ENV.to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let json = serde_json::to_string(&state).expect("state json");
    assert!(!json.contains(SENTINEL), "sentinel leaked in DTO: {json}");
    let target = target_for(&root, DownloadKind::Upscaler, "RealESRGAN_x4plus.pth");
    assert_eq!(std::fs::read(&target).expect("final file"), body);
    assert!(!with_meta(&target).exists(), "meta removed on commit");
    if let Ok(raw) = std::fs::read_to_string(sibling(&target, ".sha256.json")) {
        assert!(!raw.contains(SENTINEL), "sentinel leaked in sidecar: {raw}");
    }
    let seen = seen.lock().expect("seen").clone();
    assert_eq!(
        seen,
        vec![format!("Bearer {SENTINEL}")],
        "the bearer header is sent once, exactly as Bearer <value>"
    );
    downloads::DownloadManager::set_token_env_override(TOKEN_ENV, None);
    std::fs::remove_dir_all(&root).ok();
}

/// Resume: seeded `.part` + meta ⇒ ranged GET with `Range`/`If-Range`; the
/// 206 suffix appends and the file assembles whole.
#[tokio::test]
async fn resume_206_appends_prefix() {
    let root = temp_root("resume206");
    let prefix = b"PREFIX".to_vec();
    let suffix = b"SUFFIX12".to_vec();
    let total = prefix.len() + suffix.len();
    let payload = suffix.clone();
    let server = MockServer::new(move |req| {
        assert_eq!(req.header("range"), Some("bytes=6-"));
        assert_eq!(req.header("if-range"), Some("\"etag-206\""));
        MockResponse::once(
            206,
            vec![
                ("ETag".to_owned(), "\"etag-206\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                ("Content-Range".to_owned(), format!("bytes 6-13/{total}")),
            ],
            payload.clone(),
        )
    });
    let url = server.url("resume.gguf");
    let target = target_for(&root, DownloadKind::Llm, "resume.gguf");
    seed_part(&target, &prefix, &url, Some("\"etag-206\""));
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.bytes_done, total as u64);
    assert_eq!(state.bytes_total, Some(total as u64));
    let mut whole = prefix;
    whole.extend_from_slice(&suffix);
    assert_eq!(std::fs::read(&target).expect("final file"), whole);
    assert!(!with_meta(&target).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// Resume against a server that ignores the range (200): truncate +
/// restart from scratch — the final file is the fresh body only.
#[tokio::test]
async fn resume_200_restarts_from_scratch() {
    let root = temp_root("resume200");
    let body = b"fresh-full-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |req| {
        // The ranged request WAS sent; the server just ignores it.
        assert!(req.header("range").is_some());
        MockResponse::once(
            200,
            vec![
                ("ETag".to_owned(), "\"etag-new\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
            ],
            payload.clone(),
        )
    });
    let url = server.url("restart.gguf");
    let target = target_for(&root, DownloadKind::Llm, "restart.gguf");
    seed_part(&target, b"stale-bytes", &url, Some("\"etag-new\""));
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.bytes_done, body.len() as u64);
    assert_eq!(std::fs::read(&target).expect("final file"), body);
    std::fs::remove_dir_all(&root).ok();
}

/// A `.part` without a usable meta sidecar cannot be validated: cold
/// restart over it, and without validator headers the DTO advertises
/// `resumable: false`.
#[tokio::test]
async fn resume_without_meta_cold_restarts_unresumable() {
    let root = temp_root("resume-nometa");
    let body = b"no-meta-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |_| MockResponse::once(200, Vec::new(), payload.clone()));
    let url = server.url("nometa.gguf");
    let target = target_for(&root, DownloadKind::Llm, "nometa.gguf");
    std::fs::create_dir_all(target.parent().expect("dir")).expect("dir");
    std::fs::write(with_part(&target), b"orphan-part").expect("seed orphan .part");
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(std::fs::read(&target).expect("final file"), body);
    assert!(!state.resumable, "no etag/accept-ranges ⇒ resumable: false");
    std::fs::remove_dir_all(&root).ok();
}

/// Resume is gated on a saved strong `ETag`: a missing or weak validator must
/// cold-restart even when a non-empty `.part` exists.
#[tokio::test]
async fn resume_requires_strong_saved_etag() {
    let root = temp_root("resume-etag-gate");
    let body = b"fresh-whole-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |req| {
        assert_eq!(
            req.header("range"),
            None,
            "no strong saved etag ⇒ no Range request"
        );
        MockResponse::once(200, Vec::new(), payload.clone())
    });
    let no_etag = target_for(&root, DownloadKind::Llm, "gate-noetag.gguf");
    let weak_etag = target_for(&root, DownloadKind::Llm, "gate-weak.gguf");
    let no_url = server.url("gate-noetag.gguf");
    let weak_url = server.url("gate-weak.gguf");
    seed_part(&no_etag, b"stale-prefix", &no_url, None);
    seed_part(
        &weak_etag,
        b"stale-prefix",
        &weak_url,
        Some("W/\"weak-etag\""),
    );
    let mgr = manager(&root);
    for (target, url) in [(&no_etag, no_url), (&weak_etag, weak_url)] {
        let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
        let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
        assert_eq!(state.bytes_done, body.len() as u64);
        assert_eq!(std::fs::read(target).expect("final file"), body);
    }
    std::fs::remove_dir_all(&root).ok();
}

/// A 206 whose `ETag` differs from the saved one is unusable: the poisoned
/// sidecars are deleted and the file is fetched cold once.
#[tokio::test]
async fn resume_206_etag_mismatch_retries_cold() {
    let root = temp_root("resume-etag-mismatch");
    let prefix = b"OLD-PREFIX".to_vec();
    let full = b"brand-new-full-body".to_vec();
    let calls = Arc::new(Mutex::new(0usize));
    let seen = Arc::clone(&calls);
    let full_payload = full.clone();
    let server = MockServer::new(move |req| {
        let mut calls = seen.lock().expect("calls lock");
        *calls += 1;
        if *calls == 1 {
            assert_eq!(req.header("range"), Some("bytes=10-"));
            assert_eq!(req.header("if-range"), Some("\"old-etag\""));
            MockResponse::once(
                206,
                vec![
                    ("ETag".to_owned(), "\"new-etag\"".to_owned()),
                    ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                    ("Content-Range".to_owned(), "bytes 10-28/29".to_owned()),
                ],
                b"new-tail-123456789".to_vec(),
            )
        } else {
            assert_eq!(req.header("range"), None, "retry must be cold");
            MockResponse::once(
                200,
                vec![
                    ("ETag".to_owned(), "\"new-etag\"".to_owned()),
                    ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                ],
                full_payload.clone(),
            )
        }
    });
    let url = server.url("mismatch.gguf");
    let target = target_for(&root, DownloadKind::Llm, "mismatch.gguf");
    seed_part(&target, &prefix, &url, Some("\"old-etag\""));
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(
        *calls.lock().expect("calls lock"),
        2,
        "one ranged + one cold GET"
    );
    assert_eq!(state.bytes_done, full.len() as u64);
    assert_eq!(std::fs::read(&target).expect("final file"), full);
    assert!(!with_part(&target).exists());
    assert!(!with_meta(&target).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// A 416 on a ranged request must not leave the Range in place: drop the
/// sidecars and retry cold.
#[tokio::test]
async fn resume_416_self_heals_cold() {
    let root = temp_root("resume-416");
    let full = b"cold-after-416".to_vec();
    let calls = Arc::new(Mutex::new(0usize));
    let seen = Arc::clone(&calls);
    let full_payload = full.clone();
    let server = MockServer::new(move |req| {
        let mut calls = seen.lock().expect("calls lock");
        *calls += 1;
        if *calls == 1 {
            assert_eq!(req.header("range"), Some("bytes=5-"));
            assert_eq!(req.header("if-range"), Some("\"old-etag\""));
            MockResponse::once(416, Vec::new(), Vec::new())
        } else {
            assert_eq!(req.header("range"), None, "retry must be cold");
            MockResponse::once(200, Vec::new(), full_payload.clone())
        }
    });
    let url = server.url("gone.gguf");
    let target = target_for(&root, DownloadKind::Llm, "gone.gguf");
    seed_part(&target, b"OLD-5", &url, Some("\"old-etag\""));
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(*calls.lock().expect("calls lock"), 2);
    assert_eq!(state.bytes_done, full.len() as u64);
    assert_eq!(std::fs::read(&target).expect("final file"), full);
    assert!(!with_part(&target).exists());
    assert!(!with_meta(&target).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// Self-healing a bad Range must not drop the checksum saved in the sidecar:
/// the cold retry still rejects a body that does not match it.
#[tokio::test]
async fn resume_self_heal_keeps_saved_checksum() {
    let root = temp_root("resume-sha-heal");
    let calls = Arc::new(Mutex::new(0usize));
    let seen = Arc::clone(&calls);
    let server = MockServer::new(move |req| {
        let mut calls = seen.lock().expect("calls lock");
        *calls += 1;
        if *calls == 1 {
            assert!(req.header("range").is_some());
            MockResponse::once(416, Vec::new(), Vec::new())
        } else {
            assert_eq!(req.header("range"), None, "retry must be cold");
            MockResponse::once(200, Vec::new(), b"wrong-body".to_vec())
        }
    });
    let url = server.url("sha-heal.gguf");
    let target = target_for(&root, DownloadKind::Llm, "sha-heal.gguf");
    let meta = format!(
        "{{\"url\":{url:?},\"etag\":\"\\\"old-etag\\\"\",\"bytes_total\":10,\"sha256\":{:?}}}",
        sha256_hex(b"expected-body")
    );
    std::fs::create_dir_all(target.parent().expect("dir")).expect("dir");
    std::fs::write(with_part(&target), b"OLD-PREFIX").expect("seed .part");
    std::fs::write(with_meta(&target), meta).expect("seed meta");
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;
    assert!(
        state
            .error
            .as_deref()
            .is_some_and(|e| e.contains("checksum"))
    );
    assert_eq!(*calls.lock().expect("calls lock"), 2);
    assert!(!with_part(&target).exists());
    assert!(!with_meta(&target).exists());
    assert!(!target.exists());
    std::fs::remove_dir_all(&root).ok();
}

/// A 206 starting at the wrong offset is just as unusable as a 416: self-heal
/// with one cold retry instead of retrying the same bad Range forever.
#[tokio::test]
async fn resume_206_wrong_offset_retries_cold() {
    let root = temp_root("resume-offset");
    let full = b"fresh-after-bad-range".to_vec();
    let calls = Arc::new(Mutex::new(0usize));
    let seen = Arc::clone(&calls);
    let full_payload = full.clone();
    let server = MockServer::new(move |req| {
        let mut calls = seen.lock().expect("calls lock");
        *calls += 1;
        if *calls == 1 {
            MockResponse::once(
                206,
                vec![
                    ("ETag".to_owned(), "\"same-etag\"".to_owned()),
                    ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                    ("Content-Range".to_owned(), "bytes 0-21/22".to_owned()),
                ],
                full_payload.clone(),
            )
        } else {
            assert_eq!(req.header("range"), None, "retry must be cold");
            MockResponse::once(200, Vec::new(), full_payload.clone())
        }
    });
    let url = server.url("offset.gguf");
    let target = target_for(&root, DownloadKind::Llm, "offset.gguf");
    seed_part(&target, b"PREFIX", &url, Some("\"same-etag\""));
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(*calls.lock().expect("calls lock"), 2);
    assert_eq!(std::fs::read(&target).expect("final file"), full);
    assert!(!with_part(&target).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// An unusable resume (a 206 at the wrong offset) must self-heal with one
/// cold retry and NEVER surface the `resume_not_possible` failure class:
/// the defensive mapping (`fetch.rs` / `staged_tree.rs`) stays unreachable
/// while the cold retry can still commit.
#[tokio::test]
async fn unusable_resume_self_heals_without_resume_not_possible_class() {
    let root = temp_root("resume-class");
    let full = b"cold-retry-wins".to_vec();
    let calls = Arc::new(Mutex::new(0usize));
    let seen = Arc::clone(&calls);
    let full_payload = full.clone();
    let server = MockServer::new(move |req| {
        let mut calls = seen.lock().expect("calls lock");
        *calls += 1;
        if *calls == 1 {
            MockResponse::once(
                206,
                vec![
                    ("ETag".to_owned(), "\"shared-etag\"".to_owned()),
                    ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                    // Offset 0 != the seeded prefix size (6): unusable resume.
                    ("Content-Range".to_owned(), "bytes 0-14/15".to_owned()),
                ],
                full_payload.clone(),
            )
        } else {
            assert_eq!(req.header("range"), None, "retry must be cold");
            MockResponse::once(200, Vec::new(), full_payload.clone())
        }
    });
    let url = server.url("resume-class.gguf");
    let target = target_for(&root, DownloadKind::Llm, "resume-class.gguf");
    seed_part(&target, b"PREFIX", &url, Some("\"shared-etag\""));
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(*calls.lock().expect("calls lock"), 2);
    // The unusable resume repaired itself: no failure, no taxonomy class.
    assert_eq!(state.failure_class, None);
    assert_eq!(std::fs::read(&target).expect("final file"), full);
    assert!(!with_part(&target).exists(), "sidecars consumed by commit");
    std::fs::remove_dir_all(&root).ok();
}

/// `Content-Range: bytes N-M/*` leaves the total unknown but the range valid:
/// the suffix still appends and the DTO keeps `bytes_total: None`.
#[tokio::test]
async fn resume_206_unknown_total_appends() {
    let root = temp_root("resume-unknown-total");
    let prefix = b"PREFIX".to_vec();
    let server = MockServer::new(move |req| {
        assert_eq!(req.header("range"), Some("bytes=6-"));
        MockResponse::once(
            206,
            vec![
                ("ETag".to_owned(), "\"etag-unknown\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                ("Content-Range".to_owned(), "bytes 6-13/*".to_owned()),
            ],
            b"SUFFIX12".to_vec(),
        )
    });
    let url = server.url("unknown-total.gguf");
    let target = target_for(&root, DownloadKind::Llm, "unknown-total.gguf");
    std::fs::create_dir_all(target.parent().expect("dir")).expect("dir");
    std::fs::write(with_part(&target), &prefix).expect("seed .part");
    let meta = format!("{{\"url\":{url:?},\"etag\":\"\\\"etag-unknown\\\"\"}}");
    std::fs::write(with_meta(&target), meta).expect("seed meta");
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.bytes_total, None, "unknown total stays unknown");
    let mut whole = prefix;
    whole.extend_from_slice(b"SUFFIX12");
    assert_eq!(std::fs::read(&target).expect("final file"), whole);
    std::fs::remove_dir_all(&root).ok();
}

/// Checksum enforced when provided: a matching body completes.
#[tokio::test]
async fn checksum_ok_completes() {
    let root = temp_root("sha-ok");
    let body = b"checked-body".to_vec();
    let expected = sha256_hex(&body);
    let server = MockServer::new(move |_| MockResponse::once(200, Vec::new(), body.clone()));
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue_with_sha(
            DownloadKind::Llm,
            server.url("checked.gguf"),
            Some(expected),
        )
        .await
        .expect("enqueue with sha");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    std::fs::remove_dir_all(&root).ok();
}

/// Checksum mismatch: the download fails, the sidecars are deleted (no
/// bogus bytes left for a future resume), and the failure metric counts.
#[tokio::test]
async fn checksum_mismatch_deletes_sidecars() {
    let root = temp_root("sha-bad");
    let body = b"real-body".to_vec();
    let wrong = sha256_hex(b"not-the-body");
    let server = MockServer::new(move |_| MockResponse::once(200, Vec::new(), body.clone()));
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue_with_sha(DownloadKind::Llm, server.url("mismatch.gguf"), Some(wrong))
        .await
        .expect("enqueue with sha");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;
    assert!(
        state
            .error
            .as_deref()
            .is_some_and(|e| e.contains("checksum"))
    );
    let target = target_for(&root, DownloadKind::Llm, "mismatch.gguf");
    assert!(!with_part(&target).exists(), "mismatch deletes .part");
    assert!(!with_meta(&target).exists(), "mismatch deletes meta");
    assert!(!target.exists());
    assert!(downloads::exposition().contains("honkbox_download_failures_total{kind=\"llm\"}"));
    std::fs::remove_dir_all(&root).ok();
}

/// Resume with checksum: the persisted sidecar sha applies to the resumed
/// fetch; a mismatched body fails exactly like a cold fetch.
#[tokio::test]
async fn resume_with_checksum_mismatch_fails() {
    let root = temp_root("sha-resume");
    let prefix = b"PRE".to_vec();
    let body = b"wrong-suffix".to_vec();
    let server = MockServer::new(move |_| {
        MockResponse::once(
            206,
            vec![
                ("ETag".to_owned(), "\"etag-sha\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                ("Content-Range".to_owned(), "bytes 3-14/15".to_owned()),
            ],
            body.clone(),
        )
    });
    let url = server.url("sha-resume.gguf");
    let target = target_for(&root, DownloadKind::Llm, "sha-resume.gguf");
    let mut meta = String::new();
    let _ = write!(
        meta,
        "{{\"url\":{url:?},\"etag\":\"\\\"etag-sha\\\"\",\"bytes_total\":15,\"sha256\":\"{}\"}}",
        sha256_hex(b"not-this")
    );
    std::fs::create_dir_all(target.parent().expect("dir")).expect("dir");
    std::fs::write(with_part(&target), &prefix).expect("seed .part");
    std::fs::write(with_meta(&target), meta).expect("seed meta");
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;
    assert!(
        state
            .error
            .as_deref()
            .is_some_and(|e| e.contains("checksum"))
    );
    assert!(!with_part(&target).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// Cancel mid-stream: DELETE triggers the token, the task stops at the
/// next chunk boundary, deletes sidecars, and lands in `cancelled`.
#[tokio::test]
async fn cancel_mid_stream_deletes_sidecars() {
    let root = temp_root("cancel");
    let body = vec![0xAB; 16 * 1024];
    let server =
        MockServer::new(move |_| MockResponse::drip(200, Vec::new(), body.clone(), 1024, 50));
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("cancel.gguf")))
        .await
        .expect("enqueue");
    let target = target_for(&root, DownloadKind::Llm, "cancel.gguf");
    // Wait until at least one chunk landed, then cancel.
    wait_progress(&mgr, &accepted.id, |state| state.bytes_done >= 1024).await;
    mgr.cancel(&accepted.id).expect("cancel");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Cancelled).await;
    assert_eq!(state.state, DownloadStatus::Cancelled);
    // Cleanup is task-side (the handler only marks cancelled): wait for both
    // sidecar deletions at the task's chunk boundary.
    for _ in 0..250 {
        if !with_part(&target).exists() && !with_meta(&target).exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(!with_part(&target).exists(), "cancel deletes .part");
    assert!(!with_meta(&target).exists(), "cancel deletes .meta");
    assert!(!target.exists());
    // Terminal: a second cancel conflicts.
    assert_eq!(
        mgr.cancel(&accepted.id),
        Err(downloads::CancelError::Terminal)
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Single-flight: a second pull of the same file while the first is
/// running joins it (same id) instead of racing.
#[tokio::test]
async fn single_flight_joins_in_flight() {
    let root = temp_root("single-flight");
    let body = vec![0xCD; 8 * 1024];
    let server =
        MockServer::new(move |_| MockResponse::drip(200, Vec::new(), body.clone(), 512, 40));
    let mgr = manager(&root);
    let url = server.url("join.gguf");
    let first = mgr.enqueue(llm_request(url.clone())).await.expect("first");
    let second = mgr.enqueue(llm_request(url)).await.expect("second");
    assert_eq!(first.id, second.id, "join returns the in-flight id");
    wait_state(&mgr, &first.id, |s| s == &DownloadStatus::Done).await;
    std::fs::remove_dir_all(&root).ok();
}

/// Two plans that differ only in source but name the same destination file
/// never interleave on one `.part`: the second POST is a 409 `TargetBusy`,
/// and the committed file is exactly the first source's bytes.
#[tokio::test]
async fn second_source_same_destination_is_target_busy() {
    let root = temp_root("dest-claim");
    let body = vec![0xAB_u8; 8 * 1024];
    let payload = body.clone();
    let slow =
        MockServer::new(move |_| MockResponse::drip(200, Vec::new(), payload.clone(), 512, 40));
    let other = MockServer::new(|_| MockResponse::once(200, Vec::new(), b"other-source".to_vec()));
    let mgr = manager(&root);
    let server = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        Arc::clone(&mgr),
    ))))
    .await;
    let first = post_json(
        &server,
        &serde_json::json!({"url": slow.url("shared.gguf"), "kind": "llm"}),
    )
    .await;
    assert_eq!(first.status, StatusCode::ACCEPTED, "{}", first.text());
    let accepted: honkbox_api_types::DownloadAccepted = first.json().expect("accepted");
    let second = post_json(
        &server,
        &serde_json::json!({"url": other.url("shared.gguf"), "kind": "llm"}),
    )
    .await;
    assert_eq!(second.status, StatusCode::CONFLICT, "{}", second.text());
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(
        std::fs::read(target_for(&root, DownloadKind::Llm, "shared.gguf")).expect("final"),
        body
    );
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// A ranged body shorter than the total it declares is never committed:
/// the download fails as incomplete, the `.part` survives for resume, and
/// no final model file appears.
#[tokio::test]
async fn truncated_ranged_body_fails_and_keeps_part() {
    let root = temp_root("short-range");
    let prefix = b"PREFIX".to_vec();
    let server = MockServer::new(|req| {
        assert_eq!(req.header("range"), Some("bytes=6-"));
        MockResponse::once(
            206,
            vec![
                ("ETag".to_owned(), "\"etag-short\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
                ("Content-Range".to_owned(), "bytes 6-10/100".to_owned()),
            ],
            b"SHORT".to_vec(),
        )
    });
    let url = server.url("short.gguf");
    let target = target_for(&root, DownloadKind::Llm, "short.gguf");
    seed_part(&target, &prefix, &url, Some("\"etag-short\""));
    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Failed).await;
    assert!(
        state
            .error
            .as_deref()
            .is_some_and(|err| err.contains("incomplete body")),
        "{:?}",
        state.error
    );
    assert_eq!(
        std::fs::read(with_part(&target)).expect("part kept").len(),
        prefix.len() + 5
    );
    assert!(!target.exists(), "a short body must never be committed");
    std::fs::remove_dir_all(&root).ok();
}
/// A target file that already exists resolves as `done` + `already_present`
/// without fetching anything.
#[tokio::test]
async fn already_present_short_circuits() {
    let root = temp_root("present");
    let target = target_for(&root, DownloadKind::Llm, "present.gguf");
    std::fs::create_dir_all(target.parent().expect("dir")).expect("dir");
    std::fs::write(&target, b"already-here").expect("seed final");
    let hits = Arc::new(Mutex::new(0usize));
    let hit = Arc::clone(&hits);
    let server = MockServer::new(move |_| {
        *hit.lock().expect("hit") += 1;
        MockResponse::once(200, Vec::new(), b"should-not-fetch".to_vec())
    });
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("present.gguf")))
        .await
        .expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert!(state.already_present);
    assert_eq!(state.bytes_done, 0);
    assert_eq!(*hits.lock().expect("hit"), 0, "no bytes fetched");
    assert_eq!(
        std::fs::read(&target).expect("final untouched"),
        b"already-here"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Post-download refresh metadata: a fresh commit reports
/// `refresh_outcome: queued`, an already-present target reports `skipped`,
/// and `mark_refresh` (the `rescan_on_downloads` loop body,
/// `routes/catalog.rs`) lands queued entries on `succeeded`/`failed` — a
/// failed refresh never touches the committed file.
#[tokio::test]
async fn refresh_outcome_reports_queued_skipped_and_rescan_result() {
    let root = temp_root("refresh");
    let body = b"refreshed-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |_| MockResponse::once(200, Vec::new(), payload.clone()));
    let mgr = manager(&root);

    // Fresh commit → `queued` (the commit fired the rescan signal).
    let fresh = mgr
        .enqueue(llm_request(server.url("fresh.gguf")))
        .await
        .expect("enqueue fresh");
    let state = wait_state(&mgr, &fresh.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.refresh_outcome, Some(DownloadRefreshOutcome::Queued));

    // Pre-existing target → `skipped` (no refresh signal is fired).
    let target = target_for(&root, DownloadKind::Llm, "present.gguf");
    std::fs::create_dir_all(target.parent().expect("dir")).expect("dir");
    std::fs::write(&target, b"already-here").expect("seed final");
    let present = mgr
        .enqueue(llm_request(server.url("present.gguf")))
        .await
        .expect("enqueue present");
    let state = wait_state(&mgr, &present.id, |s| s == &DownloadStatus::Done).await;
    assert!(state.already_present);
    assert_eq!(state.refresh_outcome, Some(DownloadRefreshOutcome::Skipped));

    // A failed rescan lands `queued` → `failed` + detail; metadata only.
    mgr.mark_refresh(&Err("rescan failed: operator binding conflict".to_owned()));
    let state = mgr.state(&fresh.id).expect("fresh state");
    assert_eq!(state.refresh_outcome, Some(DownloadRefreshOutcome::Failed));
    assert_eq!(
        state.refresh_error.as_deref(),
        Some("rescan failed: operator binding conflict")
    );
    assert_eq!(
        std::fs::read(target_for(&root, DownloadKind::Llm, "fresh.gguf")).expect("committed"),
        body,
        "a failed refresh never touches the committed file"
    );
    // `skipped` entries are deliberately not rewritten by `mark_refresh`.
    let state = mgr.state(&present.id).expect("present state");
    assert_eq!(state.refresh_outcome, Some(DownloadRefreshOutcome::Skipped));

    // A later successful rescan lands a fresh `queued` on `succeeded`.
    let later = mgr
        .enqueue(llm_request(server.url("later.gguf")))
        .await
        .expect("enqueue later");
    wait_state(&mgr, &later.id, |s| s == &DownloadStatus::Done).await;
    mgr.mark_refresh(&Ok(()));
    let state = mgr.state(&later.id).expect("later state");
    assert_eq!(
        state.refresh_outcome,
        Some(DownloadRefreshOutcome::Succeeded)
    );
    assert_eq!(state.refresh_error, None);
    std::fs::remove_dir_all(&root).ok();
}

/// Concurrency cap: three pulls, the third stays queued while the first
/// two hold the slots; all three eventually finish.
#[tokio::test]
async fn concurrency_cap_two_slots() {
    let root = temp_root("cap");
    let body = vec![0xEF; 4 * 1024];
    let server =
        MockServer::new(move |_| MockResponse::drip(200, Vec::new(), body.clone(), 256, 60));
    let mgr = manager(&root);
    let mut ids = Vec::new();
    for i in 0..3 {
        let accepted = mgr
            .enqueue(llm_request(server.url(&format!("cap{i}.gguf"))))
            .await
            .expect("enqueue");
        ids.push(accepted.id);
    }
    // Stable while bodies drip: the third stays queued.
    let third = wait_progress(&mgr, &ids[2], |state| state.state == DownloadStatus::Queued).await;
    assert_eq!(third.state, DownloadStatus::Queued);
    for id in &ids {
        wait_state(&mgr, id, |s| s == &DownloadStatus::Done).await;
    }
    std::fs::remove_dir_all(&root).ok();
}

/// A server error status fails the download; nothing commits.
#[tokio::test]
async fn server_error_status_fails_without_commit() {
    let root = temp_root("failed");
    let server =
        MockServer::new(move |_| MockResponse::once(503, Vec::new(), b"overloaded".to_vec()));
    let mgr = manager(&root);
    let url = server.url("failing.gguf");
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;
    assert!(state.error.as_deref().is_some_and(|e| e.contains("503")));
    let target = target_for(&root, DownloadKind::Llm, "failing.gguf");
    assert!(!target.exists());
    assert!(!with_part(&target).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// Repo-form validation: bad repo ids, unusable names, ambiguous or missing
/// sources are rejected without any network activity.
#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn rejects_bad_repo_and_names() {
    let root = temp_root("reject");
    let mgr = manager(&root);
    let bad_repo = DownloadRequest {
        hf_kind: None,
        repo: Some("no-slash".to_owned()),
        file: Some("model.gguf".to_owned()),
        url: None,
        kind: DownloadKind::Llm,
        provider: None,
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
    };
    assert!(matches!(
        mgr.enqueue(bad_repo).await,
        Err(downloads::EnqueueError::BadRepo(_))
    ));
    let bad_file = DownloadRequest {
        hf_kind: None,
        repo: Some("owner/repo".to_owned()),
        file: Some(String::new()),
        url: None,
        kind: DownloadKind::Llm,
        provider: None,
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
    };
    assert!(matches!(
        mgr.enqueue(bad_file).await,
        Err(downloads::EnqueueError::BadFileName(_))
    ));
    // A `file` whose last segment is `..` aims the destination at the kind
    // dir itself: refused like the empty name (same guard as ModelScope).
    let bad_file_dotdot = DownloadRequest {
        hf_kind: None,
        repo: Some("owner/repo".to_owned()),
        file: Some("sub/..".to_owned()),
        url: None,
        kind: DownloadKind::Llm,
        provider: None,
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
    };
    assert!(matches!(
        mgr.enqueue(bad_file_dotdot).await,
        Err(downloads::EnqueueError::BadFileName(_))
    ));
    let both = DownloadRequest {
        hf_kind: None,
        repo: Some("owner/repo".to_owned()),
        file: Some("model.gguf".to_owned()),
        url: Some("http://127.0.0.1/x".to_owned()),
        kind: DownloadKind::Llm,
        provider: None,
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
    };
    assert_eq!(
        mgr.enqueue(both).await,
        Err(downloads::EnqueueError::InvalidSource)
    );
    let neither = DownloadRequest {
        hf_kind: None,
        repo: None,
        file: None,
        url: None,
        kind: DownloadKind::Tts,
        provider: None,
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
    };
    assert_eq!(
        mgr.enqueue(neither).await,
        Err(downloads::EnqueueError::InvalidSource)
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Startup sweep contract: stale `.part` files are counted, not deleted.
#[test]
fn count_stale_parts_counts_not_deletes() {
    let root = temp_root("stale");
    let dir = root.join("models/llm");
    std::fs::create_dir_all(&dir).expect("dir");
    std::fs::write(dir.join("a.gguf.part"), b"x").expect("part");
    std::fs::write(dir.join("a.gguf.part.meta.json"), b"{}").expect("meta");
    std::fs::write(dir.join("b.gguf"), b"y").expect("final");
    assert_eq!(downloads::count_stale_parts(Some(&root)), 1);
    assert!(dir.join("a.gguf.part").exists(), "kept for resume");
    assert_eq!(downloads::count_stale_parts(None), 0);
    std::fs::remove_dir_all(&root).ok();
}

/// A strict supervisor refuses non-public destinations at enqueue time —
/// before any request can leave the process (SSRF regression).
#[tokio::test]
async fn unsafe_urls_are_refused_before_http() {
    let root = temp_root("unsafe-url");
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let server = MockServer::new(move |_| {
        counter.fetch_add(1, Ordering::SeqCst);
        MockResponse::once(200, Vec::new(), b"data".to_vec())
    });
    let strict = Arc::new(
        downloads::DownloadManager::new(Some(root.join("models"))).expect("strict manager"),
    );

    let cases = [
        server.url("loopback.gguf"), // 127.0.0.1 literal
        "http://169.254.169.254/latest/meta-data/iam.gguf".to_owned(), // link-local metadata
        "http://10.1.2.3/private.gguf".to_owned(), // RFC1918 private
        "http://[::1]/v6loop.gguf".to_owned(), // IPv6 loopback
        "http://[fd00:ec2::254]/imds.gguf".to_owned(), // IPv6 ULA metadata
        "http://100.100.100.200/cgnat.gguf".to_owned(), // CGNAT / Alibaba metadata
        "http://localhost:9/localhost.gguf".to_owned(), // hostname resolving to loopback
        "ftp://example.com/file.gguf".to_owned(), // wrong scheme
        "not a url".to_owned(),      // unparseable
    ];
    for url in cases {
        assert_eq!(
            strict.enqueue(llm_request(url)).await.unwrap_err(),
            downloads::EnqueueError::UnsafeUrl,
        );
    }
    assert_eq!(hits.load(Ordering::SeqCst), 0, "no HTTP before validation");
    std::fs::remove_dir_all(&root).ok();
}

/// Exactly one redirect is resolved explicitly: the resolve hop is followed
/// once, then the bytes stream from the resolved URL.
#[tokio::test]
async fn redirect_is_resolved_once_then_completes() {
    let root = temp_root("redirect-once");
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let server = MockServer::new(move |req| {
        counter.fetch_add(1, Ordering::SeqCst);
        if req.path == "/origin.gguf" {
            MockResponse::once(
                302,
                vec![
                    ("Location".to_owned(), "/target.gguf".to_owned()),
                    ("X-Linked-ETag".to_owned(), "\"linked-etag\"".to_owned()),
                ],
                Vec::new(),
            )
        } else {
            MockResponse::once(200, Vec::new(), b"redirected-body".to_vec())
        }
    });
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("origin.gguf")))
        .await
        .expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Done).await;
    assert_eq!(state.error, None);
    assert_eq!(hits.load(Ordering::SeqCst), 2, "resolve hop + byte fetch");
    let target = target_for(&root, DownloadKind::Llm, "origin.gguf");
    assert_eq!(
        std::fs::read(&target).expect("target bytes"),
        b"redirected-body"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A `Location` pointing at a private/metadata address is refused with a
/// named code and never contacted (SSRF guard runs before any byte).
#[tokio::test]
async fn redirect_to_private_target_is_refused() {
    let root = temp_root("redirect-private");
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let server = MockServer::new(move |_| {
        counter.fetch_add(1, Ordering::SeqCst);
        MockResponse::once(
            302,
            vec![(
                "Location".to_owned(),
                "http://169.254.169.254/latest/meta-data/".to_owned(),
            )],
            Vec::new(),
        )
    });
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("origin.gguf")))
        .await
        .expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Failed).await;
    assert_eq!(
        state.failure_class,
        Some(DownloadFailureClass::InvalidRequest)
    );
    assert_eq!(state.error.as_deref(), Some("redirect_target_refused"));
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "the private target was never contacted"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A redirect on the resolved URL is not followed again: one hop only.
#[tokio::test]
async fn second_redirect_is_not_followed() {
    let root = temp_root("redirect-limit");
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let server = MockServer::new(move |_| {
        counter.fetch_add(1, Ordering::SeqCst);
        MockResponse::once(
            302,
            vec![("Location".to_owned(), "/again.gguf".to_owned())],
            Vec::new(),
        )
    });
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("origin.gguf")))
        .await
        .expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Failed).await;
    assert_eq!(
        state.failure_class,
        Some(DownloadFailureClass::InvalidRequest)
    );
    assert_eq!(state.error.as_deref(), Some("redirect_limit_exceeded"));
    assert_eq!(hits.load(Ordering::SeqCst), 2, "exactly one hop followed");
    std::fs::remove_dir_all(&root).ok();
}

/// The resolve hop's `X-Linked-ETag` is persisted as the resume validator.
#[tokio::test]
async fn redirect_pins_linked_etag_in_sidecar() {
    let root = temp_root("redirect-etag");
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let server = MockServer::new(move |_| {
        let hit = counter.fetch_add(1, Ordering::SeqCst);
        if hit == 0 {
            MockResponse::once(
                302,
                vec![
                    ("Location".to_owned(), "/target.gguf".to_owned()),
                    ("X-Linked-ETag".to_owned(), "\"linked-etag\"".to_owned()),
                ],
                Vec::new(),
            )
        } else {
            // Slow body: the sidecar is observable while bytes stream.
            MockResponse::drip(200, Vec::new(), vec![b'x'; 4096], 1, 5)
        }
    });
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("origin.gguf")))
        .await
        .expect("enqueue");
    let meta_path = with_meta(&target_for(&root, DownloadKind::Llm, "origin.gguf"));
    let mut persisted = None;
    for _ in 0..250 {
        if let Ok(raw) = std::fs::read_to_string(&meta_path)
            && let Ok(meta) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            persisted = meta
                .get("etag")
                .and_then(|etag| etag.as_str())
                .map(str::to_owned);
            if persisted.as_deref() == Some("\"linked-etag\"") {
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(
        persisted.as_deref(),
        Some("\"linked-etag\""),
        "X-Linked-ETag must be persisted as the validator"
    );
    mgr.cancel(&accepted.id).expect("cancel");
    wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Cancelled).await;
    std::fs::remove_dir_all(&root).ok();
}

/// The staged-tree path resolves a redirect per component: the metadata API
/// lists two files, each resolve URL redirects once, and the tree commits.
#[tokio::test]
async fn staged_tree_resolves_redirect_per_component() {
    let root = temp_root("tree-redirect");
    let config_sha = sha256_hex(b"CONFIG");
    let tokenizer_sha = sha256_hex(b"TOKENIZER");
    let seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_out = Arc::clone(&seen);
    let server = MockServer::new(move |req| {
        seen_out.lock().expect("seen").push(req.path.clone());
        if req.path.contains("blobs=true") {
            let meta = format!(
                "{{\"siblings\":[{{\"rfilename\":\"config.json\",\"size\":6,\"lfs\":{{\"sha256\":\"{config_sha}\"}}}},{{\"rfilename\":\"tokenizer.json\",\"size\":9,\"lfs\":{{\"sha256\":\"{tokenizer_sha}\"}}}}]}}"
            );
            MockResponse::once(200, Vec::new(), meta.into_bytes())
        } else if req.path.starts_with("/cdn/") {
            let body = if req.path.ends_with("config.json") {
                b"CONFIG".to_vec()
            } else {
                b"TOKENIZER".to_vec()
            };
            MockResponse::once(200, Vec::new(), body)
        } else {
            let name = req.path.rsplit('/').next().unwrap_or("").to_owned();
            MockResponse::once(
                302,
                vec![("Location".to_owned(), format!("/cdn/{name}"))],
                Vec::new(),
            )
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let request = DownloadRequest {
        hf_kind: None,
        repo: Some("owner/repo".to_owned()),
        file: None,
        url: None,
        kind: DownloadKind::Llm,
        provider: None,
        revision: None,
        path: None,
        allow_patterns: vec!["*.json".to_owned()],
        ignore_patterns: Vec::new(),
        destination_root: Some("redirect-tree".to_owned()),
        token_env: None,
        token: None,
        expected_sha256: None,
        dry_run: None,
        resume: None,
        profile: None,
    };
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Done).await;
    assert_eq!(state.error, None);
    assert_eq!(
        std::fs::read(root.join("models/llm/redirect-tree/config.json")).expect("config"),
        b"CONFIG"
    );
    assert_eq!(
        std::fs::read(root.join("models/llm/redirect-tree/tokenizer.json")).expect("tokenizer"),
        b"TOKENIZER"
    );
    let seen = seen.lock().expect("seen").clone();
    assert!(
        seen.iter()
            .filter(|path| path.contains("/resolve/"))
            .count()
            >= 2,
        "each component hit the resolve hop: {seen:?}"
    );
    assert!(
        seen.iter()
            .filter(|path| path.contains("/resolve/"))
            .all(|path| path.starts_with("/owner/repo/resolve/")),
        "tree component resolve hits carry the full owner/name repo id: {seen:?}"
    );
    assert!(
        seen.iter().any(|path| path.starts_with("/cdn/config.json")),
        "the component was fetched from the resolved URL: {seen:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Mid-tree invariants: the shared entry stays non-terminal while a later
/// component streams, DTO progress never regresses at a component boundary,
/// and a mid-tree DELETE cancels (409 only once terminal).
#[tokio::test]
async fn tree_download_stays_non_terminal_cancellable_and_monotonic_mid_run() {
    const TOKENIZER: &[u8] = &[b'T'; 60];
    let root = temp_root("tree-midrun");
    let config_sha = sha256_hex(b"CONFIG");
    let server = MockServer::new(move |req| {
        if req.path.contains("blobs=true") {
            let meta = format!(
                "{{\"siblings\":[{{\"rfilename\":\"config.json\",\"size\":6,\"lfs\":{{\"sha256\":\"{config_sha}\"}}}},{{\"rfilename\":\"tokenizer.json\",\"size\":60}}]}}"
            );
            MockResponse::once(200, Vec::new(), meta.into_bytes())
        } else if req.path.ends_with("/config.json") {
            MockResponse::once(200, Vec::new(), b"CONFIG".to_vec())
        } else if req.path.ends_with("/tokenizer.json") {
            // Slow second component holds the tree mid-run: 1 byte every
            // 60 ms (60 bytes = ~3.6 s of streaming, comfortably longer
            // than the observation window below).
            MockResponse::drip(200, Vec::new(), TOKENIZER.to_vec(), 1, 60)
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let request = DownloadRequest {
        hf_kind: None,
        repo: Some("owner/repo".to_owned()),
        file: None,
        url: None,
        kind: DownloadKind::Llm,
        provider: None,
        revision: None,
        path: None,
        allow_patterns: vec!["*.json".to_owned()],
        ignore_patterns: Vec::new(),
        destination_root: Some("midrun".to_owned()),
        token_env: None,
        token: None,
        expected_sha256: None,
        dry_run: None,
        resume: None,
        profile: None,
    };
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    // First (shared) component committed: its bytes show in the DTO…
    wait_progress(&mgr, &accepted.id, |s| {
        s.bytes_done == 6 && s.state == DownloadStatus::Running
    })
    .await;
    // …and they must never regress while the second component streams
    // (a per-component reset would dip `bytes_done` back to ~0 here).
    // Sample only while the second component is still streaming and stop
    // the moment the entry goes terminal, so the monotonic assertion never
    // reads past the end of the stream. The ~3.6 s drip outlasts the whole
    // window, so the post-loop assertion below still sees a mid-tree run.
    for _ in 0..50 {
        let Some(state) = mgr.state(&accepted.id) else {
            panic!("download vanished mid-tree");
        };
        if matches!(
            state.state,
            DownloadStatus::Done | DownloadStatus::Failed | DownloadStatus::Cancelled
        ) {
            break;
        }
        assert!(
            state.bytes_done >= 6,
            "DTO progress regressed at a component boundary: {state:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // Still mid-tree (the ~3.6 s tokenizer drip holds the run open): non-terminal.
    let mid = mgr.state(&accepted.id).expect("state");
    assert!(
        !matches!(
            mid.state,
            DownloadStatus::Done | DownloadStatus::Failed | DownloadStatus::Cancelled
        ),
        "entry went terminal before the tree finished: {mid:?}"
    );
    // DELETE mid-tree cancels (409 only once terminal).
    mgr.cancel(&accepted.id).expect("mid-tree cancel");
    // The handler marks `cancelled` immediately; `failure_class` is written
    // by the task's terminal handler (the same task-side split as `.part`
    // removal), so wait for the full terminal write, not just the status.
    let state = wait_progress(&mgr, &accepted.id, |s| {
        s.state == DownloadStatus::Cancelled
            && s.failure_class == Some(DownloadFailureClass::Cancelled)
    })
    .await;
    assert_eq!(state.failure_class, Some(DownloadFailureClass::Cancelled));
    assert!(
        !root.join("models/llm/midrun/config.json").exists(),
        "a cancelled tree publishes nothing"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Two concurrent IDENTICAL tree enqueues join ONE launch: the plan key is
/// claimed synchronously at launch, so the twin sees the key and joins the
/// same download id instead of starting a second staging dir.
#[tokio::test]
async fn concurrent_identical_tree_enqueues_join_one_launch() {
    let root = temp_root("tree-join");
    let config_sha = sha256_hex(b"CONFIG");
    let tokenizer_sha = sha256_hex(b"TOKENIZER");
    let server = MockServer::new(move |req| {
        if req.path.contains("blobs=true") {
            let meta = format!(
                "{{\"siblings\":[{{\"rfilename\":\"config.json\",\"size\":6,\"lfs\":{{\"sha256\":\"{config_sha}\"}}}},{{\"rfilename\":\"tokenizer.json\",\"size\":9,\"lfs\":{{\"sha256\":\"{tokenizer_sha}\"}}}}]}}"
            );
            MockResponse::once(200, Vec::new(), meta.into_bytes())
        } else if req.path.ends_with("/config.json") {
            MockResponse::once(200, Vec::new(), b"CONFIG".to_vec())
        } else if req.path.ends_with("/tokenizer.json") {
            MockResponse::once(200, Vec::new(), b"TOKENIZER".to_vec())
        } else {
            MockResponse::once(404, Vec::new(), Vec::new())
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let request = || DownloadRequest {
        hf_kind: None,
        repo: Some("owner/repo".to_owned()),
        file: None,
        url: None,
        kind: DownloadKind::Llm,
        provider: None,
        revision: None,
        path: None,
        allow_patterns: vec!["*.json".to_owned()],
        ignore_patterns: Vec::new(),
        destination_root: Some("join".to_owned()),
        token_env: None,
        token: None,
        expected_sha256: None,
        dry_run: None,
        resume: None,
        profile: None,
    };
    let (first, second) = tokio::join!(mgr.enqueue(request()), mgr.enqueue(request()));
    let first = first.expect("first accepted");
    let second = second.expect("second accepted");
    assert_eq!(
        first.id, second.id,
        "identical concurrent tree plans must join one download"
    );
    wait_state(&mgr, &first.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(
        std::fs::read(root.join("models/llm/join/tokenizer.json")).expect("tokenizer"),
        b"TOKENIZER"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// The provider bearer is scoped to the provider host: a cross-host redirect
/// drops it, records the named reason in the sidecar, and never leaks the
/// sentinel value into the DTO or the sidecar.
#[tokio::test]
async fn bearer_is_scoped_to_provider_host_across_redirect() {
    const TOKEN_NAME: &str = "HONKBOX_DL_SCOPE_TOKEN";
    const SENTINEL: &str = "scope-sentinel-value";
    let root = temp_root("bearer-scope");
    let provider_seen = Arc::new(Mutex::new(Vec::new()));
    let redirect_seen = Arc::new(Mutex::new(Vec::new()));
    let provider_out = Arc::clone(&provider_seen);
    let redirect_out = Arc::clone(&redirect_seen);
    // A second loopback HOST (different address, not just port).
    let redirect = MockServer::new_on("127.0.0.2:0", move |req| {
        redirect_out
            .lock()
            .expect("seen")
            .push(req.header("authorization").map(str::to_owned));
        // Slow body keeps the sidecar observable while bytes stream.
        MockResponse::drip(200, Vec::new(), vec![b'x'; 4096], 1, 5)
    });
    let target = redirect.url("target.gguf");
    let provider = MockServer::new(move |req| {
        provider_out
            .lock()
            .expect("seen")
            .push(req.header("authorization").map(str::to_owned));
        MockResponse::once(
            302,
            vec![("Location".to_owned(), target.clone())],
            Vec::new(),
        )
    });
    downloads::DownloadManager::set_token_env_override(TOKEN_NAME, Some(SENTINEL));
    let mgr = manager(&root);
    let mut request = llm_request(provider.url("origin.gguf"));
    request.token_env = Some(TOKEN_NAME.to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let meta_path = with_meta(&target_for(&root, DownloadKind::Llm, "origin.gguf"));
    let mut raw_meta = None;
    for _ in 0..250 {
        if let Ok(raw) = std::fs::read_to_string(&meta_path)
            && let Ok(meta) = serde_json::from_str::<serde_json::Value>(&raw)
            && meta.get("auth_dropped").and_then(|v| v.as_str()) == Some("cross_host_redirect")
        {
            raw_meta = Some(raw);
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    mgr.cancel(&accepted.id).expect("cancel");
    let state = wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Cancelled).await;
    downloads::DownloadManager::set_token_env_override(TOKEN_NAME, None);
    assert_eq!(
        provider_seen.lock().expect("seen").as_slice(),
        [Some(format!("Bearer {SENTINEL}"))],
        "provider host receives the bearer"
    );
    assert_eq!(
        redirect_seen.lock().expect("seen").as_slice(),
        [None],
        "redirect host must not receive the bearer"
    );
    let raw_meta = raw_meta.expect("cross-host drop recorded in the sidecar");
    assert!(
        !raw_meta.contains(SENTINEL),
        "sentinel leaked in sidecar: {raw_meta}"
    );
    assert_eq!(
        state.auth_dropped.as_deref(),
        Some("cross_host_redirect"),
        "the DTO surfaces the named drop reason"
    );
    let json = serde_json::to_string(&state).expect("state json");
    assert!(!json.contains(SENTINEL), "sentinel leaked in DTO: {json}");
    std::fs::remove_dir_all(&root).ok();
}

/// A failed fetch returns a named cause, never the absolute `.part` path.
#[tokio::test]
async fn failure_dto_has_no_absolute_path() {
    let root = temp_root("no-path-leak");
    let server = MockServer::new(|_| MockResponse::once(200, Vec::new(), b"data".to_vec()));
    let mgr = manager(&root);
    let url = server.url("blocked.gguf");
    // A directory at the `.part` path makes `open_part` fail deterministically.
    let target = target_for(&root, DownloadKind::Llm, "blocked.gguf");
    std::fs::create_dir_all(with_part(&target)).expect("blocked part dir");

    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Failed).await;
    let cause = state.error.expect("failure cause");
    assert_eq!(cause, "part_open_failed");
    assert!(!cause.contains('/'), "host path leaked to client: {cause}");
    assert!(!cause.contains(root.to_string_lossy().as_ref()));
    std::fs::remove_dir_all(&root).ok();
}

// ----------------------------------------------------------- route tests

/// POST a JSON body at `/v1/downloads`.
async fn post_json(server: &TestServer, body: &serde_json::Value) -> ResponseEnvelope {
    server.post_json("/v1/downloads", body).await
}

/// GET a URI (helper for the polling loop).
async fn get_uri(server: &TestServer, uri: String) -> ResponseEnvelope {
    server.get(&uri).await
}

/// DELETE a URI on the test server.
async fn delete_uri(server: &TestServer, uri: &str) -> ResponseEnvelope {
    server
        .request(TestServer::client().delete(server.url(uri)))
        .await
}

/// Full app flow over the routes: 202 acceptance, poll to done, list,
/// unknown-id 404, cancel-after-done 409, bad payloads 400.
#[tokio::test]
async fn downloads_route_flow() {
    let root = temp_root("routes");
    let body = b"route-body".to_vec();
    let payload = body.clone();
    let mock = MockServer::new(move |_| MockResponse::once(200, Vec::new(), payload.clone()));
    let server = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        manager(&root),
    ))))
    .await;

    // Bad payload: no source at all → 400.
    let response = post_json(&server, &serde_json::json!({"kind": "llm"})).await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);

    // Happy path: POST → 202 with an id, then poll GET until done.
    let response = post_json(
        &server,
        &serde_json::json!({"url": mock.url("route.gguf"), "kind": "llm"}),
    )
    .await;
    assert_eq!(response.status, StatusCode::ACCEPTED);
    let accepted: honkbox_api_types::DownloadAccepted = response.json().expect("accepted dto");
    let id = accepted.id;

    let mut done = None;
    for _ in 0..250 {
        let response = get_uri(&server, format!("/v1/downloads/{id}")).await;
        assert_eq!(response.status, StatusCode::OK);
        let state: honkbox_api_types::DownloadState = response.json().expect("state dto");
        if state.state == DownloadStatus::Done {
            done = Some(state);
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let state = done.expect("download done via route polling");
    assert_eq!(state.bytes_done, body.len() as u64);
    assert_eq!(
        state.target_path.as_deref(),
        Some("llm/route.gguf"),
        "target_path is models-root-relative, never a host path"
    );

    // List contains the download.
    let response = get_uri(&server, "/v1/downloads".to_owned()).await;
    assert_eq!(response.status, StatusCode::OK);
    let list: honkbox_api_types::DownloadList = response.json().expect("list");
    assert!(list.downloads.iter().any(|d| d.id == id));

    // Cancel after done → 409; unknown id → 404 (DELETE and GET).
    assert_eq!(
        delete_uri(&server, &format!("/v1/downloads/{id}"))
            .await
            .status,
        StatusCode::CONFLICT
    );
    assert_eq!(
        delete_uri(&server, "/v1/downloads/dl_unknown").await.status,
        StatusCode::NOT_FOUND
    );
    let response = get_uri(&server, "/v1/downloads/dl_unknown".to_owned()).await;
    assert_eq!(response.status, StatusCode::NOT_FOUND);
    let envelope: serde_json::Value = response.json().expect("openai error envelope");
    assert_eq!(envelope["error"]["type"], "invalid_request_error");
    assert!(
        envelope["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("dl_unknown"))
    );
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// `GET /v1/catalog`: curated manifest merged with the app's snapshot and
/// the configured budget — present entry gets a green pill, absent entry
/// has no `local`, envelope shape matches.
#[tokio::test]
async fn catalog_route_merges_snapshot_and_budget() {
    let root = temp_root("catalog");
    let mut config = app_config(&root, manager(&root));
    config.vram_budget = Some(2_000_000);
    let snapshot = honkbox_api_types::ModelCatalog {
        object: "list".to_owned(),
        data: vec![honkbox_api_types::ModelCatalogEntry {
            provenance: None,
            aliases: Vec::new(),
            id: "llm:models/llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf".to_owned(),
            slug: "llm:models/llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf".to_owned(),
            kind: honkbox_api_types::ModelKind::Llm,
            owned_by: "local".to_owned(),
            context_length: None,
            max_output: None,
            thinking: false,
            tool_calling: false,
            modalities: vec!["text".to_owned()],
            modality: honkbox_api_types::ModelModalities::empty(),
            capabilities: honkbox_api_types::ModelCapabilities::for_kind(
                honkbox_api_types::ModelKind::Llm,
            ),
            category: "root".to_owned(),
            path: root
                .join("models/llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
                .display()
                .to_string(),
            bytes: 1_000_000, // est 1_350_000 <= budget 2_000_000 → ok
            metadata: None,
            components: Vec::new(),
        }],
    };
    *config.catalog.write().expect("catalog lock") = std::sync::Arc::new(snapshot);
    let server = TestServer::start(salvo_app::router(&Arc::new(config))).await;

    let response = get_uri(&server, "/v1/catalog".to_owned()).await;
    assert_eq!(response.status, StatusCode::OK);
    let list: honkbox_api_types::CatalogList = response.json().expect("list dto");
    assert_eq!(list.object, "list");
    assert_ne!(list.data.len(), 0);
    let llama = list
        .data
        .iter()
        .find(|entry| entry.id == "llama-3.2-1b-q4")
        .expect("curated llama entry");
    assert_eq!(llama.repo, "bartowski/Llama-3.2-1B-Instruct-GGUF");
    assert_eq!(llama.verified_date, "2026-11");
    let local = llama.local.as_ref().expect("present in the snapshot");
    assert_eq!(local.bytes, 1_000_000);
    assert_eq!(local.est_vram_bytes, Some(1_350_000));
    assert_eq!(local.pill, Some(honkbox_api_types::Pill::Ok));
    // Absent file: manifest metadata only, no local/pill.
    let flux = list
        .data
        .iter()
        .find(|entry| entry.id == "flux1-schnell-bf16")
        .expect("curated flux entry");
    assert!(flux.local.is_none());
    server.shutdown().await;
}

/// POST without a managed models root maps the enqueue error to 500.
#[tokio::test]
async fn post_without_models_root_is_500() {
    let root = temp_root("noroot");
    let server = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        Arc::new(downloads::DownloadManager::new(None).expect("manager")),
    ))))
    .await;
    let response = post_json(
        &server,
        &serde_json::json!({"url": "http://127.0.0.1:9/x.gguf", "kind": "llm"}),
    )
    .await;
    assert_eq!(response.status, StatusCode::INTERNAL_SERVER_ERROR);
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// Release-shaped `AppConfig` (empty catalog, stub pipelines) with the
/// given download supervisor.
fn app_config(root: &Path, mgr: Arc<downloads::DownloadManager>) -> AppConfig {
    AppConfig {
        auth: AuthConfig::default(),
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(std::sync::RwLock::new(Arc::new(
            honkbox_api_types::ModelCatalog {
                object: "list".to_owned(),
                data: Vec::new(),
            },
        ))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: None,
        tts_model: None,
        llm: Arc::new(honkbox_llm_worker::StubLlm::default()),
        stt: Arc::new(honkbox_audio_worker::StubStt),
        tts: Arc::new(honkbox_audio_worker::StubTts),
        sd: std::sync::Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: Some(root.to_path_buf()),
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            Some(root.to_path_buf()).clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: mgr,
    }
}

/// A control body over the shared 1 MiB ceiling is refused during the
/// bounded read: 413 with the shared envelope, never a 64 MiB buffer.
#[tokio::test]
async fn oversized_download_body_is_413() {
    let root = temp_root("oversized-body");
    let server = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        manager(&root),
    ))))
    .await;
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/downloads"))
                .header("content-type", "application/json")
                .body(vec![b' '; routes::DOWNLOAD_CONTROL_BODY_LIMIT_BYTES + 1024]),
        )
        .await;
    assert_eq!(response.status, StatusCode::PAYLOAD_TOO_LARGE);
    let value: serde_json::Value = response.json().expect("413 envelope");
    assert_eq!(value["error"]["code"], "payload_too_large");
}

// ------------------------------------------------------- verify + import
// FEAT-downloads-verify-verb / FEAT-models-local-path-import.

/// POST a JSON body at `/v1/downloads/verify`.
async fn post_verify(server: &TestServer, body: &serde_json::Value) -> ResponseEnvelope {
    server.post_json("/v1/downloads/verify", body).await
}

/// POST a JSON body at `/v1/models/import`.
async fn post_import(server: &TestServer, body: &serde_json::Value) -> ResponseEnvelope {
    server.post_json("/v1/models/import", body).await
}

/// A flipped byte against a recorded sidecar claim returns `failed`, the
/// file is still present, the sidecar is untouched, and the tracked
/// download entry carries the failed verdict.
#[tokio::test]
async fn verify_flipped_byte_fails_and_keeps_file() {
    let root = temp_root("verify-flip");
    let body = b"verify-body".to_vec();
    let mock = MockServer::new(move |_| MockResponse::once(200, Vec::new(), body.clone()));
    let mgr = manager(&root);
    let server =
        TestServer::start(salvo_app::router(&Arc::new(app_config(&root, mgr.clone())))).await;
    let response = post_json(
        &server,
        &serde_json::json!({"url": mock.url("v.gguf"), "kind": "llm"}),
    )
    .await;
    assert_eq!(response.status, StatusCode::ACCEPTED);
    let accepted: honkbox_api_types::DownloadAccepted = response.json().expect("accepted dto");
    let target = root.join("models/llm/v.gguf");
    wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Done).await;

    let original = std::fs::read(&target).expect("committed file");
    let claim = sha256_hex(&original);
    let sidecar = sibling(&target, ".sha256.json");
    std::fs::write(&sidecar, format!("{{\"sha256\":\"{claim}\"}}")).expect("sidecar");

    // Flip one byte: a mismatch must never delete or repair anything.
    let mut corrupted = original.clone();
    corrupted[0] ^= 0xFF;
    std::fs::write(&target, &corrupted).expect("flip");

    let response = post_verify(
        &server,
        &serde_json::json!({"kind": "llm", "path": "v.gguf"}),
    )
    .await;
    assert_eq!(response.status, StatusCode::OK);
    let result: honkbox_api_types::DownloadVerifyResult = response.json().expect("verify dto");
    assert_eq!(result.state, DownloadVerificationState::Failed);
    assert_eq!(result.expected_sha256.as_deref(), Some(claim.as_str()));
    assert_eq!(result.sha256, sha256_hex(&corrupted));
    assert_eq!(result.bytes, corrupted.len() as u64);
    assert_eq!(std::fs::read(&target).expect("file kept"), corrupted);
    assert_eq!(
        std::fs::read_to_string(&sidecar).expect("sidecar kept"),
        format!("{{\"sha256\":\"{claim}\"}}")
    );
    // The tracked download entry carries the same verdict.
    let state = mgr.state(&accepted.id).expect("entry");
    assert_eq!(
        state.verification_state,
        Some(DownloadVerificationState::Failed)
    );
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// A sidecar whose recorded stamp no longer describes the file is
/// re-hashed, never trusted: the returned digest is the digest of the
/// actual bytes, not the stale claim.
#[tokio::test]
async fn verify_rehashes_stale_stamp() {
    let root = temp_root("verify-stale");
    std::fs::create_dir_all(root.join("models/llm")).expect("kind dir");
    let target = root.join("models/llm/stale.gguf");
    let bytes = b"stale-body".to_vec();
    std::fs::write(&target, &bytes).expect("file");
    // Stale claim + a stamp that describes some other file shape.
    let stale = sha256_hex(b"never-the-real-bytes");
    let sidecar = sibling(&target, ".sha256.json");
    std::fs::write(
        &sidecar,
        format!("{{\"sha256\":\"{stale}\",\"origin\":\"source\",\"bytes\":999,\"mtime_secs\":1,\"mtime_nanos\":0}}"),
    )
    .expect("stale sidecar");

    let server = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        manager(&root),
    ))))
    .await;
    let response = post_verify(
        &server,
        &serde_json::json!({"kind": "llm", "path": "stale.gguf"}),
    )
    .await;
    assert_eq!(response.status, StatusCode::OK);
    let result: honkbox_api_types::DownloadVerifyResult = response.json().expect("verify dto");
    assert_eq!(
        result.sha256,
        sha256_hex(&bytes),
        "fresh digest wins over the stale claim"
    );
    assert_eq!(result.expected_sha256.as_deref(), Some(stale.as_str()));
    assert_eq!(result.state, DownloadVerificationState::Failed);
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// No recorded claim: the fresh digest is the only recorded truth, so the
/// verdict is `verified` with `expected_sha256` absent, and the sidecar is
/// not rewritten by the verify verb.
#[tokio::test]
async fn verify_without_sidecar_is_verified_with_no_claim() {
    let root = temp_root("verify-nosidecar");
    std::fs::create_dir_all(root.join("models/llm")).expect("kind dir");
    let bytes = b"plain-body";
    std::fs::write(root.join("models/llm/plain.gguf"), bytes).expect("file");
    let server = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        manager(&root),
    ))))
    .await;
    let response = post_verify(
        &server,
        &serde_json::json!({"kind": "llm", "path": "plain.gguf"}),
    )
    .await;
    assert_eq!(response.status, StatusCode::OK);
    let result: honkbox_api_types::DownloadVerifyResult = response.json().expect("verify dto");
    assert_eq!(result.state, DownloadVerificationState::Verified);
    assert_eq!(result.expected_sha256, None);
    assert_eq!(result.sha256, sha256_hex(bytes));
    assert!(!sibling(&root.join("models/llm/plain.gguf"), ".sha256.json").exists());
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// Rejections mutate nothing: escaping paths are 400, unknown files 404,
/// and no registry row or sidecar appears.
#[tokio::test]
async fn verify_rejections_mutate_nothing() {
    let root = temp_root("verify-reject");
    std::fs::create_dir_all(root.join("models/llm")).expect("kind dir");
    let server = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        manager(&root),
    ))))
    .await;
    let response = post_verify(
        &server,
        &serde_json::json!({"kind": "llm", "path": "../escape.gguf"}),
    )
    .await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    let response = post_verify(
        &server,
        &serde_json::json!({"kind": "llm", "path": "absent.gguf"}),
    )
    .await;
    assert_eq!(response.status, StatusCode::NOT_FOUND);
    let response = post_verify(&server, &serde_json::json!({"kind": "llm"})).await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        std::fs::read_dir(root.join("models/llm"))
            .expect("dir")
            .count(),
        0
    );
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// Import copies (never moves) the caller's file into the managed root,
/// hashes it, writes a sidecar, and the entry surfaces on the next scan
/// with the default `user_supplied` provenance.
#[tokio::test]
async fn import_copies_hashes_and_surfaces_on_scan() {
    let root = temp_root("import-ok");
    let source_dir = temp_root("import-src");
    let source = source_dir.join("mine.gguf");
    let bytes = b"imported-weights".to_vec();
    std::fs::write(&source, &bytes).expect("source file");

    let mut config = app_config(&root, manager(&root));
    config.roots.llm_dirs = vec![root.join("models/llm")];
    let server = TestServer::start(salvo_app::router(&Arc::new(config))).await;

    let response = post_import(
        &server,
        &serde_json::json!({"kind": "llm", "path": "imported/mine.gguf", "source_path": source.display().to_string()}),
    ).await;
    assert_eq!(response.status, StatusCode::OK);
    let result: honkbox_api_types::ModelImportResult = response.json().expect("import dto");
    assert_eq!(result.bytes, bytes.len() as u64);
    assert_eq!(result.sha256, sha256_hex(&bytes));

    let dest = root.join("models/llm/imported/mine.gguf");
    assert_eq!(std::fs::read(&dest).expect("copied"), bytes);
    assert_eq!(std::fs::read(&source).expect("source untouched"), bytes);
    assert!(sibling(&dest, ".sha256.json").exists(), "sidecar written");

    // The imported entry appears in the model catalog after the next scan.
    let response = server
        .post_json("/v1/models/refresh", &serde_json::json!(null))
        .await;
    assert_eq!(response.status, StatusCode::OK);
    let response = server.get("/v1/models").await;
    assert_eq!(response.status, StatusCode::OK);
    let catalog: serde_json::Value = response.json().expect("catalog");
    let data = catalog["data"].as_array().expect("catalog data");
    let entry = data
        .iter()
        .find(|entry| entry["path"] == serde_json::json!(dest.display().to_string()))
        .expect("imported entry scanned");
    assert_eq!(
        entry["provenance"]["provider"],
        serde_json::json!("user_supplied")
    );
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
    std::fs::remove_dir_all(&source_dir).ok();
}

/// Import refusals: existing destination 409 (never overwritten), escaping
/// path 400, missing source 404; a rejected import leaves no bytes behind.
#[tokio::test]
async fn import_refusals_leave_no_bytes() {
    let root = temp_root("import-refuse");
    let source_dir = temp_root("import-src2");
    let source = source_dir.join("x.gguf");
    let bytes = b"payload".to_vec();
    std::fs::write(&source, &bytes).expect("source file");
    std::fs::create_dir_all(root.join("models/llm")).expect("kind dir");
    std::fs::write(root.join("models/llm/taken.gguf"), b"existing").expect("dest");

    let server = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        manager(&root),
    ))))
    .await;
    let response = post_import(
        &server,
        &serde_json::json!({"kind": "llm", "path": "taken.gguf", "source_path": source.display().to_string()}),
    ).await;
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(
        std::fs::read(root.join("models/llm/taken.gguf")).expect("dest kept"),
        b"existing"
    );
    let response = post_import(
        &server,
        &serde_json::json!({"kind": "llm", "path": "../out.gguf", "source_path": source.display().to_string()}),
    ).await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    let response = post_import(
        &server,
        &serde_json::json!({"kind": "llm", "path": "new.gguf", "source_path": source_dir.join("absent.gguf").display().to_string()}),
    ).await;
    assert_eq!(response.status, StatusCode::NOT_FOUND);
    assert_eq!(
        std::fs::read_dir(root.join("models/llm"))
            .expect("dir")
            .count(),
        1
    );
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
    std::fs::remove_dir_all(&source_dir).ok();
}
