//! Offline loopback tests for the gated dogfood auto-download helper
//! (`tests/support/fixture_model.rs`): flag-off skips with zero requests,
//! an already-present hash-matching file wins without any request, the
//! dry-run byte cap refuses oversized downloads before any real POST, the
//! happy path drives honkbox's own download endpoint to `done` and sees the
//! slug in `GET /v1/models`, and the flag/cap parser is a hard-error
//! contract. No external network.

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
// Sidecar walk helpers stay unused in this binary (bin-unittest-only).
#[allow(dead_code)]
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

#[path = "support/fixture_model.rs"]
mod fixture_model;
#[path = "support/listener.rs"]
mod listener;

// Included only so `routes.rs`'s `crate::swap` paths resolve in this test
// binary; the swap module itself is not exercised here.
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use fixture_model::{AutoDownload, EnsureError, FixtureModel};
use honkbox_api_types::DownloadKind;
use listener::TestServer;
use routes::{AppConfig, AuthConfig};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------- fixture

/// Shared request handler type (keeps signatures clippy-simple).
type MockHandler = Arc<dyn Fn(&str) -> (u16, Vec<u8>) + Send + Sync>;

/// Local HTTP server answering every connection from `handler`.
struct MockServer {
    /// Base URL (`http://127.0.0.1:PORT`).
    base: String,
}

impl MockServer {
    /// Bind an ephemeral port and spawn per-connection threads.
    fn new(handler: impl Fn(&str) -> (u16, Vec<u8>) + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let base = format!("http://{}", listener.local_addr().expect("mock addr"));
        let handler: MockHandler = Arc::new(handler);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let handler = Arc::clone(&handler);
                std::thread::spawn(move || serve_connection(stream, &handler));
            }
        });
        Self { base }
    }
}

/// Read one request line, answer, close.
fn serve_connection(mut stream: TcpStream, handler: &MockHandler) {
    let mut byte = [0u8; 1];
    let mut raw = Vec::new();
    loop {
        match stream.read(&mut byte) {
            Ok(0) | Err(_) => return,
            Ok(_) => {
                raw.push(byte[0]);
                if raw.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
        }
        if raw.len() > 64 * 1024 {
            return;
        }
    }
    let head = String::from_utf8_lossy(&raw);
    let request_line = head.lines().next().unwrap_or_default();
    let path = request_line.split_whitespace().nth(1).unwrap_or("/");
    let (status, body) = handler(path);
    let response = format!(
        "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    if stream.write_all(response.as_bytes()).is_err() {
        return;
    }
    let _ = stream.write_all(&body);
}

/// Request counters for the fake HF origin (metadata + resolve legs).
#[derive(Default)]
struct Counters {
    metadata: AtomicUsize,
    resolve: AtomicUsize,
}

impl Counters {
    /// Every request the helper (or the supervisor) made against the origin.
    fn total(&self) -> usize {
        self.metadata.load(Ordering::SeqCst) + self.resolve.load(Ordering::SeqCst)
    }
}

/// Fake HF origin serving one repo file: a metadata siblings doc on every
/// non-resolve GET, body bytes on the resolve GET.
fn mock_hf(
    counters: Arc<Counters>,
    repo_file: &'static str,
    size: u64,
    sha: String,
    body: Vec<u8>,
) -> MockServer {
    MockServer::new(move |path| {
        if path.contains("/resolve/") {
            counters.resolve.fetch_add(1, Ordering::SeqCst);
            (200, body.clone())
        } else {
            counters.metadata.fetch_add(1, Ordering::SeqCst);
            let meta = serde_json::json!({
                "siblings": [{
                    "rfilename": repo_file,
                    "size": size,
                    "lfs": {"sha256": sha, "size": size}
                }]
            });
            (200, meta.to_string().into_bytes())
        }
    })
}

/// Unique per-test temp dir under the system temp dir.
fn temp_root(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-fixture-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).expect("temp root");
    dir
}

/// Release-shaped `AppConfig` rooted at `root` with the given supervisor and
/// the managed sd scan root, so the rescan loop publishes downloaded slugs.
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
            comfyui_dirs: vec![root.join("models").join("sd")],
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
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_secs(60),
        data_dir: Some(root.to_path_buf()),
        artifacts: Arc::new(artifacts::Registry::new(
            Some(root.to_path_buf()),
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: mgr,
    }
}

/// sha256 of `data` as lowercase hex (mirrors the checksum format).
fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// The offline fixture entry: a fake `owner/repo` upscaler pinned to the mock
/// body's sha (upscaler classification under the scanned sd root is proven by
/// `tests/downloads.rs`).
fn upscaler_fx<'a>(
    repo_file: &'a str,
    sha: &'a str,
    slug: &'a str,
    min_bytes: u64,
) -> FixtureModel<'a> {
    FixtureModel {
        name: "test-upscaler",
        slug,
        kind: DownloadKind::Upscaler,
        repo: "owner/repo",
        revision: None,
        file: repo_file,
        sha256: Some(sha),
        min_bytes,
    }
}

/// Managed target path for the fixture file (mirrors the supervisor).
fn upscaler_target(root: &Path) -> PathBuf {
    root.join("models")
        .join("sd")
        .join("upscale_models")
        .join("anime.pth")
}

// ---------------------------------------------------------------- tests

/// (a) flag off + file absent → `AutoDownloadDisabled`, zero requests to the
/// mock origin.
#[tokio::test]
async fn flag_off_and_absent_file_disables_without_requests() {
    let root = temp_root("flag-off");
    let counters = Arc::new(Counters::default());
    let _mock = mock_hf(
        Arc::clone(&counters),
        "x4plus/anime.pth",
        100,
        "cafe".to_owned(),
        vec![],
    );
    let slug = "comfy:upscale_models/anime.pth".to_owned();
    let fx = upscaler_fx("x4plus/anime.pth", "cafe", &slug, 1);
    let server = TestServer::start(salvo::Router::new()).await;
    let outcome = fixture_model::ensure_model_with(None, &server, &fx, &root).await;
    assert!(
        matches!(outcome, Err(EnsureError::AutoDownloadDisabled)),
        "{outcome:?}"
    );
    assert_eq!(
        counters.total(),
        0,
        "disabled gate must not touch the origin"
    );
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// (b) flag off + file present with matching sha → path returned, zero
/// requests (the hash check never touches HTTP).
#[tokio::test]
async fn flag_off_present_matching_sha_returns_without_requests() {
    let root = temp_root("present");
    let counters = Arc::new(Counters::default());
    let _mock = mock_hf(
        Arc::clone(&counters),
        "x4plus/anime.pth",
        100,
        "cafe".to_owned(),
        vec![],
    );
    let body = b"present-upscaler-body".to_vec();
    let target = upscaler_target(&root);
    std::fs::create_dir_all(target.parent().expect("parent")).expect("seed dir");
    std::fs::write(&target, &body).expect("seed file");
    let sha = sha256_hex(&body);
    let slug = "comfy:upscale_models/anime.pth".to_owned();
    let fx = upscaler_fx("x4plus/anime.pth", &sha, &slug, body.len() as u64);
    let server = TestServer::start(salvo::Router::new()).await;
    let outcome = fixture_model::ensure_model_with(None, &server, &fx, &root).await;
    assert_eq!(outcome.expect("present file served"), target);
    assert_eq!(
        counters.total(),
        0,
        "present file must not touch the origin"
    );
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// (c) flag on + dry-run size > cap → refused with `TooLarge`, and no real
/// POST was ever enqueued (`GET /v1/downloads` stays empty).
#[tokio::test]
async fn oversized_download_refused_before_any_real_post() {
    honkbox_registry::db::set_db_override(None);
    let root = temp_root("cap");
    let counters = Arc::new(Counters::default());
    let body = vec![0xAB; 16];
    let sha = sha256_hex(&body);
    let server = mock_hf(
        Arc::clone(&counters),
        "x4plus/anime.pth",
        100_000,
        sha.clone(),
        body,
    );
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let config = Arc::new(app_config(&root, Arc::clone(&mgr)));
    let app = TestServer::start(salvo_app::router(&config)).await;
    let slug = "comfy:upscale_models/anime.pth".to_owned();
    let fx = upscaler_fx("x4plus/anime.pth", &sha, &slug, 1);
    let gate = AutoDownload { max_bytes: 1_000 };
    let outcome = fixture_model::ensure_model_with(Some(&gate), &app, &fx, &root).await;
    match outcome {
        Err(EnsureError::TooLarge {
            bytes_total,
            max_bytes,
        }) => {
            assert_eq!(bytes_total, 100_000);
            assert_eq!(max_bytes, 1_000);
        }
        other => panic!("expected a cap refusal, got {other:?}"),
    }
    let listed = app.get("/v1/downloads").await;
    assert!(
        listed.text().contains("\"downloads\":[]"),
        "{}",
        listed.text()
    );
    assert_eq!(counters.resolve.load(Ordering::SeqCst), 0, "no real fetch");
    app.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// (d) flag on + happy path: dry-run under the cap, real POST, polled to
/// `done`, slug polled out of `GET /v1/models`, file path returned.
#[tokio::test]
async fn happy_path_downloads_polls_done_and_publishes_slug() {
    honkbox_registry::db::set_db_override(None);
    let root = temp_root("happy");
    let counters = Arc::new(Counters::default());
    let body = vec![0xCD; 64];
    let sha = sha256_hex(&body);
    let server = mock_hf(
        Arc::clone(&counters),
        "x4plus/anime.pth",
        body.len() as u64,
        sha.clone(),
        body.clone(),
    );
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let config = Arc::new(app_config(&root, Arc::clone(&mgr)));
    // The production rescan loop: swap the catalog when downloads commit.
    tokio::spawn(routes::rescan_on_downloads(
        (*config).clone(),
        mgr.rescan_signal(),
    ));
    let app = TestServer::start(salvo_app::router(&config)).await;
    let slug = "comfy:upscale_models/anime.pth".to_owned();
    let fx = upscaler_fx("x4plus/anime.pth", &sha, &slug, 1);
    let gate = AutoDownload { max_bytes: 10_000 };
    let outcome = fixture_model::ensure_model_with(Some(&gate), &app, &fx, &root).await;
    let target = outcome.expect("auto-download happy path");
    assert_eq!(target, upscaler_target(&root));
    assert_eq!(std::fs::read(&target).expect("committed bytes"), body);
    assert!(
        counters.resolve.load(Ordering::SeqCst) >= 1,
        "real fetch ran"
    );
    app.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// (e) the flag/cap parser is a hard-error contract: on requires a positive
/// parsable cap; anything else is off — never a silent default.
#[test]
fn flag_cap_parse_contract() {
    use fixture_model::parse_auto_download as parse;
    assert!(matches!(parse(None, None), Ok(None)));
    assert!(matches!(parse(Some(""), None), Ok(None)));
    assert!(matches!(parse(Some("0"), Some("1")), Ok(None)));
    assert!(matches!(
        parse(Some("2"), Some("1")),
        Err(EnsureError::Misconfigured(_))
    ));
    assert!(matches!(
        parse(Some("1"), None),
        Err(EnsureError::Misconfigured(_))
    ));
    assert!(matches!(
        parse(Some("1"), Some("abc")),
        Err(EnsureError::Misconfigured(_))
    ));
    assert!(matches!(
        parse(Some("1"), Some("0")),
        Err(EnsureError::Misconfigured(_))
    ));
    let gate = parse(Some("1"), Some(" 4096 ")).expect("parsable cap");
    assert_eq!(gate.as_ref().map(|g| g.max_bytes), Some(4_096));
}
