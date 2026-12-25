//! Owed HTTP integration coverage for the download contract/UX wave
//! (TASK-download-options-contract + TASK-download-job-state-ux-enrichment):
//! sentinel `token_env` discipline, staged-tree commit race preservation,
//! distinct-revision/digest single-flight, failure-taxonomy DTOs, and the
//! model-component prepare gate (`deps_downloading` 503 before any job
//! record). Local `TcpListener` fixtures only; no live network.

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
#[allow(dead_code)]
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
#[path = "../src/swap.rs"]
mod swap;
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

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use honkbox_api_types::{
    DownloadFailureClass, DownloadKind, DownloadProvider, DownloadRequest, DownloadStatus,
    DownloadVerificationState,
};
use listener::TestServer;
use reqwest::StatusCode;
use routes::{AppConfig, AuthConfig};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------- fixture

/// One parsed fixture request (request line + lowercased headers).
struct MockRequest {
    /// Path component of the request line.
    path: String,
    /// Header `(name, value)` pairs, names lowercased.
    headers: Vec<(String, String)>,
}

impl MockRequest {
    /// First header value matching `name`.
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

/// Canned response for one fixture request.
struct MockResponse {
    status: u16,
    body: Vec<u8>,
    headers: Vec<(String, String)>,
}

impl MockResponse {
    fn ok(body: impl Into<Vec<u8>>) -> Self {
        Self {
            status: 200,
            body: body.into(),
            headers: Vec::new(),
        }
    }
}

/// Local HTTP server answering every connection from `handler`
/// (`Connection: close`; single request per connection).
struct MockServer {
    base: String,
}

impl MockServer {
    fn new(handler: impl Fn(&MockRequest) -> MockResponse + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        Self::serve(listener, handler)
    }

    /// Serve `handler` on an already-bound listener, so a fixture that must
    /// know its own base URL before building responses can bind first.
    fn serve(
        listener: TcpListener,
        handler: impl Fn(&MockRequest) -> MockResponse + Send + Sync + 'static,
    ) -> Self {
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

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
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
    let mut head = format!("HTTP/1.1 {} X\r\n", response.status);
    for (name, value) in &response.headers {
        let _ = write!(head, "{name}: {value}\r\n");
    }
    let _ = write!(
        head,
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        response.body.len()
    );
    if stream.write_all(head.as_bytes()).is_err() {
        return;
    }
    let _ = stream.write_all(&response.body);
}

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
    let text = String::from_utf8_lossy(&raw);
    let mut lines = text.split("\r\n");
    let request_line = lines.next()?;
    let path = request_line.split_whitespace().nth(1)?.to_owned();
    let headers = lines
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            Some((name.trim().to_ascii_lowercase(), value.trim().to_owned()))
        })
        .collect();
    Some(MockRequest { path, headers })
}

// ---------------------------------------------------------------- helpers

fn temp_root(tag: &str) -> PathBuf {
    honkbox_residency::scratch_dir(&format!("dl-http-{tag}")).expect("temp root")
}

/// Fixture supervisor rooted at `root/models` (loopback allowed).
fn manager(root: &Path) -> Arc<downloads::DownloadManager> {
    Arc::new(
        downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
            .expect("download manager"),
    )
}

/// Minimal probeable GGUF file: magic + version 2 + empty counts + payload.
fn gguf_bytes(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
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

/// Poll until the download reaches a terminal-ish `want`ed status.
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
    let last = manager.state(id);
    panic!("download {id} never reached the expected state: {last:?}");
}

/// Release-shaped `AppConfig` with the given download supervisor and an
/// empty catalog (the prepare-gate tests depend on the slug being absent).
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

/// HF tree-API metadata document for one repo revision.
fn hf_meta(siblings: &[(&str, &str)]) -> serde_json::Value {
    serde_json::json!({
        "siblings": siblings.iter().map(|(rel, sha)| serde_json::json!({
            "rfilename": rel,
            "size": 8,
            "lfs": {"sha256": sha, "size": 8}
        })).collect::<Vec<_>>()
    })
}
// ------------------------------------------------- provider-auth fixtures

/// Formatted `tracing` output captured for sentinel non-leak assertions.
#[derive(Clone)]
struct Cg2LogCapture {
    buffer: Arc<Mutex<Vec<u8>>>,
}

impl Cg2LogCapture {
    fn new() -> Self {
        Self {
            buffer: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn text(&self) -> String {
        let bytes = self
            .buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

impl std::io::Write for Cg2LogCapture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Cg2LogCapture {
    type Writer = Self;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

/// Recorded `(path, authorization)` for every request reaching a fixture.
type RecordedRequests = Arc<Mutex<Vec<(String, Option<String>)>>>;

/// Serve every request through `handler`, recording path + bearer header and
/// exposing the fixture base (known only once the listener is bound).
fn recording_server(
    handler: impl Fn(&MockRequest, &str) -> MockResponse + Send + Sync + 'static,
) -> (MockServer, RecordedRequests) {
    let recorded: RecordedRequests = Arc::new(Mutex::new(Vec::new()));
    let recorded_out = Arc::clone(&recorded);
    let base_cell = Arc::new(std::sync::OnceLock::<String>::new());
    let cell = Arc::clone(&base_cell);
    let server = MockServer::new(move |req| {
        let base = cell.get().expect("fixture base set").clone();
        recorded_out
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((
                req.path.clone(),
                req.header("authorization").map(str::to_owned),
            ));
        handler(req, &base)
    });
    let _ = base_cell.set(server.base.clone());
    (server, recorded)
}

/// Loopback HTTP endpoint for the production `GET /v1/model-catalog/search`
/// route: the real handler pins `HF_API_BASE` to huggingface.co, so this
/// fixture server binds the same user-facing path and delegates to the
/// production `parse_search_params` + `search_models` with the loopback base.
#[salvo::handler]
async fn fixture_catalog_search_hoop(
    req: &mut salvo::prelude::Request,
    depot: &mut salvo::prelude::Depot,
    res: &mut salvo::prelude::Response,
    ctrl: &mut salvo::prelude::FlowCtrl,
) {
    if req.uri().path() != "/v1/model-catalog/search" {
        ctrl.call_next(req, depot, res).await;
        return;
    }
    let base = depot
        .get_typed::<String>()
        .expect("fixture catalog base")
        .clone();
    let outcome = routes::model_catalog_search::parse_search_params(req.uri().query()).map(
        |(q, _source, limit)| {
            (
                q,
                limit.unwrap_or(routes::model_catalog_search::DEFAULT_LIMIT),
            )
        },
    );
    match outcome {
        Ok((q, limit)) => {
            match routes::model_catalog_search::search_models(&base, &q, limit).await {
                Ok(page) => res.render(salvo::prelude::Json(page)),
                Err(err) => {
                    res.status_code(salvo::http::StatusCode::BAD_GATEWAY);
                    res.render(salvo::prelude::Text::Plain(err.to_string()));
                }
            }
        }
        Err(err) => {
            res.status_code(salvo::http::StatusCode::BAD_REQUEST);
            res.render(salvo::prelude::Text::Plain(err.to_string()));
        }
    }
    ctrl.skip_rest();
}

const GITHUB_ASSET: &[u8] = b"fake-github-release-asset";
const GITHUB_TAG: &str = "v1.2.3";

/// GitHub release-metadata JSON for one asset with the published digest.
fn github_release_metadata(asset_url: &str) -> MockResponse {
    let digest = sha256_hex(GITHUB_ASSET);
    let body = serde_json::json!({
        "tag_name": GITHUB_TAG,
        "assets": [{
            "name": "model.gguf",
            "size": GITHUB_ASSET.len(),
            "digest": format!("sha256:{digest}"),
            "browser_download_url": asset_url,
        }]
    });
    MockResponse {
        status: 200,
        body: body.to_string().into_bytes(),
        headers: Vec::new(),
    }
}

/// GitHub release-shaped download request for `repo`.
fn github_request_for(repo: &str) -> DownloadRequest {
    let mut request = llm_request(String::new());
    request.url = None;
    request.repo = Some(repo.to_owned());
    request.file = Some("model.gguf".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::GithubRelease);
    request.revision = Some(GITHUB_TAG.to_owned());
    request
}

/// Run one GitHub metadata+asset download and assert every outbound request
/// carried exactly `Bearer <expected>`.
async fn assert_github_bearer(
    root_tag: &str,
    default_github_env: Option<&str>,
    configure: impl FnOnce(&mut DownloadRequest),
    expected: &str,
) {
    let root = temp_root(root_tag);
    let (server, recorded) = recording_server(|req, base| {
        if req.path.contains("/releases/") {
            github_release_metadata(&format!("{base}/dl/model.gguf"))
        } else {
            MockResponse::ok(GITHUB_ASSET.to_vec())
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_github_fixture_base(&mut dl, Some(server.base.clone()));
    let dl = dl.with_download_defaults(
        None,
        None,
        default_github_env.map(str::to_owned),
        None,
        None,
    );
    let mgr = Arc::new(dl);
    let mut request = github_request_for("owner/repo");
    configure(&mut request);
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let seen = recorded
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        seen.len(),
        2,
        "{root_tag}: expected metadata + asset requests, saw {seen:?}"
    );
    let want = format!("Bearer {expected}");
    for (path, auth) in &seen {
        assert_eq!(
            auth.as_deref(),
            Some(want.as_str()),
            "{root_tag}: request {path} carried the wrong credential: {seen:?}"
        );
    }
    std::fs::remove_dir_all(&root).ok();
}

// ------------------------------------------------------------------ tests

/// One capturing log writer: every `tracing` line lands in the shared
/// buffer, so the sentinel scan covers real log output, not a guess.
struct CaptureWriter(Arc<Mutex<Vec<u8>>>);

impl Write for CaptureWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("log buffer").extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// `token_env`: the sentinel VALUE rides the outbound `Authorization`
/// header only. One fixture asserts it reaches none of the four stores:
/// a DTO, a log line, the in-memory entry cache, or the
/// `.part.meta.json` sidecar.
#[tokio::test]
async fn sentinel_token_env_never_leaks() {
    const TOKEN_ENV: &str = "HONKBOX_DL_SENTINEL_TOKEN";
    const SENTINEL: &str = "sentinel-credential-value";
    let logs = Arc::new(Mutex::new(Vec::new()));
    let writer_logs = Arc::clone(&logs);
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || CaptureWriter(Arc::clone(&writer_logs)))
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .finish();
    let _capture = tracing::subscriber::set_default(subscriber);

    let root = temp_root("sentinel");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_out = Arc::clone(&seen);
    let server = MockServer::new(move |req| {
        if let Some(auth) = req.header("authorization") {
            seen_out.lock().expect("seen").push(auth.to_owned());
        }
        MockResponse {
            status: 200,
            body: b"token-body".to_vec(),
            headers: Vec::new(),
        }
    });
    downloads::DownloadManager::set_token_env_override(TOKEN_ENV, Some(SENTINEL));

    let mgr = manager(&root);
    let mut request = llm_request(server.url("/sentinel.gguf"));
    request.token_env = Some(TOKEN_ENV.to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    // While in flight: DTO JSON, the entry cache and the meta sidecar must
    // be sentinel-free.
    for _ in 0..250 {
        if let Some(state) = mgr.state(&accepted.id)
            && state.state == DownloadStatus::Done
        {
            break;
        }
        if let Some(state) = mgr.state(&accepted.id) {
            let json = serde_json::to_string(&state).expect("state json");
            assert!(!json.contains(SENTINEL), "sentinel leaked in DTO: {json}");
            let cache = serde_json::to_string(&mgr.states()).expect("entry cache json");
            assert!(
                !cache.contains(SENTINEL),
                "sentinel leaked in entry cache: {cache}"
            );
            let meta = root.join("models/llm/sentinel.gguf.part.meta.json");
            if let Ok(raw) = std::fs::read_to_string(&meta) {
                assert!(!raw.contains(SENTINEL), "sentinel leaked in sidecar: {raw}");
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    // After completion: DTO + entry cache stay sentinel-free.
    let json = serde_json::to_string(&state).expect("state json");
    assert!(
        !json.contains(SENTINEL),
        "sentinel leaked in final DTO: {json}"
    );
    let cache = serde_json::to_string(&mgr.states()).expect("entry cache json");
    assert!(
        !cache.contains(SENTINEL),
        "sentinel leaked in final entry cache: {cache}"
    );
    // The bearer header WAS sent on the outbound fetch — exactly once,
    // exactly as `Bearer <sentinel>`.
    let seen = seen.lock().expect("seen").clone();
    assert_eq!(seen, vec![format!("Bearer {SENTINEL}")]);
    // Log lines: a probe proves the capture is live, then the whole
    // buffer is scanned for the sentinel.
    tracing::info!(target: "sentinel_probe", "capture probe");
    let logs = String::from_utf8_lossy(&logs.lock().expect("log buffer")).into_owned();
    assert!(
        logs.contains("capture probe"),
        "log capture not live: {logs}"
    );
    assert!(
        !logs.contains(SENTINEL),
        "sentinel leaked in log lines: {logs}"
    );
    downloads::DownloadManager::set_token_env_override(TOKEN_ENV, None);
    std::fs::remove_dir_all(&root).ok();
}

/// Staged-tree commit: a target that appears before the commit is
/// preserved untouched, the other components still commit, and no
/// staging directory survives.
#[tokio::test]
async fn staged_tree_race_preserves_preexisting_target() {
    let root = temp_root("staged-race");
    let config_sha = sha256_hex(b"CONFIG");
    let weights_body = gguf_bytes(b"WEIGHTS");
    let weights_sha = sha256_hex(&weights_body);
    let final_weights = root.join("models/llm/race/weights/model.gguf");
    let final_weights_in_race = final_weights.clone();
    let server = MockServer::new(move |req| {
        if req.path.starts_with("/api/models/")
            || (req.path.starts_with("/owner/repo") && !req.path.contains("/resolve/"))
        {
            let meta = hf_meta(&[
                ("config.json", &config_sha),
                ("weights/model.gguf", &weights_sha),
            ]);
            MockResponse {
                status: 200,
                body: meta.to_string().into_bytes(),
                headers: Vec::new(),
            }
        } else if req.path.ends_with("/weights/model.gguf") {
            // The race: the final target appears DURING the fetch.
            if let Some(parent) = final_weights_in_race.parent() {
                std::fs::create_dir_all(parent).expect("race dir");
            }
            std::fs::write(&final_weights_in_race, b"PRE-EXISTING").expect("race target");
            MockResponse {
                status: 200,
                body: weights_body.clone(),
                headers: Vec::new(),
            }
        } else {
            MockResponse {
                status: 200,
                body: b"CONFIG".to_vec(),
                headers: Vec::new(),
            }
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
        allow_patterns: vec!["*.json".to_owned(), "*.gguf".to_owned()],
        ignore_patterns: Vec::new(),
        destination_root: Some("race".to_owned()),
        token_env: None,
        token: None,
        expected_sha256: None,
        dry_run: None,
        resume: None,
        profile: None,
    };
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert!(state.already_present, "racing target reported preserved");
    assert_eq!(
        std::fs::read(&final_weights).expect("preserved bytes"),
        b"PRE-EXISTING",
        "the pre-existing target was overwritten"
    );
    // The commit is all-or-nothing: a preserved component publishes
    // nothing, so the uncontested sibling stays unstaged too.
    assert!(
        !root.join("models/llm/race/config.json").exists(),
        "no component may publish when the commit aborts"
    );
    let leftovers: Vec<_> = std::fs::read_dir(root.join("models/llm"))
        .expect("llm dir")
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".staging-"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "staging survived the commit: {leftovers:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A mismatched staged component fails the whole plan and leaves ZERO
/// final tree (nothing published, staging discarded).
#[tokio::test]
async fn staged_tree_mismatched_component_publishes_nothing() {
    let root = temp_root("staged-bad");
    let good_sha = sha256_hex(b"CONFIG");
    let pinned = sha256_hex(b"EXPECTED-WEIGHTS");
    let server = MockServer::new(move |req| {
        if req.path.starts_with("/api/models/")
            || (req.path.starts_with("/owner/repo") && !req.path.contains("/resolve/"))
        {
            let meta = hf_meta(&[("config.json", &good_sha), ("weights/model.gguf", &pinned)]);
            MockResponse {
                status: 200,
                body: meta.to_string().into_bytes(),
                headers: Vec::new(),
            }
        } else if req.path.ends_with("/weights/model.gguf") {
            // Wrong bytes for the pinned digest.
            MockResponse {
                status: 200,
                body: b"MISMATCHED".to_vec(),
                headers: Vec::new(),
            }
        } else {
            MockResponse {
                status: 200,
                body: b"CONFIG".to_vec(),
                headers: Vec::new(),
            }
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
        allow_patterns: vec!["*.json".to_owned(), "*.gguf".to_owned()],
        ignore_patterns: Vec::new(),
        destination_root: Some("bad".to_owned()),
        token_env: None,
        token: None,
        expected_sha256: None,
        dry_run: None,
        resume: None,
        profile: None,
    };
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;
    assert_eq!(
        state.failure_class,
        Some(DownloadFailureClass::ChecksumMismatch)
    );
    assert_eq!(
        state.verification_state,
        Some(DownloadVerificationState::Failed)
    );
    let dest = root.join("models/llm/bad");
    assert!(
        !dest.join("config.json").exists(),
        "unrelated component published"
    );
    assert!(
        !dest.join("weights/model.gguf").exists(),
        "mismatched component published"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Single-flight identity includes the revision and the expected digest:
/// the same file name with a different 40-hex revision (or different
/// `expected_sha256`) never joins — two distinct download ids.
#[tokio::test]
async fn distinct_revision_and_digest_do_not_join() {
    let root = temp_root("distinct");
    let rev_a = "a".repeat(40);
    let rev_b = "b".repeat(40);
    let sha_a = sha256_hex(b"rev-a-body");
    let sha_b = sha256_hex(b"rev-b-body");
    let rev_a_in_mock = rev_a.clone();
    let mock_a = sha_a.clone();
    let mock_b = sha_b.clone();
    let server = MockServer::new(move |req| {
        if req.path.contains("/revision/") {
            let sha = if req.path.contains(&rev_a_in_mock) {
                &mock_a
            } else {
                &mock_b
            };
            let meta = hf_meta(&[("dual.gguf", sha)]);
            MockResponse {
                status: 200,
                body: meta.to_string().into_bytes(),
                headers: Vec::new(),
            }
        } else if req.path.contains(&format!("resolve/{rev_a_in_mock}/")) {
            MockResponse {
                status: 200,
                body: b"rev-a-body".to_vec(),
                headers: Vec::new(),
            }
        } else {
            MockResponse {
                status: 200,
                body: b"rev-b-body".to_vec(),
                headers: Vec::new(),
            }
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let mut request = llm_request(String::new());
    request.repo = Some("owner/repo".to_owned());
    request.file = Some("dual.gguf".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::Hf);
    request.url = None;

    let mut first = request.clone();
    first.revision = Some(rev_a.clone());
    let mut second = request.clone();
    second.revision = Some(rev_b.clone());
    let a = mgr.enqueue(first).await.expect("enqueue rev A");
    wait_state(&mgr, &a.id, |s| s == &DownloadStatus::Done).await;
    // A distinct revision for the same path never joins `a`: the committed
    // rev-A file is verified against rev B expectations and REFUSED as a
    // target conflict — the old pull is preserved byte-for-byte.
    assert!(matches!(
        mgr.enqueue(second).await,
        Err(downloads::EnqueueError::TargetConflict(_))
    ));

    // Distinct digests on the same URL are equally non-joining.
    let mut digest_one = llm_request(server.url("/digest.gguf"));
    digest_one.expected_sha256 = Some(sha_a);
    let mut digest_two = llm_request(server.url("/digest.gguf"));
    digest_two.expected_sha256 = Some(sha_b);
    let c = mgr.enqueue(digest_one).await.expect("enqueue digest A");
    assert_ne!(a.id, c.id);
    wait_state(&mgr, &a.id, |s| s == &DownloadStatus::Done).await;
    // The mock serves `rev-b-body` for the bare URL: the rev-A-digest pull
    // must fail the checksum — it never joined `b` (distinct digest), and
    // its cleanup never touches a concurrent pull of the same target.
    wait_state(&mgr, &c.id, |s| s == &DownloadStatus::Failed).await;
    // Sequential retry with the matching digest commits on the same target.
    let d = mgr.enqueue(digest_two).await.expect("enqueue digest B");
    wait_state(&mgr, &d.id, |s| s == &DownloadStatus::Done).await;
    std::fs::remove_dir_all(&root).ok();
}

/// Failure taxonomy over the DTO: checksum mismatch names
/// `checksum_mismatch` with `verification_state: failed`; a non-resumable
/// 200 fallback advertises `resumable: false` with a reason.
#[tokio::test]
async fn failure_taxonomy_and_verification_dtos() {
    let root = temp_root("taxonomy");
    // Checksum mismatch (enforced digest disagrees with the body).
    let server_bad = MockServer::new(|_| MockResponse {
        status: 200,
        body: b"real-body".to_vec(),
        headers: Vec::new(),
    });
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue_with_sha(
            DownloadKind::Llm,
            server_bad.url("/mismatch.gguf"),
            Some(sha256_hex(b"not-the-body")),
        )
        .await
        .expect("enqueue with sha");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;
    assert_eq!(
        state.failure_class,
        Some(DownloadFailureClass::ChecksumMismatch)
    );
    assert_eq!(
        state.verification_state,
        Some(DownloadVerificationState::Failed)
    );
    assert!(
        state
            .error
            .as_deref()
            .is_some_and(|e| e.contains("checksum")),
        "error text: {:?}",
        state.error
    );

    // Non-resumable 200 fallback on a resumed pull: orphan `.part`, no
    // meta sidecar, no validator headers in the answer.
    let body = b"fresh-body".to_vec();
    let server_ok = MockServer::new(move |_| MockResponse {
        status: 200,
        body: body.clone(),
        headers: Vec::new(),
    });
    let url = server_ok.url("/nometa.gguf");
    let target = root.join("models/llm/nometa.gguf");
    std::fs::create_dir_all(target.parent().expect("dir")).expect("dir");
    std::fs::write(root.join("models/llm/nometa.gguf.part"), b"stale").expect("orphan part");
    let accepted = mgr.enqueue(llm_request(url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert!(
        !state.resumable,
        "200 fallback without validators is not resumable"
    );
    assert!(
        state
            .resumable_reason
            .as_deref()
            .is_some_and(|r| !r.is_empty()),
        "resumable_reason must explain the fallback: {:?}",
        state.resumable_reason
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Prepare gate over HTTP: while a required slug's download is in
/// flight, the chat route refuses 503 `deps_downloading` naming the slug
/// BEFORE any job record exists (`GET /v1/jobs` stays empty, no
/// `X-Job-Id`). Once the download commits, the refusal disappears.
#[tokio::test]
async fn prepare_gate_refuses_downloading_slug_before_any_job() {
    let root = temp_root("prepare-gate");
    let body = vec![0xAB; 8 * 1024];
    let server = MockServer::new(move |_| MockResponse {
        status: 200,
        body: body.clone(),
        headers: Vec::new(),
    });
    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("/gated.gguf")))
        .await
        .expect("enqueue gated slug");
    let slug = "llm:models/llm/gated.gguf";

    // Gate semantics on the supervisor, then over the HTTP route.
    let catalog = honkbox_api_types::ModelCatalog {
        object: "list".to_owned(),
        data: Vec::new(),
    };
    let deps = mgr
        .check_model_ready(std::slice::from_ref(&slug), &catalog)
        .expect_err("downloading slug refused");
    assert_eq!(deps.downloading, vec![slug]);

    let server_app = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        Arc::clone(&mgr),
    ))))
    .await;
    let chat = serde_json::json!({
        "model": slug,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let response = server_app.post_json("/v1/chat/completions", &chat).await;
    assert_eq!(response.status, StatusCode::SERVICE_UNAVAILABLE);
    let text = response.text();
    assert!(text.contains("deps_downloading"), "503 body: {text}");
    assert!(
        text.contains("gated.gguf"),
        "503 must name the slug: {text}"
    );
    assert!(
        !response.headers.contains_key("x-job-id"),
        "a refused request must not carry a job id"
    );
    let jobs = server_app.get("/v1/jobs").await;
    assert_eq!(jobs.status, StatusCode::OK);
    assert!(
        !jobs.text().contains("gated.gguf") && !jobs.text().contains("Chat"),
        "no job record may exist on refusal: {}",
        jobs.text()
    );

    // Once the download commits, the 503 disappears (the slug is now
    // downloading-free; chat answers with its normal unknown-model 400
    // against the empty test catalog).
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    // Terminal download leaves the slug merely MISSING against the empty
    // test catalog — refused, but with an empty `downloading` list, so the
    // route proceeds to its normal unknown-model answer.
    let deps = mgr
        .check_model_ready(std::slice::from_ref(&slug), &catalog)
        .expect_err("slug still missing from the empty catalog");
    assert!(deps.downloading.is_empty(), "{deps:?}");
    let response = server_app.post_json("/v1/chat/completions", &chat).await;
    assert_ne!(response.status, StatusCode::SERVICE_UNAVAILABLE);
    server_app.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

/// An unavailable HF metadata call FAILS the enqueue with the named
/// `Metadata` class instead of silently proceeding unverified.
#[tokio::test]
async fn hf_metadata_unavailable_fails_enqueue() {
    let root = temp_root("hf-meta-unavailable");
    let server = MockServer::new(|_| MockResponse {
        status: 500,
        body: b"boom".to_vec(),
        headers: Vec::new(),
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let mut request = llm_request(String::new());
    request.repo = Some("owner/repo".to_owned());
    request.file = Some("m.gguf".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::Hf);
    request.url = None;
    let err = mgr.enqueue(request).await.expect_err("metadata 500 fails");
    assert!(
        matches!(err, downloads::EnqueueError::Metadata(_)),
        "want named metadata class, got {err:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Metadata that is available but publishes no digest proceeds unverified:
/// `digest_source` stays `None` / `NotRequested`, distinct from unavailable.
#[tokio::test]
async fn hf_metadata_without_digest_proceeds_unverified() {
    let root = temp_root("hf-meta-nodigest");
    let server = MockServer::new(|req| {
        if req.path.contains("/resolve/") {
            MockResponse {
                status: 200,
                body: b"plain-body".to_vec(),
                headers: Vec::new(),
            }
        } else {
            let meta = serde_json::json!({
                "siblings": [{"rfilename": "m.gguf", "size": 10}]
            });
            MockResponse {
                status: 200,
                body: meta.to_string().into_bytes(),
                headers: Vec::new(),
            }
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let mut request = llm_request(String::new());
    request.repo = Some("owner/repo".to_owned());
    request.file = Some("m.gguf".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::Hf);
    request.url = None;
    let accepted = mgr.enqueue(request).await.expect("enqueue without digest");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.digest_source, None);
    // `NotRequested` is the DTO spelling of `None` (nothing to verify).
    assert_eq!(state.verification_state, None);
    std::fs::remove_dir_all(&root).ok();
}

/// A tree component whose repo publishes only `lfs.oid` carries that digest
/// into verification (it must not land as `NotRequested`): wrong bytes fail
/// the whole staged plan.
#[tokio::test]
async fn hf_tree_component_oid_digest_is_enforced() {
    let root = temp_root("hf-tree-oid");
    let good = gguf_bytes(b"WEIGHTS");
    let oid = sha256_hex(&good);
    let server = MockServer::new(move |req| {
        if req.path.contains("/resolve/") {
            MockResponse {
                status: 200,
                body: b"WRONG-BYTES".to_vec(),
                headers: Vec::new(),
            }
        } else {
            let meta = serde_json::json!({
                "siblings": [{
                    "rfilename": "weights/model.gguf",
                    "size": good.len(),
                    "lfs": {"oid": oid, "size": good.len()}
                }]
            });
            MockResponse {
                status: 200,
                body: meta.to_string().into_bytes(),
                headers: Vec::new(),
            }
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let mut request = llm_request(String::new());
    request.repo = Some("owner/repo".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::Hf);
    request.url = None;
    request.allow_patterns = vec!["*.gguf".to_owned()];
    request.destination_root = Some("oid-tree".to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue tree");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;
    assert_eq!(
        state.failure_class,
        Some(DownloadFailureClass::ChecksumMismatch)
    );
    std::fs::remove_dir_all(&root).ok();
}

// --------------------------------------- precedence / sentinel / gated crawl

/// Captures formatted log lines. Installed as the process-global default
/// subscriber ONCE for the whole test binary: the per-thread
/// `set_default` would miss the download work that runs inside
/// `tokio::spawn` on other runtime threads.
#[derive(Clone)]
struct LogCapture(Arc<Mutex<Vec<String>>>);

struct LogWriter(Arc<Mutex<Vec<String>>>);

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogCapture {
    type Writer = LogWriter;

    fn make_writer(&'a self) -> Self::Writer {
        LogWriter(Arc::clone(&self.0))
    }
}

impl std::io::Write for LogWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .expect("log capture")
            .push(String::from_utf8_lossy(buf).into_owned());
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

static GLOBAL_LOG_CAPTURE: OnceLock<Arc<Mutex<Vec<String>>>> = OnceLock::new();
static GLOBAL_LOG_SUBSCRIBER: std::sync::Once = std::sync::Once::new();

/// The process-global capture buffer, installing the capturing subscriber
/// exactly once on first use. `set_global_default` would panic if any
/// other test already installed one, so the install is best-effort: if it
/// loses the race the existing global subscriber stays (and this test
/// binary installs none of its own outside this helper), so the buffer
/// still fills from whichever capture won.
fn global_log_capture() -> Arc<Mutex<Vec<String>>> {
    GLOBAL_LOG_SUBSCRIBER.call_once(|| {
        let capture = Arc::new(Mutex::new(Vec::new()));
        GLOBAL_LOG_CAPTURE.set(Arc::clone(&capture)).ok();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_writer(LogCapture(capture))
            .finish();
        let _ = tracing::subscriber::set_global_default(subscriber);
    });
    GLOBAL_LOG_CAPTURE
        .get()
        .expect("global capture installed")
        .clone()
}

/// RAII for the global test token-env override: clears on drop so a
/// failing assertion cannot leak the override into parallel tests.
struct TokenEnvGuard(&'static str);

impl TokenEnvGuard {
    fn set(name: &'static str, value: &str) -> Self {
        downloads::DownloadManager::set_token_env_override(name, Some(value));
        Self(name)
    }
}

impl Drop for TokenEnvGuard {
    fn drop(&mut self) {
        downloads::DownloadManager::set_token_env_override(self.0, None);
    }
}

/// Recorded `(path, Authorization)` pairs from one mock server.
type SeenAuth = Arc<Mutex<Vec<(String, Option<String>)>>>;

/// One HF file download against a fresh loopback fixture that records every
/// Authorization header. `defaults_env` configures the operator default
/// token-env NAME on the manager; `request_env` sets the request's
/// `token_env`. Values are resolved from the global test override map.
async fn run_hf_arm(
    root: &Path,
    destination: &str,
    defaults_env: Option<&str>,
    request_env: Option<&str>,
) -> Vec<(String, Option<String>)> {
    let seen: SeenAuth = Arc::new(Mutex::new(Vec::new()));
    let seen_out = Arc::clone(&seen);
    let server = MockServer::new(move |req| {
        seen_out.lock().expect("seen").push((
            req.path.clone(),
            req.header("authorization").map(str::to_owned),
        ));
        if req.path.contains("/resolve/") {
            MockResponse {
                headers: Vec::new(),
                status: 200,
                body: gguf_bytes(b"arm-body"),
            }
        } else {
            let meta = serde_json::json!({"siblings": [{"rfilename": "m.gguf"}]});
            MockResponse {
                headers: Vec::new(),
                status: 200,
                body: meta.to_string().into_bytes(),
            }
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    dl.set_hf_fixture_base(Some(server.base.clone()));
    if let Some(name) = defaults_env {
        dl = dl.with_download_defaults(Some(name.to_owned()), None, None, None, None);
    }
    let mgr = Arc::new(dl);
    let mut request = llm_request(String::new());
    request.repo = Some("owner/repo".to_owned());
    request.file = Some("m.gguf".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::Hf);
    request.url = None;
    request.destination_root = Some(destination.to_owned());
    request.token_env = request_env.map(str::to_owned);
    let accepted = mgr.enqueue(request).await.expect("enqueue arm");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    std::mem::take(&mut *seen.lock().expect("seen"))
}

/// The fetch request of a recorded arm (the `/resolve/` hit).
fn fetch_auth(seen: &[(String, Option<String>)]) -> Option<String> {
    seen.iter()
        .find(|(path, _)| path.contains("/resolve/"))
        .map(|(_, auth)| auth.clone())
        .expect("resolve fetch seen")
}

/// The documented precedence chain, exercised for all three arms over the
/// HF provider: (1) a request `token_env` beats the operator default,
/// (2) the operator default applies when the request names nothing, and
/// (3) with neither configured the fetch is anonymous (no Authorization
/// header at all).
#[tokio::test]
async fn token_precedence_request_beats_default_beats_anonymous() {
    const DEFAULT_ENV: &str = "HONKBOX_DL_PRECEDENCE_HF_DEFAULT";
    const REQUEST_ENV: &str = "HONKBOX_DL_PRECEDENCE_HF_REQUEST";
    let root = temp_root("precedence");
    let _default_guard = TokenEnvGuard::set(DEFAULT_ENV, "operator-default-value");
    let _request_guard = TokenEnvGuard::set(REQUEST_ENV, "request-token-value");

    // Arm 1 — request `token_env` wins over the operator default.
    let seen = run_hf_arm(&root, "arm1", Some(DEFAULT_ENV), Some(REQUEST_ENV)).await;
    assert_eq!(
        fetch_auth(&seen),
        Some("Bearer request-token-value".to_owned()),
        "request token_env must beat the operator default"
    );
    // The metadata call rides the same resolved credential.
    assert!(
        seen.iter().any(|(path, auth)| !path.contains("/resolve/")
            && auth.as_deref() == Some("Bearer request-token-value")),
        "metadata call must carry the request credential"
    );

    // Arm 2 — no request `token_env`: the operator default applies.
    let seen = run_hf_arm(&root, "arm2", Some(DEFAULT_ENV), None).await;
    assert_eq!(
        fetch_auth(&seen),
        Some("Bearer operator-default-value".to_owned()),
        "operator default must apply when the request names nothing"
    );

    // Arm 3 — neither configured: anonymous (no Authorization header).
    let seen = run_hf_arm(&root, "arm3", None, None).await;
    assert_eq!(
        fetch_auth(&seen),
        None,
        "anonymous is the default when no credential is configured"
    );

    std::fs::remove_dir_all(&root).ok();
}

/// One fixture, four assertions: while a sentinel credential VALUE is live
/// in the process, it appears in no DTO JSON, no log line, no
/// provider-metadata cache entry, and no `.part.meta.json` sidecar (the
/// sidecar survives the deliberately truncated fetch). The
/// log capture is proven live by a probe event before the absence
/// assertions are trusted; the cache assertion is a second identical
/// catalog search provably served from the bounded in-process cache (the
/// provider saw exactly one request) whose cached DTO serializes
/// sentinel-free — cache keys and values never carry credentials.
#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn sentinel_value_absent_from_dto_log_cache_entry_and_sidecar() {
    const TOKEN_ENV: &str = "HONKBOX_DL_SENTINEL_ALL_FOUR";
    const SENTINEL: &str = "sentinel-credential-all-four";
    let capture = LogCapture(global_log_capture());
    // Prove the GLOBAL capture covers spawned work (the download runs
    // inside `tokio::spawn`) before trusting the absence assertions.
    tokio::spawn(async {
        tracing::warn!("spawned-log-capture-probe");
    });
    let mut probe_seen = false;
    for _ in 0..250 {
        if capture
            .0
            .lock()
            .expect("logs")
            .iter()
            .any(|line| line.contains("spawned-log-capture-probe"))
        {
            probe_seen = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        probe_seen,
        "the global log capture does not cover tokio::spawn work"
    );

    let _token_guard = TokenEnvGuard::set(TOKEN_ENV, SENTINEL);
    let root = temp_root("sentinel-four");
    let seen = Arc::new(Mutex::new(Vec::new()));
    // Raw loopback fixture: the resolve answer declares a longer
    // Content-Length than it sends, so the fetch FAILS after the headers
    // landed and the .part.meta.json sidecar survives for inspection.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("loopback addr");
    let base = format!("http://{addr}");
    let meta_body = serde_json::json!({"siblings": [{"rfilename": "four.gguf"}]}).to_string();
    let meta_resp = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{meta_body}",
        meta_body.len()
    )
    .into_bytes();
    let fetch_body = gguf_bytes(b"four-body");
    let truncated_head = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/octet-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        fetch_body.len() + 64
    )
    .into_bytes();
    let seen_in = Arc::clone(&seen);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten().take(4) {
            let mut stream = stream;
            let Some(req) = read_request(&mut stream) else {
                continue;
            };
            if let Some(auth) = req.header("authorization") {
                seen_in.lock().expect("seen").push(auth.to_owned());
            }
            let response = if req.path.contains("/resolve/") {
                let mut raw = truncated_head.clone();
                raw.extend_from_slice(&fetch_body);
                raw
            } else {
                meta_resp.clone()
            };
            let _ = stream.write_all(&response);
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    dl.set_hf_fixture_base(Some(base.clone()));
    let mgr = Arc::new(dl);
    let mut request = llm_request(String::new());
    request.repo = Some("owner/repo".to_owned());
    request.file = Some("four.gguf".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::Hf);
    request.url = None;
    request.token_env = Some(TOKEN_ENV.to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;
    // The truncated fetch body is a retryable transport error, so
    // `fetch_one` retries once: metadata + fetch are each sent twice,
    // every time bearing the sentinel and nothing else.
    let seen = seen.lock().expect("seen").clone();
    let expected_auth = format!("Bearer {SENTINEL}");
    assert_eq!(seen.len(), 4, "two attempts x (metadata + fetch): {seen:?}");
    assert!(
        seen.iter().all(|auth| auth == &expected_auth),
        "unexpected auth header: {seen:?}"
    );

    // (1) DTO (the failed state) and (4) the surviving .part.meta.json
    // sidecar (a failed pull keeps it for resume).
    let json = serde_json::to_string(&state).expect("state json");
    assert!(!json.contains(SENTINEL), "sentinel leaked in DTO: {json}");
    let meta_path = root.join("models/llm/four.gguf.part.meta.json");
    let sidecar = std::fs::read_to_string(&meta_path).expect("sidecar survives a failed pull");
    assert!(
        !sidecar.contains(SENTINEL),
        "sentinel leaked in sidecar: {sidecar}"
    );

    // (2) Log lines: nothing the pipeline logged carried the value.
    for line in capture.0.lock().expect("logs").iter() {
        assert!(!line.contains(SENTINEL), "sentinel leaked in log: {line}");
    }

    // (3) Cache entry: first search fills the cache, second identical
    // search is provably served from it (provider hit count stays 1),
    // and the cached value serializes sentinel-free.
    let page_body = r#"[{"id": "org/sentinel-probe", "downloads": 1}]"#;
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("loopback addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let response = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{page_body}",
        page_body.len()
    );
    let counter = Arc::clone(&hits);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten().take(4) {
            let mut stream = stream;
            counter.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(response.as_bytes());
        }
    });
    let base = format!("http://{addr}");
    routes::model_catalog_search::search_models(&base, "sentinel-cache-probe", 5)
        .await
        .expect("first search");
    let cached = routes::model_catalog_search::search_models(&base, "sentinel-cache-probe", 5)
        .await
        .expect("cached search");
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "second lookup must be served from the cache"
    );
    let cached_json = serde_json::to_string(&cached).expect("cached dto json");
    assert!(
        !cached_json.contains(SENTINEL),
        "sentinel leaked in cache entry"
    );

    std::fs::remove_dir_all(&root).ok();
}

/// A gated fake provider refuses anonymous metadata with 401: the same
/// repo succeeds end-to-end when a token is configured, and without one
/// the enqueue fails closed with the named `Metadata` class (anonymous
/// stays the default — nothing impersonates credentials).
#[tokio::test]
async fn gated_metadata_succeeds_with_token_and_fails_closed_anonymous() {
    const GATED_ENV: &str = "HONKBOX_DL_GATED_TOKEN";
    let root = temp_root("gated-meta");
    let seen: SeenAuth = Arc::new(Mutex::new(Vec::new()));
    let seen_out = Arc::clone(&seen);
    let server = MockServer::new(move |req| {
        seen_out.lock().expect("seen").push((
            req.path.clone(),
            req.header("authorization").map(str::to_owned),
        ));
        if req.path.contains("/resolve/") {
            MockResponse {
                headers: Vec::new(),
                status: 200,
                body: gguf_bytes(b"gated-body"),
            }
        } else if req.header("authorization") == Some("Bearer gate-token") {
            let meta = serde_json::json!({"siblings": [{"rfilename": "gated.gguf"}]});
            MockResponse {
                headers: Vec::new(),
                status: 200,
                body: meta.to_string().into_bytes(),
            }
        } else {
            MockResponse {
                headers: Vec::new(),
                status: 401,
                body: b"gated".to_vec(),
            }
        }
    });
    let _token_guard = TokenEnvGuard::set(GATED_ENV, "gate-token");
    let make_manager = || {
        let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
            .expect("download manager");
        dl.set_hf_fixture_base(Some(server.base.clone()));
        Arc::new(dl)
    };

    // With a token: metadata 200, fetch 200, download commits.
    let mgr = make_manager();
    let mut request = llm_request(String::new());
    request.repo = Some("owner/gated".to_owned());
    request.file = Some("gated.gguf".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::Hf);
    request.url = None;
    request.destination_root = Some("with-token".to_owned());
    request.token_env = Some(GATED_ENV.to_owned());
    let accepted = mgr
        .enqueue(request)
        .await
        .expect("gated metadata with token");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert!(
        seen.lock()
            .expect("seen")
            .iter()
            .any(|(path, auth)| !path.contains("/resolve/")
                && auth.as_deref() == Some("Bearer gate-token")),
        "the metadata call must carry the bearer token"
    );

    // Anonymous (no token, no default): the gated metadata 401 fails the
    // enqueue closed with the named `Metadata` class.
    let anon = make_manager();
    let mut request = llm_request(String::new());
    request.repo = Some("owner/gated".to_owned());
    request.file = Some("gated.gguf".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::Hf);
    request.url = None;
    request.destination_root = Some("anonymous".to_owned());
    let err = anon
        .enqueue(request)
        .await
        .expect_err("anonymous is refused");
    assert!(
        matches!(err, downloads::EnqueueError::Metadata(_)),
        "want named metadata class, got {err:?}"
    );

    std::fs::remove_dir_all(&root).ok();
}

/// No startup crawl: manager and HTTP server are up and an unrelated
/// request is served, yet ZERO provider requests happen before the first
/// user action (the download enqueue); that action then visibly reaches
/// the provider exactly once for metadata and once for the fetch.
#[tokio::test]
async fn zero_provider_requests_before_first_user_action() {
    let root = temp_root("zero-crawl");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_out = Arc::clone(&hits);
    let server = MockServer::new(move |req| {
        hits_out.fetch_add(1, Ordering::SeqCst);
        if req.path.contains("/resolve/") {
            MockResponse {
                headers: Vec::new(),
                status: 200,
                body: gguf_bytes(b"crawl-body"),
            }
        } else {
            let meta = serde_json::json!({"siblings": [{"rfilename": "crawl.gguf"}]});
            MockResponse {
                headers: Vec::new(),
                status: 200,
                body: meta.to_string().into_bytes(),
            }
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    dl.set_hf_fixture_base(Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let app = TestServer::start(salvo_app::router(&Arc::new(app_config(
        &root,
        Arc::clone(&mgr),
    ))))
    .await;
    // Startup plus one unrelated user request must not touch the provider.
    let jobs = app.get("/v1/jobs").await;
    assert_eq!(jobs.status, StatusCode::OK);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "startup crawled the provider before any user action"
    );

    // The first user action DOES reach the provider.
    let mut request = llm_request(String::new());
    request.repo = Some("owner/repo".to_owned());
    request.file = Some("crawl.gguf".to_owned());
    request.provider = Some(honkbox_api_types::DownloadProvider::Hf);
    request.url = None;
    request.destination_root = Some("crawl".to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        2,
        "exactly the metadata call and the fetch may reach the provider"
    );
    app.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}
// ------------------------------------------------- provider credentials

/// GitHub release loopback fixture: release metadata for `owner/repo@v1`
/// advertising one asset `model.gguf`, whose bytes come from a second
/// loopback host. Gated metadata answers 401 unless the request carries an
/// `Authorization` header. Every request's `authorization` header is
/// recorded in order (metadata call first, then the asset fetch).
struct GithubFixture {
    base: String,
    auth_seen: Arc<Mutex<Vec<Option<String>>>>,
}

impl GithubFixture {
    fn drain_auth(&self) -> Vec<Option<String>> {
        std::mem::take(&mut *self.auth_seen.lock().expect("auth log"))
    }
}

fn github_fixture(gated: bool) -> GithubFixture {
    const ASSET: &[u8] = b"github-asset-body";
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let base = format!("http://{}", listener.local_addr().expect("mock addr"));
    let metadata = format!(
        "{{\"tag_name\":\"v1\",\"assets\":[{{\"name\":\"model.gguf\",\"size\":{},\
         \"digest\":\"sha256:{}\",\"browser_download_url\":\"{base}/dl/model.gguf\"}}]}}",
        ASSET.len(),
        sha256_hex(ASSET),
    );
    let auth_seen: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&auth_seen);
    let server = MockServer::serve(listener, move |req| {
        recorded
            .lock()
            .expect("auth log")
            .push(req.header("authorization").map(str::to_owned));
        if req.path.contains("/releases/") {
            if gated && req.header("authorization").is_none() {
                return MockResponse {
                    headers: Vec::new(),
                    status: 401,
                    body: b"requires a credential".to_vec(),
                };
            }
            MockResponse {
                headers: Vec::new(),
                status: 200,
                body: metadata.clone().into_bytes(),
            }
        } else {
            MockResponse {
                headers: Vec::new(),
                status: 200,
                body: ASSET.to_vec(),
            }
        }
    });
    GithubFixture {
        base: server.base,
        auth_seen,
    }
}

/// GitHub release request for the fixture's single asset.
fn github_request() -> DownloadRequest {
    DownloadRequest {
        provider: Some(DownloadProvider::GithubRelease),
        repo: Some("owner/repo".to_owned()),
        file: Some("model.gguf".to_owned()),
        revision: Some("v1".to_owned()),
        url: None,
        ..llm_request(String::new())
    }
}

/// Fixture supervisor with the GitHub metadata base and an optional
/// `[downloads] github_token_env` operator default.
fn github_manager(
    root: &Path,
    base: &str,
    github_default: Option<&str>,
) -> Arc<downloads::DownloadManager> {
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    dl.set_github_fixture_base(Some(base.to_owned()));
    Arc::new(dl.with_download_defaults(None, None, github_default.map(str::to_owned), None, None))
}

/// The credential precedence chain, all three arms over the loopback
/// GitHub fixture: explicit per-request `token` > request `token_env` value
/// > `[downloads]` operator default. Both the metadata call and the asset
/// fetch carry the winning credential, and nothing else.
#[tokio::test]
async fn provider_token_precedence_explicit_then_request_env_then_operator_default() {
    const REQUEST_ENV: &str = "HONKBOX_DL_PRECEDENCE_REQUEST";
    const OPERATOR_ENV: &str = "HONKBOX_DL_PRECEDENCE_OPERATOR";
    let root = temp_root("token-precedence");
    let fixture = github_fixture(false);
    let mgr = github_manager(&root, &fixture.base, Some(OPERATOR_ENV));
    downloads::DownloadManager::set_token_env_override(REQUEST_ENV, Some("request-env-value"));
    downloads::DownloadManager::set_token_env_override(
        OPERATOR_ENV,
        Some("operator-default-value"),
    );

    // Arm 1: the explicit per-request VALUE wins over both env sources.
    let mut req = github_request();
    req.token = Some("explicit-token-value".to_owned());
    req.token_env = Some(REQUEST_ENV.to_owned());
    req.destination_root = Some("arm-explicit".to_owned());
    let accepted = mgr.enqueue(req).await.expect("explicit token enqueue");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let seen = fixture.drain_auth();
    assert!(seen.len() >= 2, "metadata + fetch expected: {seen:?}");
    assert!(
        seen.iter()
            .all(|auth| auth.as_deref() == Some("Bearer explicit-token-value")),
        "{seen:?}"
    );

    // Arm 2: no VALUE, so the env value behind the request's NAME wins.
    let mut req = github_request();
    req.token_env = Some(REQUEST_ENV.to_owned());
    req.destination_root = Some("arm-request-env".to_owned());
    let accepted = mgr.enqueue(req).await.expect("request env enqueue");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let seen = fixture.drain_auth();
    assert!(seen.len() >= 2, "metadata + fetch expected: {seen:?}");
    assert!(
        seen.iter()
            .all(|auth| auth.as_deref() == Some("Bearer request-env-value")),
        "{seen:?}"
    );

    // Arm 3: the request names neither, so the operator default applies.
    let mut req = github_request();
    req.destination_root = Some("arm-operator-default".to_owned());
    let accepted = mgr.enqueue(req).await.expect("operator default enqueue");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let seen = fixture.drain_auth();
    assert!(seen.len() >= 2, "metadata + fetch expected: {seen:?}");
    assert!(
        seen.iter()
            .all(|auth| auth.as_deref() == Some("Bearer operator-default-value")),
        "{seen:?}"
    );

    downloads::DownloadManager::set_token_env_override(REQUEST_ENV, None);
    downloads::DownloadManager::set_token_env_override(OPERATOR_ENV, None);
    std::fs::remove_dir_all(&root).ok();
}

/// Private/gated provider metadata: a token opens the gated GitHub fixture,
/// while an anonymous request stays the default (no credential invented)
/// and fails closed with the named `Metadata` class.
#[tokio::test]
async fn gated_provider_metadata_succeeds_with_token_and_stays_anonymous_by_default() {
    let root = temp_root("gated-metadata");
    let fixture = github_fixture(true);
    let mgr = github_manager(&root, &fixture.base, None);

    // Anonymous is the default: no token, no token_env, no operator default.
    let err = mgr
        .enqueue(github_request())
        .await
        .expect_err("gated metadata without a credential");
    assert!(
        matches!(err, downloads::EnqueueError::Metadata(_)),
        "want named metadata class, got {err:?}"
    );
    assert_eq!(
        fixture.drain_auth(),
        vec![None],
        "anonymous request must not invent a bearer"
    );

    // The same gated metadata succeeds once a token is supplied.
    let mut req = github_request();
    req.token = Some("gated-token-value".to_owned());
    let accepted = mgr.enqueue(req).await.expect("gated metadata with token");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let seen = fixture.drain_auth();
    assert_eq!(
        seen.first().and_then(|auth| auth.as_deref()),
        Some("Bearer gated-token-value"),
        "{seen:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// No startup crawl: constructing the supervisor and its route config
/// contacts no provider; the first user action (an enqueue) is what does.
#[tokio::test]
async fn no_provider_requests_before_the_first_user_action() {
    let root = temp_root("no-startup-crawl");
    let fixture = github_fixture(false);
    let mgr = github_manager(&root, &fixture.base, None);
    let _config = app_config(&root, Arc::clone(&mgr));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        fixture.drain_auth().is_empty(),
        "provider was contacted before any user action"
    );
    let accepted = mgr.enqueue(github_request()).await.expect("enqueue");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert!(
        !fixture.drain_auth().is_empty(),
        "enqueue performed no provider call"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A single-file provider download with a `destination_root` still fetches
/// from the provider host (never a rebuilt HF repo URL) and carries the
/// credential only there.
#[tokio::test]
async fn provider_destination_root_keeps_the_provider_host() {
    let root = temp_root("dest-root-host");
    let fixture = github_fixture(false);
    let mgr = github_manager(&root, &fixture.base, None);
    let mut req = github_request();
    req.token = Some("destination-root-token".to_owned());
    req.destination_root = Some("sub".to_owned());
    let accepted = mgr.enqueue(req).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(state.target_path.as_deref(), Some("llm/sub/model.gguf"));
    let seen = fixture.drain_auth();
    assert_eq!(
        seen,
        vec![
            Some("Bearer destination-root-token".to_owned()),
            Some("Bearer destination-root-token".to_owned()),
        ],
        "{seen:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}
/// Acceptance box 1, arm 1: a per-request `token` VALUE outranks the
/// per-request `token_env` env value and the operator default.
#[tokio::test]
async fn precedence_arm1_per_request_token_wins() {
    const REQUEST_ENV: &str = "HONKBOX_DL_PRECEDENCE_ARM1_REQUEST";
    const DEFAULT_ENV: &str = "HONKBOX_DL_PRECEDENCE_ARM1_DEFAULT";
    let _request_env = TokenEnvGuard::set(REQUEST_ENV, "request-env-value");
    let _default_env = TokenEnvGuard::set(DEFAULT_ENV, "operator-default-value");
    assert_github_bearer(
        "precedence-arm1",
        Some(DEFAULT_ENV),
        |request| {
            request.token = Some("per-request-value".to_owned());
            request.token_env = Some(REQUEST_ENV.to_owned());
        },
        "per-request-value",
    )
    .await;
}

/// Acceptance box 1, arm 2: the env value behind the per-request
/// `token_env` NAME outranks the operator default.
#[tokio::test]
async fn precedence_arm2_request_token_env_wins() {
    const REQUEST_ENV: &str = "HONKBOX_DL_PRECEDENCE_ARM2_REQUEST";
    const DEFAULT_ENV: &str = "HONKBOX_DL_PRECEDENCE_ARM2_DEFAULT";
    let _request_env = TokenEnvGuard::set(REQUEST_ENV, "request-env-value");
    let _default_env = TokenEnvGuard::set(DEFAULT_ENV, "operator-default-value");
    assert_github_bearer(
        "precedence-arm2",
        Some(DEFAULT_ENV),
        |request| {
            request.token_env = Some(REQUEST_ENV.to_owned());
        },
        "request-env-value",
    )
    .await;
}

/// Acceptance box 1, arm 3: operator default `[downloads] github_token_env`
/// supplies the credential when the request omits both token fields.
#[tokio::test]
async fn precedence_arm3_operator_default_wins() {
    const DEFAULT_ENV: &str = "HONKBOX_DL_PRECEDENCE_ARM3_DEFAULT";
    let _default_env = TokenEnvGuard::set(DEFAULT_ENV, "operator-default-value");
    assert_github_bearer(
        "precedence-arm3",
        Some(DEFAULT_ENV),
        |_| {},
        "operator-default-value",
    )
    .await;
}

/// Acceptance box 2 (partial): ONE fixture asserts a sentinel credential
/// VALUE appears in no DTO JSON, captured log line, or artifact sidecar
/// (while it IS sent outbound where expected). The provider-metadata cache
/// surface is not exercised here: `search_models` has no credential input,
/// and the catalog route never reads Authorization, so no token-bearing path
/// into the cached value exists.
#[tokio::test(flavor = "current_thread")]
async fn sentinel_token_absent_from_dto_log_and_sidecar() {
    const TOKEN_ENV: &str = "HONKBOX_DL_BOX2_SENTINEL";
    const SENTINEL: &str = "box2-sentinel-secret-value";
    let _guard = TokenEnvGuard::set(TOKEN_ENV, SENTINEL);
    let root = temp_root("box2-sentinel");
    let (server, recorded) = recording_server(|req, base| {
        if req.path.contains("/releases/") {
            github_release_metadata(&format!("{base}/dl/model.gguf"))
        } else if req.path == "/dl/model.gguf" {
            let port = base.rsplit(':').next().expect("fixture port");
            MockResponse {
                status: 302,
                body: Vec::new(),
                headers: vec![(
                    "Location".to_owned(),
                    format!("http://localhost:{port}/cdn/model.gguf"),
                )],
            }
        } else if req.path == "/cdn/model.gguf" {
            MockResponse::ok(GITHUB_ASSET.to_vec())
        } else {
            MockResponse {
                status: 404,
                body: Vec::new(),
                headers: Vec::new(),
            }
        }
    });

    let logs = Cg2LogCapture::new();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(logs.clone())
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .finish();
    let _dispatch = tracing::subscriber::set_default(subscriber);

    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_github_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let mut request = github_request_for("owner/repo");
    request.token_env = Some(TOKEN_ENV.to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;

    // The sentinel rode the outbound metadata + same-host fetch requests and
    // was dropped on the cross-host redirect hop (which logs a warning).
    let seen = recorded
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let bearer = format!("Bearer {SENTINEL}");
    assert!(
        seen.iter()
            .any(|(path, auth)| path.contains("/releases/")
                && auth.as_deref() == Some(bearer.as_str())),
        "metadata request did not carry the sentinel bearer: {seen:?}"
    );
    assert!(
        seen.iter().any(
            |(path, auth)| path == "/dl/model.gguf" && auth.as_deref() == Some(bearer.as_str())
        ),
        "same-host fetch did not carry the sentinel bearer: {seen:?}"
    );
    assert!(
        seen.iter()
            .any(|(path, auth)| path == "/cdn/model.gguf" && auth.is_none()),
        "cross-host redirect hop must drop the credential: {seen:?}"
    );

    // 1. DTO JSON.
    let dto = serde_json::to_string(&state).expect("state json");
    assert!(!dto.contains(SENTINEL), "sentinel leaked in DTO: {dto}");

    // 2. Captured log output (must include the auth-drop warning).
    let logs_text = logs.text();
    assert!(
        logs_text.contains("provider credential dropped on cross-host redirect"),
        "fixture did not capture the auth-drop log line: {logs_text}"
    );
    assert!(
        !logs_text.contains(SENTINEL),
        "sentinel leaked in log output: {logs_text}"
    );

    // 3. Sidecar (the verified artifact digest sidecar beside the target).
    let sidecar = root.join("models/llm/model.gguf.sha256.json");
    let sidecar_text = std::fs::read_to_string(&sidecar).expect("artifact sidecar");
    assert!(
        !sidecar_text.contains(SENTINEL),
        "sentinel leaked in sidecar: {sidecar_text}"
    );

    std::fs::remove_dir_all(&root).ok();
}

/// Acceptance box 3: private/gated fake-provider metadata succeeds with a
/// token, while anonymous stays the default (no Authorization header, gated
/// metadata refused, public metadata still works).
#[tokio::test]
async fn private_provider_metadata_needs_token_anonymous_is_default() {
    const PRIVATE_TOKEN: &str = "private-provider-token";
    let root = temp_root("private-metadata");
    let (server, recorded) = recording_server(|req, base| {
        let private = req.path.starts_with("/private/repo");
        let bearer = format!("Bearer {PRIVATE_TOKEN}");
        if private && req.header("authorization") != Some(bearer.as_str()) {
            return MockResponse {
                status: 401,
                body: b"unauthorized".to_vec(),
                headers: Vec::new(),
            };
        }
        if req.path.contains("/releases/") {
            let repo = if private {
                "private/repo"
            } else {
                "public/repo"
            };
            github_release_metadata(&format!("{base}/{repo}/dl/model.gguf"))
        } else {
            MockResponse::ok(GITHUB_ASSET.to_vec())
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_github_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);

    // Private metadata + asset succeed with the token.
    let mut request = github_request_for("private/repo");
    request.token = Some(PRIVATE_TOKEN.to_owned());
    let accepted = mgr
        .enqueue(request)
        .await
        .expect("private metadata succeeds with token");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let seen = recorded
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let want = format!("Bearer {PRIVATE_TOKEN}");
    assert_eq!(seen.len(), 2, "private metadata + asset: {seen:?}");
    assert!(
        seen.iter()
            .all(|(_, auth)| auth.as_deref() == Some(want.as_str())),
        "private provider calls must carry the token: {seen:?}"
    );

    // Anonymous private metadata is refused and sends no credential.
    std::fs::remove_dir_all(root.join("models")).ok();
    recorded
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    let err = mgr
        .enqueue(github_request_for("private/repo"))
        .await
        .expect_err("anonymous gated metadata must be refused");
    assert!(
        matches!(err, downloads::EnqueueError::Metadata(_)),
        "want Metadata refusal, got {err:?}"
    );
    let seen = recorded
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        seen.len(),
        1,
        "anonymous private stops at metadata: {seen:?}"
    );
    assert_eq!(seen[0].0, "/private/repo/releases/tags/v1.2.3");
    assert_eq!(
        seen[0].1, None,
        "anonymous default must send no Authorization header"
    );

    // Public metadata still works anonymously with no Authorization header.
    recorded
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    let accepted = mgr
        .enqueue(github_request_for("public/repo"))
        .await
        .expect("anonymous public metadata succeeds");
    wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    let seen = recorded
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(seen.len(), 2, "public metadata + asset: {seen:?}");
    assert!(
        seen.iter().all(|(_, auth)| auth.is_none()),
        "anonymous default must send no Authorization header: {seen:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Acceptance box 4: no startup crawl — constructing and starting the server
/// makes zero provider requests; the first user-triggered search is the first
/// request, and no background sync follows.
#[tokio::test]
async fn no_startup_crawl_before_first_user_action() {
    let root = temp_root("no-startup-crawl");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_out = Arc::clone(&hits);
    let server = MockServer::new(move |req| {
        hits_out.fetch_add(1, Ordering::SeqCst);
        if req.path.starts_with("/api/models") {
            MockResponse::ok(
                br#"[{"id": "org/startup-probe", "downloads": 7, "gated": false}]"#.to_vec(),
            )
        } else {
            MockResponse {
                status: 500,
                body: b"unexpected provider request".to_vec(),
                headers: Vec::new(),
            }
        }
    });
    // Start the production router, with the fixture hoop bound to the same
    // user-facing `GET /v1/model-catalog/search` path.
    let production = salvo_app::router(&Arc::new(app_config(&root, manager(&root))));
    let app = TestServer::start(
        salvo::Router::new()
            .hoop(salvo::affix_state::inject(server.base.clone()))
            .hoop(fixture_catalog_search_hoop)
            .push(production),
    )
    .await;

    // Startup + a quiet window: zero upstream requests.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "server startup must not contact any provider"
    );

    // First user action: HTTP search reaches the provider exactly once.
    let first = app
        .get("/v1/model-catalog/search?q=startup-probe&limit=5")
        .await;
    assert_eq!(first.status, StatusCode::OK, "body: {}", first.text());
    let first_body: serde_json::Value = first.json().expect("search response json");
    assert_eq!(
        first_body["results"].as_array().map(Vec::len),
        Some(1),
        "user-triggered search body: {}",
        first.text()
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "first user request must issue exactly one provider request"
    );

    // Repeat identical HTTP request: served from the bounded metadata cache.
    let repeated = app
        .get("/v1/model-catalog/search?q=startup-probe&limit=5")
        .await;
    assert_eq!(repeated.status, StatusCode::OK, "body: {}", repeated.text());
    assert_eq!(
        repeated.text(),
        first.text(),
        "cache hit must replay the stored response"
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "repeated user request must be served from cache"
    );

    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "no background crawl or sync after the user action"
    );
    app.shutdown().await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "no background crawl or sync after shutdown"
    );
    std::fs::remove_dir_all(&root).ok();
}
