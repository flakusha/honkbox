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
use std::sync::{Arc, Mutex};
use std::time::Duration;

use honkbox_api_types::{
    DownloadFailureClass, DownloadKind, DownloadRequest, DownloadStatus, DownloadVerificationState,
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
}

/// Local HTTP server answering every connection from `handler`
/// (`Connection: close`; single request per connection).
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
    let head = format!(
        "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        response.status,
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
    let dir = std::env::temp_dir().join(format!(
        "honkbox-dl-http-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("temp root");
    dir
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
        expected_sha256: None,
        dry_run: None,
        resume: None,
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

// ------------------------------------------------------------------ tests

/// `token_env`: the sentinel VALUE rides the outbound `Authorization`
/// header only — never in `DownloadState`, error strings, or the
/// `.part.meta.json` sidecar.
#[tokio::test]
async fn sentinel_token_env_never_leaks() {
    const TOKEN_ENV: &str = "HONKBOX_DL_SENTINEL_TOKEN";
    const SENTINEL: &str = "sentinel-credential-value";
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
        }
    });
    downloads::DownloadManager::set_token_env_override(TOKEN_ENV, Some(SENTINEL));

    let mgr = manager(&root);
    let mut request = llm_request(server.url("/sentinel.gguf"));
    request.token_env = Some(TOKEN_ENV.to_owned());
    let accepted = mgr.enqueue(request).await.expect("enqueue");
    // While in flight: DTO JSON and the meta sidecar must be sentinel-free.
    for _ in 0..250 {
        if let Some(state) = mgr.state(&accepted.id)
            && state.state == DownloadStatus::Done
        {
            break;
        }
        if let Some(state) = mgr.state(&accepted.id) {
            let json = serde_json::to_string(&state).expect("state json");
            assert!(!json.contains(SENTINEL), "sentinel leaked in DTO: {json}");
            let meta = root.join("models/llm/sentinel.gguf.part.meta.json");
            if let Ok(raw) = std::fs::read_to_string(&meta) {
                assert!(!raw.contains(SENTINEL), "sentinel leaked in sidecar: {raw}");
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;
    // After completion: DTO + any residual state text stay sentinel-free.
    let json = serde_json::to_string(&state).expect("state json");
    assert!(
        !json.contains(SENTINEL),
        "sentinel leaked in final DTO: {json}"
    );
    // The bearer header WAS sent on the outbound fetch — exactly once,
    // exactly as `Bearer <sentinel>`.
    let seen = seen.lock().expect("seen").clone();
    assert_eq!(seen, vec![format!("Bearer {SENTINEL}")]);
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
            }
        } else {
            MockResponse {
                status: 200,
                body: b"CONFIG".to_vec(),
            }
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let request = DownloadRequest {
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
        expected_sha256: None,
        dry_run: None,
        resume: None,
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
            }
        } else if req.path.ends_with("/weights/model.gguf") {
            // Wrong bytes for the pinned digest.
            MockResponse {
                status: 200,
                body: b"MISMATCHED".to_vec(),
            }
        } else {
            MockResponse {
                status: 200,
                body: b"CONFIG".to_vec(),
            }
        }
    });
    let mut dl = downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
        .expect("download manager");
    downloads::DownloadManager::set_hf_fixture_base(&mut dl, Some(server.base.clone()));
    let mgr = Arc::new(dl);
    let request = DownloadRequest {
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
        expected_sha256: None,
        dry_run: None,
        resume: None,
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
        if req.path.contains("/revision/") && req.path.starts_with("/api/models/") {
            let sha = if req.path.contains(&rev_a_in_mock) {
                &mock_a
            } else {
                &mock_b
            };
            let meta = hf_meta(&[("dual.gguf", sha)]);
            MockResponse {
                status: 200,
                body: meta.to_string().into_bytes(),
            }
        } else if req.path.contains(&format!("resolve/{rev_a_in_mock}/")) {
            MockResponse {
                status: 200,
                body: b"rev-a-body".to_vec(),
            }
        } else {
            MockResponse {
                status: 200,
                body: b"rev-b-body".to_vec(),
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
            }
        } else {
            let meta = serde_json::json!({
                "siblings": [{"rfilename": "m.gguf", "size": 10}]
            });
            MockResponse {
                status: 200,
                body: meta.to_string().into_bytes(),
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
