//! ENOSPC fault-injection fixture (TASK-download-job-state-ux-enrichment
//! fixture follow-up): the real fetch path must classify a body-write
//! failure shaped like `ENOSPC` (raw errno 28) as `failed` with
//! `failure_class: disk_full` and the actionable message, keeping the
//! `.part` + meta sidecar for a later resume, without committing the
//! target, firing the rescan signal, or counting download bytes.
//!
//! The fault is a runtime hook in `fetch.rs`: this binary arms it with
//! `HONKBOX_TEST_PART_FAULT_PREFIX`, naming the `.part` file-name prefix
//! (read once per process) whose first streamed write fails exactly once;
//! a second, differently named download in the same process completes
//! normally.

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

// Included only so `routes.rs`'s `crate::swap` paths resolve in this test
// binary; the swap module itself is not exercised here.
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use honkbox_api_types::{DownloadFailureClass, DownloadKind, DownloadRequest, DownloadStatus};

// ---------------------------------------------------------------- fixture

/// One parsed request (request path included; the fixture GETs carry no
/// body).
struct MockRequest {
    /// Path component of the request line (query included when present).
    path: String,
}

/// Canned response for one request (whole body, one write).
struct MockResponse {
    /// HTTP status line code.
    status: u16,
    /// Extra headers (e.g. `ETag`, `Accept-Ranges`).
    headers: Vec<(String, String)>,
    /// Body bytes (Content-Length declared up front, close after).
    body: Vec<u8>,
}

/// Local HTTP server answering every connection from `handler`.
struct MockServer {
    /// Base URL (`http://127.0.0.1:PORT`).
    base: String,
}

impl MockServer {
    /// Bind an ephemeral loopback port and spawn per-connection threads.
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
    let mut raw = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        match stream.read(&mut byte) {
            Ok(0) | Err(_) => return,
            Ok(_) => raw.push(byte[0]),
        }
        if raw.ends_with(b"\r\n\r\n") {
            break;
        }
        if raw.len() > 64 * 1024 {
            return;
        }
    }
    let text = String::from_utf8_lossy(&raw);
    let request_line = text.lines().next().unwrap_or_default();
    let path = request_line
        .split_whitespace()
        .nth(1)
        .unwrap_or_default()
        .to_owned();
    let response = handler(&MockRequest { path });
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
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&response.body);
}

// ---------------------------------------------------------------- helpers

/// Unique per-test temp dir under the honkbox temp root.
fn temp_root(tag: &str) -> PathBuf {
    honkbox_residency::scratch_dir(&format!("dl-diskfull-{tag}")).expect("temp root")
}

/// Supervisor rooted at `root/models`.
fn manager(root: &Path) -> Arc<downloads::DownloadManager> {
    Arc::new(
        downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
            .expect("download manager"),
    )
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
fn target_for(root: &Path, name: &str) -> PathBuf {
    root.join("models").join("llm").join(name)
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

// ------------------------------------------------------------------ tests

/// Env var the fetch hook reads once per process.
const FAULT_ENV: &str = "HONKBOX_TEST_PART_FAULT_PREFIX";
/// Sentinel `.part` file-name prefix this fixture arms the hook with.
const FAULT_PREFIX: &str = "diskfull-probe";

/// Arm the fetch hook for this process. `std::env::set_var` is unsafe in
/// edition 2024 and `unsafe_code = "forbid"` cannot be lifted in-source
/// (see ash-backend Cargo.toml:13-20), so an unarmed process re-spawns this
/// same test binary with the variable set and adopts the child's exit code;
/// the armed child runs the real assertions below exactly once. This is the
/// in-repo pattern (`tests/cache_unknown_identity.rs`,
/// `tests/model_provenance.rs`); replace with a shared env helper if one
/// lands later. All harness args
/// after argv[0] are forwarded verbatim and stdio is inherited, so
/// `--exact`/`--nocapture`/filters behave and failures stay visible.
fn arm_fault_env() {
    if let Some(prefix) = std::env::var_os(FAULT_ENV) {
        // Recursion guard: the child inherits the variable; if an armed run
        // somehow lacks it the hook would silently stay cold forever.
        assert_eq!(
            prefix, FAULT_PREFIX,
            "unexpected {FAULT_ENV} value in armed run"
        );
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let status = std::process::Command::new(exe)
        .args(std::env::args_os().skip(1))
        .env(FAULT_ENV, FAULT_PREFIX)
        .status()
        .expect("spawn fault-armed rerun");
    std::process::exit(status.code().unwrap_or(1));
}

/// The sentinel-named download fails disk-full through the real write path
/// (sidecars kept, nothing committed, no rescan permit, failure metric
/// counted); a following non-sentinel download completes normally, proving
/// the fault fired exactly once and only for the sentinel.
#[tokio::test]
async fn enospc_write_failure_is_classified_disk_full() {
    // Armed before anything else: the hook is read once, at the first
    // streamed write, so the variable must exist before any download runs.
    arm_fault_env();
    let root = temp_root("enospc");
    let body = b"diskfull-probe-body".to_vec();
    let payload = body.clone();
    let server = MockServer::new(move |req| {
        assert!(
            std::path::Path::new(&req.path)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")),
            "unexpected request path: {}",
            req.path
        );
        MockResponse {
            status: 200,
            headers: vec![
                ("ETag".to_owned(), "\"etag-diskfull\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
            ],
            body: payload.clone(),
        }
    });

    let mgr = manager(&root);
    let rescan = mgr.rescan_signal();
    let accepted = mgr
        .enqueue(llm_request(server.url("diskfull-probe.gguf")))
        .await
        .expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;

    // Classification: `failed` + DiskFull + the actionable message.
    assert_eq!(state.failure_class, Some(DownloadFailureClass::DiskFull));
    let error = state.error.as_deref().expect("error text present");
    assert!(
        error.contains("disk full (ENOSPC)"),
        "actionable disk-full message expected, got: {error}"
    );
    assert_eq!(state.bytes_done, 0, "first write failed; no bytes counted");

    // No staged commit: final file absent, `.part` + meta kept for resume.
    let target = target_for(&root, "diskfull-probe.gguf");
    assert!(!target.exists(), "failed download must not commit");
    let part = sibling(&target, ".part");
    assert!(part.exists(), "disk-full keeps the .part bytes");
    assert!(
        sibling(&target, ".part.meta.json").exists(),
        "disk-full keeps the resume sidecar"
    );

    // No model registered: the rescan loop is driven by the commit signal,
    // which a failed download never fires.
    tokio::time::timeout(Duration::from_millis(200), rescan.notified())
        .await
        .expect_err("failed download must not notify the rescan signal");

    // The failure is counted in the kind's metric series.
    let expo = downloads::exposition();
    let line = expo
        .lines()
        .find(|line| line.starts_with("honkbox_download_failures_total{kind=\"llm\"}"))
        .expect("llm failure metric series present");
    let value: u64 = line
        .rsplit(' ')
        .next()
        .and_then(|value| value.parse().ok())
        .expect("parseable metric value");
    assert!(value >= 1, "failure metric counted, got: {line}");

    // The fault was one-shot and sentinel-scoped: a fresh, differently
    // named download in the same process commits normally.
    let second = mgr
        .enqueue(llm_request(server.url("healthy-after-fault.gguf")))
        .await
        .expect("enqueue after fault");
    let done = wait_state(&mgr, &second.id, |s| s == &DownloadStatus::Done).await;
    assert_eq!(done.bytes_done, body.len() as u64);
    let healthy = target_for(&root, "healthy-after-fault.gguf");
    assert_eq!(std::fs::read(&healthy).expect("committed bytes"), body);
    // The healthy pull touches only its own target: the failed download's
    // `.part` (keep_part resume contract) survives untouched.
    assert!(
        part.exists(),
        "failed pull keeps its .part across a later pull"
    );

    let _ = std::fs::remove_dir_all(&root);
}
