//! Retry/resumability fixtures for the downloads seam
//! (TASK-job-retry-resumability-contract): the ticket's backoff policy is
//! exercised through the real fetch path against local `TcpListener`
//! fixtures only — no live network, no policy-relevant sleeping (the
//! inter-attempt delay is capped by `HONKBOX_TEST_RETRY_SLEEP_MS`, read
//! once per process by the hook in `downloads/fetch.rs`; the delay MATH is
//! unit-tested on the pure `retry_delay` in `downloads/state.rs`).
//!
//! Pinned here:
//! - `429` with `Retry-After` (and a bare `503`) are retried on the
//!   transfer path, then succeed.
//! - A transport error is retried up to the policy budget, then lands as
//!   terminal `network_transient`.
//! - `checksum_mismatch` and `disk_full` are fatal: one attempt, never
//!   retried.
//! - `404` maps to a PERMANENT class (`invalid_request`), never
//!   `network_transient`.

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
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[path = "../src/salvo_version.rs"]
mod salvo_version;

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use honkbox_api_types::{
    DownloadFailureClass, DownloadKind, DownloadRequest, DownloadStatus, DownloadVerificationState,
};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------- fixture

/// One parsed request (request path included; the fixture GETs carry no
/// body).
struct MockRequest {
    /// Path component of the request line.
    path: String,
}

/// Canned response for one request (whole body, one write).
struct MockResponse {
    status: u16,
    body: Vec<u8>,
    headers: Vec<(String, String)>,
}

impl MockResponse {
    fn once(status: u16, headers: Vec<(String, String)>, body: Vec<u8>) -> Self {
        Self {
            status,
            body,
            headers,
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
    let request_line = text.lines().next()?;
    let path = request_line.split_whitespace().nth(1)?.to_owned();
    Some(MockRequest { path })
}

/// A listener that accepts and immediately closes every connection: the
/// transport always fails, which is the ticket's retryable network class.
struct CloserServer {
    url: String,
    attempts: Arc<AtomicUsize>,
}

impl CloserServer {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind closer");
        let url = format!(
            "http://{}/closer.gguf",
            listener.local_addr().expect("addr")
        );
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&attempts);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                counter.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            }
        });
        Self { url, attempts }
    }
}

// ---------------------------------------------------------------- helpers

/// Unique per-test temp dir under the honkbox temp root.
fn temp_root(tag: &str) -> PathBuf {
    honkbox_residency::scratch_dir(&format!("dl-retry-{tag}")).expect("temp root")
}

/// Supervisor rooted at `root/models` (fixture build: loopback allowed).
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
    let last = manager.state(id);
    panic!("download {id} never reached the expected state: {last:?}");
}

// --------------------------------------------------------- env arming

/// Env var the fetch hook reads once per process (ENOSPC fault).
const FAULT_ENV: &str = "HONKBOX_TEST_PART_FAULT_PREFIX";
/// Sentinel `.part` file-name prefix this fixture arms the fault hook with.
const FAULT_PREFIX: &str = "retry-diskfull-probe";
/// Env var the fetch hook reads once per process (backoff sleep cap).
const SLEEP_ENV: &str = "HONKBOX_TEST_RETRY_SLEEP_MS";
/// Cap value: retries wait 0 ms (the delay math is unit-tested in
/// `downloads/state.rs`; only the wiring is pinned here).
const SLEEP_VALUE: &str = "0";

/// First-armed flag: exactly one rerun child is spawned per unarmed run.
static ARMED: AtomicBool = AtomicBool::new(false);

/// Arm the fetch hooks for this process. `std::env::set_var` is unsafe in
/// edition 2024 and `unsafe_code = "forbid"` cannot be lifted in-source, so
/// an unarmed run re-spawns this same test binary with both variables set
/// and adopts the child's exit code (the in-repo pattern:
/// `tests/download_disk_full.rs`). All harness args after argv[0] are
/// forwarded verbatim and stdio is inherited.
fn arm_env() {
    let wanted = [(FAULT_ENV, FAULT_PREFIX), (SLEEP_ENV, SLEEP_VALUE)];
    if wanted
        .iter()
        .all(|(name, want)| std::env::var(name).is_ok_and(|got| got == *want))
    {
        return;
    }
    if !ARMED.swap(true, Ordering::SeqCst) {
        let exe = std::env::current_exe().expect("test binary path");
        let mut command = std::process::Command::new(exe);
        command.args(std::env::args_os().skip(1));
        for (name, value) in wanted {
            command.env(name, value);
        }
        let status = command.status().expect("spawn hook-armed rerun");
        std::process::exit(status.code().unwrap_or(1));
    }
    // An armed rerun is already in flight; this unarmed sibling's own
    // assertions may still run (its exit code is never observed).
}

// ------------------------------------------------------------------ tests

/// `429` + `Retry-After: 1` is retried on the transfer path, then
/// succeeds: exactly one retry (two requests), the body commits, and no
/// failure was recorded.
#[tokio::test]
async fn retry_after_429_is_retried_then_succeeds() {
    arm_env();
    let root = temp_root("429");
    let body = b"retry-after-body".to_vec();
    let payload = body.clone();
    let attempts = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&attempts);
    let server = MockServer::new(move |_| {
        let attempt = counter.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            MockResponse::once(
                429,
                vec![("Retry-After".to_owned(), "1".to_owned())],
                Vec::new(),
            )
        } else {
            MockResponse::once(200, Vec::new(), payload.clone())
        }
    });

    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("/rate-limited.gguf")))
        .await
        .expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;

    assert_eq!(state.failure_class, None, "no failure on the happy path");
    assert_eq!(state.bytes_done, body.len() as u64);
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        2,
        "one 429 + one successful retry"
    );
    let target = target_for(&root, "rate-limited.gguf");
    assert_eq!(std::fs::read(&target).expect("committed"), body);
    assert!(!sibling(&target, ".part").exists(), "no .part residue");
    assert!(
        !sibling(&target, ".part.meta.json").exists(),
        "no meta residue"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A bare `503` (no `Retry-After` header) is retried with the computed
/// backoff and then succeeds.
#[tokio::test]
async fn bare_503_is_retried_then_succeeds() {
    arm_env();
    let root = temp_root("503");
    let body = b"upstream-hiccup".to_vec();
    let payload = body.clone();
    let attempts = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&attempts);
    let server = MockServer::new(move |_| {
        let attempt = counter.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            MockResponse::once(503, Vec::new(), Vec::new())
        } else {
            MockResponse::once(200, Vec::new(), payload.clone())
        }
    });

    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("/flapping.gguf")))
        .await
        .expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Done).await;

    assert_eq!(state.failure_class, None);
    assert_eq!(state.bytes_done, body.len() as u64);
    assert_eq!(attempts.load(Ordering::SeqCst), 2, "one retry");
    std::fs::remove_dir_all(&root).ok();
}

/// A `checksum_mismatch` outcome is fatal: exactly one attempt, the
/// sidecars are deleted, nothing is ever re-requested.
#[tokio::test]
async fn checksum_mismatch_is_never_retried() {
    arm_env();
    let root = temp_root("checksum");
    let attempts = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&attempts);
    let server = MockServer::new(move |req| {
        counter.fetch_add(1, Ordering::SeqCst);
        assert!(
            req.path.ends_with("mismatch-retry.gguf"),
            "path: {}",
            req.path
        );
        MockResponse::once(200, Vec::new(), b"real-body".to_vec())
    });

    let mgr = manager(&root);
    let accepted = mgr
        .enqueue_with_sha(
            DownloadKind::Llm,
            server.url("/mismatch-retry.gguf"),
            Some({
                let digest = Sha256::digest(b"not-the-body");
                hex_lower(&digest)
            }),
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
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        1,
        "digest mismatch is fatal: never retried"
    );
    let target = target_for(&root, "mismatch-retry.gguf");
    assert!(!target.exists());
    assert!(
        !sibling(&target, ".part").exists(),
        "mismatch drops sidecars"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A `disk_full` outcome is fatal: exactly one attempt (one request), the
/// `.part` stays for a later resume, nothing is re-requested.
#[tokio::test]
async fn disk_full_is_never_retried() {
    arm_env();
    let root = temp_root("diskfull");
    let attempts = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&attempts);
    let server = MockServer::new(move |_| {
        counter.fetch_add(1, Ordering::SeqCst);
        MockResponse::once(
            200,
            vec![
                ("ETag".to_owned(), "\"etag-retry-diskfull\"".to_owned()),
                ("Accept-Ranges".to_owned(), "bytes".to_owned()),
            ],
            b"diskfull-retry-body".to_vec(),
        )
    });

    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("/retry-diskfull-probe.gguf")))
        .await
        .expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;

    assert_eq!(state.failure_class, Some(DownloadFailureClass::DiskFull));
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        1,
        "disk full is fatal: never retried"
    );
    let target = target_for(&root, "retry-diskfull-probe.gguf");
    assert!(!target.exists(), "failed download must not commit");
    assert!(
        sibling(&target, ".part").exists(),
        "disk-full keeps the .part bytes"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A `404` maps to a PERMANENT failure class (`invalid_request` — the
/// caller's URL names a missing source), never `network_transient`, and is
/// never retried.
#[tokio::test]
async fn http_404_is_permanent_never_transient() {
    arm_env();
    let root = temp_root("404");
    let attempts = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&attempts);
    let server = MockServer::new(move |_| {
        counter.fetch_add(1, Ordering::SeqCst);
        MockResponse::once(404, Vec::new(), Vec::new())
    });

    let mgr = manager(&root);
    let accepted = mgr
        .enqueue(llm_request(server.url("/missing.gguf")))
        .await
        .expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;

    assert_ne!(
        state.failure_class,
        Some(DownloadFailureClass::NetworkTransient),
        "404 must never be reported as network_transient"
    );
    assert_eq!(
        state.failure_class,
        Some(DownloadFailureClass::InvalidRequest),
        "permanent class for a missing source"
    );
    assert!(
        state
            .error
            .as_deref()
            .is_some_and(|error| error.contains("404")),
        "cause names the status: {:?}",
        state.error
    );
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        1,
        "permanent class is never retried"
    );
    let target = target_for(&root, "missing.gguf");
    assert!(!target.exists());
    std::fs::remove_dir_all(&root).ok();
}

/// A transport error (connection closed before any byte) is retried with
/// the backoff budget, then lands as terminal `network_transient` with the
/// sidecars kept for a later resume.
#[tokio::test]
async fn transport_error_is_retried_then_exhausted() {
    arm_env();
    let root = temp_root("transport");
    let closer = CloserServer::new();

    let mgr = manager(&root);
    let accepted = mgr.enqueue(llm_request(closer.url)).await.expect("enqueue");
    let state = wait_state(&mgr, &accepted.id, |s| s == &DownloadStatus::Failed).await;

    assert_eq!(
        state.failure_class,
        Some(DownloadFailureClass::NetworkTransient)
    );
    assert!(
        state
            .error
            .as_deref()
            .is_some_and(|error| error.contains("request failed")),
        "transport cause surfaced: {:?}",
        state.error
    );
    let seen = closer.attempts.load(Ordering::SeqCst);
    assert!(
        (2..=6).contains(&seen),
        "retried within the policy budget (initial + at most 3 retries), \
         got {seen} connects (small slack for reqwest internals)"
    );
    let target = target_for(&root, "closer.gguf");
    assert!(!target.exists());
    std::fs::remove_dir_all(&root).ok();
}

/// sha256 digest → 64-char lowercase hex (same shape as the seam helper).
fn hex_lower(digest: &[u8]) -> String {
    digest
        .iter()
        .fold(String::new(), |out, byte| format!("{out}{byte:02x}"))
}
