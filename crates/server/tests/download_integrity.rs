//! Download-integrity fixtures (REVIEW-bughunt-downloads-2026-12-18 F1/F2
//! coverage holes): (a) a second enqueue of the same kind + destination from
//! a different source is refused with the named `TargetBusy` error while the
//! first is in flight, and the committed bytes are exactly the first
//! source's; (b) an origin that declares N bytes (`Content-Length`) but
//! serves M < N and closes never commits as `done` — the outcome is
//! terminal `failed`, the destination is absent, the `.part` survives for
//! resume, and the commit-time rescan signal is never fired.
//!
//! Local `TcpListener` fixtures only; no external network, no GPU request
//! (the supervisor is exercised through `DownloadManager` directly, so no
//! `SLOT_LOCK`/residency GPU slot is involved). All waits are bounded so a
//! hang fails instead of blocking.

// No lib target on this binary crate, so include the modules directly
// (same mounting as `tests/downloads.rs`, minus the route-only modules —
// these fixtures drive `DownloadManager` and never build a router).
#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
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
#[allow(dead_code)]
#[path = "../src/job_journal.rs"]
mod job_journal;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use honkbox_api_types::{DownloadFailureClass, DownloadKind, DownloadRequest, DownloadStatus};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------- fixture

/// Read one request head (headers end at the blank line); fixture GETs
/// carry no body, so the head is all the client sends. `None` on a
/// closed/short read.
fn read_request_head(stream: &mut TcpStream) -> Option<()> {
    let mut byte = [0u8; 1];
    let mut raw = Vec::new();
    loop {
        match stream.read(&mut byte) {
            Ok(0) | Err(_) => return None,
            Ok(_) => {
                raw.push(byte[0]);
                if raw.ends_with(b"\r\n\r\n") {
                    return Some(());
                }
            }
        }
        if raw.len() > 64 * 1024 {
            return None;
        }
    }
}

/// Origin that lies with its length: answers every GET with `200` and
/// `Content-Length: total`, streams exactly `served` deterministic bytes,
/// then closes the connection mid-body. This is the fixture `MockServer`
/// cannot express: a canned body's own `Content-Length` always matches
/// what is written.
struct ShortServer {
    /// Base URL (`http://127.0.0.1:PORT`).
    base: String,
}

impl ShortServer {
    /// Bind an ephemeral loopback port and serve lying responses forever.
    fn new(total: u64, served: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind short server");
        let base = format!("http://{}", listener.local_addr().expect("short addr"));
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                std::thread::spawn(move || {
                    let mut stream = stream;
                    if read_request_head(&mut stream).is_none() {
                        return;
                    }
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
                    );
                    if stream.write_all(head.as_bytes()).is_err() {
                        return;
                    }
                    // Deterministic prefix, then an abrupt close: the client
                    // sees M of the declared N bytes and a closed socket.
                    let prefix: Vec<u8> = (0..served)
                        .map(|i| u8::try_from(i % 251).unwrap_or(0))
                        .collect();
                    let _ = stream.write_all(&prefix);
                    // `stream` drops here: close before the declared body ends.
                });
            }
        });
        Self { base }
    }

    /// `base/path` convenience for the source URL.
    fn url(&self, path: &str) -> String {
        format!("{}/{}", self.base, path.trim_start_matches('/'))
    }
}

/// Honest origin serving a whole or dripped body.
struct DripServer {
    /// Base URL (`http://127.0.0.1:PORT`).
    base: String,
}

impl DripServer {
    /// Whole-body origin: `Content-Length` matches a body served in one
    /// write.
    fn once(total: u64, body: Vec<u8>) -> DripServer {
        Self::drip(total, body, usize::MAX, 0)
    }

    /// Honest origin: `Content-Length` matches a body dripped in
    /// `chunk_bytes` pieces, `gap_ms` apart (keeps a download in flight).
    fn drip(total: u64, body: Vec<u8>, chunk_bytes: usize, gap_ms: u64) -> DripServer {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind drip server");
        let base = format!("http://{}", listener.local_addr().expect("drip addr"));
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let body = body.clone();
                std::thread::spawn(move || {
                    let mut stream = stream;
                    if read_request_head(&mut stream).is_none() {
                        return;
                    }
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
                    );
                    if stream.write_all(head.as_bytes()).is_err() {
                        return;
                    }
                    for piece in body.chunks(chunk_bytes.min(body.len().max(1))) {
                        if stream.write_all(piece).is_err() {
                            return; // client gone (cancel path)
                        }
                        if gap_ms > 0 {
                            std::thread::sleep(Duration::from_millis(gap_ms));
                        }
                    }
                });
            }
        });
        DripServer { base }
    }

    /// `base/path` convenience for the source URL.
    fn url(&self, path: &str) -> String {
        format!("{}/{}", self.base, path.trim_start_matches('/'))
    }
}

// ---------------------------------------------------------------- helpers

/// Unique per-test temp dir under the honkbox temp root.
fn temp_root(tag: &str) -> PathBuf {
    honkbox_residency::scratch_dir(&format!("dl-{tag}")).expect("temp root")
}

/// Supervisor rooted at `root/models` (no registry/salvo wiring: the
/// observable commit side effect is the manager's rescan signal).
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

/// Poll until the download reaches a `want`ed status (20 ms steps, 10 s
/// ceiling: a hang fails the test instead of blocking the suite).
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

/// Target path the supervisor derives for kind `llm` + file name.
fn llm_target(root: &Path, name: &str) -> PathBuf {
    root.join("models").join("llm").join(name)
}

// ----------------------------------------------------------------- tests

/// (a) Two downloads aimed at the same kind + destination file name from
/// DIFFERENT sources never share one `.part`: the second enqueue gets the
/// named `EnqueueError::TargetBusy` refusal (the 409 contract at
/// `routes/downloads.rs`), while the first completes `Done` with exactly
/// its own bytes on disk and no staging residue from the refused twin.
#[tokio::test]
async fn same_destination_second_enqueue_is_refused() {
    let root = temp_root("integrity-busy");
    let body = vec![0xAB_u8; 8 * 1024];
    // Drip A slowly enough that the second enqueue lands while A is
    // in flight (8 KiB / 512 B per 40 ms = 640 ms of streaming).
    let slow = DripServer::drip(8 * 1024, body.clone(), 512, 40);
    let other = DripServer::once(12, b"other-source".to_vec());

    let mgr = manager(&root);
    let first = mgr
        .enqueue(llm_request(slow.url("shared.gguf")))
        .await
        .expect("first enqueue accepted");
    // Hold until A actually owns the destination (claimed at launch).
    wait_state(&mgr, &first.id, |s| s == &DownloadStatus::Running).await;

    let second = mgr.enqueue(llm_request(other.url("shared.gguf"))).await;
    // Named refusal, `state.rs:119-122`: "another live legacy download
    // already owns this destination (same file name from a different
    // source or revision); refused so two writers never share one `.part`".
    let err = second.expect_err("second same-destination enqueue must be refused");
    let busy_name = match &err {
        downloads::EnqueueError::TargetBusy(name) => name,
        other => panic!("want TargetBusy, got {other:?}"),
    };
    assert!(busy_name.contains("shared.gguf"), "{err:?}");
    assert!(
        err.to_string()
            .contains("target is already being downloaded"),
        "display must carry the named busy refusal, got {err}"
    );

    let state = wait_state(&mgr, &first.id, |s| s == &DownloadStatus::Done).await;
    let target = llm_target(&root, "shared.gguf");
    // The committed file is EXACTLY the first source's bytes (byte
    // compare plus digest), never interleaved with the refused twin's.
    let committed = std::fs::read(&target).expect("committed file");
    assert_eq!(committed, body);
    assert_eq!(sha256_hex(&committed), sha256_hex(&body));
    assert_eq!(state.bytes_done, u64::try_from(body.len()).expect("len"));
    // No residue: the refused enqueue never opened a `.part`, and A's
    // own staging was consumed by the commit — only the final file is left.
    let mut landed = std::fs::read_dir(target.parent().expect("dir"))
        .expect("target dir")
        .map(|entry| entry.expect("entry").file_name())
        .collect::<Vec<_>>();
    landed.sort();
    assert_eq!(
        landed,
        vec![std::ffi::OsString::from("shared.gguf")],
        "no .part/meta residue"
    );
    assert!(!with_part(&target).exists());
    assert!(!with_meta(&target).exists());

    std::fs::remove_dir_all(&root).ok();
}

/// (b) An origin that declares `Content-Length: N` but serves M < N and
/// closes mid-body is never committed as `done`. Contract (read, pinned
/// here): with no published digest, only the negotiated total can catch
/// truncation — `fetch.rs:286-296` (`finalize`) turns `done != total` into
/// `Outcome::Failed { error: "incomplete body: got M of N bytes",
/// failure_class: Unknown, keep_part: true }`; when the transport itself
/// errors on the short close, `fetch.rs:487-496` maps it to
/// `"transfer failed: ..."` with `failure_class: NetworkTransient`
/// (`Outcome::failed`, `state.rs:663-669`) — also `keep_part: true`. Either
/// way `finish_failed` (`fetch.rs:170-192`) writes terminal `failed` and
/// keeps the sidecars; only `finish_done` fires the commit-time rescan
/// signal (`fetch.rs:162-164`), so a failed download must not notify it.
/// The negotiated total is the cold `Content-Length` (`resume.rs:126-132`).
#[tokio::test]
async fn short_body_never_commits_as_done() {
    const TOTAL: u64 = 4096;
    const SERVED: usize = 512;
    let root = temp_root("integrity-short");
    let server = ShortServer::new(TOTAL, SERVED);
    let mgr = manager(&root);

    // Subscribe before the run: only a COMMIT notifies this signal
    // (`fetch.rs:163`), so silence after failure == nothing registered.
    let rescan = mgr.rescan_signal();
    let mut rescan_rx = Box::pin(rescan.notified());

    let accepted = mgr
        .enqueue(llm_request(server.url("short.gguf")))
        .await
        .expect("enqueue accepted");
    let state = wait_state(&mgr, &accepted.id, |s| *s == DownloadStatus::Failed).await;

    // Terminal failure, never `Done`, with one of the two pinned causes.
    let error = state.error.clone().expect("failed state carries a cause");
    assert!(
        error.contains("incomplete body") || error.contains("transfer failed"),
        "want the truncation cause, got {error:?}"
    );
    if error.contains("incomplete body") {
        assert_eq!(
            state.failure_class,
            Some(DownloadFailureClass::Unknown),
            "{error:?}"
        );
    } else {
        assert_eq!(
            state.failure_class,
            Some(DownloadFailureClass::NetworkTransient),
            "{error:?}"
        );
    }
    // The declared total was negotiated from `Content-Length` and the
    // shortfall is visible in the DTO.
    // `bytes_done` counts only whole delivered chunks, so it can land
    // anywhere in (0, SERVED] under chunk splitting; pin it against the
    // `.part` length below instead of a hard constant.
    assert_eq!(state.bytes_total, Some(TOTAL));
    assert!(state.bytes_done > 0, "some bytes arrived before the close");

    let target = llm_target(&root, "short.gguf");
    assert!(!target.exists(), "a short body must never be committed");
    // Transient-failure sidecar discipline (`downloads.rs:26-27`): both
    // the `.part` (exactly the M served bytes, ready for resume) and the
    // meta sidecar survive a failed fetch.
    let part = std::fs::read(with_part(&target)).expect(".part kept for resume");
    assert!(!part.is_empty() && part.len() <= SERVED, "{}", part.len());
    assert_eq!(state.bytes_done, u64::try_from(part.len()).expect("len"));
    let served_prefix: Vec<u8> = (0..SERVED)
        .map(|i| u8::try_from(i % 251).unwrap_or(0))
        .collect();
    assert!(
        served_prefix.starts_with(&part),
        ".part must be exactly the served prefix, got {} bytes",
        part.len()
    );
    assert!(
        with_meta(&target).exists(),
        "meta sidecar kept alongside the .part on a transient failure"
    );

    // The commit-time rescan never fired: no model was registered, no
    // catalog refresh queued. Bounded wait — the signal MUST stay silent.
    let notified = tokio::time::timeout(Duration::from_secs(1), &mut rescan_rx).await;
    assert!(
        notified.is_err(),
        "a failed download must not fire the commit-time rescan signal"
    );

    std::fs::remove_dir_all(&root).ok();
}
