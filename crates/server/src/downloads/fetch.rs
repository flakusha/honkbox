use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use honkbox_api_types::{DownloadFailureClass, DownloadStatus, DownloadVerificationState};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt as _;
use tokio_stream::StreamExt as _;
use tokio_util::sync::CancellationToken;

use super::artifact_digest::write_artifact_meta;
use super::metrics::{DOWNLOAD_BYTES, DOWNLOAD_FAILURES, kind_slot};
use super::options::{classify_io, disk_full_message, redact_error};
use super::resume::{
    ResumeInputs, hex_lower, negotiate_response, open_part, resume_state, send_get, strong_etag,
};
use super::sidecars::{record_meta, remove_sidecars, with_suffix};
use super::state::{
    ARTIFACT_META_SUFFIX, AttemptError, AttemptFailure, DownloadManager, Entry, Job, META_SUFFIX,
    Outcome, PART_FLUSH_FAILED, PART_SUFFIX, RETRY_MAX, clock_jitter, retry_delay,
};

/// Remove the single-flight mapping only when it is still ours (a newer
/// pull may have replaced it in the tiny cancelled-but-cleaning window).
fn release_target(manager: &DownloadManager, key: &super::state::FlightKey, id: &str) {
    let mut in_flight = manager
        .in_flight
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if in_flight.get(key).map(String::as_str) == Some(id) {
        in_flight.remove(key);
    }
}

/// Drop the destination claim of a terminal legacy (non-staged) download.
fn release_dest(manager: &DownloadManager, job: &Job) {
    if job.staging.is_none() {
        manager
            .dest_claims
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&job.target);
    }
}

/// Release every per-component single-flight mapping owned by this job
/// (tree plans register one key per fetched component; shared-component
/// joiners derive the same keys).
fn release_component_keys(manager: &DownloadManager, job: &Job) {
    for key in &job.component_keys {
        release_target(manager, key, &job.id);
    }
}

/// Field-write helper (locks are never held across IO).
fn patch_entry(entry: &Arc<Mutex<Entry>>, patch: impl FnOnce(&mut Entry)) {
    let mut guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    patch(&mut guard);
}

/// Task body: wait for a slot, fetch, then land the terminal state. The
/// terminal write wins over a racing handler-side `cancelled` mark — the
/// task owns the truth about the outcome.
pub(super) async fn run_download(manager: Arc<DownloadManager>, job: Job) {
    let token = entry_token(&job.entry);
    let _permit = match token
        .run_until_cancelled(Arc::clone(&manager.sem).acquire_owned())
        .await
    {
        Some(Ok(permit)) => permit,
        Some(Err(err)) => {
            finish_failed(
                &manager,
                &job,
                &format!("download scheduler failed: {err}"),
                DownloadFailureClass::Unknown,
                true,
            )
            .await;
            return;
        }
        // Cancelled while queued: never started, just clean up.
        None => return finish_cancelled(&manager, &job).await,
    };
    match fetch_one(&manager.client, &job, &token).await {
        Outcome::Done => finish_done(&manager, &job, false, None),
        Outcome::AlreadyPresent => {
            finish_done(
                &manager,
                &job,
                true,
                Some("target appeared during fetch; preserved"),
            );
        }
        Outcome::Cancelled => finish_cancelled(&manager, &job).await,
        Outcome::Failed {
            error,
            keep_part,
            failure_class,
        } => {
            finish_failed(&manager, &job, &error, failure_class, keep_part).await;
        }
        // Defensive: `fetch` resolves this internally; it never reaches here.
        Outcome::RetryCold { .. } => {
            finish_failed(
                &manager,
                &job,
                "unusable resume response",
                DownloadFailureClass::ResumeNotPossible,
                false,
            )
            .await;
        }
    }
}

/// Clone the entry's cancel handle (short lock).
fn entry_token(entry: &Arc<Mutex<Entry>>) -> CancellationToken {
    entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .token
        .clone()
}

/// Terminal write: committed → `done` + rescan signal (the catalog refresh
/// loop picks the file up with its normal slug). A fresh commit reports
/// `refresh_outcome: queued`; a preserved pre-existing target reports the
/// preservation reason and `skipped`.
pub(super) fn finish_done(
    manager: &DownloadManager,
    job: &Job,
    already_present: bool,
    reason: Option<&str>,
) {
    release_component_keys(manager, job);
    release_target(manager, &job.key, &job.id);
    release_dest(manager, job);
    patch_entry(&job.entry, |e| {
        e.state = DownloadStatus::Done;
        e.already_present = already_present;
        e.already_present_reason = reason.map(str::to_owned);
        e.failure_class = if already_present {
            Some(DownloadFailureClass::AlreadyPresent)
        } else {
            None
        };
        e.error = None;
        e.verification_state = if e.expected_sha256.is_some() {
            DownloadVerificationState::Verified
        } else {
            DownloadVerificationState::NotRequested
        };
        e.refresh_outcome = if already_present {
            honkbox_api_types::DownloadRefreshOutcome::Skipped
        } else {
            honkbox_api_types::DownloadRefreshOutcome::Queued
        };
    });
    if !already_present {
        manager.rescan.notify_one();
    }
}

/// Terminal write: failed → `failed` + failure metric + failure class.
/// Sidecars survive unless the fetcher already removed them (checksum
/// mismatch); a checksum mismatch also marks verification `failed`.
pub(super) async fn finish_failed(
    manager: &DownloadManager,
    job: &Job,
    error: &str,
    failure_class: DownloadFailureClass,
    keep_part: bool,
) {
    if !keep_part {
        remove_sidecars(&job.target).await;
    }
    DOWNLOAD_FAILURES[kind_slot(job.kind)].fetch_add(1, Ordering::Relaxed);
    release_component_keys(manager, job);
    release_target(manager, &job.key, &job.id);
    release_dest(manager, job);
    patch_entry(&job.entry, |e| {
        e.state = DownloadStatus::Failed;
        e.error = Some(error.to_owned());
        e.failure_class = Some(failure_class);
        if failure_class == DownloadFailureClass::ChecksumMismatch {
            e.verification_state = DownloadVerificationState::Failed;
        }
    });
}

/// Terminal write: cancelled → `cancelled` + sidecar removal.
pub(super) async fn finish_cancelled(manager: &DownloadManager, job: &Job) {
    remove_sidecars(&job.target).await;
    if let Some(staging) = &job.staging {
        super::staged_tree::discard(staging);
    }
    release_component_keys(manager, job);
    release_target(manager, &job.key, &job.id);
    release_dest(manager, job);
    patch_entry(&job.entry, |e| {
        e.state = DownloadStatus::Cancelled;
        e.failure_class = Some(DownloadFailureClass::Cancelled);
    });
}

/// Commit a fully fetched `.part`: honor an externally landed target,
/// otherwise rename into place and drop the sidecar, persisting the
/// verified digest (if the source published one and it matched) as the
/// artifact provenance sidecar.
async fn commit(job: &Job, part: &Path, verified: Option<String>) -> Outcome {
    // Someone landed the file while we fetched: keep theirs, drop ours.
    if job.target.is_file() {
        remove_sidecars(&job.target).await;
        let _ = tokio::fs::remove_file(with_suffix(&job.target, ARTIFACT_META_SUFFIX)).await;
        return Outcome::AlreadyPresent;
    }
    if let Err(err) = commit_rename(part, &job.target, sync_directory).await {
        // Local IO, not the network: permanent.
        return Outcome::failed_as(
            format!("commit rename failed: {err}"),
            DownloadFailureClass::Unknown,
        );
    }
    let _ = tokio::fs::remove_file(with_suffix(&job.target, META_SUFFIX)).await;
    if let Some(sha256) = verified {
        let target = job.target.clone();
        let written =
            tokio::task::spawn_blocking(move || write_artifact_meta(&target, &sha256)).await;
        if let Err(err) = written {
            tracing::warn!(%err, "artifact meta task failed");
        }
    }
    Outcome::Done
}

/// Rename the fetched `.part` into place, then flush the target directory's
/// entry so the rename itself survives a crash (the bytes were already
/// fsynced). The flush is best-effort: the file is committed, so a flush
/// failure is logged, never reported as a failed download (mirrors
/// `jobs::write_atomic` / BUG-jobs-fsync-dir-windows).
async fn commit_rename(
    part: &Path,
    target: &Path,
    dir_sync: fn(&Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    tokio::fs::rename(part, target).await?;
    if let Some(dir) = target.parent() {
        let dir = dir.to_path_buf();
        match tokio::task::spawn_blocking(move || dir_sync(&dir)).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => tracing::warn!(%err, "commit directory flush failed"),
            Err(err) => tracing::warn!(%err, "commit directory flush task failed"),
        }
    }
    Ok(())
}

/// Directory-entry flush: Unix can open and sync a directory; elsewhere
/// (Windows) this is a no-op.
#[cfg(unix)]
fn sync_directory(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

#[cfg(not(unix))]
fn sync_directory(_dir: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Terminal tail of a fetched stream: fsync, checksum enforcement (only
/// when the source published one — a mismatch deletes the sidecars), then
/// the commit rename, carrying the verified digest for provenance.
async fn finalize(
    job: &Job,
    part: &Path,
    file: tokio::fs::File,
    hasher: Option<Sha256>,
    expected: Option<String>,
    done: u64,
    total: Option<u64>,
) -> Outcome {
    if let Err(err) = file.sync_all().await {
        tracing::warn!(path = %part.display(), %err, "part flush failed");
        // Local IO, not the network: permanent (previously misreported as
        // `network_transient`).
        return Outcome::failed_as(PART_FLUSH_FAILED.to_owned(), DownloadFailureClass::Unknown);
    }
    drop(file);
    // A short-but-clean stream must never be committed as complete: with no
    // published digest, only the negotiated total can catch truncation.
    if let Some(total) = total
        && done != total
    {
        return Outcome::Failed {
            error: format!("incomplete body: got {done} of {total} bytes"),
            keep_part: true,
            failure_class: DownloadFailureClass::Unknown,
        };
    }
    let mut verified: Option<String> = None;
    if let (Some(expected), Some(hash)) = (expected, hasher) {
        let got = hex_lower(&hash.finalize());
        if got != expected.to_ascii_lowercase() {
            remove_sidecars(&job.target).await;
            return Outcome::Failed {
                error: format!("checksum mismatch: expected sha256 {expected}, got {got}"),
                keep_part: false,
                failure_class: DownloadFailureClass::ChecksumMismatch,
            };
        }
        verified = Some(got);
    }
    let outcome = commit(job, part, verified).await;
    if outcome == Outcome::Done {
        patch_entry(&job.entry, |e| {
            e.bytes_done = done.saturating_add(job.progress_offset);
        });
    }
    outcome
}

/// Test hook (`tests/download_retry.rs`): `HONKBOX_TEST_RETRY_SLEEP_MS`
/// caps the inter-attempt backoff sleep so fixture runs never really wait
/// out the policy delay (the delay MATH is unit-tested on the pure
/// `retry_delay` with an injected jitter). Read once per process; unset
/// (the production default) honors the computed delay. Never set outside
/// tests; every download harness leaves it unset.
static RETRY_SLEEP_CAP_MS: OnceLock<Option<u64>> = OnceLock::new();

/// Backoff sleep between retry attempts: the computed policy delay, capped
/// by the test hook when armed. Cancellation-aware (the caller wraps it in
/// `run_until_cancelled`).
async fn retry_sleep(delay: Duration) {
    let cap = RETRY_SLEEP_CAP_MS
        .get_or_init(|| {
            std::env::var("HONKBOX_TEST_RETRY_SLEEP_MS")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
        })
        .map(Duration::from_millis);
    if cap.is_some_and(|cap| cap < delay) {
        tokio::time::sleep(cap.expect("checked")).await;
    } else {
        tokio::time::sleep(delay).await;
    }
}

/// The actual ranged fetch: ETag-gated resume negotiation, streamed writes
/// with cancel-at-chunk-boundary, checksum verification, fsync + rename. A
/// poisoned resume prefix (416 / wrong offset / wrong `ETag`) self-heals:
/// sidecars are dropped and the fetch retried cold once (outside the
/// backoff budget). Retryable failures (429 / 5xx / transport errors) are
/// retried with the ticket's jittered exponential backoff (base 1 s, ×2,
/// cap 30 s, at most `RETRY_MAX` retries, a larger upstream `Retry-After`
/// honored); permanent failures (404, checksum mismatch, disk full, …)
/// return immediately. Also drives staged tree components (the staged-tree
/// runner calls it per component).
pub(super) async fn fetch_one(
    client: &reqwest::Client,
    job: &Job,
    token: &CancellationToken,
) -> Outcome {
    let part = with_suffix(&job.target, PART_SUFFIX);
    let meta_path = with_suffix(&job.target, META_SUFFIX);
    let mut cold_sha = None;
    for cold_retry in [false, true] {
        let mut retries: u32 = 0;
        loop {
            match fetch_attempt(
                client,
                job,
                token,
                &part,
                &meta_path,
                cold_retry,
                cold_sha.clone(),
            )
            .await
            {
                Ok(outcome) => return outcome,
                Err(AttemptError::Cancelled) => return Outcome::Cancelled,
                Err(AttemptError::RetryCold { saved_sha }) => {
                    // Drop the poisoned prefix; carry its checksum into the
                    // cold retry so verification cannot silently disappear.
                    remove_sidecars(&job.target).await;
                    cold_sha = saved_sha;
                    break;
                }
                Err(AttemptError::Failure(failure)) if failure.retryable && retries < RETRY_MAX => {
                    let Some(delay) = retry_delay(retries, failure.retry_after, clock_jitter())
                    else {
                        return failure.into();
                    };
                    retries += 1;
                    // One warn-log per attempt: attempt / reason / next delay.
                    tracing::warn!(
                        download = %job.id,
                        attempt = retries,
                        reason = %failure.error,
                        delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
                        "download attempt failed; retrying with backoff"
                    );
                    if token
                        .run_until_cancelled(retry_sleep(delay))
                        .await
                        .is_none()
                    {
                        return Outcome::Cancelled;
                    }
                }
                Err(AttemptError::Failure(failure)) => return failure.into(),
            }
        }
    }
    // Unreachable: without a resume there is no Range to reject.
    Outcome::failed("cold retry after unusable resume failed".to_owned())
}

/// Test hook (`tests/download_disk_full.rs`): `HONKBOX_TEST_PART_FAULT_PREFIX`
/// names a `.part` FILE-NAME prefix whose first streamed body write must
/// fail once with raw `errno 28` (`ENOSPC`) — the exact error shape
/// `classify_io` maps to `DiskFull`. Read once per process; unset (the
/// production default) disables the hook. Never set outside tests, and
/// every download harness leaves it unset: the sentinel scope keeps the
/// blast radius to destinations a fixture itself names.
static PART_FAULT_PREFIX: OnceLock<Option<String>> = OnceLock::new();

/// One-shot flag so an armed fault fires exactly once per process.
static PART_FAULT_TAKEN: AtomicBool = AtomicBool::new(false);

/// Runtime-armed ENOSPC injection point on the `.part` body-write path
/// (read-once env arm, then a cheap `OnceLock` lookup per write): the
/// first streamed write against a sentinel-named part fails with raw
/// `errno 28` (`ENOSPC`). Returns `None` (write proceeds) whenever the
/// hook is unset or already consumed.
fn part_write_fault(part: &Path) -> Option<std::io::Error> {
    let prefix = PART_FAULT_PREFIX
        .get_or_init(|| std::env::var("HONKBOX_TEST_PART_FAULT_PREFIX").ok())
        .as_deref()?;
    let armed = part
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|name| name.starts_with(prefix));
    (armed && !PART_FAULT_TAKEN.swap(true, Ordering::SeqCst))
        .then(|| std::io::Error::from_raw_os_error(28))
}

/// One fetch attempt; `cold_retry` ignores the sidecar entirely. Returns
/// the terminal outcome, or an attempt-level error (`AttemptError`) whose
/// retryable arm `fetch_one` resolves with the backoff loop.
// Setup → negotiate → stream → finalize stays in one function so cancel
// handling and sidecar state cannot drift apart.
#[allow(clippy::too_many_lines)]
async fn fetch_attempt(
    client: &reqwest::Client,
    job: &Job,
    token: &CancellationToken,
    part: &Path,
    meta_path: &Path,
    cold_retry: bool,
    cold_sha: Option<String>,
) -> Result<Outcome, AttemptError> {
    // Another pull (or process) committed the file while we waited.
    if job.target.is_file() {
        remove_sidecars(&job.target).await;
        return Ok(Outcome::AlreadyPresent);
    }
    let (saved, resumed_size) = if cold_retry {
        (None, 0)
    } else {
        // Resume identity compares the REDACTED source (queries are an
        // internal fetch detail; sidecars never carry them).
        resume_state(part, meta_path, &job.state_source).await
    };
    let resume = resumed_size > 0
        && saved
            .as_ref()
            .and_then(|meta| strong_etag(meta.etag.as_deref()))
            .is_some();

    patch_entry(&job.entry, |e| {
        e.state = if resume {
            DownloadStatus::Resuming
        } else {
            DownloadStatus::Running
        };
        // Tree components accumulate DTO progress: `progress_offset` is
        // what earlier components already streamed (0 for single-file).
        e.bytes_done = if resume { resumed_size } else { 0 }.saturating_add(job.progress_offset);
        e.bytes_total = if resume {
            saved
                .as_ref()
                .and_then(|meta| meta.bytes_total)
                .map(|total| total.saturating_add(job.progress_offset))
        } else {
            None
        };
        // Keep the recorded drop reason visible across a resume until this
        // attempt resolves its own (the sidecar is the only carrier from a
        // previous process).
        e.auth_dropped = saved.as_ref().and_then(|meta| meta.auth_dropped.clone());
    });

    let resolved = match send_get(client, job, token, saved.as_ref(), resumed_size, resume).await {
        Ok(resolved) => resolved,
        Err(err) => return Err(err),
    };
    let negotiated = match negotiate_response(
        resolved.response.status(),
        resolved.response.headers(),
        resolved.response.content_length(),
        resolved.pinned_etag.as_deref(),
        &ResumeInputs {
            resume,
            resumed_size,
            saved_total: saved.as_ref().and_then(|meta| meta.bytes_total),
            saved_sha: saved
                .as_ref()
                .and_then(|meta| meta.sha256.clone())
                .or(cold_sha),
            saved_etag: saved.as_ref().and_then(|meta| meta.etag.clone()),
            fresh_sha: job.expected_sha.clone(),
        },
    ) {
        Ok(negotiated) => negotiated,
        Err(err) => return Err(err),
    };

    patch_entry(&job.entry, |e| {
        e.bytes_done = negotiated.start_done.saturating_add(job.progress_offset);
        e.bytes_total = negotiated
            .total
            .map(|total| total.saturating_add(job.progress_offset));
        e.resumable = negotiated.can_resume;
        e.resumable_reason = if negotiated.can_resume {
            None
        } else {
            Some("source lacks a strong validator and byte ranges".to_owned())
        };
        if negotiated.expected_sha.is_some() {
            e.verification_state = DownloadVerificationState::Pending;
        }
        // This attempt's own reason (or None when it did not drop the
        // credential): the DTO reports the current fetch, not stale provenance.
        e.auth_dropped.clone_from(&resolved.auth_dropped);
    });
    record_meta(
        meta_path,
        job,
        &negotiated,
        &resolved.url,
        resolved.auth_dropped.as_deref(),
    )
    .await;

    let (mut file, mut hasher) = match open_part(
        part,
        negotiated.append,
        resumed_size,
        negotiated.expected_sha.as_ref(),
    )
    .await
    {
        Ok(opened) => opened,
        Err(err) => return Err(err),
    };

    let stream = resolved.response.bytes_stream();
    tokio::pin!(stream);
    let mut done = negotiated.start_done;
    loop {
        let chunk = tokio::select! {
            biased;
            () = token.cancelled() => {
                drop(file);
                return Err(AttemptError::Cancelled);
            }
            item = stream.next() => match item {
                Some(Ok(chunk)) => chunk,
                Some(Err(err)) => {
                    drop(file);
                    // Transport errors can embed the fetched URL; redact it
                    // (query/fragment stripped) before the text reaches a
                    // DTO or the log. They are the ticket's retryable
                    // network class: the sidecars stay and `fetch_one`
                    // re-attempts with backoff (a resume re-decides
                    // freshness via `If-Range`).
                    return Err(AttemptError::Failure(AttemptFailure {
                        error: redact_error(format!("transfer failed: {err}"), &job.url),
                        failure_class: DownloadFailureClass::NetworkTransient,
                        keep_part: true,
                        retryable: true,
                        retry_after: None,
                    }));
                }
                None => break,
            }
        };
        // Runtime ENOSPC seam: an armed sentinel-named `.part` fails its
        // first body write so the real fetch path exercises the DiskFull
        // classification (see tests/download_disk_full.rs); unset by
        // default, `part_write_fault` then returns `None` here.
        let written = match part_write_fault(part) {
            Some(fault) => Err(fault),
            None => file.write_all(&chunk).await,
        };
        if let Err(err) = written {
            drop(file);
            // Disk full is actionable and FATAL per the ticket contract:
            // never retried (the sidecars stay for a later resume).
            if classify_io(&err) == DownloadFailureClass::DiskFull {
                return Err(AttemptError::Failure(AttemptFailure::permanent(
                    disk_full_message(),
                    DownloadFailureClass::DiskFull,
                )));
            }
            // Other write errors are local IO, not the network: permanent
            // too (previously misreported as `network_transient`).
            return Err(AttemptError::Failure(AttemptFailure::permanent(
                redact_error(format!("write failed: {err}"), &job.url),
                DownloadFailureClass::Unknown,
            )));
        }
        if let Some(hash) = hasher.as_mut() {
            hash.update(&chunk);
        }
        let chunk_len = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
        done += chunk_len;
        DOWNLOAD_BYTES[kind_slot(job.kind)].fetch_add(chunk_len, Ordering::Relaxed);
        patch_entry(&job.entry, |e| e.bytes_done = done);
    }
    Ok(finalize(
        job,
        part,
        file,
        hasher,
        negotiated.expected_sha.clone(),
        done,
        negotiated.total,
    )
    .await)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Mutex;

    static FLUSHED: Mutex<Option<PathBuf>> = Mutex::new(None);

    fn scratch(tag: &str) -> PathBuf {
        honkbox_residency::scratch_dir(&format!("fetch-{tag}")).expect("scratch dir created")
    }

    #[allow(clippy::unnecessary_wraps)]
    fn recording(dir: &Path) -> std::io::Result<()> {
        *FLUSHED.lock().expect("flush lock") = Some(dir.to_path_buf());
        Ok(())
    }

    fn failing(_dir: &Path) -> std::io::Result<()> {
        Err(std::io::Error::other("simulated dir flush failure"))
    }

    #[tokio::test]
    async fn commit_rename_flushes_the_target_directory() {
        let dir = scratch("flush");
        let part = dir.join("model.gguf.part");
        let target = dir.join("model.gguf");
        std::fs::write(&part, b"weights").expect("part written");

        commit_rename(&part, &target, recording)
            .await
            .expect("commit");

        assert_eq!(std::fs::read(&target).expect("committed"), b"weights");
        assert_eq!(
            FLUSHED.lock().expect("flush lock").as_deref(),
            Some(dir.as_path())
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn commit_rename_tolerates_a_directory_flush_failure() {
        let dir = scratch("flush-fail");
        let part = dir.join("model.gguf.part");
        let target = dir.join("model.gguf");
        std::fs::write(&part, b"weights").expect("part written");

        commit_rename(&part, &target, failing)
            .await
            .expect("a committed file is never reported as failed");

        assert!(target.is_file());
        std::fs::remove_dir_all(&dir).ok();
    }
}
