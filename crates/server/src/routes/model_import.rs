//! `POST /v1/models/import` (FEAT-models-local-path-import): copy a local
//! file into the managed root. The caller's file is never moved, renamed
//! or deleted; an existing destination is refused, never overwritten; the
//! digest is computed from the copied bytes in bounded chunks and recorded
//! beside the file as a locally computed digest; provenance stays
//! `user_supplied` by the scan default (no provider, revision or licence
//! is ever inferred from the file name).

use std::fmt;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use honkbox_api_types::{ModelImportRequest, ModelImportResult};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::downloads::enqueue_rejection;
use super::openai_constraints::{json_response, openai_error_response};
use crate::downloads::{FileStamp, hash_and_persist};

/// Monotonic suffix of the staging file name: `<name>.import.<pid>.<n>.part`.
/// The pid separates processes, the counter separates concurrent imports in
/// one process, and `create_new` refuses an existing path, so no import can
/// clobber another's partial file (or a stale `<dest>.part`).
static STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Bounded retries when a staging name is (unexpectedly) already taken.
const STAGING_ATTEMPTS: u32 = 16;

/// Why a copy produced no import. `SourceMissing` maps to 404 (the caller
/// named a file that is not there), the rest to 400/500 by shape.
#[derive(Debug, PartialEq, Eq)]
enum ImportError {
    SourceMissing,
    SourceNotFile,
    SourceIo(String),
    DestinationExists,
    CopyFailed(String),
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceMissing => write!(f, "source_path: not found"),
            Self::SourceNotFile => write!(f, "source_path: not a regular file"),
            Self::SourceIo(msg) => write!(f, "source_path: {msg}"),
            Self::DestinationExists => write!(f, "destination already exists"),
            Self::CopyFailed(msg) => write!(f, "import copy failed: {msg}"),
        }
    }
}

impl ImportError {
    /// `OpenAI`-envelope response with a stable machine-readable code.
    fn into_response(self) -> Response {
        let (status, code) = match &self {
            Self::SourceMissing => (StatusCode::NOT_FOUND, "source_not_found"),
            Self::SourceNotFile => (StatusCode::BAD_REQUEST, "source_not_regular_file"),
            Self::SourceIo(_) => (StatusCode::INTERNAL_SERVER_ERROR, "source_io_error"),
            Self::DestinationExists => (StatusCode::CONFLICT, "destination_exists"),
            Self::CopyFailed(_) => (StatusCode::INTERNAL_SERVER_ERROR, "import_copy_failed"),
        };
        openai_error_response(status, self.to_string(), Some(code))
    }
}

/// Named code for an `enqueue_rejection` status (path confinement/root errors).
fn rejection_code(status: StatusCode) -> &'static str {
    match status {
        StatusCode::CONFLICT => "target_busy",
        StatusCode::INTERNAL_SERVER_ERROR => "internal_error",
        _ => "invalid_request",
    }
}

/// Error mapping shared by the async pre-check and the blocking re-state:
/// a missing path is 404, a non-file (directory, FIFO, device) is 400, and
/// any other stat failure is a source IO 500.
fn check_source(meta: std::io::Result<std::fs::Metadata>) -> Result<(), ImportError> {
    match meta {
        Ok(meta) if meta.is_file() => Ok(()),
        Ok(_) => Err(ImportError::SourceNotFile),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Err(ImportError::SourceMissing),
        Err(err) => Err(ImportError::SourceIo(err.to_string())),
    }
}

/// The import request must be small (a few hundred bytes); 1 MiB bounds
/// even a hostile body.
pub(crate) const IMPORT_BODY_CAP: usize = 1024 * 1024;

/// `POST /v1/models/import`: copy a local file into an allowlisted managed
/// subroot, hash it with the downloads supervisor's bounded streamer, and
/// write the artifact sidecar. The destination is confined by
/// `validate_relative` (no `..`, absolute paths, backslashes or control
/// characters); an existing destination is refused with 409; the source is
/// never modified. The registry scan defaults the imported entry to
/// `user_supplied` provenance; the shared rescan signal is fired so the
/// entry surfaces on the next scan.
#[utoipa::path(
    post,
    path = "/v1/models/import",
    request_body = ModelImportRequest,
    responses(
        (status = 200, description = "Copied, hashed and sidecar written", body = ModelImportResult),
        (status = 400, description = "Unusable path/source shape or invalid JSON body"),
        (status = 404, description = "Source file not found"),
        (status = 409, description = "Destination already exists (never overwritten)"),
        (status = 500, description = "No managed models root or copy IO failure")
    )
)]
pub(crate) async fn post_model_import(config: AppConfig, body: Vec<u8>) -> Response {
    let request: ModelImportRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(err) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("invalid JSON body: {err}"),
                Some("invalid_request"),
            );
        }
    };
    let dest = match config.downloads.managed_file(request.kind, &request.path) {
        Ok(dest) => dest,
        Err(err) => {
            let (status, message) = enqueue_rejection(&err);
            return openai_error_response(status, message, Some(rejection_code(status)));
        }
    };
    let source = PathBuf::from(&request.source_path);
    if !source.is_absolute() {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "source_path: absolute host path required".to_owned(),
            Some("invalid_request"),
        );
    }
    if let Err(err) = check_source(tokio::fs::metadata(&source).await) {
        return err.into_response();
    }
    let outcome = tokio::task::spawn_blocking(move || copy_and_hash(&source, &dest)).await;
    let (sha256, bytes) =
        match outcome.unwrap_or_else(|err| Err(ImportError::CopyFailed(err.to_string()))) {
            Ok(imported) => imported,
            Err(err) => {
                if matches!(&err, ImportError::CopyFailed(_)) {
                    tracing::warn!(%err, "model import failed");
                }
                return err.into_response();
            }
        };
    // The imported file only appears once a scan sees it: fire the same
    // rescan signal download commits use.
    config.downloads.rescan_signal().notify_one();
    json_response(
        StatusCode::OK,
        &ModelImportResult {
            kind: request.kind,
            path: request.path,
            bytes,
            sha256,
        },
    )
}

/// Synchronous copy + hash (callers run this on the blocking pool):
/// stream 1 MiB chunks into a unique sibling staging file, commit it with a
/// no-overwrite hard link, hash the committed copy with the downloads
/// supervisor bounded streamer and persist the digest beside it (`local`
/// origin - honkbox computed it; no publisher claim exists). Returns the
/// digest and the committed file exact byte count (stamped after the copy,
/// never taken from the source before it). The staging file is removed on
/// success and failure; the source is only read.
fn copy_and_hash(source: &Path, dest: &Path) -> Result<(String, u64), ImportError> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| ImportError::CopyFailed(format!("mkdir: {err}")))?;
    }
    let (tmp, out) = create_staging(dest)?;
    if let Err(err) = stream_copy(source, out) {
        std::fs::remove_file(&tmp).ok();
        return Err(err);
    }
    commit_staged(&tmp, dest)?;
    let stamp = FileStamp::stamp_of(dest)
        .map_err(|err| ImportError::CopyFailed(format!("stamp: {err}")))?;
    let sha256 = hash_and_persist(dest, &stamp).map_err(|err| {
        // The copy exists; only the digest failed. The file stays (an
        // import that lost its sidecar is still the caller bytes).
        tracing::warn!(target = %dest.display(), error = %err, "import sidecar write failed");
        ImportError::CopyFailed(err.to_string())
    })?;
    Ok((sha256, stamp.bytes))
}

/// Create a unique staging file beside `dest` with `create_new`, so it never
/// clobbers another import partial file or a stale `<dest>.part`.
fn create_staging(dest: &Path) -> Result<(PathBuf, std::fs::File), ImportError> {
    let name = dest
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .ok_or_else(|| ImportError::CopyFailed("destination has no file name".to_owned()))?;
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    for _ in 0..STAGING_ATTEMPTS {
        let sequence = STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(
            "{name}.import.{}.{sequence}.part",
            std::process::id()
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => return Ok((tmp, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => {
                return Err(ImportError::CopyFailed(format!("create staging: {err}")));
            }
        }
    }
    Err(ImportError::CopyFailed(
        "no unique staging file name".to_owned(),
    ))
}

/// Commit the staging file at `dest` without overwriting: `hard_link` fails
/// with `AlreadyExists` instead of replacing (unlike `rename`). The staging
/// link is removed whichever way the commit goes; the parent-directory sync
/// is best effort after success (a committed file is never reported failed).
fn commit_staged(tmp: &Path, dest: &Path) -> Result<(), ImportError> {
    let linked = std::fs::hard_link(tmp, dest);
    std::fs::remove_file(tmp).ok();
    match linked {
        Ok(()) => {
            sync_parent(dest);
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(ImportError::DestinationExists)
        }
        Err(err) => Err(ImportError::CopyFailed(format!("commit: {err}"))),
    }
}

/// Flush the committed directory entry (best effort; Unix only, like
/// `jobs.rs::fsync_commit`).
#[cfg(unix)]
fn sync_parent(dest: &Path) {
    let Some(parent) = dest.parent() else {
        return;
    };
    if let Err(err) = std::fs::File::open(parent).and_then(|directory| directory.sync_all()) {
        tracing::warn!(target = %dest.display(), error = %err, "import directory sync failed");
    }
}

#[cfg(not(unix))]
fn sync_parent(_dest: &Path) {}

/// Bounded 1 MiB chunked copy into `out`. The source path is re-stated
/// immediately before it is opened, and the open handle is re-stated again:
/// the async pre-check ran earlier, and `File::open` on a FIFO swapped in
/// since would block this thread before any post-open check could run.
/// (The stat narrows that window but cannot close it: std exposes no
/// `O_NONBLOCK` open. ponytail: one parked blocking-pool thread per raced
/// request is the ceiling; add a non-blocking open if the endpoint ever
/// faces untrusted callers.) A failed chunk leaves the staging file for
/// the caller cleanup.
fn stream_copy(source: &Path, mut out: std::fs::File) -> Result<(), ImportError> {
    check_source(std::fs::metadata(source))?;
    let mut src = std::fs::File::open(source).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            ImportError::SourceMissing
        } else {
            ImportError::SourceIo(err.to_string())
        }
    })?;
    let meta = src
        .metadata()
        .map_err(|err| ImportError::SourceIo(err.to_string()))?;
    if !meta.is_file() {
        return Err(ImportError::SourceNotFile);
    }
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = match src.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => read,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(ImportError::SourceIo(err.to_string())),
        };
        out.write_all(&buffer[..read])
            .map_err(|err| ImportError::CopyFailed(format!("write: {err}")))?;
    }
    out.flush()
        .and_then(|()| out.sync_all())
        .map_err(|err| ImportError::CopyFailed(format!("flush: {err}")))?;
    Ok(())
}
