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

use honkbox_api_types::{ModelImportRequest, ModelImportResult};
use salvo::http::StatusCode;
use salvo::prelude::{Response, Text};

use super::AppConfig;
use super::downloads::enqueue_rejection;
use super::openai_constraints::json_response;
use crate::downloads::{FileStamp, hash_and_persist};

fn text_response(status: StatusCode, message: String) -> Response {
    let mut response = Response::new();
    response.status_code(status);
    response.render(Text::Plain(message));
    response
}

/// Why a copy produced no import. `SourceMissing` maps to 404 (the caller
/// named a file that is not there), the rest to 400/500 by shape.
#[derive(Debug, PartialEq, Eq)]
enum ImportError {
    SourceMissing,
    SourceIo(String),
    DestinationExists,
    CopyFailed(String),
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceMissing => write!(f, "source_path: not found"),
            Self::SourceIo(msg) => write!(f, "source_path: {msg}"),
            Self::DestinationExists => write!(f, "destination already exists"),
            Self::CopyFailed(msg) => write!(f, "import copy failed: {msg}"),
        }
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
            return text_response(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    };
    let dest = match config.downloads.managed_file(request.kind, &request.path) {
        Ok(dest) => dest,
        Err(err) => {
            let (status, message) = enqueue_rejection(&err);
            return text_response(status, message);
        }
    };
    let source = PathBuf::from(&request.source_path);
    if !source.is_absolute() {
        return text_response(
            StatusCode::BAD_REQUEST,
            "source_path: absolute host path required".to_owned(),
        );
    }
    let source_meta = match tokio::fs::metadata(&source).await {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return text_response(
                StatusCode::NOT_FOUND,
                ImportError::SourceMissing.to_string(),
            );
        }
        Err(err) => {
            return text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                ImportError::SourceIo(err.to_string()).to_string(),
            );
        }
    };
    if source_meta.is_dir() {
        return text_response(
            StatusCode::BAD_REQUEST,
            "source_path: not a regular file".to_owned(),
        );
    }
    let bytes = source_meta.len();
    let outcome = tokio::task::spawn_blocking(move || copy_and_hash(&source, &dest)).await;
    let sha256 = match outcome.unwrap_or_else(|err| Err(ImportError::CopyFailed(err.to_string()))) {
        Ok(sha256) => sha256,
        Err(ImportError::DestinationExists) => {
            return text_response(
                StatusCode::CONFLICT,
                "destination already exists".to_owned(),
            );
        }
        Err(ImportError::SourceMissing) => {
            return text_response(StatusCode::NOT_FOUND, "source_path: not found".to_owned());
        }
        Err(ImportError::SourceIo(msg)) => {
            return text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("source_path: {msg}"),
            );
        }
        Err(ImportError::CopyFailed(msg)) => {
            tracing::warn!(msg, "model import failed");
            return text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("import copy failed: {msg}"),
            );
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
/// stream 1 MiB chunks into a sibling `.part` file so neither the read nor
/// the write buffers the whole file, then hash the committed copy with the
/// downloads supervisor's bounded streamer and persist the digest beside
/// it (`local` origin — honkbox computed it; no publisher claim exists).
/// Any failure removes the partial destination; the source is only read.
fn copy_and_hash(source: &Path, dest: &Path) -> Result<String, ImportError> {
    if dest.exists() {
        return Err(ImportError::DestinationExists);
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| ImportError::CopyFailed(format!("mkdir: {err}")))?;
    }
    let mut tmp = dest.as_os_str().to_os_string();
    tmp.push(".part");
    let tmp = PathBuf::from(tmp);
    let result = stream_copy(source, &tmp).and_then(|()| {
        std::fs::rename(&tmp, dest).map_err(|err| ImportError::CopyFailed(format!("rename: {err}")))
    });
    if let Err(err) = result {
        std::fs::remove_file(&tmp).ok();
        return Err(err);
    }
    let stamp = FileStamp::stamp_of(dest)
        .map_err(|err| ImportError::CopyFailed(format!("stamp: {err}")))?;
    hash_and_persist(dest, &stamp).map_err(|err| {
        // The copy exists; only the digest failed. The file stays (an
        // import that lost its sidecar is still the caller's bytes).
        tracing::warn!(target = %dest.display(), error = %err, "import sidecar write failed");
        ImportError::CopyFailed(err.to_string())
    })
}

/// Bounded 1 MiB chunked copy; a failed chunk leaves the `.part` for the
/// caller's cleanup.
fn stream_copy(source: &Path, tmp: &Path) -> Result<(), ImportError> {
    let mut src = std::fs::File::open(source).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            ImportError::SourceMissing
        } else {
            ImportError::SourceIo(err.to_string())
        }
    })?;
    let mut out = std::fs::File::create(tmp)
        .map_err(|err| ImportError::CopyFailed(format!("create: {err}")))?;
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
