//! Binary artifact transport (TASK-binary-artifact-api): content-addressed
//! blob storage with chunked/resumable upload and ranged streaming download.
//!
//! Storage shape (under the resolved data dir's `artifacts/` root):
//! - `blobs/<aa>/<sha256>` — the artifact bytes, addressed by their own
//!   sha256 (`<aa>` = first two hex chars). Content addressing makes
//!   uploads idempotent at the storage layer: the same bytes always land at
//!   the same path, so a completed blob is immutable and deduplicated.
//! - `blobs/<aa>/<sha256>.json` — the served sidecar ([`ArtifactInfo`]):
//!   size, chunk count, declared content type.
//! - `uploads/<ulid>/` — one in-progress upload per directory: received
//!   chunks (`<index>-<digest8>.chunk`, renamed into place after fsync) and
//!   a small `manifest.json` chunk registry (`index → {sha256, bytes}`).
//!   The on-disk manifest is what makes an interrupted upload resumable
//!   across a server restart; the client re-sends only the chunks missing
//!   from the manifest it last saw.
//!
//! Temp discipline mirrors `downloads.rs`: bytes land in a sibling `.part`
//! file in the final directory tree, fsync, then `rename` — a reader never
//! sees a half-written blob, and a crash leaves the `.part` (or the intact
//! `uploads/` manifest) for the next attempt. Both `blobs/` and `uploads/`
//! live under one root, so every rename is same-filesystem.
//!
//! Memory contract: request bytes arrive as one `Bytes` (zero-copy slices
//! for multipart parts) and stream to disk through the hash/write loop;
//! downloads stream from disk through [`BlobStream`] (64 KiB heap per
//! in-flight response regardless of blob size). Chunk payloads travel as
//! multipart binary parts or a raw body — never base64 — so the wire and
//! the disk see the same bytes.
//!
//! Caps: [`CHUNK_MAX_BYTES`] bounds one multipart part (8 MiB),
//! `MAX_CHUNK_COUNT` bounds a session's declared chunks, and
//! `MAX_PARTS_PER_REQUEST` bounds parts per request; `max_artifact_bytes`
//! (config `[artifacts] max_artifact_bytes`, default
//! [`crate::config::DEFAULT_ARTIFACT_MAX_BYTES`]) bounds the total artifact.
//! Byte caps are reject-not-clamp with named 413 codes (`chunk_too_large` /
//! `artifact_too_large`); count/part bounds and active declared content types
//! are named 400s.
//!
//! Path safety: ids and upload ids are the ONLY client-controlled strings,
//! and both are validated to closed formats (64 hex chars / canonical ULID)
//! before they ever touch the filesystem — there is no client-supplied
//! path anywhere.
//!
//! Route admission is deliberately NOT wired into the GPU resource ledger:
//! uploads/downloads are pure disk IO with no model residency, so there is
//! no slot to acquire.

use bytes::Bytes;
use honkbox_api_types::{ArtifactInfo, ArtifactManifest};
use salvo::http::{HeaderMap, HeaderValue, Method, ResBody, StatusCode, header};
use salvo::prelude::Response;

use crate::routes::AppConfig;

#[path = "artifacts/layout.rs"]
mod layout;
#[path = "artifacts/routes.rs"]
mod routes;
#[path = "artifacts/store.rs"]
mod store;

// Used by routes/capabilities.rs in the server binary; integration tests
// path-include this module without that consumer.
#[allow(unused_imports)]
pub use layout::CHUNK_MAX_BYTES;
use routes::{BlobStream, if_match_matches, if_range_matches, parse_range, read_sidecar};
pub use store::Registry;
use store::{declared_content_type, normalize_artifact_id, store_single_shot};

// Used by routes/images_edit.rs and routes/images_generate.rs in the server binary.
#[allow(unused_imports)]
pub(crate) use store::hex_lower;

#[path = "artifacts/error.rs"]
mod error;
pub(crate) use error::*;
/// `POST /v1/artifacts`: upload one binary artifact.
///
/// Two modes on one route:
///
/// **Single-shot** — any non-multipart body (usually
/// `application/octet-stream`). The whole body is the artifact; it streams
/// to disk (never buffered) and is rejected with a named 413
/// `artifact_too_large` past the configured cap. Returns `201` with the
/// [`ArtifactInfo`] descriptor — `id` IS the content sha256, and it is the
/// `{id}` of the bytes route.
///
/// **Chunked/resumable** — `multipart/form-data`. Declare `X-Chunk-Count`
/// on the first request; each form part is one binary chunk, optionally
/// tagged with an `X-Chunk-Index` header (parts without it fill the lowest
/// unreceived index, so chunks may arrive in any order). Every response
/// carries the current [`ArtifactManifest`] (`status: "uploading"` with the
/// received-chunk registry). To resume an interrupted upload, re-send ONLY
/// the missing chunks with `X-Upload-Id: <upload_id>` set (the count must
/// match); a duplicate chunk re-POST with identical bytes is idempotent
/// (`200`, no state change), while different bytes for a received index are
/// `409 upload_conflict`. The request delivering the last missing chunk
/// finalizes in-line: its manifest flips to `status: "complete"` with the
/// `artifact` descriptor (content sha256, size, chunk count, id). Chunks
/// are capped at 8 MiB each (named 413 `chunk_too_large`), the artifact
/// total at the configured cap (`artifact_too_large`).
///
/// Optional `X-Artifact-Content-Type` (both modes) records the content type
/// served by `GET /v1/artifacts/{id}/bytes` (default
/// `application/octet-stream`). Active types (HTML, SVG, JavaScript, XML
/// markup) and parameterised values are rejected. GET always forces
/// `Content-Disposition: attachment` and `X-Content-Type-Options: nosniff`.
#[utoipa::path(
    post,
    path = "/v1/artifacts",
    request_body(content = String, description = "raw artifact bytes (single-shot), or multipart/form-data where each part is one binary chunk"),
    responses(
        (status = 201, description = "Single-shot upload stored", body = ArtifactInfo),
        (status = 200, description = "Chunk(s) accepted; current upload manifest (complete when the final chunk landed)", body = ArtifactManifest),
        (status = 400, description = "Bad chunk count/index or unusable content type", body = honkbox_api_types::OpenAiError),
        (status = 404, description = "Unknown X-Upload-Id", body = honkbox_api_types::OpenAiError),
        (status = 409, description = "Chunk index re-sent with different bytes, or chunk count changed", body = honkbox_api_types::OpenAiError),
        (status = 413, description = "Chunk over 8 MiB (chunk_too_large) or artifact over the configured total cap (artifact_too_large)", body = honkbox_api_types::OpenAiError),
        (status = 500, description = "No data dir (storage unavailable) or disk failure", body = honkbox_api_types::OpenAiError)
    )
)]
pub async fn post_artifact(config: AppConfig, headers: HeaderMap, body: Bytes) -> Response {
    let reg = &config.artifacts;
    let is_multipart = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("multipart/form-data"));
    if is_multipart {
        return match store_multipart(reg, &headers, body).await {
            Ok(response) => response,
            Err(err) => err.into_response(),
        };
    }
    let content_type = match declared_content_type(&headers) {
        Ok(content_type) => content_type,
        Err(err) => return err.into_response(),
    };
    // Content-Length pre-check: reject oversized single-shots BEFORE
    // streaming when the client declared the size (a named 413 instead of
    // the framework's bare one).
    if let Some(length) = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        && length > reg.max_artifact_bytes
    {
        return ArtifactError::ArtifactTooLarge(reg.max_artifact_bytes).into_response();
    }
    match store_single_shot(reg, content_type, body).await {
        Ok(info) => json_response(StatusCode::CREATED, info),
        Err(err) => err.into_response(),
    }
}
#[path = "artifacts/multipart.rs"]
mod multipart;
pub(crate) use multipart::*;
/// `GET /v1/artifacts/{id}/bytes` (HEAD behaves identically minus the
/// body): stream the stored artifact from disk.
///
/// Always answers `Accept-Ranges: bytes` and `ETag: "<sha256>"`. A single
/// `Range: bytes=a-b` request gets `206` + `Content-Range` + exactly the
/// slice; bogus/multi/unsatisfiable ranges are a named `416 invalid_range`
/// carrying `Content-Range: bytes */<size>`. `If-Match` with a stale `ETag`
/// is `412 precondition_failed`; `If-Range` with a stale `ETag` serves the
/// full `200` (RFC 7233). `{id}` is the content sha256 hex digest from the
/// upload manifest (`artifact.id`). Range responses leave this route
/// uncompressed — the router's compression predicate skips every response
/// carrying `Content-Range` — so range math and resume offsets stay honest.
#[utoipa::path(
    get,
    path = "/v1/artifacts/{id}/bytes",
    params(("id" = String, Path, description = "Artifact id (the content sha256 hex digest) from the upload manifest")),
    responses(
        (status = 200, description = "Full artifact bytes (binary body)", content_type = "application/octet-stream"),
        (status = 206, description = "Single byte-range slice (Content-Range included)", content_type = "application/octet-stream"),
        (status = 404, description = "Unknown artifact id", body = honkbox_api_types::OpenAiError),
        (status = 412, description = "If-Match does not match the current ETag", body = honkbox_api_types::OpenAiError),
        (status = 416, description = "Malformed, multi-, or unsatisfiable Range", body = honkbox_api_types::OpenAiError)
    )
)]
pub async fn get_artifact_bytes(
    config: AppConfig,
    method: Method,
    headers: HeaderMap,
    id: String,
) -> Response {
    let Some(id) = normalize_artifact_id(&id) else {
        return ArtifactError::ArtifactNotFound(id).into_response();
    };
    let Some(root) = config.artifacts.root.clone() else {
        return ArtifactError::ArtifactNotFound(id).into_response();
    };
    let target = Registry::blob_path(&root, &id);
    let size = match tokio::fs::metadata(&target).await {
        Ok(meta) => meta.len(),
        Err(_) => return ArtifactError::ArtifactNotFound(id).into_response(),
    };
    let content_type = read_sidecar(&root, &id, size).await.content_type;
    let etag = format!("\"{id}\"");

    if !if_match_matches(&headers, &id) {
        return ArtifactError::PreconditionFailed.into_response();
    }

    let range = if headers.contains_key(header::RANGE) {
        let raw = headers
            .get(header::RANGE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        if if_range_matches(&headers, &id) {
            match parse_range(raw, size) {
                Ok(slice) => slice,
                Err(err) => {
                    let mut response = err.into_response();
                    if let Ok(value) = HeaderValue::from_str(&format!("bytes */{size}")) {
                        response.headers_mut().insert(header::CONTENT_RANGE, value);
                    }
                    return response;
                }
            }
        } else {
            None // stale If-Range: serve the full representation
        }
    } else {
        None
    };

    let is_head = method == Method::HEAD;
    let (file, range_headers) = if let Some((start, end)) = range {
        use tokio::io::AsyncSeekExt as _;
        let mut file = match tokio::fs::File::open(&target).await {
            Ok(file) => file,
            Err(err) => return ArtifactError::Storage(format!("open blob: {err}")).into_response(),
        };
        if let Err(err) = file.seek(std::io::SeekFrom::Start(start)).await {
            return ArtifactError::Storage(format!("seek blob: {err}")).into_response();
        }
        let length = end - start + 1;
        (file, Some((format!("bytes {start}-{end}/{size}"), length)))
    } else {
        let file = match tokio::fs::File::open(&target).await {
            Ok(file) => file,
            Err(err) => return ArtifactError::Storage(format!("open blob: {err}")).into_response(),
        };
        (file, None)
    };

    let length = range_headers.as_ref().map_or(size, |&(_, length)| length);
    let mut response = Response::new();
    if is_head {
        drop(file);
    } else {
        response.body = ResBody::stream(BlobStream::new(file, length));
    }
    if range_headers.is_some() {
        response.status_code(StatusCode::PARTIAL_CONTENT);
    }
    {
        let out = response.headers_mut();
        if let Ok(value) = HeaderValue::from_str(&content_type) {
            out.insert(header::CONTENT_TYPE, value);
        }
        out.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        // Stored bytes must never execute in the server origin: force a
        // download and block sniffing even if a bad type slipped in.
        out.insert(
            header::CONTENT_DISPOSITION,
            HeaderValue::from_static("attachment"),
        );
        out.insert(
            "x-content-type-options",
            HeaderValue::from_static("nosniff"),
        );
        if let Ok(value) = HeaderValue::from_str(&etag) {
            out.insert(header::ETAG, value);
        }
        if let Ok(value) = length.to_string().parse() {
            out.insert(header::CONTENT_LENGTH, value);
        }
        if let Some((content_range, _)) = range_headers
            && let Ok(value) = HeaderValue::from_str(&content_range)
        {
            out.insert(header::CONTENT_RANGE, value);
        }
    }
    response
}
#[cfg(test)]
#[path = "artifacts/tests.rs"]
mod tests;
