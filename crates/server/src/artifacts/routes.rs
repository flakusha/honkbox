//! Request-side helpers: multipart consumption, conditional and ranged GET support.

use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use honkbox_api_types::{ArtifactInfo, ArtifactManifest};
use salvo::http::{HeaderMap, StatusCode, header};
use salvo::prelude::Response;
use tokio::io::{AsyncRead, ReadBuf};
use tokio::sync::Mutex;
use tokio_stream::Stream;

use super::error::ArtifactError;
use super::layout::{MAX_PARTS_PER_REQUEST, STREAM_BUF, UploadState};
use super::store::{
    Registry, check_declared_count, chunk_index_for, finalize_upload, manifest_dto, store_one_chunk,
};
use super::{MultipartParts, json_response};
/// Consume every part of an already-resolved upload. Errors on a resumed
/// session leave it intact for a later retry; fresh-session cleanup is the
/// caller's job.
pub(super) async fn receive_chunks(
    reg: &Registry,
    headers: &HeaderMap,
    upload: Arc<Mutex<UploadState>>,
    parts: &mut MultipartParts,
) -> Result<Response, ArtifactError> {
    {
        let state = upload.lock().await;
        check_declared_count(&state, headers)?;
    }

    let mut last_manifest: Option<ArtifactManifest> = None;
    let mut part_count = 0u32;
    while let Some(part) = parts.next_part()? {
        part_count += 1;
        if part_count > MAX_PARTS_PER_REQUEST {
            return Err(ArtifactError::TooManyParts(MAX_PARTS_PER_REQUEST));
        }
        let mut state = upload.lock().await;
        let index = chunk_index_for(&state, part.explicit_index)?;
        if index >= state.chunk_count {
            return Err(ArtifactError::InvalidChunkIndex(index));
        }
        let dir = reg
            .upload_dir(&state.id)
            .ok_or(ArtifactError::StorageUnavailable)?;
        store_one_chunk(reg, &mut state, &dir, index, part.data).await?;
        if u32::try_from(state.chunks.len()) == Ok(state.chunk_count) {
            let info = finalize_upload(reg, &state).await?;
            let manifest = manifest_dto(&state, Some(info));
            let id = state.id.clone();
            drop(state);
            reg.forget(&id).await;
            return Ok(json_response(StatusCode::OK, manifest));
        }
        last_manifest = Some(manifest_dto(&state, None));
    }
    // No parts at all is a client bug, not a manifest to report.
    last_manifest
        .map(|manifest| json_response(StatusCode::OK, manifest))
        .ok_or_else(|| {
            ArtifactError::InvalidChunkCount(
                "multipart body carried no chunks (no form parts)".to_owned(),
            )
        })
}

/// Read one stored sidecar (or fall back to metadata-only when the sidecar
/// was lost between the blob rename and its write).
pub(super) async fn read_sidecar(root: &Path, id: &str, size: u64) -> ArtifactInfo {
    match tokio::fs::read(Registry::sidecar_path(root, id)).await {
        Ok(raw) => {
            serde_json::from_slice::<ArtifactInfo>(&raw).unwrap_or_else(|_| metadata_info(id, size))
        }
        Err(_) => metadata_info(id, size),
    }
}

/// Sidecar-less descriptor: default content type, single-chunk provenance.
fn metadata_info(id: &str, size: u64) -> ArtifactInfo {
    ArtifactInfo {
        id: id.to_owned(),
        sha256: id.to_owned(),
        size_bytes: size,
        chunk_count: 1,
        content_type: "application/octet-stream".to_owned(),
    }
}
/// `Range: bytes=a-b` (single range only) → inclusive `(start, end)` slice;
/// `None` when no range was asked. `Err` is the honest 416: bogus syntax,
/// multiple ranges, or an unsatisfiable range, each naming the artifact
/// size.
pub(super) fn parse_range(value: &str, size: u64) -> Result<Option<(u64, u64)>, ArtifactError> {
    let invalid = |msg: String| ArtifactError::InvalidRange(msg);
    let raw = value.trim();
    let Some(spec) = raw.strip_prefix("bytes=") else {
        return Err(invalid(format!(
            "only `bytes=` ranges are supported, got {raw:?}"
        )));
    };
    if spec.contains(',') {
        return Err(invalid(
            "multi-range requests are not supported: send a single bytes=a-b range".to_owned(),
        ));
    }
    let spec = spec.trim();
    let unsatisfiable = || {
        ArtifactError::InvalidRange(format!(
            "range {spec:?} is unsatisfiable for a {size} byte artifact"
        ))
    };
    // Suffix form: the last N bytes.
    if let Some(suffix) = spec.strip_prefix('-') {
        let n: u64 = suffix
            .trim()
            .parse()
            .map_err(|_| invalid(format!("malformed range {spec:?}")))?;
        if n == 0 || size == 0 {
            return Err(unsatisfiable());
        }
        return Ok(Some((size.saturating_sub(n), size - 1)));
    }
    let (start_raw, end_raw) = spec
        .split_once('-')
        .ok_or_else(|| invalid(format!("malformed range {spec:?}: want bytes=a-b")))?;
    let start: u64 = start_raw
        .trim()
        .parse()
        .map_err(|_| invalid(format!("malformed range {spec:?}: bad start")))?;
    let end = match end_raw.trim() {
        "" => size.checked_sub(1).ok_or_else(unsatisfiable)?,
        raw => raw
            .trim()
            .parse::<u64>()
            .map_err(|_| invalid(format!("malformed range {spec:?}: bad end")))?,
    };
    if start > end {
        return Err(invalid(format!(
            "malformed range {spec:?}: start exceeds end"
        )));
    }
    if start >= size {
        return Err(unsatisfiable());
    }
    Ok(Some((start, end.min(size - 1))))
}

/// `If-Match` against the current strong `ETag`: `*` matches any existing
/// artifact, otherwise each listed validator compares by digest (weak
/// `W/` validators never match a strong `ETag`).
pub(super) fn if_match_matches(headers: &HeaderMap, id: &str) -> bool {
    let Some(raw) = headers
        .get(header::IF_MATCH)
        .and_then(|value| value.to_str().ok())
    else {
        return true;
    };
    raw.split(',').any(|candidate| {
        let candidate = candidate.trim();
        // A weak validator never matches a strong ETag (RFC 9110 §13.1.2).
        candidate == "*" || candidate.trim_matches('"') == id
    })
}

/// `If-Range` with the `ETag`: only a match on the current digest applies the
/// `Range`; any other value (stale `ETag` or a date form) serves the full
/// representation (RFC 7233 §3.2).
pub(super) fn if_range_matches(headers: &HeaderMap, id: &str) -> bool {
    headers
        .get(header::IF_RANGE)
        .and_then(|value| value.to_str().ok())
        .is_none_or(|raw| raw.trim().trim_matches('"') == id)
}
/// Disk → HTTP body stream: reads the open file through a fixed reusable
/// buffer with a byte budget (the range length or the full size). One
/// allocation up front; nothing accumulates, so a multi-GiB artifact costs
/// [`STREAM_BUF`] bytes of heap while streaming.
pub(super) struct BlobStream {
    file: tokio::fs::File,
    buf: Vec<u8>,
    remaining: u64,
}

impl BlobStream {
    pub(super) fn new(file: tokio::fs::File, length: u64) -> Self {
        Self {
            file,
            buf: vec![0u8; STREAM_BUF],
            remaining: length,
        }
    }
}

impl Stream for BlobStream {
    type Item = std::io::Result<Bytes>;

    fn poll_next(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.remaining == 0 {
            return std::task::Poll::Ready(None);
        }
        let mut read_buf = ReadBuf::new(&mut this.buf);
        match <tokio::fs::File as AsyncRead>::poll_read(Pin::new(&mut this.file), cx, &mut read_buf)
        {
            std::task::Poll::Pending => std::task::Poll::Pending,
            std::task::Poll::Ready(Ok(())) => {
                let filled = read_buf.filled().len();
                if filled == 0 {
                    this.remaining = 0;
                    return std::task::Poll::Ready(Some(Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "artifact blob ended before the promised length",
                    ))));
                }
                let take = usize::try_from(this.remaining)
                    .unwrap_or(usize::MAX)
                    .min(filled);
                this.remaining -= take as u64;
                std::task::Poll::Ready(Some(Ok(Bytes::copy_from_slice(&read_buf.filled()[..take]))))
            }
            std::task::Poll::Ready(Err(err)) => {
                this.remaining = 0;
                std::task::Poll::Ready(Some(Err(err)))
            }
        }
    }
}
