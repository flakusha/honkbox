use bytes::Bytes;
use salvo::http::{HeaderMap, header};
use salvo::prelude::Response;

use super::error::ArtifactError;
use super::layout::CHUNK_INDEX_HEADER;
use super::routes::receive_chunks;
use super::store::{Registry, declared_content_type, resolve_upload_session};

/// Locate `needle` in `haystack` at or after `from`.
pub(crate) fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from > haystack.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|index| index + from)
}

/// Boundary parameter of a `multipart/form-data` Content-Type.
pub(crate) fn multipart_boundary(headers: &HeaderMap) -> Result<Vec<u8>, ArtifactError> {
    let raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| {
            ArtifactError::Storage("multipart parse: missing Content-Type".to_owned())
        })?;
    // ponytail: simple `boundary=` scan; quoted boundaries with embedded
    // semicolons are out of scope for binary artifact chunks.
    let boundary = raw
        .split(';')
        .skip(1)
        .find_map(|param| {
            let (name, value) = param.split_once('=')?;
            name.trim()
                .eq_ignore_ascii_case("boundary")
                .then(|| value.trim().trim_matches('"').to_owned())
        })
        .filter(|value| !value.is_empty() && !value.contains('\r') && !value.contains('\n'))
        .ok_or_else(|| ArtifactError::Storage("multipart parse: missing boundary".to_owned()))?;
    Ok(boundary.into_bytes())
}

/// One binary form part: optional `X-Chunk-Index` and zero-copy bytes.
pub(crate) struct MultipartPart {
    pub(crate) explicit_index: Option<u32>,
    pub(crate) data: Bytes,
}

/// Minimal `multipart/form-data` reader over the body handed to the handler.
///
/// ponytail: in-memory framing only (the adapter already holds the whole
/// body) — no multipart dependency for a boundary scan; each part is a
/// `Bytes` slice sharing the original allocation.
pub(crate) struct MultipartParts {
    body: Bytes,
    delimiter: Vec<u8>, // CRLF + "--" + boundary
    pos: usize,
    done: bool,
}

impl MultipartParts {
    #[allow(clippy::needless_pass_by_value)] // callers own the boundary Vec; only its bytes are read
    pub(crate) fn new(body: Bytes, boundary: Vec<u8>) -> Self {
        let mut delimiter = Vec::with_capacity(boundary.len() + 4);
        delimiter.extend_from_slice(b"\r\n--");
        delimiter.extend_from_slice(&boundary);
        let opening = &delimiter[2..];
        let pos = if body.starts_with(opening) {
            opening.len()
        } else {
            // Skip a multipart preamble, if the client sent one.
            find_subslice(&body, &delimiter, 0).map_or(body.len(), |at| at + delimiter.len())
        };
        Self {
            body,
            delimiter,
            pos,
            done: false,
        }
    }

    pub(crate) fn next_part(&mut self) -> Result<Option<MultipartPart>, ArtifactError> {
        if self.done || self.pos >= self.body.len() {
            return Ok(None);
        }
        if self.body[self.pos..].starts_with(b"--") {
            self.done = true;
            return Ok(None);
        }
        if !self.body[self.pos..].starts_with(b"\r\n") {
            return Err(ArtifactError::Storage(
                "multipart parse: malformed boundary delimiter".to_owned(),
            ));
        }
        let headers_start = self.pos + 2;
        let headers_end =
            find_subslice(&self.body, b"\r\n\r\n", headers_start).ok_or_else(|| {
                ArtifactError::Storage("multipart parse: unterminated part headers".to_owned())
            })?;
        let explicit_index = std::str::from_utf8(&self.body[headers_start..headers_end])
            .ok()
            .and_then(|headers| {
                headers.split("\r\n").find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case(CHUNK_INDEX_HEADER)
                        .then(|| value.trim().parse::<u32>().ok())
                        .flatten()
                })
            });
        let data_start = headers_end + 4;
        let mut search = data_start;
        let at = loop {
            let Some(at) = find_subslice(&self.body, &self.delimiter, search) else {
                return Err(ArtifactError::Storage(
                    "multipart parse: missing closing boundary".to_owned(),
                ));
            };
            let after = at + self.delimiter.len();
            if self.body[after..].starts_with(b"\r\n") || self.body[after..].starts_with(b"--") {
                break at;
            }
            // Boundary-like bytes inside a binary part are payload.
            search = at + 1;
        };
        let data = self.body.slice(data_start..at);
        self.pos = at + self.delimiter.len();
        Ok(Some(MultipartPart {
            explicit_index,
            data,
        }))
    }
}

/// Chunked multipart upload; `Ok` is always a 200 manifest response.
pub(crate) async fn store_multipart(
    reg: &Registry,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<Response, ArtifactError> {
    let content_type = declared_content_type(headers)?;
    let boundary = multipart_boundary(headers)?;
    let mut parts = MultipartParts::new(body, boundary);
    let (upload, created_here) = resolve_upload_session(reg, headers, content_type).await?;
    let session_id = upload.lock().await.id.clone();

    let result = receive_chunks(reg, headers, upload, &mut parts).await;
    if result.is_err() && created_here {
        // A fresh session whose request failed was never handed to the
        // client, so nobody can resume it: drop its dir and live entry.
        if let Some(dir) = reg.upload_dir(&session_id) {
            let _ = tokio::fs::remove_dir_all(dir).await;
        }
        reg.forget(&session_id).await;
    }
    result
}
