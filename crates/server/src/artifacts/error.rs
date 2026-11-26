use std::fmt;

use salvo::http::{HeaderValue, StatusCode, header};
use salvo::prelude::{Json, Response};

/// Why an artifact request was rejected; rendered as the OpenAI-style
/// envelope by [`ArtifactError::into_response`] (named codes per the ticket
/// contract, following the house envelope conventions).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ArtifactError {
    /// Storage root unresolved (server has no data dir): 500.
    StorageUnavailable,
    /// Not a real artifact / unknown or malformed id: 404.
    ArtifactNotFound(String),
    /// Unknown or malformed upload id: 404.
    UploadNotFound(String),
    /// Artifact byte total over the configured cap: 413.
    ArtifactTooLarge(u64),
    /// One chunk over the per-chunk cap: 413.
    ChunkTooLarge(u64),
    /// Same chunk index re-sent with different bytes, or a conflicting
    /// mid-upload redeclaration: 409.
    UploadConflict(String),
    /// Chunk index not below the declared count: 400.
    InvalidChunkIndex(u32),
    /// Missing/invalid `X-Chunk-Count`: 400.
    InvalidChunkCount(String),
    /// Unusable `X-Artifact-Content-Type` value: 400.
    InvalidContentType(String),
    /// A multipart part carried zero bytes: 400.
    EmptyChunk(u32),
    /// More parts in one request than the bound allows: 400.
    TooManyParts(u32),
    /// Malformed, multi-range, or unsatisfiable `Range`: 416.
    InvalidRange(String),
    /// `If-Match` does not match the current `ETag`: 412.
    PreconditionFailed,
    /// Disk IO failed mid-stream: 500.
    Storage(String),
}

impl fmt::Display for ArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StorageUnavailable => {
                f.write_str("artifact storage unavailable: server has no data dir")
            }
            Self::ArtifactNotFound(id) => write!(f, "unknown artifact {id:?}"),
            Self::UploadNotFound(id) => write!(f, "unknown upload id {id:?}"),
            Self::ArtifactTooLarge(cap) => {
                write!(
                    f,
                    "artifact exceeds the {cap} byte cap: rejected, not clamped"
                )
            }
            Self::ChunkTooLarge(cap) => write!(
                f,
                "chunk exceeds the {cap} byte per-chunk cap: rejected, not clamped"
            ),
            Self::UploadConflict(msg) => write!(f, "upload conflict: {msg}"),
            Self::InvalidChunkIndex(index) => {
                write!(f, "chunk index {index} is beyond the declared chunk count")
            }
            Self::InvalidChunkCount(msg)
            | Self::InvalidContentType(msg)
            | Self::InvalidRange(msg) => write!(f, "{msg}"),
            Self::EmptyChunk(index) => {
                write!(
                    f,
                    "chunk {index} carried zero bytes; empty parts are rejected"
                )
            }
            Self::TooManyParts(limit) => {
                write!(f, "multipart request carried more than {limit} parts")
            }
            Self::PreconditionFailed => f.write_str("If-Match does not match the current ETag"),
            Self::Storage(msg) => write!(f, "artifact storage failure: {msg}"),
        }
    }
}

/// Any serializable body → JSON response with the house content type.
pub(crate) fn json_response<T: serde::Serialize + Send>(status: StatusCode, body: T) -> Response {
    let mut response = Response::new();
    response.status_code(status);
    response.render(Json(body));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

impl ArtifactError {
    /// Named envelope code for the `error.code` field.
    fn code(&self) -> &'static str {
        match self {
            Self::StorageUnavailable | Self::Storage(_) => "storage_unavailable",
            Self::ArtifactNotFound(_) => "artifact_not_found",
            Self::UploadNotFound(_) => "upload_not_found",
            Self::ArtifactTooLarge(_) => "artifact_too_large",
            Self::ChunkTooLarge(_) => "chunk_too_large",
            Self::UploadConflict(_) => "upload_conflict",
            Self::InvalidChunkIndex(_) => "invalid_chunk_index",
            Self::InvalidChunkCount(_) => "invalid_chunk_count",
            Self::InvalidContentType(_) => "invalid_content_type",
            Self::EmptyChunk(_) => "empty_chunk",
            Self::TooManyParts(_) => "too_many_parts",
            Self::InvalidRange(_) => "invalid_range",
            Self::PreconditionFailed => "precondition_failed",
        }
    }

    /// HTTP status for the named code.
    fn status(&self) -> StatusCode {
        match self {
            Self::StorageUnavailable | Self::Storage(_) => StatusCode::INTERNAL_SERVER_ERROR,
            Self::ArtifactNotFound(_) | Self::UploadNotFound(_) => StatusCode::NOT_FOUND,
            Self::ArtifactTooLarge(_) | Self::ChunkTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::UploadConflict(_) => StatusCode::CONFLICT,
            Self::InvalidChunkIndex(_)
            | Self::InvalidChunkCount(_)
            | Self::InvalidContentType(_)
            | Self::EmptyChunk(_)
            | Self::TooManyParts(_) => StatusCode::BAD_REQUEST,
            Self::InvalidRange(_) => StatusCode::RANGE_NOT_SATISFIABLE,
            Self::PreconditionFailed => StatusCode::PRECONDITION_FAILED,
        }
    }

    /// Render as the OpenAI-style error envelope.
    pub(crate) fn into_response(self) -> Response {
        let code = self.code();
        let status = self.status();
        let message = match &self {
            // Storage errors carry absolute <data_dir> paths: log the full
            // detail server-side, never echo it back to the client.
            Self::Storage(detail) => {
                tracing::warn!(detail = %detail, "artifact storage failure");
                "artifact storage failure".to_owned()
            }
            _ => self.to_string(),
        };
        crate::routes::openai_error_response(status, message, Some(code))
    }
}
