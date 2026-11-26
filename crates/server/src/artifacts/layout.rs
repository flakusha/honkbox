//! Fixed caps, header names, and the small state DTOs shared by artifact modules.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::pin::Pin;
use std::time::Duration;

use bytes::Bytes;
use tokio_stream::Stream;
/// Maximum bytes for ONE multipart chunk (8 MiB). The total artifact cap is
/// the configurable bound; this one exists so a single part can neither
/// balloon a request body nor stall the hash/write loop on an unbounded
/// read. Raw single-shot bodies are bounded by the total cap only — a whole
/// artifact in one body is a legitimate upload shape.
pub const CHUNK_MAX_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum chunks one upload may declare. Bounds the index space (and the
/// per-chunk finalize work); the total byte cap applies independently.
pub(super) const MAX_CHUNK_COUNT: u32 = 10_000;
/// Maximum multipart parts accepted in one request, regardless of the
/// declared chunk count (chunks may arrive across several requests).
pub(super) const MAX_PARTS_PER_REQUEST: u32 = 1_024;

/// Fixed streaming buffer (64 KiB): several chunk writes per syscall batch,
/// small enough that dozens of concurrent transfers stay memory-trivial.
pub(super) const STREAM_BUF: usize = 64 * 1024;

/// Age past which an upload directory not live in the registry is reclaimed
/// on the next chunked request. Deliberately generous: a client can idle an
/// hour and still resume.
pub(super) const UPLOAD_SESSION_TTL: Duration = Duration::from_hours(1);

/// Header carrying the upload id of a chunked upload being resumed.
pub(super) const UPLOAD_ID_HEADER: &str = "x-upload-id";
/// Header declaring the total number of chunks (required when starting a
/// chunked upload; must match on every resumed request).
pub(super) const CHUNK_COUNT_HEADER: &str = "x-chunk-count";
/// Header recording the artifact's content type for later GETs (default
/// `application/octet-stream`).
pub(super) const CONTENT_TYPE_HEADER: &str = "x-artifact-content-type";
/// Per-part header carrying the chunk index (0-based). Parts without it
/// fill the lowest unreceived index, in arrival order.
pub(super) const CHUNK_INDEX_HEADER: &str = "x-chunk-index";

/// Declared content types that can execute script or markup if a browser
/// ever renders them. Refused at upload; GET also forces attachment +
/// nosniff, so no stored type can execute in the server origin regardless.
pub(super) const ACTIVE_CONTENT_TYPES: &[&str] = &[
    "text/html",
    "text/xhtml",
    "application/xhtml+xml",
    "image/svg",
    "image/svg+xml",
    "text/javascript",
    "text/ecmascript",
    "text/jscript",
    "text/vbscript",
    "text/x-javascript",
    "application/javascript",
    "application/ecmascript",
    "application/x-javascript",
    "application/x-ecmascript",
    "application/x-vbscript",
    "text/xml",
    "application/xml",
    "application/xslt+xml",
    "application/xaml+xml",
    "application/x-shockwave-flash",
    "application/x-silverlight-app",
    "message/rfc822",
];
/// Per-upload mutable state. Lives in `Registry::uploads` while the
/// upload is active and persists to `uploads/<id>/manifest.json` after
/// every accepted chunk, so an interrupted upload resumes even after a
/// server restart.
#[derive(Debug)]
pub(super) struct UploadState {
    pub(super) id: String,
    /// Total chunk count declared by the client; immutable once created.
    pub(super) chunk_count: u32,
    /// Declared content type served by later GETs.
    pub(super) content_type: String,
    /// Received chunk registry: index → digest + byte count.
    pub(super) chunks: BTreeMap<u32, ChunkRecord>,
    /// Running byte total (the artifact cap checks against this).
    pub(super) total_bytes: u64,
    /// Lowest unreceived index; untagged parts fill this first (O(1) per part).
    pub(super) lowest_free: u32,
}

/// One received chunk's identity (content-addressed, size-accounted).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) struct ChunkRecord {
    pub(super) sha256: String,
    pub(super) bytes: u64,
}
/// On-disk shape of `uploads/<id>/manifest.json` ([`UploadState`] plus its
/// id, so a restored upload can be keyed under the right map entry).
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct SavedManifest {
    pub(super) upload_id: String,
    pub(super) chunk_count: u32,
    pub(super) content_type: String,
    pub(super) total_bytes: u64,
    pub(super) chunks: BTreeMap<u32, ChunkRecord>,
}

impl From<&UploadState> for SavedManifest {
    fn from(state: &UploadState) -> Self {
        Self {
            upload_id: state.id.clone(),
            chunk_count: state.chunk_count,
            content_type: state.content_type.clone(),
            total_bytes: state.total_bytes,
            chunks: state.chunks.clone(),
        }
    }
}
/// Identity of one streamed payload.
pub(super) struct Streamed {
    pub(super) sha256: String,
    pub(super) bytes: u64,
}

/// Deletes a streamed `.part` on drop unless [`PartGuard::disarm`] was
/// called. Created at every `.part` creation site so cap breaches, IO errors,
/// and digest conflicts cannot strand bytes — whichever `?` fires.
pub(super) struct PartGuard {
    path: PathBuf,
    armed: bool,
}

impl PartGuard {
    pub(super) fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    /// The bytes now live at their final path (or were deliberately
    /// discarded); nothing to clean up.
    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PartGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Mapped body chunks: both the raw request stream and multipart fields
/// surface as `Result<Bytes, _>`, so errors are pre-stringified and both
/// callers share this type. Lifetime-generic because a multipart `Field`
/// borrows its parser.
pub(super) type ChunkStream<'a> = Pin<Box<dyn Stream<Item = Result<Bytes, String>> + Send + 'a>>;
