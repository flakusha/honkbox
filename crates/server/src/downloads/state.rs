use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use honkbox_api_types::{DownloadKind, DownloadState, DownloadStatus};
use tokio::sync::{Notify, Semaphore};
use tokio_util::sync::CancellationToken;

/// Concurrent download cap: two parallel fetches are generous for one disk.
pub(super) const MAX_CONCURRENT: usize = 2;
/// Sibling temp extension of the in-progress file.
pub(super) const PART_SUFFIX: &str = ".part";
/// Sibling sidecar recording `{url, etag, bytes_total, sha256?}` for resume.
pub(super) const META_SUFFIX: &str = ".part.meta.json";
/// Sibling sidecar holding the VERIFIED digest of a completed download
/// (`<final>.sha256.json` `{"sha256": "…"}`). Written only when the source
/// published a checksum AND the streamed bytes matched it — the file never
/// records an unverified value. Survives completion (unlike
/// `.part.meta.json`) so generations can attribute provenance
/// (TASK-determinism-contract).
pub(super) const ARTIFACT_META_SUFFIX: &str = ".sha256.json";
/// `HuggingFace` repo-metadata endpoint (`siblings[].lfs.sha256`).
pub(super) const HF_API_BASE: &str = "https://huggingface.co/api/models";
/// `HuggingFace` raw-file resolve endpoint.
pub(super) const HF_RESOLVE_BASE: &str = "https://huggingface.co";
/// Per-request timeout for the (small) HF metadata lookup only; body
/// transfers are unbounded — a 40 GiB pull must not die on a timer.
pub(super) const METADATA_TIMEOUT: Duration = Duration::from_secs(30);

/// Client-facing cause when the `.part` file cannot be opened. The detailed
/// host path stays in server-side tracing (it may disclose the models root).
pub(super) const PART_OPEN_FAILED: &str = "part_open_failed";
/// Client-facing cause when the `.part` file cannot be flushed.
pub(super) const PART_FLUSH_FAILED: &str = "part_flush_failed";

/// Why a `POST /v1/downloads` was not accepted. `NoModelsRoot`/`CreateDir`
/// map to 500 (server config/IO), the rest to 400 (caller's payload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnqueueError {
    /// No managed models root: the data dir was unresolved at startup.
    NoModelsRoot,
    /// Neither or both of `repo`+`file` and `url` were supplied.
    InvalidSource,
    /// `repo` is not a plausible `owner/name` `HuggingFace` id.
    BadRepo(String),
    /// The derived local file name is unusable (empty, separators, `..`).
    BadFileName(String),
    /// The URL is not a safe public http(s) destination. Carries no URL:
    /// it may embed credentials.
    UnsafeUrl,
    /// The target directory could not be created.
    CreateDir(String),
}

impl fmt::Display for EnqueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoModelsRoot => {
                write!(f, "no managed models root: data dir unresolved at startup")
            }
            Self::InvalidSource => {
                write!(f, "supply exactly one source: `repo`+`file`, or `url`")
            }
            Self::BadRepo(repo) => write!(f, "bad HuggingFace repo id {repo:?}: want owner/name"),
            Self::BadFileName(name) => write!(f, "unusable file name {name:?}"),
            Self::UnsafeUrl => write!(f, "download URL is not a safe public http(s) destination"),
            Self::CreateDir(err) => write!(f, "cannot create target dir: {err}"),
        }
    }
}

impl Error for EnqueueError {}

/// Why `DELETE /v1/downloads/{id}` failed; `Unknown` maps to 404, `Terminal`
/// to 409.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancelError {
    /// No download with this id (never started, or pre-restart entry).
    Unknown(String),
    /// The download already reached a terminal state.
    Terminal,
}

impl fmt::Display for CancelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(id) => write!(f, "unknown download id {id:?}"),
            Self::Terminal => write!(f, "download already finished"),
        }
    }
}

impl Error for CancelError {}

/// Sidecar of an in-progress/aborted download (`<final>.part.meta.json`).
/// `sha256` extends the documented `{url, etag, bytes_total}` shape: the
/// checksum must survive restarts or resume would silently drop enforcement.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct PartMeta {
    /// Source the `.part` bytes were fetched from (resume checks equality).
    pub(super) url: String,
    /// Strong validator for `If-Range` on the resumed request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) etag: Option<String>,
    /// Total size the server reported (drives the DTO before any response).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) bytes_total: Option<u64>,
    /// Expected sha256 when the source published one (HF LFS).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) sha256: Option<String>,
}

/// Supervisor-side mutable record of one download (shared with its task via
/// `Arc<Mutex<_>>`; locks are held for field writes only, never across IO).
pub(super) struct Entry {
    /// Lifecycle state; the handler may only enter `cancelled`, the task
    /// owns every other write (its terminal outcome always wins).
    pub(super) state: DownloadStatus,
    /// Bytes committed to the `.part` so far.
    pub(super) bytes_done: u64,
    /// Expected total, once known.
    pub(super) bytes_total: Option<u64>,
    /// Source URL.
    pub(super) source: String,
    /// Final target path.
    pub(super) target: PathBuf,
    /// Failure reason (`failed` only).
    pub(super) error: Option<String>,
    /// Ranged resume possible (strong `ETag` + `Accept-Ranges: bytes` seen).
    pub(super) resumable: bool,
    /// `done` without fetching: the target file already existed.
    pub(super) already_present: bool,
    /// Cooperative cancel handle; `DELETE` triggers it, the task observes it
    /// at the next chunk boundary.
    pub(super) token: CancellationToken,
}

impl Entry {
    /// Wire DTO projection.
    pub(super) fn dto(&self, id: &str) -> DownloadState {
        DownloadState {
            id: id.to_owned(),
            state: self.state,
            bytes_done: self.bytes_done,
            bytes_total: self.bytes_total,
            source: self.source.clone(),
            target_path: Some(self.target.display().to_string()),
            error: self.error.clone(),
            resumable: self.resumable,
            already_present: self.already_present,
        }
    }

    /// Terminal states never transition again (except the task overwriting
    /// a handler-set `cancelled` with its real outcome).
    pub(super) fn is_terminal(&self) -> bool {
        matches!(
            self.state,
            DownloadStatus::Done | DownloadStatus::Failed | DownloadStatus::Cancelled
        )
    }
}

/// Everything a spawned task needs to fetch one file.
pub(super) struct Job {
    /// Download id (`dl_<ulid>`).
    pub(super) id: String,
    /// Metrics label + managed subdir owner.
    pub(super) kind: DownloadKind,
    /// Source URL.
    pub(super) url: String,
    /// Final file path (`.part` + meta are its siblings).
    pub(super) target: PathBuf,
    /// Expected sha256, when the source published one.
    pub(super) expected_sha: Option<String>,
    /// Shared supervisor record.
    pub(super) entry: Arc<Mutex<Entry>>,
}

/// Download supervisor: registry of entries, single-flight map, the
/// concurrency semaphore, and the rescan signal fired on commit.
pub struct DownloadManager {
    /// All known downloads (terminal ones stay for `GET` history).
    pub(super) entries: Mutex<HashMap<String, Arc<Mutex<Entry>>>>,
    /// In-flight target path → id (single-flight per target file).
    pub(super) in_flight: Mutex<HashMap<PathBuf, String>>,
    /// Global concurrency cap (2 permits).
    pub(super) sem: Arc<Semaphore>,
    /// Shared HTTP client (rustls; direct connections, no proxy).
    pub(super) client: reqwest::Client,
    /// Managed models root `<data_dir>/models` (`None`: starts are refused).
    pub(super) models_root: Option<PathBuf>,
    /// Notified once per committed file; drives the post-download rescan.
    pub(super) rescan: Arc<Notify>,
    /// `cfg(test)` only: local HTTP fixtures use loopback, which production
    /// validation rejects. Set by `new_for_fixture`; absent from the binary.
    #[cfg(test)]
    pub(super) allow_non_public_hosts: bool,
}

/// Outcome of one fetch attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Outcome {
    /// Bytes committed to the final path.
    Done,
    /// Target file already existed at commit time; nothing overwritten.
    AlreadyPresent,
    /// Cancelled via the token (sidecars deleted by the finisher).
    Cancelled,
    /// Failed; `keep_part` false means the fetcher already deleted the
    /// sidecars (checksum mismatch).
    Failed {
        /// Human-readable cause for the DTO.
        error: String,
        /// False only after a checksum mismatch deleted the sidecars.
        keep_part: bool,
    },
    /// Resume response unusable (416 / wrong offset / wrong `ETag`). Resolved
    /// inside `fetch` by deleting sidecars and retrying cold once; the saved
    /// checksum is carried over so the retry still enforces it.
    RetryCold {
        /// sha256 recorded by the sidecar, if any.
        saved_sha: Option<String>,
    },
}

impl Outcome {
    /// Transient failure: sidecars kept for the next resume.
    pub(super) fn failed(error: String) -> Self {
        Self::Failed {
            error,
            keep_part: true,
        }
    }
}
