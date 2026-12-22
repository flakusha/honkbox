//! Managed model downloads (NEW-4 phase A): `POST /v1/downloads` supervisor
//! with sibling `.part` temp files, ranged resume, HF LFS sha256 checksums,
//! out-of-band cancel, and a 2-slot concurrency cap.
//!
//! Shape: one supervisor struct (`DownloadManager`: `Mutex<HashMap>` of
//! entries + `Semaphore(2)`) plus one spawned task per download — downloads
//! are independent IO with no shared state but the target path
//! (ReviewedNewItems-Approach §1), so no actor loop is needed. A second pull
//! of the same target file joins the in-flight id (single-flight).
//!
//! Temp discipline mirrors `jobs::write_atomic`: bytes land in
//! `<final>.part` inside the final directory (same-filesystem rename, and
//! the registry never classifies `.part` — its extension tables list real
//! weight extensions only), fsync, `rename`. A sidecar
//! `<final>.part.meta.json` `{url, etag, bytes_total, sha256?}` makes a
//! crash mid-download resumable only under a saved strong `ETag`: the next pull
//! resumes with `Range: bytes=<done>-` + `If-Range: <etag>`; a 206 must echo
//! that `ETag` and start at the saved offset, else the bad range is discarded
//! (sidecars deleted) and the pull retries cold. A 200 truncates + restarts;
//! without a resumable source the DTO advertises `resumable: false`.
//!
//! Checksum policy: enforced when the source provides one (HF LFS sha256,
//! fetched from the repo API for `repo`+`file` requests and persisted in
//! the meta sidecar across resumes), never invented otherwise — no local
//! hashing ceremony for plain files. A mismatch deletes the `.part` and
//! fails the download. Cancel deletes `.part` + meta; transient failures
//! keep both so the next pull resumes. ENOSPC surfaces as `failed` with the
//! `.part` kept (no free-space preflight; std has no statvfs).
//!
//! Metrics: `honkbox_download_bytes_total{kind}` +
//! `honkbox_download_failures_total{kind}` are owned here as `AtomicU64`
//! grids and appended to `/metrics` by `exposition`.
//!
//! Startup: `.part` files are intentional resume state, not garbage. The
//! startup sweep only removes entries older than `STALE_PART_MAX_AGE`
//! (7 days) under `<data_dir>/models`, and never a destination claimed by a
//! live download; entries whose age cannot be read are kept. Only the count
//! and the sweep report are logged. Download cancel is the other sanctioned
//! remover. No automatic model eviction.

// Explicit `#[path]` attributes keep every sub-module anchored to `src/downloads/`
// when this file is included by the many bin-only test harnesses via
// `#[path = "../src/downloads.rs"] mod downloads;`.
#[path = "downloads/adapters.rs"]
mod adapters;
#[path = "downloads/ambient_extract.rs"]
mod ambient_extract;
#[path = "downloads/bootstrap.rs"]
pub(crate) mod bootstrap;
#[path = "downloads/fetch.rs"]
mod fetch;
#[path = "downloads/manager.rs"]
mod manager;
#[path = "downloads/metrics.rs"]
mod metrics;
#[path = "downloads/options.rs"]
mod options;
#[path = "downloads/prepare_gate.rs"]
mod prepare_gate;
#[path = "downloads/resume.rs"]
mod resume;
#[path = "downloads/sidecars.rs"]
mod sidecars;
#[path = "downloads/staged_tree.rs"]
mod staged_tree;
#[path = "downloads/state.rs"]
mod state;
#[path = "downloads/verify.rs"]
mod verify;

#[allow(unused_imports)] // used by the bin routes and the downloads harness, not every harness
pub(crate) use verify::{VerifyError, verify_managed_file};

#[allow(unused_imports)] // exposition is wired only by the metrics harness
pub(crate) use metrics::exposition;
#[allow(unused_imports)] // each path-include harness uses a different subset
pub use prepare_gate::DepsDownloadingError;
// Re-exported for the many `#[path]`-included test harnesses; several of
// them reference these by the short `downloads::` path (which ones varies
// per harness binary, hence the allow).
#[allow(unused_imports)] // used by the bin and downloads harness, not every path-include
pub use sidecars::{STALE_PART_MAX_AGE, SweepReport, count_stale_parts, sweep_stale_parts};
#[allow(unused_imports)]
pub use state::{CancelError, DownloadManager, EnqueueError};

// Private imports keep the pre-cut `super::*` names available to the
// unchanged artifact_digest and inline test children.
#[allow(unused_imports)]
use sha2::{Digest, Sha256};
#[allow(unused_imports)]
use sidecars::with_suffix;
#[allow(unused_imports)]
use state::ARTIFACT_META_SUFFIX;

#[allow(unused_imports)]
use resume::hex_lower;
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::error::Error;
#[allow(unused_imports)]
use std::fmt;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::sync::Mutex;

#[path = "downloads/artifact_digest.rs"]
#[allow(clippy::wildcard_imports)] // split-out module shares the parent imports
mod artifact_digest;
pub(crate) use artifact_digest::*;

#[cfg(test)]
#[path = "downloads/tests.rs"]
mod tests;
