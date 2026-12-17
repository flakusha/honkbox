//! Supervised `Tesseract` OCR behind `POST /v1/ocr/ingest`
//! (`TASK-ocr-tesseract-cli-engine`).
//!
//! `Tesseract` never links into honkbox. One page is one supervised
//! external process — `tesseract page.png stdout -l <langs> --psm 3 tsv` —
//! bounded by a wall-clock timeout, an RSS cap and a thread cap, cancellable
//! through the job token, and torn down as a whole process GROUP on every
//! exit path: a cancelled, failed or timed-out page leaves no orphan and
//! releases the OCR lease. Every handled outcome still carries a log; the
//! route commits it next to the result as `tesseract.log`.
//!
//! The route owns admission (probe, language, cache identity); this module
//! only plans the job and runs the page.

use std::path::{Path, PathBuf};
use std::time::Duration;

use honkbox_api_types::OcrPage;
use honkbox_external_tools::tesseract;
use tokio_util::sync::CancellationToken;

use crate::admission::GpuLease;

use super::TesseractEngine;

/// Request value selecting this engine on `POST /v1/ocr/ingest`.
pub(crate) const ENGINE_NAME: &str = tesseract::CACHE_ENGINE;

/// Engine id reported in `OcrEngineMeta` and stamped on the job bundle.
pub(crate) const ENGINE_ID: &str = tesseract::ENGINE_ID;

/// The run log's file name in the job bundle.
pub(crate) const LOG_NAME: &str = "tesseract.log";

/// Whether the host can supervise the engine (process groups are unix).
pub(crate) fn host_supported() -> bool {
    cfg!(unix)
}

/// The deterministic per-job work dir under the honkbox tmp bucket
/// (`<tmp>/honkbox/ocr-tesseract/<job id>`): the page PNG is named by the
/// job id, so a retry reuses the same place. Removed on `WorkDir` Drop;
/// stale crash-orphan dirs are swept by `jobs::gc_jobs`.
pub(crate) fn work_dir(job_id: &str) -> PathBuf {
    honkbox_residency::tmp_root()
        .join("ocr-tesseract")
        .join(job_id)
}

/// Per-page run limits the supervisor enforces.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PageLimits {
    /// Wall-clock bound for one page; the process group is killed when it
    /// expires.
    pub timeout: Duration,
    /// Resident-memory cap of the process-group leader (needs procfs).
    pub rss_limit_bytes: u64,
    /// OpenMP thread cap handed to the engine through the environment.
    pub threads: u32,
    /// Cap on the captured TSV (stdout) and stderr bytes.
    pub log_bytes: usize,
}

impl Default for PageLimits {
    fn default() -> Self {
        // Tesseract scales its LSTM OpenMP pool with the core count; four
        // threads is plenty for one page and keeps OCR a polite neighbour
        // of the inference workers.
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        Self {
            timeout: Duration::from_secs(120),
            rss_limit_bytes: 2 * 1024 * 1024 * 1024,
            threads: u32::try_from(threads.min(4)).unwrap_or(1),
            log_bytes: 8 * 1024 * 1024,
        }
    }
}

/// One accepted `Tesseract` job before admission: the probed engine, the
/// validated languages and the traineddata identity they resolve to.
#[derive(Debug, Clone)]
pub(crate) struct TesseractPlan {
    /// Probed `Tesseract` version.
    pub version: String,
    /// The binary the probe ran; the supervisor starts exactly this one.
    pub binary: PathBuf,
    /// Validated Tesseract language codes (never empty).
    pub languages: Vec<String>,
    /// sha256 identity of the requested languages' traineddata, or `None`
    /// when those files cannot be located — the job then never reads or
    /// writes the result cache.
    pub identity: Option<String>,
    /// The run limits the supervisor enforces for the page.
    pub limits: PageLimits,
}

impl TesseractPlan {
    /// The OCR cache key's model identity: engine version plus traineddata
    /// identity. `None` means "unknown — do not cache".
    pub(crate) fn cache_model_version(&self) -> Option<String> {
        self.identity
            .as_ref()
            .map(|identity| format!("{}+{identity}", self.version))
    }
}

/// Why a `Tesseract` job is refused before admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TesseractReject {
    /// The language hint is not a `+`-joined list of Tesseract language
    /// codes (named 400).
    InvalidLanguage(String),
    /// A requested language has no installed traineddata (named 501).
    LanguageUnavailable(Vec<String>),
}

/// Resolve the probed engine and the language hint into a job plan.
pub(crate) fn plan(
    engine: &TesseractEngine,
    language: Option<&str>,
) -> Result<TesseractPlan, TesseractReject> {
    let languages = tesseract::parse_language(language)
        .map_err(|err| TesseractReject::InvalidLanguage(err.to_string()))?;
    let missing: Vec<String> = languages
        .iter()
        .filter(|code| !engine.languages.contains(code))
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(TesseractReject::LanguageUnavailable(missing));
    }
    // A missing file leaves the identity unknown; the route then skips the
    // cache instead of keying on a guess.
    let identity = engine
        .tessdata_dir
        .as_deref()
        .and_then(|dir| tesseract::traineddata_identity(dir, &languages));
    Ok(TesseractPlan {
        version: engine.version.clone(),
        binary: engine.binary.clone(),
        languages,
        identity,
        limits: PageLimits::default(),
    })
}

/// Everything one supervised run produced, on every exit path.
#[derive(Debug)]
pub(crate) struct RunOutcome {
    /// Recognized pages; empty when the page was not processed to the end.
    pub pages: Vec<OcrPage>,
    /// `true` when the job token ended the run.
    pub cancelled: bool,
    /// Why the engine produced no result (failure, timeout, memory cap);
    /// `None` once the page was processed, even when it held no text.
    pub note: Option<String>,
    /// The run log, committed as `tesseract.log`.
    pub log: String,
    /// `false` only for an engine failure: a cancelled or empty result is a
    /// valid job outcome (the existing OCR job contract).
    pub successful: bool,
}

/// Recognize one image page under the process supervisor.
pub(crate) fn run(
    plan: &TesseractPlan,
    image: &[u8],
    work_dir: &Path,
    token: &CancellationToken,
    lease: Option<GpuLease>,
) -> RunOutcome {
    #[cfg(unix)]
    {
        unix::run(plan, image, work_dir, token, lease)
    }
    // Process-group supervision is a unix mechanism. The route answers the
    // named 501 before admission on other hosts; dropping the inputs still
    // releases the lease.
    #[cfg(not(unix))]
    {
        drop((plan, image, work_dir, token, lease));
        RunOutcome {
            pages: Vec::new(),
            cancelled: false,
            note: Some(
                "tesseract OCR needs a unix host: the process supervisor tears down the process group"
                    .to_owned(),
            ),
            log: String::new(),
            successful: false,
        }
    }
}

/// Unix implementation: the supervisor owns the process group and tears the
/// child and every helper down on success, failure, timeout and cancel.
#[cfg(unix)]
#[path = "ocr_tesseract/unix.rs"]
mod unix;
