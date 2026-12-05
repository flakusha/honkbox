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

/// The deterministic per-job work dir under the OS temp dir: the page PNG
/// is named by the job id, so a retry reuses the same place and a crash
/// leaves a `honkbox-`-prefixed leftover rather than a random one.
pub(crate) fn work_dir(job_id: &str) -> PathBuf {
    std::env::temp_dir().join(format!("honkbox-ocr-tesseract-{job_id}"))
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
        let threads = std::thread::available_parallelism().map_or(1, |cores| cores.get());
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
mod unix {
    use std::io::Cursor;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};

    use honkbox_api_types::{OcrPage, OcrRegion};
    use honkbox_external_tools::tesseract::{self, TsvPage};
    use tokio_util::sync::CancellationToken;

    use crate::admission::GpuLease;

    use super::super::image_ops_exec::{ImageOpWorkError, decode_flat_raster_upright};
    use super::super::supervisor::{self, Termination};
    use super::{ENGINE_ID, PageLimits, RunOutcome, TesseractPlan};

    /// Largest stderr tail kept in the run log.
    const STDERR_TAIL_BYTES: usize = 4096;

    /// Run one page: prepare, supervise, and map the termination.
    pub(super) fn run(
        plan: &TesseractPlan,
        image: &[u8],
        work_dir: &Path,
        token: &CancellationToken,
        lease: Option<GpuLease>,
    ) -> RunOutcome {
        // The lease rides in the spec: the supervisor releases it — and
        // wakes the queued waiters — the moment the child is reaped, on the
        // cancelled, failed and timed-out paths too. It stays held here
        // while the page is prepared, before there is a child to own it.
        let limits = plan.limits;
        let mut log = Log::new(plan, limits);
        if token.is_cancelled() {
            log.push("cancelled before the page was prepared");
            return cancelled(&mut log);
        }
        let dir = match WorkDir::new(work_dir) {
            Ok(dir) => dir,
            Err(note) => return failed(&mut log, note),
        };
        if let Err(note) = prepare_page(&dir, image) {
            return failed(&mut log, note);
        }
        let args = tesseract::page_args(&plan.languages);
        log.push(&format!("page 0 argv: {}", args.join(" ")));
        let mut spec = supervisor::Spec::new(plan.binary.clone(), args, &dir.0, limits.timeout);
        // Thread cap: environment, never argv — Tesseract reads its OpenMP
        // budget from the environment.
        spec.env = tesseract::thread_env(limits.threads);
        spec.rss_limit_bytes = Some(limits.rss_limit_bytes);
        spec.cancel = Some(token.clone());
        spec.lease = lease;
        // The TSV stream is the result, not a log: the default 64 KiB cap
        // would truncate a dense page. The same bound covers stderr.
        spec.log_bytes = limits.log_bytes;
        let outcome = match supervisor::run(spec) {
            Ok(outcome) => outcome,
            Err(err) => return failed(&mut log, format!("cannot start tesseract: {err}")),
        };
        log_termination(&mut log, &outcome);
        match outcome.termination {
            Termination::Exited(0) if outcome.stdout_truncated => failed(
                &mut log,
                format!("the TSV output exceeded the {}-byte cap", limits.log_bytes),
            ),
            Termination::Exited(0) => match tesseract::parse_tsv(&outcome.stdout) {
                Ok(page) => success(vec![ocr_page(&page)], &mut log),
                Err(err) => failed(&mut log, format!("the TSV output is malformed: {err}")),
            },
            Termination::Exited(code) => failed(
                &mut log,
                format!(
                    "tesseract exited with code {code}: {}",
                    diagnostic(&outcome.stderr)
                ),
            ),
            Termination::Cancelled => cancelled(&mut log),
            Termination::TimedOut => failed(
                &mut log,
                format!(
                    "the page exceeded its {:?} deadline; the process group was killed",
                    limits.timeout
                ),
            ),
            Termination::Signalled(signal) => {
                failed(&mut log, format!("tesseract was killed by signal {signal}"))
            }
            Termination::RssExceeded => failed(
                &mut log,
                format!(
                    "the page exceeded its {}-byte memory cap; the process group was killed",
                    limits.rss_limit_bytes
                ),
            ),
        }
    }

    /// A processed page (possibly one that held no text).
    fn success(pages: Vec<OcrPage>, log: &mut Log) -> RunOutcome {
        log.push("page 0: processed");
        RunOutcome {
            pages,
            cancelled: false,
            note: None,
            log: log.finish(),
            successful: true,
        }
    }

    /// The job token ended the run.
    fn cancelled(log: &mut Log) -> RunOutcome {
        log.push("cancelled: the process group was killed");
        RunOutcome {
            pages: Vec::new(),
            cancelled: true,
            note: Some("cancelled: the process group was killed".to_owned()),
            log: log.finish(),
            successful: true,
        }
    }

    /// An engine failure; `note` says which, the log says why.
    fn failed(log: &mut Log, note: String) -> RunOutcome {
        log.push(&format!("failed: {note}"));
        RunOutcome {
            pages: Vec::new(),
            cancelled: false,
            note: Some(note),
            log: log.finish(),
            successful: false,
        }
    }

    /// Map one parsed TSV page onto the result page: real boxes and real
    /// confidence — the honest opposite of the in-process `ocrs` backend.
    fn ocr_page(page: &TsvPage) -> OcrPage {
        OcrPage {
            index: 0,
            text: page.text.clone(),
            regions: page
                .words
                .iter()
                .map(|word| OcrRegion {
                    bbox: Some(word.bbox),
                    text: word.text.clone(),
                    confidence: Some(word.confidence),
                })
                .collect(),
        }
    }

    /// Decode the input with the image-ops decoder (bounded against
    /// decompression bombs, EXIF-upright) and write it as the grayscale
    /// PNG page the engine reads.
    fn prepare_page(dir: &WorkDir, image: &[u8]) -> Result<(), String> {
        let upright = decode_flat_raster_upright(image).map_err(|err| match err {
            ImageOpWorkError::Bad { message, .. } | ImageOpWorkError::Failed(message) => message,
            ImageOpWorkError::Cancelled { .. } => "image decode was cancelled".to_owned(),
        })?;
        let mut png = Cursor::new(Vec::new());
        upright
            .into_luma8()
            .write_to(&mut png, image::ImageFormat::Png)
            .map_err(|e| format!("cannot encode the page as PNG: {e}"))?;
        crate::jobs::write_atomic(&dir.0, tesseract::PAGE_FILE, png.get_ref())
            .map_err(|e| format!("cannot write the page image: {e}"))
    }

    /// The bounded run log: one line per fact, committed as `tesseract.log`.
    struct Log {
        lines: Vec<String>,
    }

    impl Log {
        fn new(plan: &TesseractPlan, limits: PageLimits) -> Self {
            let header = format!(
                "{} {} languages={} traineddata={} threads={} rss_limit_bytes={} timeout_secs={}",
                ENGINE_ID,
                plan.version,
                plan.languages.join("+"),
                plan.identity.as_deref().unwrap_or("unknown"),
                limits.threads,
                limits.rss_limit_bytes,
                limits.timeout.as_secs()
            );
            Self {
                lines: vec![header],
            }
        }

        fn push(&mut self, line: &str) {
            self.lines.push(line.to_owned());
        }

        fn finish(&self) -> String {
            format!("{}\n", self.lines.join("\n"))
        }
    }

    /// Record how the supervised process ended and its stderr tail.
    fn log_termination(log: &mut Log, outcome: &supervisor::Outcome) {
        log.push(&format!(
            "page 0: {:?} stdout_bytes={} stderr_bytes={}",
            outcome.termination,
            outcome.stdout.len(),
            outcome.stderr.len()
        ));
        if !outcome.stderr.trim().is_empty() {
            log.push(&format!(
                "page 0 stderr (last {STDERR_TAIL_BYTES} bytes): {}",
                tail(&outcome.stderr, STDERR_TAIL_BYTES)
            ));
        }
    }

    /// The first non-empty stderr line, or a placeholder.
    fn diagnostic(stderr: &str) -> &str {
        stderr
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("no diagnostic on stderr")
    }

    /// The last `max` bytes of a stream, cut on a character boundary.
    fn tail(text: &str, max: usize) -> &str {
        if text.len() <= max {
            return text;
        }
        let mut start = text.len() - max;
        while !text.is_char_boundary(start) {
            start += 1;
        }
        &text[start..]
    }

    /// A per-job directory removed on every exit path (Drop): the page PNG
    /// never outlives the run.
    struct WorkDir(PathBuf);

    impl WorkDir {
        fn new(path: &Path) -> Result<Self, String> {
            std::fs::create_dir_all(path)
                .map_err(|e| format!("cannot create work dir {}: {e}", path.display()))?;
            // The page is the caller's document: owner-only, like the
            // Blender scratch dirs.
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
            Ok(Self(path.to_path_buf()))
        }
    }

    impl Drop for WorkDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}
