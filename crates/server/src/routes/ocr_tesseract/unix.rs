//! Unix implementation of the supervised `Tesseract` page run: the process
//! supervisor owns the process group and tears the child and every helper down
//! on success, failure, timeout and cancel.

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
