//! Unified logging: human-readable events to stderr, structured JSONL to a
//! file, both delivered through one bounded queue drained by a dedicated
//! writer thread.
//!
//! Stdout stays reserved for program output (the `codegen` envelope).
//!
//! Emitting never performs I/O: the `tracing` layers format into a buffer on
//! the calling thread and enqueue one [`Record`]; a single OS thread owns both
//! sinks (stderr and the [`RotatingLogFile`]) and does every write. The queue
//! is bounded (`HONKBOX_LOG_QUEUE`, default 8192 records): `trace`/`debug`/
//! `info` are dropped and counted when it is full, `warn`/`error` wait up to
//! `HONKBOX_LOG_ERROR_WAIT_MS` (default 100 ms) and then fall back to one
//! best-effort raw stderr write. Dropped records are summarised by a
//! rate-limited `log_dropped` warning the writer thread emits itself.
//!
//! Every record is rendered as exactly one line centrally (newline escaping
//! and the `HONKBOX_LOG_MAX_LINE_BYTES` cap run in the queue path), so a
//! record is never split across lines by a call site.
//!
//! Rotation: a log file over [`LOG_ROTATE_BYTES`] is renamed to
//! `<name>.log.1` (single backup, overwriting the previous `.1`) — once at
//! startup, and again mid-run whenever a write would cross the cap. Chosen
//! over `tracing-appender` daily rolling to keep one predictable file and no
//! extra dependency surface; the boring size-cap + one-backup scheme matches
//! the single-user local-first deployment.

use std::fs::{self, File};
use std::io::{IsTerminal as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

use tracing::{Level, Metadata};
use tracing_subscriber::{
    EnvFilter, fmt, fmt::MakeWriter, prelude::__tracing_subscriber_SubscriberExt,
    util::SubscriberInitExt,
};

/// Log rotation cap: files over this many bytes rotate to `<name>.log.1`
/// (10 MiB), checked at startup and on every write that would cross the cap.
pub const LOG_ROTATE_BYTES: u64 = 10 * 1024 * 1024;

/// Default bounded-queue capacity (`HONKBOX_LOG_QUEUE`): 8192 records times
/// the 8 KiB line cap bounds memory at roughly 64 MiB worst case.
const DEFAULT_QUEUE_CAPACITY: usize = 8192;
/// Per-record rendered-line cap (`HONKBOX_LOG_MAX_LINE_BYTES`): longer lines
/// are truncated after newline escaping, never split across records.
const DEFAULT_MAX_LINE_BYTES: usize = 8192;
/// How long a full-queue `warn`/`error` waits for the writer thread
/// (`HONKBOX_LOG_ERROR_WAIT_MS`) before the raw-stderr fallback.
const DEFAULT_ERROR_WAIT_MS: u64 = 100;
/// Built-in directive when neither `HONKBOX_LOG` nor `RUST_LOG` is set (the
/// registry scan is chatty at `info`).
const DEFAULT_DIRECTIVE: &str = "info,honkbox_registry=warn";
/// Writer-thread poll interval; also bounds how soon after the first drop in
/// a fresh window the `log_dropped` summary is emitted.
const WRITER_POLL: Duration = Duration::from_millis(500);
/// Minimum spacing between rate-limited `log_dropped` summaries.
const DROP_SUMMARY_WINDOW: Duration = Duration::from_secs(1);

/// Default log file: `<data_dir>/logs/honkbox.log` (derived from the
/// resolved data dir; `None` when no data dir could be resolved).
fn default_log_file(data_dir: Option<&Path>) -> Option<PathBuf> {
    data_dir.map(|base| base.join("logs").join("honkbox.log"))
}

/// Resolve the log path: explicit arg beats `HONKBOX_LOG_FILE` beats the
/// data-dir default. This is the single owner of the env override (clap
/// leaves it alone so `--log-file` always wins); an empty value counts as
/// unset.
fn resolve_log_file(arg: Option<PathBuf>, data_dir: Option<&Path>) -> Option<PathBuf> {
    if arg.is_some() {
        return arg;
    }
    if let Ok(env) = std::env::var("HONKBOX_LOG_FILE")
        && !env.is_empty()
    {
        return Some(PathBuf::from(env));
    }
    default_log_file(data_dir)
}

/// Parse a count knob. Missing/blank → `(default, false)`; a positive integer
/// → the parsed value; anything else (zero, negative text, non-numeric) →
/// `(default, true)` so the caller can warn. Pure: takes the raw value so
/// tests never touch the process environment.
fn parse_env_count(raw: Option<&str>, default: usize) -> (usize, bool) {
    let Some(s) = raw else {
        return (default, false);
    };
    let s = s.trim();
    if s.is_empty() {
        return (default, false);
    }
    match s.parse::<usize>() {
        Ok(n) if n > 0 => (n, false),
        _ => (default, true),
    }
}

/// Filter precedence: `HONKBOX_LOG` > `RUST_LOG` > built-in default
/// (`None`). A blank value counts as unset, matching `resolve_log_file`.
fn choose_directive<'a>(
    honkbox_log: Option<&'a str>,
    rust_log: Option<&'a str>,
) -> Option<&'a str> {
    let usable = |v: Option<&'a str>| v.filter(|s| !s.trim().is_empty());
    usable(honkbox_log).or_else(|| usable(rust_log))
}

/// Central line policy: escape `\n` and `\r` into literal backslash escapes
/// so one record is always one line, then truncate to `cap` bytes on a char
/// boundary. A truncated record is never split into a second record.
fn apply_line_policy(raw: &str, cap: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(cap));
    for ch in raw.chars() {
        match ch {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
        if out.len() > cap {
            break;
        }
    }
    if out.len() > cap {
        let mut end = cap;
        while end > 0 && !out.is_char_boundary(end) {
            end -= 1;
        }
        out.truncate(end);
    }
    out
}

/// Which sink a queued record is destined for; the writer thread dispatches
/// on it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Sink {
    /// Human-readable line to stderr.
    Stderr,
    /// JSONL line to the rotating log file.
    File,
}

/// One fully rendered log line (formatting happened on the emitting thread)
/// plus the sink it belongs to. The level steers only the enqueue policy
/// in `LogQueue::send`, so it is not stored.
struct Record {
    sink: Sink,
    line: String,
}

/// Best-effort raw stderr write for records that could not be queued. Used
/// after the bounded wait on a full queue and for queue-disconnect fallbacks.
fn raw_stderr_fallback(line: &str) {
    let mut stderr = std::io::stderr().lock();
    let _ = stderr.write_all(line.as_bytes());
    let _ = stderr.write_all(b"\n");
    let _ = stderr.flush();
}

/// Injectable stderr fallback so tests can observe the warn/error overflow
/// path without capturing the real stderr.
type Fallback = Arc<dyn Fn(&str) + Send + Sync>;

/// The emitting side of the queue: shared by both `fmt` layers through an
/// `Arc`, so every layer clone enforces the same drop policy.
struct LogQueue {
    /// `SyncSender` is not `Clone`; the sender is shared through an `Arc` so
    /// the two layers and each per-event writer can hold one.
    tx: Arc<SyncSender<Record>>,
    /// Count of `trace`/`debug`/`info` records dropped on a full queue; the
    /// writer thread summarises the delta rate-limited.
    dropped: Arc<AtomicU64>,
    /// Per-record line cap applied by [`QueueWriter`] before enqueueing.
    max_line: usize,
    /// How long `warn`/`error` wait for queue space before the fallback.
    wait: Duration,
    fallback: Fallback,
}

impl LogQueue {
    /// Enqueue one record according to the drop policy. `warn`/`error` are
    /// never dropped: bounded wait, then the raw-stderr fallback. Everything
    /// else uses non-blocking `try_send` and is counted when the queue is
    /// full.
    fn send(&self, level: Level, sink: Sink, line: String) {
        let rec = Record { sink, line };
        if matches!(level, Level::WARN | Level::ERROR) {
            // `SyncSender::send_timeout` is unstable on stable std, so poll
            // `try_send` against a deadline instead (1 ms naps).
            let deadline = Instant::now() + self.wait;
            let mut rec = rec;
            loop {
                match self.tx.try_send(rec) {
                    Ok(()) => break,
                    Err(mpsc::TrySendError::Disconnected(returned)) => {
                        (self.fallback)(&returned.line);
                        break;
                    }
                    Err(mpsc::TrySendError::Full(returned)) => {
                        rec = returned;
                        if Instant::now() >= deadline {
                            (self.fallback)(&rec.line);
                            break;
                        }
                        thread::sleep(Duration::from_millis(1));
                    }
                }
            }
        } else if self.tx.try_send(rec).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// `MakeWriter` for the two `fmt` layers: each event gets a [`QueueWriter`]
/// that buffers the rendered line and enqueues it on drop, so the emitting
/// thread never touches stderr or the file.
#[derive(Clone)]
struct QueueMakeWriter {
    queue: Arc<LogQueue>,
    sink: Sink,
}

impl QueueMakeWriter {
    fn writer_for(&self, level: Level) -> QueueWriter {
        QueueWriter {
            queue: Arc::clone(&self.queue),
            sink: self.sink,
            level,
            buf: Vec::new(),
        }
    }
}

impl<'a> MakeWriter<'a> for QueueMakeWriter {
    type Writer = QueueWriter;

    fn make_writer(&'a self) -> QueueWriter {
        // Events without metadata are rare; the level only steers the drop
        // policy, so INFO is a safe default here.
        self.writer_for(Level::INFO)
    }

    fn make_writer_for(&'a self, meta: &Metadata<'_>) -> QueueWriter {
        self.writer_for(*meta.level())
    }
}

/// Buffered per-event writer: the `fmt` layer formats the whole event into
/// `buf` (possibly over several `write` calls); dropping it enqueues the
/// finished line.
struct QueueWriter {
    queue: Arc<LogQueue>,
    sink: Sink,
    level: Level,
    buf: Vec<u8>,
}

impl std::io::Write for QueueWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for QueueWriter {
    fn drop(&mut self) {
        // The `fmt` layers terminate each event with a newline; strip it so
        // the writer thread re-terminates the record after the central line
        // policy runs.
        if self.buf.ends_with(b"\n") {
            self.buf.pop();
        }
        if self.buf.is_empty() {
            return;
        }
        let raw = String::from_utf8_lossy(&self.buf);
        let line = apply_line_policy(&raw, self.queue.max_line);
        self.queue.send(self.level, self.sink, line);
    }
}

/// Start the single writer thread. Detached on purpose: the exit-flush guard
/// (plan D10) is out of scope this slice and `main.rs` is off-limits, so the
/// thread can be killed mid-line at process exit and the last records lost.
fn spawn_writer(rx: Receiver<Record>, file: Option<RotatingLogFile>, dropped: Arc<AtomicU64>) {
    let spawned = thread::Builder::new()
        .name("honkbox-log-writer".to_owned())
        .spawn(move || writer_loop(&rx, file, &dropped));
    if let Err(e) = spawned {
        eprintln!("warn: cannot start log writer thread: {e}; log records will be lost");
    }
}

/// Drain the queue to its sinks until every sender is gone, then flush the
/// file. Between records, summarise newly dropped records rate-limited.
fn writer_loop(rx: &Receiver<Record>, mut file: Option<RotatingLogFile>, dropped: &Arc<AtomicU64>) {
    let mut last_summary: Option<Instant> = None;
    let mut summarized: u64 = 0;
    loop {
        match rx.recv_timeout(WRITER_POLL) {
            Ok(rec) => write_record(&rec, file.as_mut()),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        let dropped_now = dropped.load(Ordering::Relaxed);
        if dropped_now > summarized
            && last_summary.is_none_or(|t| t.elapsed() >= DROP_SUMMARY_WINDOW)
        {
            summarize_drops(dropped_now - summarized, file.as_mut());
            summarized = dropped_now;
            last_summary = Some(Instant::now());
        }
    }
    while let Ok(rec) = rx.try_recv() {
        write_record(&rec, file.as_mut());
    }
    if let Some(file) = file.as_mut() {
        let _ = file.flush();
    }
}

fn write_record(rec: &Record, file: Option<&mut RotatingLogFile>) {
    match rec.sink {
        Sink::Stderr => raw_stderr_fallback(&rec.line),
        Sink::File => {
            if let Some(file) = file {
                let _ = file.write_all(rec.line.as_bytes());
                let _ = file.write_all(b"\n");
            }
        }
    }
}

/// Rate-limited `log_dropped` summary, written directly by the writer thread
/// (bypassing the queue so a summary can never be dropped by a full queue).
/// The stderr line is plain (the human layer's timestamped format is owned by
/// the `fmt` layer); the file line is minimal JSONL.
fn summarize_drops(n: u64, file: Option<&mut RotatingLogFile>) {
    raw_stderr_fallback(&format!(
        "warn: log_dropped dropped={n} log events dropped while the queue was full"
    ));
    if let Some(file) = file {
        let json = format!(
            "{{\"level\":\"WARN\",\"target\":\"honkbox_server::logging\",\"fields\":{{\"event\":\"log_dropped\",\"dropped\":{n}}}}}"
        );
        let _ = file.write_all(json.as_bytes());
        let _ = file.write_all(b"\n");
    }
}

/// Install the global subscriber. Never fails: a bad log file warns to stderr
/// and serving continues stderr-only. Called after `config::load` so the
/// file-refined data dir applies to the log path too.
pub fn init(log_file: Option<PathBuf>, data_dir: Option<&Path>) {
    let queue_raw = std::env::var("HONKBOX_LOG_QUEUE").ok();
    let line_raw = std::env::var("HONKBOX_LOG_MAX_LINE_BYTES").ok();
    let wait_raw = std::env::var("HONKBOX_LOG_ERROR_WAIT_MS").ok();
    let default_wait = usize::try_from(DEFAULT_ERROR_WAIT_MS).unwrap_or(100);
    let (queue_cap, queue_bad) = parse_env_count(queue_raw.as_deref(), DEFAULT_QUEUE_CAPACITY);
    let (max_line, line_bad) = parse_env_count(line_raw.as_deref(), DEFAULT_MAX_LINE_BYTES);
    let (wait_ms, wait_bad) = parse_env_count(wait_raw.as_deref(), default_wait);
    for (name, bad, default) in [
        ("HONKBOX_LOG_QUEUE", queue_bad, DEFAULT_QUEUE_CAPACITY),
        (
            "HONKBOX_LOG_MAX_LINE_BYTES",
            line_bad,
            DEFAULT_MAX_LINE_BYTES,
        ),
        ("HONKBOX_LOG_ERROR_WAIT_MS", wait_bad, default_wait),
    ] {
        if bad {
            eprintln!("warn: invalid {name} value; using the default ({default})");
        }
    }

    let (tx, rx) = mpsc::sync_channel::<Record>(queue_cap);
    let dropped = Arc::new(AtomicU64::new(0));
    // The file is opened (and the startup rotation run) on the calling
    // thread, then moved into the writer thread, which becomes its sole
    // owner — no `Mutex` anywhere.
    let file = resolve_log_file(log_file, data_dir)
        .and_then(|path| RotatingLogFile::open(&path, LOG_ROTATE_BYTES));
    let has_file = file.is_some();
    spawn_writer(rx, file, Arc::clone(&dropped));

    let queue = Arc::new(LogQueue {
        tx: Arc::new(tx),
        dropped,
        max_line,
        wait: Duration::from_millis(u64::try_from(wait_ms).unwrap_or(DEFAULT_ERROR_WAIT_MS)),
        fallback: Arc::new(raw_stderr_fallback),
    });

    // `HONKBOX_LOG` beats `RUST_LOG` beats the built-in default; an
    // unparseable directive falls back to the default (as `RUST_LOG` did).
    let honkbox_log = std::env::var("HONKBOX_LOG").ok();
    let rust_log = std::env::var("RUST_LOG").ok();
    let directive = choose_directive(honkbox_log.as_deref(), rust_log.as_deref());
    let filter = directive
        .and_then(|d| EnvFilter::try_new(d).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT_DIRECTIVE));

    let stderr_layer = fmt::layer()
        .with_writer(QueueMakeWriter {
            queue: Arc::clone(&queue),
            sink: Sink::Stderr,
        })
        .with_ansi(std::io::stderr().is_terminal());
    let registry = tracing_subscriber::registry()
        .with(filter)
        .with(stderr_layer);
    if has_file {
        let file_layer = fmt::layer()
            .json()
            .with_writer(QueueMakeWriter {
                queue,
                sink: Sink::File,
            })
            .with_ansi(false);
        registry.with(file_layer).init();
    } else {
        registry.init();
    }
}

/// Append-only log writer that keeps the one-file-plus-one-backup contract
/// mid-run: a write that would cross `cap` rotates first (best-effort; on
/// failure the write still lands in the current file and rotation is
/// retried on the next crossing write). Owned exclusively by the writer
/// thread, so no locking is needed.
struct RotatingLogFile {
    path: PathBuf,
    cap: u64,
    file: File,
    written: u64,
}

impl RotatingLogFile {
    /// Create parent dirs, run the init-time rotation, and open (append)
    /// the log file; `None` after a stderr warning.
    fn open(path: &Path, cap: u64) -> Option<Self> {
        if let Some(parent) = path.parent()
            && let Err(e) = fs::create_dir_all(parent)
        {
            eprintln!("warn: cannot create log dir {}: {e}", parent.display());
            return None;
        }
        rotate_if_large(path, cap);
        match fs::OpenOptions::new().create(true).append(true).open(path) {
            Ok(file) => {
                let written = file.metadata().map_or(0, |m| m.len());
                Some(Self {
                    path: path.to_owned(),
                    cap,
                    file,
                    written,
                })
            }
            Err(e) => {
                eprintln!(
                    "warn: cannot open log file {}: {e}; continuing stderr-only",
                    path.display()
                );
                None
            }
        }
    }

    /// Rename `path` to `<path>.1` (overwriting the previous backup) and
    /// reopen fresh; best-effort, never fails the write.
    fn rotate(&mut self) {
        let mut backup = self.path.clone().into_os_string();
        backup.push(".1");
        let backup = PathBuf::from(backup);
        let _ = self.file.flush();
        let _ = fs::remove_file(&backup);
        if fs::rename(&self.path, &backup).is_ok()
            && let Ok(file) = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)
        {
            self.file = file;
            self.written = 0;
        }
    }
}

impl std::io::Write for RotatingLogFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.written + buf.len() as u64 > self.cap {
            self.rotate();
        }
        let n = self.file.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Rotate `path` to `<path>.1` (single backup, previous `.1` overwritten)
/// when it exists and exceeds `cap`; best-effort, never fails startup.
fn rotate_if_large(path: &Path, cap: u64) {
    let over = fs::metadata(path).is_ok_and(|m| m.len() > cap);
    if !over {
        return;
    }
    let mut backup = path.to_owned().into_os_string();
    backup.push(".1");
    let backup = PathBuf::from(backup);
    let _ = fs::remove_file(&backup);
    match fs::rename(path, &backup) {
        Ok(()) => eprintln!(
            "info: rotated {} to {} (over {} bytes)",
            path.display(),
            backup.display(),
            cap
        ),
        Err(e) => eprintln!(
            "warn: cannot rotate {} to {}: {e}; appending anyway",
            path.display(),
            backup.display()
        ),
    }
}

#[cfg(test)]
#[path = "logging/tests.rs"]
mod tests;
