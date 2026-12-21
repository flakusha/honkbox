use super::*;
use honkbox_external_tools::scratch_dir;
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Prod naming: `<path>.1` (os-string push, not an extension swap).
fn backup_of(path: &Path) -> PathBuf {
    let mut b = path.to_owned().into_os_string();
    b.push(".1");
    PathBuf::from(b)
}

fn temp_log(tag: &str) -> PathBuf {
    scratch_dir("log-rotate")
        .expect("scratch dir")
        .join(format!("{tag}.log"))
}

#[test]
fn small_file_not_rotated() {
    let path = temp_log("small");
    fs::write(&path, b"tiny").expect("write log");
    rotate_if_large(&path, 1024);
    assert!(path.exists(), "log kept");
    assert!(!backup_of(&path).exists(), "no backup");
    fs::remove_dir_all(path.parent().expect("parent")).ok();
}

#[test]
fn large_file_rotates_to_single_backup() {
    let path = temp_log("large");
    fs::write(&path, [0u8; 2048]).expect("write log");
    // Pre-seed an old backup: it must be overwritten, not merged.
    fs::write(backup_of(&path), b"old-backup").expect("seed backup");
    rotate_if_large(&path, 1024);
    assert!(!path.exists(), "oversized log rotated away");
    let backup = fs::read(backup_of(&path)).expect("backup");
    assert_eq!(backup.len(), 2048, "backup holds the rotated log");
    fs::remove_dir_all(path.parent().expect("parent")).ok();
}

#[test]
fn missing_file_is_noop() {
    let path = temp_log("missing");
    let _ = fs::remove_file(&path);
    rotate_if_large(&path, 0);
    assert!(!path.exists());
    fs::remove_dir_all(path.parent().expect("parent")).ok();
}

#[test]
fn writer_rotates_when_crossing_cap() {
    let path = temp_log("writer");
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(backup_of(&path));
    let mut w = RotatingLogFile::open(&path, 16).expect("open log");
    w.write_all(b"0123456789").expect("write");
    // This write crosses the 16-byte cap: the first 10 bytes move to
    // the backup, the new bytes land in a fresh file.
    w.write_all(b"abcdefghij").expect("write");
    w.flush().expect("flush");
    assert_eq!(fs::read(backup_of(&path)).expect("backup").len(), 10);
    assert_eq!(fs::read(&path).expect("current").len(), 10);
    fs::remove_dir_all(path.parent().expect("parent")).ok();
}

/// Log path derivation: arg > env-independent default under the data
/// dir; no data dir → `None` (stderr-only).
#[test]
fn log_file_resolves_under_data_dir() {
    let base = scratch_dir("log-base").expect("scratch dir");
    assert_eq!(
        resolve_log_file(Some(PathBuf::from("/explicit/log")), Some(&base)),
        Some(PathBuf::from("/explicit/log"))
    );
    assert_eq!(
        resolve_log_file(None, Some(&base)),
        Some(base.join("logs/honkbox.log"))
    );
    assert_eq!(resolve_log_file(None, None), None);
}

// --- env knobs (pure functions; no process-environment mutation) ---

#[test]
fn env_count_defaults_on_missing_blank_and_invalid() {
    assert_eq!(parse_env_count(None, 8), (8, false));
    assert_eq!(parse_env_count(Some(""), 8), (8, false));
    assert_eq!(parse_env_count(Some("  "), 8), (8, false));
    assert_eq!(parse_env_count(Some("16"), 8), (16, false));
    assert_eq!(parse_env_count(Some(" 32 "), 8), (32, false));
    assert_eq!(parse_env_count(Some("0"), 8), (8, true), "zero is invalid");
    assert_eq!(parse_env_count(Some("-4"), 8), (8, true));
    assert_eq!(parse_env_count(Some("abc"), 8), (8, true));
}

// --- filter precedence ---

#[test]
fn filter_directive_precedence() {
    assert_eq!(
        choose_directive(Some("debug"), Some("trace")),
        Some("debug"),
        "HONKBOX_LOG beats RUST_LOG"
    );
    assert_eq!(choose_directive(None, Some("trace")), Some("trace"));
    assert_eq!(choose_directive(Some("debug"), None), Some("debug"));
    // A blank value counts as unset, matching `resolve_log_file`.
    assert_eq!(choose_directive(Some(""), Some("trace")), Some("trace"));
    assert_eq!(choose_directive(Some("  "), Some("trace")), Some("trace"));
    assert_eq!(choose_directive(Some("debug"), Some("")), Some("debug"));
    assert_eq!(choose_directive(None, None), None, "falls back to default");
}

#[test]
fn chosen_directive_builds_env_filter() {
    assert!(EnvFilter::try_new("debug").is_ok());
}

// --- central line policy ---

#[test]
fn line_policy_escapes_newlines_into_one_line() {
    assert_eq!(apply_line_policy("a\nb\r\rc", 1024), "a\\nb\\r\\rc");
    assert_eq!(apply_line_policy("no-newline", 1024), "no-newline");
}

#[test]
fn line_policy_truncates_over_cap_without_splitting() {
    let out = apply_line_policy(&"x".repeat(20_000), DEFAULT_MAX_LINE_BYTES);
    assert_eq!(out.len(), DEFAULT_MAX_LINE_BYTES);
    assert!(!out.contains('\n'), "a record is never split across lines");
}

#[test]
fn line_policy_truncates_on_char_boundary() {
    // 'é' is two bytes; a byte cap landing mid-character must round down.
    let out = apply_line_policy(&"é".repeat(5_000), DEFAULT_MAX_LINE_BYTES + 1);
    assert!(out.is_char_boundary(out.len()));
    assert_eq!(out.len(), DEFAULT_MAX_LINE_BYTES);
}

// --- queue drop policy ---

/// A `LogQueue` wired to a real bounded channel plus a collecting fallback,
/// so tests can observe both the queue and the warn/error overflow path.
/// The receiver is returned but never drained by a writer thread, which is
/// exactly the "parked writer" state the drop policy must survive.
struct TestQueue {
    queue: LogQueue,
    rx: mpsc::Receiver<Record>,
    fallback: Arc<Mutex<Vec<String>>>,
}

fn test_queue(capacity: usize, wait_ms: u64) -> TestQueue {
    let (tx, rx) = mpsc::sync_channel::<Record>(capacity);
    let fallback = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&fallback);
    TestQueue {
        queue: LogQueue {
            tx: Arc::new(tx),
            dropped: Arc::new(AtomicU64::new(0)),
            max_line: DEFAULT_MAX_LINE_BYTES,
            wait: Duration::from_millis(wait_ms),
            fallback: Arc::new(move |line: &str| {
                sink.lock().expect("fallback lock").push(line.to_owned());
            }),
        },
        rx,
        fallback,
    }
}

#[test]
fn full_queue_drops_info_without_blocking() {
    let tq = test_queue(1, 100);
    tq.queue.send(Level::INFO, Sink::File, "first".to_owned());
    let start = Instant::now();
    tq.queue.send(Level::INFO, Sink::File, "second".to_owned());
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "info must never block on a full queue"
    );
    assert_eq!(
        tq.queue.dropped.load(Ordering::Relaxed),
        1,
        "the dropped info is counted"
    );
    assert_eq!(tq.rx.try_recv().expect("first record queued").line, "first");
    assert!(tq.rx.try_recv().is_err(), "the dropped record never queued");
}

#[test]
fn full_queue_error_falls_back_after_bounded_wait() {
    let tq = test_queue(1, 5);
    tq.queue.send(Level::INFO, Sink::File, "filler".to_owned());
    let start = Instant::now();
    tq.queue
        .send(Level::ERROR, Sink::Stderr, "must-not-lose".to_owned());
    let elapsed = start.elapsed();
    assert!(
        elapsed >= Duration::from_millis(5),
        "warn/error wait for space"
    );
    assert!(elapsed < Duration::from_secs(1), "the wait is bounded");
    assert_eq!(
        tq.queue.dropped.load(Ordering::Relaxed),
        0,
        "warn/error are never counted as dropped"
    );
    assert_eq!(
        *tq.fallback.lock().expect("fallback lock"),
        vec!["must-not-lose".to_owned()],
        "the record reaches raw stderr after the bounded wait"
    );
    assert_eq!(tq.rx.try_recv().expect("filler queued").line, "filler");
    assert!(
        tq.rx.try_recv().is_err(),
        "the fallback record never entered the queue"
    );
}

#[test]
fn queue_writer_escapes_and_enqueues_one_record() {
    let tq = test_queue(4, 1);
    let mw = QueueMakeWriter {
        queue: Arc::new(tq.queue),
        sink: Sink::File,
    };
    {
        let mut w = mw.make_writer();
        w.write_all(b"line1\nline2\r").expect("buffer the event");
    } // drop enqueues the finished record
    let rec = tq.rx.try_recv().expect("one record per writer");
    assert_eq!(rec.line, "line1\\nline2\\r", "newlines escaped centrally");
    assert_eq!(rec.sink, Sink::File);
    assert!(tq.rx.try_recv().is_err(), "exactly one record was queued");
}

#[test]
fn queue_writer_drops_empty_writes() {
    let tq = test_queue(4, 1);
    let mw = QueueMakeWriter {
        queue: Arc::new(tq.queue),
        sink: Sink::File,
    };
    {
        let mut w = mw.make_writer();
        w.write_all(b"\n").expect("buffer a bare newline");
    }
    assert!(
        tq.rx.try_recv().is_err(),
        "an empty rendered event is never queued"
    );
}
