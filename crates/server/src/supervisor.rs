//! Supervised execution of external engines (`TASK-process-supervisor`).
//!
//! One supervisor owns the whole child lifecycle for the engines honkbox
//! drives (the Blender CLI, a `ComfyUI` server, future tools): it starts the
//! process with EXPLICIT arguments, bounds the run (wall-clock timeout, RSS
//! cap, cancellation), tears the whole process GROUP down on every exit path
//! (success, failure, timeout, cancel) and collects the run's logs and
//! output artifacts.
//!
//! Teardown is process-group-wide on purpose: Blender spawns helpers, and a
//! cancel that only kills the direct child leaves orphans behind. The child
//! is started in its own process group (`CommandExt::process_group`) and the
//! group is killed through `rustix::process::kill_process_group` — the
//! workspace forbids `unsafe`, so the syscall is reached through rustix's
//! safe wrapper instead of a hand-rolled `libc` call.
//!
//! The GPU lease is handed IN and held for the child's whole lifetime: the
//! server's admission path owns the queueing, the supervisor owns the
//! reservation, and the lease is released (waking the queued waiters) the
//! moment the child is reaped — a cancelled job never keeps the slot.
//!
//! Deliberate ceilings:
//!
//! - The RSS cap watches the process-group LEADER's resident set (procfs),
//!   not a cgroup total. ponytail: per-leader RSS, not cgroup v2 accounting
//!   — move the child into a delegated cgroup with `memory.max` when the
//!   host grants one.
//! - Process groups are a unix mechanism. ponytail: unix-only — Windows
//!   needs job objects for the same guarantee.
//!
//! The module is unix-only: `main.rs` declares it behind `#[cfg(unix)]`.

use std::fmt;
use std::io::Read;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use rustix::process::{Pid, Signal};
use tokio_util::sync::CancellationToken;

use crate::admission::GpuLease;

/// The cap on the captured bytes per stream when the caller sets none.
const DEFAULT_LOG_BYTES: usize = 64 * 1024;

/// How often the supervisor re-checks the child (cancel, timeout, RSS).
const POLL_INTERVAL: Duration = Duration::from_millis(25);

/// How long the supervisor waits for a log reader to finish after the child
/// is reaped. The group is killed on every path — the post-reap kill fires
/// when the leader record still matches the child or the pid is gone from
/// procfs, and is skipped only when a present record is malformed or a
/// recycled pid occupies it — so the bound covers only the rare skipped
/// case where a helper that escaped the group still holds the pipes.
const LOG_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// One supervised run: what to execute and how it is bounded.
#[derive(Debug)]
pub struct Spec {
    /// The program to run (a path, or a name resolved on `PATH`).
    pub program: PathBuf,
    /// The arguments, passed EXPLICITLY: the supervisor never builds a
    /// shell string and never guesses tool flags (thread caps, device
    /// selection) — those belong to the caller.
    pub args: Vec<String>,
    /// The child's working directory (the caller's per-job dir).
    pub work_dir: PathBuf,
    /// The wall-clock bound; the process group is killed when it expires.
    pub timeout: Duration,
    /// Optional resident-memory cap in bytes; the group is killed when the
    /// group leader's RSS exceeds it. Needs procfs (Linux).
    pub rss_limit_bytes: Option<u64>,
    /// Optional cancellation token; the group is killed when it is set.
    pub cancel: Option<CancellationToken>,
    /// The glob patterns (relative to `work_dir`) of the artifacts to
    /// collect after the run.
    pub artifacts: Vec<String>,
    /// The cap on the captured bytes per stream.
    pub log_bytes: usize,
    /// The ledger lease to hold for the child's whole lifetime (the GPU
    /// lease of GPU-backed work). It is released — and the queued waiters
    /// woken — the moment the child is reaped.
    pub lease: Option<GpuLease>,
    /// Extra environment for the child, as explicit `KEY`/`value` pairs —
    /// the caller's thread caps and similar knobs (never a shell string). A
    /// key set here replaces the inherited value; everything else is
    /// inherited.
    pub env: Vec<(String, String)>,
}

impl Spec {
    /// A spec for one run: the program, its EXPLICIT arguments, the working
    /// directory and the wall-clock bound. The log cap defaults to 64 KiB per
    /// stream; the RSS cap, the cancel token, the artifact patterns, the
    /// lease and the environment start empty.
    pub fn new(
        program: impl Into<PathBuf>,
        args: impl IntoIterator<Item = impl Into<String>>,
        work_dir: impl Into<PathBuf>,
        timeout: Duration,
    ) -> Self {
        Self {
            program: program.into(),
            args: args.into_iter().map(Into::into).collect(),
            work_dir: work_dir.into(),
            timeout,
            rss_limit_bytes: None,
            cancel: None,
            artifacts: Vec::new(),
            log_bytes: DEFAULT_LOG_BYTES,
            lease: None,
            env: Vec::new(),
        }
    }
}

/// Why a supervised run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Termination {
    /// The child exited on its own with this exit code.
    Exited(i32),
    /// The child was killed by a signal (the signal number).
    Signalled(i32),
    /// The process group was killed after the timeout expired.
    TimedOut,
    /// The process group was killed after the cancel token was set.
    Cancelled,
    /// The process group was killed after the RSS cap was exceeded.
    RssExceeded,
}

/// What a supervised run produced.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// Why the run ended.
    pub termination: Termination,
    /// The child's stdout (capped at `Spec::log_bytes`).
    pub stdout: String,
    /// The child's stderr (capped at `Spec::log_bytes`).
    // Read by the blender/python routes and the supervisor contract test;
    // harnesses that include only `routes.rs` never read it.
    #[allow(dead_code)]
    pub stderr: String,
    /// `true` when stdout hit the cap (the rest was drained, not kept).
    pub stdout_truncated: bool,
    /// `true` when stderr hit the cap.
    // Same harness pattern as `stderr` above.
    #[allow(dead_code)]
    pub stderr_truncated: bool,
    /// The artifacts matched by `Spec::artifacts`, sorted and deduplicated.
    // The blender caller reads its artifacts from the recipe manifest (it
    // needs their kinds and hashes), so nothing reads this list there.
    #[allow(dead_code)]
    pub artifacts: Vec<PathBuf>,
}

/// Why a supervised run could not happen.
#[derive(Debug)]
pub enum RunError {
    /// The program could not be started (missing binary, bad work dir).
    Spawn {
        /// The program that could not be started.
        program: PathBuf,
        /// The underlying I/O error.
        source: std::io::Error,
    },
    /// The child could not be waited for.
    Wait {
        /// The underlying I/O error.
        source: std::io::Error,
    },
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn { program, source } => {
                write!(f, "cannot start {}: {source}", program.display())
            }
            Self::Wait { source } => write!(f, "cannot wait for the child: {source}"),
        }
    }
}

impl std::error::Error for RunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn { source, .. } | Self::Wait { source } => Some(source),
        }
    }
}

/// Run one supervised job to completion.
///
/// The child is started in its own process group, bounded by the spec's
/// timeout, RSS cap and cancel token, and reaped before this returns. The
/// spec's lease (when set) is held for the child's whole lifetime and
/// released when the child is reaped.
pub fn run(spec: Spec) -> Result<Outcome, RunError> {
    let Spec {
        program,
        args,
        work_dir,
        timeout,
        rss_limit_bytes,
        cancel,
        artifacts,
        log_bytes,
        lease,
        env,
    } = spec;

    let mut command = Command::new(&program);
    command
        .args(&args)
        .current_dir(&work_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Own process group: the teardown kills the whole tree, not just the
    // direct child.
    command.process_group(0);
    for (key, value) in &env {
        command.env(key, value);
    }

    let mut child = command.spawn().map_err(|source| RunError::Spawn {
        program: program.clone(),
        source,
    })?;
    let group = Pid::from_child(&child);
    let pid = child.id();
    // The group leader's identity at spawn (procfs): the post-reap group
    // kill is guarded by it, because a reaped pid can have been recycled
    // before the second kill fires. `None` = no record (non-Linux, or the
    // entry was unreadable at spawn).
    let spawned_leader = match leader_record(pid) {
        LeaderRecord::Present(record) => Some(record),
        _ => None,
    };
    let stdout = child.stdout.take().map(|pipe| reader(pipe, log_bytes));
    let stderr = child.stderr.take().map(|pipe| reader(pipe, log_bytes));

    let deadline = Instant::now() + timeout;
    let mut killed_for: Option<Termination> = None;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(source) => return Err(RunError::Wait { source }),
        }
        let cause = if cancel.as_ref().is_some_and(CancellationToken::is_cancelled) {
            Some(Termination::Cancelled)
        } else if Instant::now() >= deadline {
            Some(Termination::TimedOut)
        } else if rss_limit_bytes.is_some_and(|limit| rss_bytes(pid).is_some_and(|rss| rss > limit))
        {
            Some(Termination::RssExceeded)
        } else {
            None
        };
        if let Some(cause) = cause {
            kill_group(group);
            killed_for = Some(cause);
            break child.wait().map_err(|source| RunError::Wait { source })?;
        }
        std::thread::sleep(POLL_INTERVAL);
    };

    // Deterministic teardown on EVERY path: a helper that outlived the
    // child dies with the group, and the log pipes close with it. The
    // post-reap kill fires when the re-read record still identifies the
    // group leader as the supervised child (live-or-zombie: same group,
    // same start time, argv0 secondary) OR when the pid is GONE from
    // procfs entirely: a missing entry (ENOENT) means the pid is not in
    // use at all, so the group kill can only signal escaped group members
    // or hit ESRCH — skipping it there is the escaped-helper regression.
    // It is skipped ONLY when a record exists and does not match (a
    // recycled pid necessarily carries a different start time) or when a
    // record exists but is unreadable/malformed (fail closed: a present
    // record we cannot interpret might be a stranger).
    let kill_allowed = match leader_record(pid) {
        LeaderRecord::Missing => true,
        LeaderRecord::Unreadable => false,
        LeaderRecord::Present(record) => match &spawned_leader {
            Some(spawned) => leader_matches(
                Some(&record),
                pid,
                spawned.start_ticks,
                spawned.argv0.as_deref().unwrap_or_default(),
            ),
            // No spawn-time baseline (no procfs at spawn): a record that
            // exists now cannot be verified — fail closed.
            None => false,
        },
    };
    if kill_allowed {
        kill_group(group);
    }
    // The lease is released here — after the child is reaped, before the
    // caller sees the outcome.
    drop(lease);

    let (stdout, stdout_truncated) = drain_log(stdout);
    let (stderr, stderr_truncated) = drain_log(stderr);
    Ok(Outcome {
        termination: killed_for.unwrap_or_else(|| termination_of(status)),
        stdout,
        stderr,
        stdout_truncated,
        stderr_truncated,
        artifacts: collect_artifacts(&work_dir, &artifacts),
    })
}

/// Why the child ended, when it ended on its own.
fn termination_of(status: ExitStatus) -> Termination {
    match status.code() {
        Some(code) => Termination::Exited(code),
        // Unix: a signalled child has no exit code, the signal is the reason.
        None => Termination::Signalled(status.signal().unwrap_or(0)),
    }
}

/// Kill the whole process group (SIGKILL): the child and every helper it
/// spawned. rustix is the safe door to the syscall — the workspace forbids
/// `unsafe`.
fn kill_group(group: Pid) {
    let _ = rustix::process::kill_process_group(group, Signal::KILL);
}

/// The procfs identity of a process-group leader, recorded at spawn and
/// re-read before the post-reap group kill: after the child is reaped, the
/// numeric group id (its pid) can have been recycled by an unrelated new
/// process-group leader, and a blind second kill would signal that
/// stranger.
struct LeaderIdentity {
    /// The process group the entry belongs to; the supervised child leads
    /// its own group, so this equals the child's pid.
    pgrp: u32,
    /// The process's start time in clock ticks since boot (stat field 22):
    /// a recycled pid carries a different start time.
    start_ticks: u64,
    /// The argv[0] the process was exec'd with, from `/proc/<pid>/cmdline`.
    /// `None` when the cmdline is empty — the kernel keeps the stat record
    /// (with a start time) for a zombie, but its cmdline is empty.
    argv0: Option<String>,
}

/// The re-read procfs record for the group leader's pid.
enum LeaderRecord {
    /// `/proc/<pid>` does not exist (ENOENT): the pid is not in use at
    /// all, so a group kill against it can only signal escaped group
    /// members (whose pgid still points at the dead leader) or hit ESRCH
    /// — it cannot hit a stranger.
    Missing,
    /// `/proc/<pid>` exists but the record is unreadable or malformed:
    /// a present record we cannot interpret — the caller fails closed
    /// and skips the kill.
    Unreadable,
    /// A readable live-or-zombie record for the pid.
    Present(LeaderIdentity),
}

/// Read the procfs record for the group leader's pid (Linux). `Missing`
/// only on ENOENT (the pid is not in use at all); any other read failure
/// or a malformed record is `Unreadable`, never `Missing`. An EMPTY
/// cmdline is not a failure — a zombie (or kernel thread) keeps its stat
/// record but has no argv0, recorded as `None` and accepted by the
/// predicate on a matching pgrp + start time.
fn leader_record(pid: u32) -> LeaderRecord {
    let stat = match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return LeaderRecord::Missing;
        }
        // A record may exist but cannot be read: fail closed.
        Err(_) => return LeaderRecord::Unreadable,
        Ok(stat) => stat,
    };
    let Some((pgrp, start_ticks)) = parse_stat_leader_fields(&stat) else {
        // Present but malformed: fail closed.
        return LeaderRecord::Unreadable;
    };
    let cmdline = std::fs::read(format!("/proc/{pid}/cmdline")).ok();
    let argv0 = cmdline.as_deref().and_then(argv0_of);
    LeaderRecord::Present(LeaderIdentity {
        pgrp,
        start_ticks,
        argv0,
    })
}

/// The group-leader fields of a `/proc/<pid>/stat` record: the `pgrp`
/// (field 5) and `starttime` (field 22). The `comm` field may itself
/// contain spaces and parentheses, so the numeric fields are read after
/// the LAST `)`. `None` on a malformed or truncated record.
fn parse_stat_leader_fields(stat: &str) -> Option<(u32, u64)> {
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace();
    // After `comm`, `state` is field 3 (index 0 here), so `pgrp` (field 5)
    // is index 2 and `starttime` (field 22) is index 19.
    let pgrp: u32 = fields.clone().nth(2)?.parse().ok()?;
    let start_ticks: u64 = fields.nth(19)?.parse().ok()?;
    Some((pgrp, start_ticks))
}

/// The first NUL-terminated argument of a raw `/proc/<pid>/cmdline` read:
/// the argv[0] the process was exec'd with. `None` when the record is
/// empty (kernel threads, zombies, recycled ids).
fn argv0_of(cmdline: &[u8]) -> Option<String> {
    let first = cmdline.split(|byte| *byte == 0).next()?;
    if first.is_empty() {
        return None;
    }
    Some(String::from_utf8_lossy(first).into_owned())
}

/// Whether the post-reap group kill may fire.
///
/// - `None` (the `/proc/<pid>` entry is missing, ENOENT): the pid is NOT
///   in use at all, so a group kill against it can only signal escaped
///   group members or hit ESRCH — it cannot hit a stranger. Returns
///   `true`: skipping the kill there is the escaped-helper regression.
/// - `Some(record)`: the entry must still BE the process-group leader
///   (`pgrp` equal to the child's pid) and carry the start time recorded
///   at spawn (a recycled pid necessarily carries a different start
///   time). The argv[0] is only a SECONDARY check: an unreaped child's
///   pid cannot be recycled, so a matching pgrp + start time is
///   sufficient proof, and a child that died to a zombie keeps its stat
///   record but has an EMPTY cmdline — an empty argv0 passes, a
///   non-empty one must match the spawn record.
///
/// A record that exists but is unreadable/malformed never reaches this
/// predicate: the reader maps it to a fail-closed skip at the call site.
/// `false` on any mismatch — the caller then skips the group kill rather
/// than risk signalling an unrelated process.
fn leader_matches(
    record: Option<&LeaderIdentity>,
    expected_pgrp: u32,
    expected_start_ticks: u64,
    expected_argv0: &str,
) -> bool {
    let Some(record) = record else {
        return true;
    };
    record.pgrp == expected_pgrp
        && record.start_ticks == expected_start_ticks
        && record
            .argv0
            .as_deref()
            .is_none_or(|argv0| argv0 == expected_argv0)
}

/// The group leader's resident memory in bytes (procfs). `None` when the
/// host has no procfs: the cap cannot be enforced there.
fn rss_bytes(pid: u32) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let line = status.lines().find(|line| line.starts_with("VmRSS:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib.saturating_mul(1024))
}

/// Read a pipe on its own thread, so the child never blocks on a full pipe.
fn reader(pipe: impl Read + Send + 'static, cap: usize) -> Receiver<(String, bool)> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(drain(pipe, cap));
    });
    rx
}

/// Drain a pipe to EOF, keeping at most `cap` bytes (the rest is read and
/// dropped so the child never blocks on a full pipe).
fn drain(mut pipe: impl Read, cap: usize) -> (String, bool) {
    let mut kept: Vec<u8> = Vec::new();
    let mut truncated = false;
    let mut buf = [0_u8; 8192];
    loop {
        match pipe.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(read) => {
                if kept.len() < cap {
                    let room = cap - kept.len();
                    let take = room.min(read);
                    kept.extend_from_slice(&buf[..take]);
                    truncated |= take < read;
                } else {
                    truncated = true;
                }
            }
        }
    }
    (String::from_utf8_lossy(&kept).into_owned(), truncated)
}

/// Wait for a log reader, bounded: a helper that escaped the process group
/// can hold the pipe open, and a stuck log must not hang the job.
fn drain_log(reader: Option<Receiver<(String, bool)>>) -> (String, bool) {
    reader.map_or_else(Default::default, |reader| {
        reader.recv_timeout(LOG_DRAIN_TIMEOUT).unwrap_or_default()
    })
}

/// The files matching the caller's glob patterns (relative to `work_dir`),
/// sorted and deduplicated.
fn collect_artifacts(work_dir: &Path, patterns: &[String]) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = patterns
        .iter()
        .flat_map(
            |pattern| match glob::glob(&work_dir.join(pattern).to_string_lossy()) {
                Ok(paths) => paths.filter_map(Result::ok).collect::<Vec<_>>(),
                Err(_) => Vec::new(),
            },
        )
        .collect();
    found.sort();
    found.dedup();
    found
}

#[cfg(test)]
mod tests {
    use super::{LeaderIdentity, argv0_of, leader_matches, parse_stat_leader_fields};

    /// The supervised child's fixed identity for the predicate tests.
    const PID: u32 = 4242;
    const START_TICKS: u64 = 987_654;
    const ARGV0: &str = "/usr/bin/blender";

    fn record(pgrp: u32, start_ticks: u64, argv0: Option<&str>) -> LeaderIdentity {
        LeaderIdentity {
            pgrp,
            start_ticks,
            argv0: argv0.map(str::to_owned),
        }
    }

    /// A realistic `/proc/<pid>/stat` record: after `comm` (with spaces and
    /// parentheses inside), `state` is index 0, `pgrp` index 2 and
    /// `starttime` index 19.
    fn stat_line(comm: &str, state: &str) -> String {
        format!(
            "{PID} ({comm}) {state} 1 {PID} {PID} 0 -1 4194560 0 0 0 0 0 0 0 20 0 1 0 50 {START_TICKS} 0 0"
        )
    }

    #[test]
    fn stat_fields_parse_after_a_comm_with_spaces_and_parens() {
        let (pgrp, start_ticks) =
            parse_stat_leader_fields(&stat_line("blender render (main)", "S")).expect("parses");
        assert_eq!(pgrp, PID);
        assert_eq!(start_ticks, START_TICKS);
    }

    #[test]
    fn malformed_stat_records_do_not_parse() {
        assert_eq!(parse_stat_leader_fields(""), None);
        // No `comm` parentheses: field positions would be untrustworthy.
        assert_eq!(parse_stat_leader_fields("4242 S 1 4242"), None);
        // Truncated before `starttime` (index 19): the record ends after
        // field 21 (`itrealvalue`).
        assert_eq!(
            parse_stat_leader_fields(&stat_line("x", "S").replace(" 987654 0 0", "")),
            None
        );
    }

    #[test]
    fn zombie_record_parses_and_passes_the_predicate_with_an_empty_cmdline() {
        // A zombie keeps its stat record (same pgrp, same start time) but
        // its cmdline is empty; the state letter is not a rejection
        // criterion.
        let (pgrp, start_ticks) =
            parse_stat_leader_fields(&stat_line("blender", "Z")).expect("parses");
        assert_eq!((pgrp, start_ticks), (PID, START_TICKS));
        // Empty cmdline => argv0 `None`; the predicate must still pass.
        assert!(leader_matches(
            Some(&record(pgrp, start_ticks, None)),
            PID,
            START_TICKS,
            ARGV0
        ));
    }

    #[test]
    fn missing_record_allows_the_post_reap_kill() {
        // `/proc/<pid>` is gone (ENOENT): the pid is not in use at all, so
        // the group kill can only signal escaped group members or hit
        // ESRCH — it cannot hit a stranger, so it must fire.
        assert!(leader_matches(None, PID, START_TICKS, ARGV0));
    }

    #[test]
    fn cmdline_argv0_is_the_first_nul_terminated_chunk() {
        assert_eq!(
            argv0_of(b"/usr/bin/blender\0--background\0--factory-startup\0"),
            Some(ARGV0.to_owned())
        );
    }

    #[test]
    fn empty_or_missing_cmdline_records_yield_no_argv0() {
        // Missing /proc entry read: empty byte buffer.
        assert_eq!(argv0_of(b""), None);
        // Zombie / kernel thread: leading NUL, empty argv[0].
        assert_eq!(argv0_of(b"\0/usr/bin/blender\0"), None);
    }

    #[test]
    fn predicate_accepts_the_matching_leader_record() {
        assert!(leader_matches(
            Some(&record(PID, START_TICKS, Some(ARGV0))),
            PID,
            START_TICKS,
            ARGV0
        ));
    }

    #[test]
    fn predicate_rejects_a_recycled_pid_via_start_time() {
        assert!(!leader_matches(
            Some(&record(PID, START_TICKS + 1, Some(ARGV0))),
            PID,
            START_TICKS,
            ARGV0
        ));
    }

    #[test]
    fn predicate_rejects_a_changed_argv_when_one_is_present() {
        assert!(!leader_matches(
            Some(&record(PID, START_TICKS, Some("/bin/sh"))),
            PID,
            START_TICKS,
            ARGV0
        ));
    }

    #[test]
    fn predicate_rejects_an_entry_that_no_longer_leads_the_group() {
        assert!(!leader_matches(
            Some(&record(1, START_TICKS, Some(ARGV0))),
            PID,
            START_TICKS,
            ARGV0
        ));
    }
}
