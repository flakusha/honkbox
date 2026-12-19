//! Bounded supervision of operator-installed binaries (tickets
//! `TASK-external-upscale-probe`, `TASK-external-edit-process-spike`,
//! `TASK-splat-turntable-job`).
//!
//! Nothing is linked into honkbox: a job names a binary, this module runs it
//! with an exact argv, records what happened, and never downloads anything.
//! On Unix the child is started in its own session so cancel and deadline can
//! terminate the whole process group with the external `kill` tool — the
//! workspace forbids `unsafe`, so no libc calls are used.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::recipe::drain;

/// A binary could not be started, or the job could not be supervised.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessError {
    /// The named binary is absent or not executable.
    Unavailable(String),
    /// The process could not be started.
    Spawn(String),
    /// A file operation failed.
    Io(String),
}

impl fmt::Display for ProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "external tool {name} unavailable: not installed"),
            Self::Spawn(reason) => write!(f, "external tool spawn failed: {reason}"),
            Self::Io(reason) => write!(f, "external tool io error: {reason}"),
        }
    }
}

impl std::error::Error for ProcessError {}

/// One supervised invocation: exact argv, deadline and an optional cancel
/// marker the child can check between units of work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunRequest {
    /// Binary chosen by the operator (never from an untrusted request path).
    pub binary: PathBuf,
    /// Arguments handed to the binary, in order.
    pub args: Vec<String>,
    /// Working directory for the child.
    pub cwd: PathBuf,
    /// Wall-clock deadline; reaching it kills the process group.
    pub deadline: Duration,
    /// Marker file written when cancel is observed.
    pub cancel: Option<PathBuf>,
}

/// What the supervised process did, for the job sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunResult {
    /// The argv actually executed, including a session wrapper when used.
    pub argv: Vec<String>,
    /// The tool's exit status code, when it exited on its own.
    pub status: Option<i32>,
    /// Standard output (bounded by the caller's arguments, not truncated here).
    pub stdout: String,
    /// Standard error.
    pub stderr: String,
    /// Whether the deadline forced a kill.
    pub timed_out: bool,
    /// Whether cancel terminated the run (marker written, group killed).
    pub cancelled: bool,
}

impl RunResult {
    /// Whether the process finished successfully.
    #[must_use]
    pub fn ok(&self) -> bool {
        !self.timed_out && !self.cancelled && self.status == Some(0)
    }
}

/// Run one process in its own session and reap it. Reaching the deadline
/// or observing cancel both terminate the whole process group (SIGTERM,
/// bounded grace, then SIGKILL); cancel additionally writes its marker
/// file first so cooperative children can exit at their stage boundary
/// during the grace. Drain threads are joined with a bounded wait, so a
/// grandchild holding a pipe open cannot hang the run past the kill.
pub fn run(req: &RunRequest, cancel: &AtomicBool) -> Result<RunResult, ProcessError> {
    std::fs::create_dir_all(&req.cwd).map_err(|e| ProcessError::Io(e.to_string()))?;
    if !binary_available(&req.binary) {
        return Err(ProcessError::Unavailable(req.binary.display().to_string()));
    }
    let wrapper = session_program();
    let prefix = wrapper.is_some();
    let program = wrapper.unwrap_or_else(|| req.binary.clone());
    let mut command = Command::new(&program);
    if prefix {
        command.arg(&req.binary);
    }
    command
        .args(&req.args)
        .current_dir(&req.cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            if prefix && !program.exists() {
                ProcessError::Unavailable(program.display().to_string())
            } else {
                ProcessError::Unavailable(req.binary.display().to_string())
            }
        } else {
            ProcessError::Spawn(format!("{}: {e}", req.binary.display()))
        }
    })?;
    // Drain both pipes from the start: a child that fills the OS pipe
    // buffer would otherwise block in write() and never exit.
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_thread = stdout_pipe.map(|pipe| thread::spawn(move || drain(pipe)));
    let err_thread = stderr_pipe.map(|pipe| thread::spawn(move || drain(pipe)));
    let mut argv = vec![program.display().to_string()];
    if prefix {
        argv.push(req.binary.display().to_string());
    }
    argv.extend(req.args.iter().cloned());

    let started = Instant::now();
    let mut marker_written = false;
    let (status, timed_out) = loop {
        if let Some(status) = child
            .try_wait()
            .map_err(|e| ProcessError::Io(e.to_string()))?
        {
            break (Some(status.code().unwrap_or(-1)), false);
        }
        if cancel.load(Ordering::Acquire) && !marker_written {
            if let Some(path) = &req.cancel {
                let _ = std::fs::write(path, b"cancelled");
            }
            marker_written = true;
            // Kill-on-cancel: same group termination as the deadline path.
            // The marker above lets a cooperative child exit during the
            // TERM grace; a child that never reads it still dies here.
            let status = terminate_group(&mut child);
            break (status, false);
        }
        if started.elapsed() >= req.deadline {
            let _ = terminate_group(&mut child);
            break (None, true);
        }
        thread::sleep(Duration::from_millis(20));
    };
    // RF-F4: bounded drain joins — a grandchild holding a pipe open past
    // the group kill must not hang the supervisor (see `join_bounded`).
    let join_deadline = Instant::now() + Duration::from_secs(2);
    let stdout = join_bounded(out_thread, join_deadline);
    let stderr = join_bounded(err_thread, join_deadline);
    Ok(RunResult {
        argv,
        status,
        stdout,
        stderr,
        timed_out,
        cancelled: marker_written,
    })
}

/// Whether an explicit path exists, or a bare name resolves on `PATH`.
pub fn binary_available(binary: &Path) -> bool {
    if binary.components().count() > 1 || binary.is_absolute() {
        binary.is_file()
    } else {
        std::env::var_os("PATH").is_some_and(|paths| {
            std::env::split_paths(&paths).any(|dir| dir.join(binary).is_file())
        })
    }
}

/// `setsid` starts the child as a session leader, making its pid the process
/// group id; `/bin/kill` delivers the group signal. Both binaries must exist,
/// otherwise the group kill could silently no-op while the fallback (no
/// session wrapper) kills only the direct child.
fn session_program() -> Option<PathBuf> {
    let setsid = PathBuf::from("/usr/bin/setsid");
    let kill = PathBuf::from("/bin/kill");
    if !kill.is_file() {
        return None;
    }
    setsid.is_file().then_some(setsid)
}

/// Send a signal to the child's process group without `unsafe` or a new
/// dependency. No-op without a `setsid` session (direct child only).
fn signal_group(pid: u32, signal: &str) {
    if session_program().is_some() {
        let _ = Command::new("/bin/kill")
            .arg(signal)
            .arg(format!("-{pid}"))
            .status();
    }
}

/// Terminate the whole group: SIGTERM, bounded grace (a cooperative child
/// may still exit on its own and report its status), then SIGKILL the
/// group and the direct child so the reap can never block forever.
fn terminate_group(child: &mut Child) -> Option<i32> {
    signal_group(child.id(), "-TERM");
    let grace = Instant::now();
    while grace.elapsed() < Duration::from_secs(5) {
        if let Ok(Some(status)) = child.try_wait() {
            return Some(status.code().unwrap_or(-1));
        }
        thread::sleep(Duration::from_millis(20));
    }
    signal_group(child.id(), "-KILL");
    let _ = child.kill();
    let _ = child.wait();
    None
}

/// Join a drain thread with a bounded wait (RF-F4). On timeout the handle
/// is dropped, detaching the thread, and that pipe's output is discarded.
// ponytail: one lingering thread per abandoned pipe until its holder
// exits; the group SIGKILL makes this the rare no-setsid fallback path.
pub(crate) fn join_bounded(
    handle: Option<thread::JoinHandle<String>>,
    deadline: Instant,
) -> String {
    let Some(handle) = handle else {
        return String::new();
    };
    while !handle.is_finished() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    if handle.is_finished() {
        handle.join().unwrap_or_default()
    } else {
        String::new()
    }
}

#[cfg(test)]
#[path = "external_process/tests.rs"]
mod tests;
