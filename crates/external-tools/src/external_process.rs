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
use std::process::{Command, Stdio};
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
    /// Whether a cancel marker was written.
    pub cancelled: bool,
}

impl RunResult {
    /// Whether the process finished successfully.
    #[must_use]
    pub fn ok(&self) -> bool {
        !self.timed_out && !self.cancelled && self.status == Some(0)
    }
}

/// Run one process in its own session and reap it, killing the group only on
/// deadline. A cancel request lands as a marker file at the next poll; the
/// child decides where its own stage boundary is.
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
        }
        if started.elapsed() >= req.deadline {
            kill_group(child.id());
            // Bounded TERM grace, then SIGKILL the direct child so the reap
            // below can never block forever (no setsid, or a TERM-ignoring child).
            let grace = Instant::now();
            while grace.elapsed() < Duration::from_secs(5)
                && child.try_wait().ok().flatten().is_none()
            {
                thread::sleep(Duration::from_millis(20));
            }
            let _ = child.kill();
            let _ = child.wait();
            break (None, true);
        }
        thread::sleep(Duration::from_millis(20));
    };
    let stdout = out_thread.map_or_else(String::new, |handle| handle.join().unwrap_or_default());
    let stderr = err_thread.map_or_else(String::new, |handle| handle.join().unwrap_or_default());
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
/// group id; the fallback kills only the direct child.
fn session_program() -> Option<PathBuf> {
    let setsid = PathBuf::from("/usr/bin/setsid");
    setsid.is_file().then_some(setsid)
}

/// Terminate the child's process group without `unsafe` or a new dependency.
fn kill_group(pid: u32) {
    if session_program().is_some() {
        let _ = Command::new("/bin/kill")
            .arg("-TERM")
            .arg(format!("-{pid}"))
            .status();
    }
}

#[cfg(test)]
#[path = "external_process/tests.rs"]
mod tests;
