//! `FFmpeg` concat render spike (`TASK-external-edit-process-spike`).
//!
//! One same-codec concat render is driven through the shared process
//! supervisor from staged local inputs. `FFmpeg`/MLT are never Rust
//! dependencies and no route or `JobKind::edit` is added: this is the spike
//! that decides whether a later render job is worth building. The bundle
//! records the operator-selected binary path, version string, license note
//! and full argv; cancel and deadline terminate the whole process group.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use crate::recipe::{sha256_hex, tail};

/// Sidecar schema.
pub const EDIT_SCHEMA: &str = "external-edit-concat/v1";
/// Provider note: licensing is build-dependent; nothing is linked.
pub const FFMPEG_LICENSE: &str =
    "LGPL-2.1+ or GPL depending on local build; run `ffmpeg -L`; subprocess only";
/// Bounds for the spike.
pub const MIN_INPUTS: usize = 2;
/// Maximum concat inputs.
pub const MAX_INPUTS: usize = 64;
/// Maximum total staged input bytes (512 MiB).
pub const MAX_INPUT_BYTES: u64 = 512 * 1024 * 1024;

/// One same-codec concat request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConcatJob {
    /// Staged input files, in playback order.
    pub inputs: Vec<PathBuf>,
    /// Output MP4 path inside the job bundle.
    pub output: PathBuf,
    /// Operator-selected `FFmpeg` binary.
    pub binary: PathBuf,
    /// Frames per second recorded in the sidecar.
    pub fps: u8,
}

/// A named spike failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditError {
    /// The named binary is absent.
    Unavailable(String),
    /// Inputs or bounds are invalid.
    Job(String),
    /// A supervised process failed.
    Process(String),
    /// Output verification failed.
    Output(String),
    /// A file operation failed.
    Io(String),
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "external tool {name} unavailable: not installed"),
            Self::Job(reason) => write!(f, "concat job invalid: {reason}"),
            Self::Process(reason) => write!(f, "concat process failed: {reason}"),
            Self::Output(reason) => write!(f, "concat output invalid: {reason}"),
            Self::Io(reason) => write!(f, "concat io error: {reason}"),
        }
    }
}

impl std::error::Error for EditError {}

fn map_process(error: ProcessError) -> EditError {
    match error {
        ProcessError::Unavailable(name) => EditError::Unavailable(name),
        ProcessError::Spawn(reason) | ProcessError::Io(reason) => EditError::Process(reason),
    }
}

/// Validate bounds, file presence and total size before any process starts.
pub fn check_job(job: &ConcatJob) -> Result<(), EditError> {
    if !(MIN_INPUTS..=MAX_INPUTS).contains(&job.inputs.len()) || job.fps == 0 {
        return Err(EditError::Job("count or fps".to_owned()));
    }
    if job.output.extension().and_then(|ext| ext.to_str()) != Some("mp4") {
        return Err(EditError::Job("output".to_owned()));
    }
    let mut total = 0_u64;
    for input in &job.inputs {
        if !input.is_file() {
            return Err(EditError::Job(input.display().to_string()));
        }
        total = total
            .checked_add(
                std::fs::metadata(input)
                    .map_err(|e| EditError::Io(e.to_string()))?
                    .len(),
            )
            .ok_or_else(|| EditError::Job("size".to_owned()))?;
    }
    if total > MAX_INPUT_BYTES {
        return Err(EditError::Job("input bytes".to_owned()));
    }
    Ok(())
}

/// The concat demuxer list; paths are escaped so a quote cannot break argv.
pub fn concat_list(job: &ConcatJob) -> Result<String, EditError> {
    let mut text = String::from("ffconcat version 1.0\n");
    for input in &job.inputs {
        let absolute = std::fs::canonicalize(input).map_err(|e| EditError::Io(e.to_string()))?;
        let path = absolute.display().to_string().replace('\'', "'\\''");
        let _ = writeln!(text, "file '{path}'");
    }
    Ok(text)
}

/// The exact argv handed to `FFmpeg`.
#[must_use]
pub fn argv(list: &Path, output: &Path, fps: u8) -> Vec<String> {
    vec![
        "-y".to_owned(),
        "-f".to_owned(),
        "concat".to_owned(),
        "-safe".to_owned(),
        "0".to_owned(),
        "-i".to_owned(),
        list.display().to_string(),
        "-c".to_owned(),
        "copy".to_owned(),
        "-r".to_owned(),
        fps.to_string(),
        output.display().to_string(),
    ]
}

/// Probe the binary version without assuming a Rust `FFmpeg` dependency.
pub fn version(binary: &Path) -> Result<String, EditError> {
    if !crate::external_process::binary_available(binary) {
        return Err(EditError::Unavailable(binary.display().to_string()));
    }
    let result = run_process(
        &RunRequest {
            binary: binary.to_path_buf(),
            args: vec!["-version".to_owned()],
            cwd: PathBuf::from("."),
            deadline: std::time::Duration::from_secs(15),
            cancel: None,
        },
        &AtomicBool::new(false),
    )
    .map_err(map_process)?;
    if !result.ok() {
        return Err(EditError::Unavailable(binary.display().to_string()));
    }
    Ok(result.stdout.lines().next().unwrap_or_default().to_owned())
}

/// Run one concat render, verify the MP4 header and publish the sidecar.
pub fn run(job: &ConcatJob, cancel: &AtomicBool) -> Result<serde_json::Value, EditError> {
    check_job(job)?;
    let version = version(&job.binary)?;
    let dir = job
        .output
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    std::fs::create_dir_all(&dir).map_err(|e| EditError::Io(e.to_string()))?;
    let list = dir.join("concat.txt");
    std::fs::write(&list, concat_list(job)?).map_err(|e| EditError::Io(e.to_string()))?;
    let args = argv(&list, &job.output, job.fps);
    let executed = run_process(
        &RunRequest {
            binary: job.binary.clone(),
            args,
            cwd: dir.clone(),
            deadline: std::time::Duration::from_mins(10),
            cancel: Some(dir.join("cancel")),
        },
        cancel,
    )
    .map_err(map_process)?;
    if !executed.ok() {
        return Err(EditError::Process(format!(
            "exit {:?}: {}",
            executed.status,
            tail(&executed.stderr, 8)
        )));
    }
    let bytes = std::fs::read(&job.output).map_err(|e| EditError::Io(e.to_string()))?;
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return Err(EditError::Output("not mp4".to_owned()));
    }
    let mut digests = Vec::new();
    for input in &job.inputs {
        let content = std::fs::read(input).map_err(|e| EditError::Io(e.to_string()))?;
        digests.push(serde_json::json!({
            "path": input.display().to_string(),
            "bytes": content.len(),
            "sha256": sha256_hex(&content),
        }));
    }
    let pin = crate::sidecar_pin::pin_or(
        "ffmpeg",
        &job.binary,
        &version,
        EditError::Unavailable,
        |reason| EditError::Process(format!("floating pin: {reason}")),
        EditError::Io,
    )?;
    let sidecar = serde_json::json!({
        "schema": EDIT_SCHEMA,
        "tool": {
            "binary": job.binary.display().to_string(),
            "version": version,
            "binary_sha256": pin.binary_sha256,
            "determinism_class": pin.determinism_class,
            "license": FFMPEG_LICENSE,
            "argv": executed.argv,
        },
        "request": { "fps": job.fps, "stream_copy": true, "inputs": digests },
        "output": {
            "path": job.output.display().to_string(),
            "bytes": bytes.len(),
            "sha256": sha256_hex(&bytes),
        },
        "no_new_route": true,
    });
    std::fs::write(
        dir.join("edit-sidecar.json"),
        serde_json::to_vec_pretty(&sidecar).expect("sidecar serializes"),
    )
    .map_err(|e| EditError::Io(e.to_string()))?;
    Ok(sidecar)
}

#[cfg(test)]
#[path = "external_edit/tests.rs"]
mod tests;
