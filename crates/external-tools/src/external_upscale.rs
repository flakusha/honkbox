//! External super-resolution probe and job (`TASK-external-upscale-probe`).
//!
//! One local binary (Real-ESRGAN ncnn Vulkan or waifu2x) is discovered by
//! name, probed for a version string, then driven through the shared process
//! supervisor. Scale, edge and batch are capped; weights stay operator-
//! supplied and are never downloaded or linked. The sidecar records the
//! binary path, version, license note and exact argv, and no byte-equality
//! claim is made across models.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use serde::Serialize;

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use crate::recipe::{png_dimensions, sha256_hex};

/// Sidecar schema.
pub const UPSCALE_SCHEMA: &str = "external-upscale/v1";
/// Largest accepted scale factor.
pub const MAX_SCALE: u32 = 4;
/// Largest accepted output edge.
pub const MAX_EDGE: u32 = 4096;
/// Largest accepted batch.
pub const MAX_BATCH: u32 = 8;

/// Supported local upscalers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscalerKind {
    /// `realesrgan-ncnn-vulkan` (Real-ESRGAN weights).
    RealEsrgan,
    /// `waifu2x` ncnn Vulkan build.
    Waifu2x,
}

impl UpscalerKind {
    /// Stable vocabulary name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RealEsrgan => "real_esrgan",
            Self::Waifu2x => "waifu2x",
        }
    }

    /// Default binary looked up on `PATH` (operator may override).
    #[must_use]
    pub const fn default_binary(self) -> &'static str {
        match self {
            Self::RealEsrgan => "realesrgan-ncnn-vulkan",
            Self::Waifu2x => "waifu2x-ncnn-vulkan",
        }
    }

    /// License note; the actual binary is operator-supplied.
    #[must_use]
    pub const fn license(self) -> &'static str {
        match self {
            Self::RealEsrgan => {
                "BSD-3-Clause upstream Real-ESRGAN / MIT ncnn port; verify local build"
            }
            Self::Waifu2x => "BSD-3-Clause upstream waifu2x / MIT ncnn port; verify local build",
        }
    }
}

/// A probed binary, before any job runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UpscalerStatus {
    /// Engine kind.
    pub kind: UpscalerKind,
    /// Binary path as configured by the operator.
    pub binary: PathBuf,
    /// Version string the binary printed.
    pub version: String,
    /// License note.
    pub license: &'static str,
}

/// A bounded upscale request. All paths come from the artifact store or the
/// operator, never from an untrusted request body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpscaleJob {
    /// Engine to use.
    pub kind: UpscalerKind,
    /// Binary path.
    pub binary: PathBuf,
    /// Staged PNG input.
    pub input: PathBuf,
    /// Output PNG path inside the job bundle.
    pub output: PathBuf,
    /// Operator-supplied weight file (never downloaded).
    pub model: PathBuf,
    /// Integer scale factor.
    pub scale: u32,
    /// Maximum accepted output edge.
    pub edge: u32,
    /// Batch size recorded in the sidecar.
    pub batch: u32,
}

/// A named failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpscaleError {
    /// The named binary is not installed.
    Unavailable(String),
    /// Bounds or staged inputs are invalid.
    Job(String),
    /// A supervised process failed.
    Process(String),
    /// Output verification failed.
    Output(String),
    /// A file operation failed.
    Io(String),
}

impl fmt::Display for UpscaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "external tool {name} unavailable: not installed"),
            Self::Job(reason) => write!(f, "upscale job invalid: {reason}"),
            Self::Process(reason) => write!(f, "upscale process failed: {reason}"),
            Self::Output(reason) => write!(f, "upscale output invalid: {reason}"),
            Self::Io(reason) => write!(f, "upscale io error: {reason}"),
        }
    }
}

impl std::error::Error for UpscaleError {}

fn map_process(error: ProcessError) -> UpscaleError {
    match error {
        ProcessError::Unavailable(name) => UpscaleError::Unavailable(name),
        ProcessError::Spawn(reason) | ProcessError::Io(reason) => UpscaleError::Process(reason),
    }
}

/// Probe one binary by name. A missing binary is reported by that name.
pub fn probe(kind: UpscalerKind, binary: &Path) -> Result<UpscalerStatus, UpscaleError> {
    if !crate::external_process::binary_available(binary) {
        return Err(UpscaleError::Unavailable(binary.display().to_string()));
    }
    let result = run_process(
        &RunRequest {
            binary: binary.to_path_buf(),
            args: vec!["--version".to_owned()],
            cwd: binary
                .parent()
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf),
            deadline: std::time::Duration::from_secs(15),
            cancel: None,
        },
        &AtomicBool::new(false),
    )
    .map_err(map_process)?;
    if !result.ok() {
        return Err(UpscaleError::Unavailable(binary.display().to_string()));
    }
    let version = format!("{} {}", kind.as_str(), result.stdout.trim());
    Ok(UpscalerStatus {
        kind,
        binary: binary.to_path_buf(),
        version,
        license: kind.license(),
    })
}

/// Validate bounds and staged inputs before a process starts.
pub fn check_job(job: &UpscaleJob) -> Result<(u32, u32), UpscaleError> {
    if !(1..=MAX_SCALE).contains(&job.scale)
        || job.edge > MAX_EDGE
        || job.edge == 0
        || !(1..=MAX_BATCH).contains(&job.batch)
    {
        return Err(UpscaleError::Job("bounds".to_owned()));
    }
    if !job.input.is_file() || !job.model.is_file() {
        return Err(UpscaleError::Job("input or model missing".to_owned()));
    }
    let input = std::fs::read(&job.input).map_err(|e| UpscaleError::Io(e.to_string()))?;
    let (width, height) =
        png_dimensions(&input).ok_or_else(|| UpscaleError::Job("input not png".to_owned()))?;
    let (out_w, out_h) = (
        width
            .checked_mul(job.scale)
            .ok_or_else(|| UpscaleError::Job("width".to_owned()))?,
        height
            .checked_mul(job.scale)
            .ok_or_else(|| UpscaleError::Job("height".to_owned()))?,
    );
    if out_w > job.edge || out_h > job.edge {
        return Err(UpscaleError::Job("edge".to_owned()));
    }
    Ok((out_w, out_h))
}

/// The exact argv handed to the selected binary.
pub fn argv(job: &UpscaleJob) -> Vec<String> {
    let mut args = vec![
        "-i".to_owned(),
        job.input.display().to_string(),
        "-o".to_owned(),
        job.output.display().to_string(),
    ];
    match job.kind {
        UpscalerKind::RealEsrgan => {
            args.extend([
                "-n".to_owned(),
                job.model
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_owned(),
                "-m".to_owned(),
                job.model
                    .parent()
                    .map_or_else(|| ".".to_owned(), |p| p.display().to_string()),
                "-f".to_owned(),
                "png".to_owned(),
            ]);
        }
        UpscalerKind::Waifu2x => {
            args.extend([
                "-m".to_owned(),
                job.model
                    .parent()
                    .map_or_else(|| ".".to_owned(), |p| p.display().to_string()),
                "-f".to_owned(),
                "png".to_owned(),
            ]);
        }
    }
    args.extend(["-s".to_owned(), job.scale.to_string()]);
    args
}

/// Probe, run under the supervisor, verify dimensions and publish a sidecar.
pub fn run(job: &UpscaleJob, cancel: &AtomicBool) -> Result<serde_json::Value, UpscaleError> {
    let (out_w, out_h) = check_job(job)?;
    let status = probe(job.kind, &job.binary)?;
    std::fs::create_dir_all(
        job.output
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf),
    )
    .map_err(|e| UpscaleError::Io(e.to_string()))?;
    let result = run_process(
        &RunRequest {
            binary: job.binary.clone(),
            args: argv(job),
            cwd: job
                .output
                .parent()
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf),
            deadline: std::time::Duration::from_mins(10),
            cancel: Some(job.output.with_extension("cancel")),
        },
        cancel,
    )
    .map_err(map_process)?;
    if !result.ok() {
        return Err(UpscaleError::Process(format!(
            "exit {:?}: {}",
            result.status,
            crate::recipe::tail(&result.stderr, 8)
        )));
    }
    let bytes = std::fs::read(&job.output).map_err(|e| UpscaleError::Io(e.to_string()))?;
    if png_dimensions(&bytes) != Some((out_w, out_h)) {
        return Err(UpscaleError::Output("dimensions".to_owned()));
    }
    let pin = crate::sidecar_pin::pin_or(
        job.kind.as_str(),
        &status.binary,
        &status.version,
        UpscaleError::Unavailable,
        |reason| UpscaleError::Process(format!("floating pin: {reason}")),
        UpscaleError::Io,
    )?;
    let manifest = serde_json::json!({
        "schema": UPSCALE_SCHEMA,
        "engine": job.kind.as_str(),
        "tool": {
            "binary": status.binary.display().to_string(),
            "version": status.version,
            "binary_sha256": pin.binary_sha256,
            "determinism_class": pin.determinism_class,
            "license": status.license,
            "argv": result.argv,
        },
        "request": {
            "scale": job.scale, "edge": job.edge, "batch": job.batch,
            "model": job.model.display().to_string(),
        },
        "input": {
            "path": job.input.display().to_string(),
            "sha256": sha256_hex(&std::fs::read(&job.input).map_err(|e| UpscaleError::Io(e.to_string()))?),
        },
        "output": {
            "path": job.output.display().to_string(),
            "width": out_w, "height": out_h,
            "sha256": sha256_hex(&bytes),
        },
        "byte_equality_claim": false,
    });
    std::fs::write(
        job.output.with_extension("sidecar.json"),
        serde_json::to_vec_pretty(&manifest).expect("sidecar serializes"),
    )
    .map_err(|e| UpscaleError::Io(e.to_string()))?;
    Ok(manifest)
}

#[cfg(test)]
#[path = "external_upscale/tests.rs"]
mod tests;
