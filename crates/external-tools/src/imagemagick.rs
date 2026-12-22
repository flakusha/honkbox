//! Bounded `ImageMagick` contact-sheet job (`TASK-imagemagick-cli-spike`).
//!
//! One operator-installed `ImageMagick` CLI is discovered by name, probed for a
//! version, then driven through the shared process supervisor to tile a
//! bounded PNG frame sequence into one contact sheet. Nothing is linked:
//! `MagickWand`/`MagickCore` are never used, the argv is fixed by this
//! module, and the frames are PNG only, so no PDF/SVG/document coder and no
//! arbitrary delegate can be reached.
//!
//! The job is deliberately narrow: one many-to-one operation, PNG in, one
//! PNG out. There is no generic "`ImageMagick` command" API, no caller-chosen
//! filter expression, no shell, and no caller-chosen binary or output path —
//! the binary is the probed operator binary and the output is derived from
//! the staged job directory. A missing tool is a named unavailable error,
//! never a silent fallback to another operation.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use serde::Serialize;

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use sha2::{Digest, Sha256};

use crate::recipe::{png_dimensions, sha256_hex};
use crate::{Capability, Status, ToolId, Unavailable};

/// Sidecar schema.
pub const CONTACT_SHEET_SCHEMA: &str = "imagemagick-contact-sheet/v1";
/// Default binary looked up on `PATH` (the operator may configure another).
pub const DEFAULT_BINARY: &str = "magick";
/// Largest accepted frame count.
pub const MAX_FRAMES: usize = 64;
/// Largest accepted bytes for one input frame.
pub const MAX_FRAME_BYTES: u64 = 64 * 1024 * 1024;
/// Largest accepted pixels of one input frame.
pub const MAX_FRAME_PIXELS: u64 = 64 * 1024 * 1024;
/// Largest accepted tile edge.
pub const MAX_TILE_EDGE: u32 = 1024;
/// Largest accepted column count.
pub const MAX_COLUMNS: u32 = 16;
/// Largest accepted contact-sheet edge.
pub const MAX_SHEET_EDGE: u32 = 8192;
/// File name of the contact sheet inside the staged job directory.
pub const OUTPUT_NAME: &str = "contact_sheet.png";
/// License note. The binary is operator-installed; honkbox never links it.
pub const LICENSE_NOTE: &str = "ImageMagick CLI, operator-installed (never linked); \
ImageMagick License, verify the local build";

/// A probed binary, before any job runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ImagemagickStatus {
    /// Binary path as configured by the operator.
    pub binary: PathBuf,
    /// Version string the binary printed.
    pub version: String,
    /// License note.
    pub license: &'static str,
}

/// One bounded contact-sheet request. The frames are staged PNG files inside
/// `job_dir`; the binary is the probed operator binary, so neither the
/// command nor the output path is chosen by a request body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContactSheetJob {
    /// Staged per-job directory holding the frames and receiving the sheet.
    pub job_dir: PathBuf,
    /// Staged PNG frames inside `job_dir`, in sheet order.
    pub frames: Vec<PathBuf>,
    /// Number of columns.
    pub columns: u32,
    /// Tile width in pixels.
    pub tile_width: u32,
    /// Tile height in pixels.
    pub tile_height: u32,
    /// Wall-clock deadline for the supervised process.
    pub deadline: Duration,
}

impl ContactSheetJob {
    /// The contact-sheet path inside the staged job directory.
    #[must_use]
    pub fn output(&self) -> PathBuf {
        self.job_dir.join(OUTPUT_NAME)
    }
}

/// A named failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImagemagickError {
    /// The named binary is not installed, or lacks the probed capability.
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

impl fmt::Display for ImagemagickError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "external tool {name} unavailable: not installed"),
            Self::Job(reason) => write!(f, "contact sheet job invalid: {reason}"),
            Self::Process(reason) => write!(f, "contact sheet process failed: {reason}"),
            Self::Output(reason) => write!(f, "contact sheet output invalid: {reason}"),
            Self::Io(reason) => write!(f, "contact sheet io error: {reason}"),
        }
    }
}

impl std::error::Error for ImagemagickError {}

fn map_process(error: ProcessError) -> ImagemagickError {
    match error {
        ProcessError::Unavailable(name) => ImagemagickError::Unavailable(name),
        ProcessError::Spawn(reason) | ProcessError::Io(reason) => ImagemagickError::Process(reason),
    }
}

/// The working directory for the version probe. A bare binary name (the
/// operator default) has an empty parent, which is not a usable working
/// directory, so it falls back to the current one.
fn probe_cwd(binary: &Path) -> PathBuf {
    binary
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

/// Probe one binary by name. A missing binary is reported by that name, and
/// a binary that does not prove the montage capability is unavailable too.
pub fn probe(binary: &Path) -> Result<ImagemagickStatus, ImagemagickError> {
    if !crate::external_process::binary_available(binary) {
        return Err(ImagemagickError::Unavailable(binary.display().to_string()));
    }
    let result = run_process(
        &RunRequest {
            binary: binary.to_path_buf(),
            args: vec!["-version".to_owned()],
            cwd: probe_cwd(binary),
            deadline: Duration::from_secs(15),
            cancel: None,
        },
        &AtomicBool::new(false),
    )
    .map_err(map_process)?;
    if !result.ok() {
        return Err(ImagemagickError::Unavailable(binary.display().to_string()));
    }
    let version = result
        .stdout
        .lines()
        .find(|line| line.trim_start().starts_with("Version:"))
        .map_or_else(|| result.stdout.trim().to_owned(), str::to_owned);
    if !version.contains("ImageMagick") {
        return Err(ImagemagickError::Unavailable(binary.display().to_string()));
    }
    Ok(ImagemagickStatus {
        binary: binary.to_path_buf(),
        version,
        license: LICENSE_NOTE,
    })
}

/// The number of sheet rows the frames fill.
#[must_use]
pub fn rows(frames: usize, columns: u32) -> u32 {
    if columns == 0 {
        return 0;
    }
    u32::try_from(frames.div_ceil(columns as usize)).unwrap_or(u32::MAX)
}

/// The `sha256` of a file, streamed through the digest in fixed 64 KiB
/// chunks, so one frame is never materialised whole. Byte-identical to
/// [`recipe_sha256`](crate::recipe::sha256_hex) over the file contents.
fn sha256_hex_streamed(path: &Path) -> Result<String, ImagemagickError> {
    const CHUNK_BYTES: usize = 64 * 1024;
    let mut file = std::fs::File::open(path).map_err(|e| ImagemagickError::Io(e.to_string()))?;
    let mut digest = Sha256::new();
    let mut chunk = vec![0u8; CHUNK_BYTES];
    loop {
        let read = file
            .read(&mut chunk)
            .map_err(|e| ImagemagickError::Io(e.to_string()))?;
        if read == 0 {
            break;
        }
        digest.update(&chunk[..read]);
    }
    let mut hex = String::with_capacity(64);
    for byte in digest.finalize() {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

/// Validate bounds and staged PNG inputs before a process starts. Returns the
/// explicit contact-sheet dimensions the output must have.
pub fn check_job(job: &ContactSheetJob) -> Result<(u32, u32), ImagemagickError> {
    if job.frames.is_empty() || job.frames.len() > MAX_FRAMES {
        return Err(ImagemagickError::Job("frames".to_owned()));
    }
    if job.columns == 0 || job.columns > MAX_COLUMNS {
        return Err(ImagemagickError::Job("columns".to_owned()));
    }
    if job.tile_width == 0
        || job.tile_height == 0
        || job.tile_width > MAX_TILE_EDGE
        || job.tile_height > MAX_TILE_EDGE
    {
        return Err(ImagemagickError::Job("tile".to_owned()));
    }
    for frame in &job.frames {
        if !frame.starts_with(&job.job_dir)
            || frame.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir | std::path::Component::CurDir
                )
            })
        {
            return Err(ImagemagickError::Job("frame outside job dir".to_owned()));
        }
        if frame
            .extension()
            .is_none_or(|ext| !ext.eq_ignore_ascii_case("png"))
        {
            return Err(ImagemagickError::Job("png frames only".to_owned()));
        }
        let meta = std::fs::metadata(frame).map_err(|e| ImagemagickError::Io(e.to_string()))?;
        if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_FRAME_BYTES {
            return Err(ImagemagickError::Job("frame size".to_owned()));
        }
        let bytes = std::fs::read(frame).map_err(|e| ImagemagickError::Io(e.to_string()))?;
        let Some((width, height)) = png_dimensions(&bytes) else {
            return Err(ImagemagickError::Job("frame not png".to_owned()));
        };
        let pixels = u64::from(width) * u64::from(height);
        if pixels == 0 || pixels > MAX_FRAME_PIXELS {
            return Err(ImagemagickError::Job("frame pixels".to_owned()));
        }
    }
    let sheet_rows = rows(job.frames.len(), job.columns);
    let width = job
        .columns
        .checked_mul(job.tile_width)
        .ok_or_else(|| ImagemagickError::Job("sheet width".to_owned()))?;
    let height = sheet_rows
        .checked_mul(job.tile_height)
        .ok_or_else(|| ImagemagickError::Job("sheet height".to_owned()))?;
    if width == 0 || height == 0 || width > MAX_SHEET_EDGE || height > MAX_SHEET_EDGE {
        return Err(ImagemagickError::Job("sheet edge".to_owned()));
    }
    Ok((width, height))
}

/// The exact argv handed to the `ImageMagick` binary. Every element is built
/// here: the PNG coder is forced on the inputs and the output, the tile grid
/// and geometry come from the typed request, and no filter expression or
/// operator string can reach the command line.
pub fn argv(job: &ContactSheetJob) -> Vec<String> {
    let mut args = vec!["montage".to_owned()];
    args.extend(
        job.frames
            .iter()
            .map(|frame| format!("png:{}", frame.display())),
    );
    args.extend([
        "-tile".to_owned(),
        format!("{}x{}", job.columns, rows(job.frames.len(), job.columns)),
        "-geometry".to_owned(),
        format!("{}x{}!", job.tile_width, job.tile_height),
        "-background".to_owned(),
        "none".to_owned(),
    ]);
    args.push(format!("png:{}", job.output().display()));
    args
}

/// Probe, run under the supervisor, verify the sheet geometry and publish a
/// sidecar recording the exact argv and the input/output digests.
pub fn run(
    binary: &Path,
    job: &ContactSheetJob,
    cancel: &AtomicBool,
) -> Result<serde_json::Value, ImagemagickError> {
    let (out_w, out_h) = check_job(job)?;
    let status = probe(binary)?;
    let output = job.output();
    std::fs::create_dir_all(&job.job_dir).map_err(|e| ImagemagickError::Io(e.to_string()))?;
    let result = run_process(
        &RunRequest {
            binary: binary.to_path_buf(),
            args: argv(job),
            cwd: job.job_dir.clone(),
            deadline: job.deadline,
            cancel: Some(output.with_extension("cancel")),
        },
        cancel,
    )
    .map_err(map_process)?;
    if !result.ok() {
        return Err(ImagemagickError::Process(format!(
            "exit {:?}: {}",
            result.status,
            crate::recipe::tail(&result.stderr, 8)
        )));
    }
    if !output.is_file() {
        return Err(ImagemagickError::Output("missing output".to_owned()));
    }
    let bytes = std::fs::read(&output).map_err(|e| ImagemagickError::Io(e.to_string()))?;
    if png_dimensions(&bytes) != Some((out_w, out_h)) {
        return Err(ImagemagickError::Output("dimensions".to_owned()));
    }
    let mut frames = Vec::with_capacity(job.frames.len());
    for frame in &job.frames {
        let digest = sha256_hex_streamed(frame)?;
        frames.push(serde_json::json!({
            "path": frame.display().to_string(),
            "sha256": digest,
        }));
    }
    let pin = crate::sidecar_pin::pin_or(
        "imagemagick",
        &status.binary,
        &status.version,
        ImagemagickError::Unavailable,
        |reason| ImagemagickError::Process(format!("floating pin: {reason}")),
        ImagemagickError::Io,
    )?;
    let manifest = serde_json::json!({
        "schema": CONTACT_SHEET_SCHEMA,
        "tool": {
            "binary": status.binary.display().to_string(),
            "version": status.version,
            "binary_sha256": pin.binary_sha256,
            "determinism_class": pin.determinism_class,
            "license": status.license,
            "argv": result.argv,
        },
        "request": {
            "columns": job.columns,
            "tile_width": job.tile_width,
            "tile_height": job.tile_height,
        },
        "frames": frames,
        "output": {
            "path": output.display().to_string(),
            "width": out_w, "height": out_h,
            "sha256": sha256_hex(&bytes),
        },
        "byte_equality_claim": false,
    });
    std::fs::write(
        output.with_extension("sidecar.json"),
        serde_json::to_vec_pretty(&manifest).expect("sidecar serializes"),
    )
    .map_err(|e| ImagemagickError::Io(e.to_string()))?;
    Ok(manifest)
}

/// A registry-shaped status for the `ImageMagick` CLI, so a caller can reuse the
/// existing capability gate. Only the CLI itself is claimed: no composition
/// operation is advertised by the probe.
#[must_use]
pub fn status(binary: &Path) -> Status {
    match probe(binary) {
        Ok(probed) => Status {
            id: ToolId::ImageMagick,
            version: Some(probed.version),
            capabilities: vec![Capability::ImageMagick],
            devices: Vec::new(),
            unavailable: None,
        },
        Err(ImagemagickError::Unavailable(_)) => {
            crate::unavailable_status(ToolId::ImageMagick, Unavailable::NotInstalled)
        }
        Err(other) => crate::unavailable_status(
            ToolId::ImageMagick,
            Unavailable::ProbeFailed(other.to_string()),
        ),
    }
}

#[cfg(test)]
#[path = "imagemagick/tests.rs"]
mod tests;
