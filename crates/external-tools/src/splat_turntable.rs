//! Splat turntable jobs (`TASK-splat-turntable-job`).
//!
//! One staged `.ply` plus a camera seed becomes a bounded preset ring: vkgs
//! renders one headless screenshot per preset through a sequencefile, and the
//! frames are packed into `output_turntable.webp`. The manifest records the
//! exact argv, tool versions, license notes and a sha256 for every artifact.
//! No binary is linked or downloaded; the live GPU run is `#[ignore]`.
//!
//! Contract risk (honest): the upstream `--activateCameraPreset <id>` /
//! `--sequencefile` surface is documented in `.tmp/research/...`, but the
//! camera-preset JSON schema and block terminator are NOT verified because
//! vkgs is not installed on this box. This module writes an explicit, closed
//! preset shape; the ignored live test is the round-trip check before the job
//! is advertised as ready.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use crate::recipe::sha256_hex;
use crate::vkgs::{DEFAULT_VKGS, VKGS_ENV};

/// Manifest schema emitted by a finished job.
pub const MANIFEST_SCHEMA: &str = "splat-turntable/v1";
/// Upstream renderer license (recorded, never linked).
pub const VKGS_LICENSE: &str = "Apache-2.0 (upstream vk_gaussian_splatting; verify local binary)";
/// `FFmpeg` license depends on the operator's build; never claimed as MIT.
pub const FFMPEG_LICENSE: &str = "operator-supplied `FFmpeg` build; inspect `ffmpeg -L`";
/// Bounds for v1: 2..=16 views, each edge <= 1024.
pub const MIN_VIEWS: u32 = 2;
/// Maximum turntable views.
pub const MAX_VIEWS: u32 = 16;
/// Maximum frame edge in pixels.
pub const MAX_EDGE: u32 = 1024;
/// Default frames per second in the packed webp.
pub const FPS: u8 = 8;

/// One camera preset: the closed shape this job writes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraPreset {
    /// Stable preset id, used by `--activateCameraPreset`.
    pub id: String,
    /// Camera origin.
    pub position: [f64; 3],
    /// Look-at point and turntable pivot.
    pub target: [f64; 3],
    /// Camera up vector.
    pub up: [f64; 3],
    /// Vertical field of view in degrees.
    pub field_of_view: f64,
}

/// A supervised turntable job. Paths are operator/artifact-store paths,
/// never request-supplied filesystem paths.
#[derive(Debug, Clone, PartialEq)]
pub struct SplatJob {
    /// The staged `.ply` artifact.
    pub ply: PathBuf,
    /// Optional IDOL `_camera.json` seed; when absent a unit orbit is used.
    pub camera_seed: Option<PathBuf>,
    /// Where frames, the sequencefile and the bundle land.
    pub output_dir: PathBuf,
    /// Number of views around the object.
    pub views: u32,
    /// Frame width and height.
    pub width: u32,
    /// Frame height.
    pub height: u32,
    /// vkgs binary (operator-supplied via `HONKBOX_VKGS`).
    pub binary: PathBuf,
    /// `FFmpeg` binary used only for the webp pack.
    pub ffmpeg: PathBuf,
}

/// A named job failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SplatError {
    /// The tool binary is absent.
    Unavailable(String),
    /// The job description violates a bound or a shape rule.
    Job(String),
    /// The render or pack process failed.
    Process(String),
    /// The renderer did not produce the declared frames.
    Frames(String),
    /// A file could not be written or read.
    Io(String),
}

impl fmt::Display for SplatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "external tool {name} unavailable: not installed"),
            Self::Job(reason) => write!(f, "splat job invalid: {reason}"),
            Self::Process(reason) => write!(f, "splat job failed: {reason}"),
            Self::Frames(reason) => write!(f, "splat frames invalid: {reason}"),
            Self::Io(reason) => write!(f, "splat job io error: {reason}"),
        }
    }
}

impl std::error::Error for SplatError {}

impl From<ProcessError> for SplatError {
    fn from(error: ProcessError) -> Self {
        match error {
            ProcessError::Unavailable(name) => Self::Unavailable(name),
            ProcessError::Spawn(reason) | ProcessError::Io(reason) => Self::Process(reason),
        }
    }
}

/// The configured renderer binary (the same seam the probe uses).
#[must_use]
pub fn binary() -> PathBuf {
    std::env::var_os(VKGS_ENV).map_or_else(|| PathBuf::from(DEFAULT_VKGS), PathBuf::from)
}

/// Build `views` deterministic presets around the seed camera. Preset 0 is
/// the seed's own view; later presets rotate its position around the target
/// at fixed azimuths. Every component is finite and bounded.
pub fn presets(job: &SplatJob) -> Result<Vec<CameraPreset>, SplatError> {
    if !(MIN_VIEWS..=MAX_VIEWS).contains(&job.views) {
        return Err(SplatError::Job("views".to_owned()));
    }
    if job.width == 0 || job.height == 0 || job.width > MAX_EDGE || job.height > MAX_EDGE {
        return Err(SplatError::Job("edge".to_owned()));
    }
    let seed = match &job.camera_seed {
        Some(path) => {
            let bytes = std::fs::read(path).map_err(|e| SplatError::Io(e.to_string()))?;
            let value: Value = serde_json::from_slice(&bytes)
                .map_err(|e| SplatError::Job(format!("camera seed: {e}")))?;
            let preset: CameraPreset = serde_json::from_value(value)
                .map_err(|e| SplatError::Job(format!("camera seed shape: {e}")))?;
            check_preset(&preset)?;
            preset
        }
        None => CameraPreset {
            id: "seed".to_owned(),
            position: [0.0, 0.0, 3.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            field_of_view: 50.0,
        },
    };
    (0..job.views)
        .map(|index| {
            let mut preset = seed.clone();
            preset.id = format!("view_{index:03}");
            let angle = std::f64::consts::TAU * f64::from(index) / f64::from(job.views);
            let (dx, dz) = (
                seed.position[0] - seed.target[0],
                seed.position[2] - seed.target[2],
            );
            let (sin, cos) = angle.sin_cos();
            preset.position[0] = seed.target[0] + dx * cos - dz * sin;
            preset.position[2] = seed.target[2] + dx * sin + dz * cos;
            check_preset(&preset)?;
            Ok(preset)
        })
        .collect()
}

/// Reject non-finite or wildly scaled camera values before any process starts.
fn check_preset(preset: &CameraPreset) -> Result<(), SplatError> {
    let finite = preset
        .position
        .iter()
        .chain(&preset.target)
        .chain(&preset.up)
        .copied()
        .chain([preset.field_of_view])
        .all(|value| value.is_finite() && value.abs() <= 1e6);
    if preset.id.is_empty()
        || preset.id.len() > 64
        || !preset
            .id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || !(1.0..=170.0).contains(&preset.field_of_view)
        || !finite
    {
        return Err(SplatError::Job(preset.id.clone()));
    }
    Ok(())
}

/// Write the presets and the sequencefile. The returned paths are the exact
/// files handed to vkgs.
pub fn prepare(
    job: &SplatJob,
    work: &Path,
) -> Result<(PathBuf, PathBuf, Vec<PathBuf>), SplatError> {
    let presets = presets(job)?;
    std::fs::create_dir_all(work).map_err(|e| SplatError::Io(e.to_string()))?;
    let presets_path = work.join("presets.json");
    std::fs::write(
        &presets_path,
        serde_json::to_vec(&presets).map_err(|e| SplatError::Job(e.to_string()))?,
    )
    .map_err(|e| SplatError::Io(e.to_string()))?;
    let frames: Vec<PathBuf> = presets
        .iter()
        .enumerate()
        .map(|(index, _)| work.join(format!("frame_{index:03}.png")))
        .collect();
    let mut cfg = String::from("# honkbox splat turntable sequence\n");
    for (preset, frame) in presets.iter().zip(&frames) {
        let _ = write!(
            cfg,
            "SEQUENCE \"{}\"\n--activateCameraPreset {}\n--screenshot {}\nEND_SEQUENCE\n",
            preset.id,
            preset.id,
            frame.display()
        );
    }
    let cfg_path = work.join("job.cfg");
    std::fs::write(&cfg_path, cfg).map_err(|e| SplatError::Io(e.to_string()))?;
    Ok((presets_path, cfg_path, frames))
}

/// One frame recorded in the bundle manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameRecord {
    /// Bundle-relative frame name.
    pub name: String,
    /// Rendered width.
    pub width: u32,
    /// Rendered height.
    pub height: u32,
    /// sha256 of the PNG bytes.
    pub sha256: String,
}

/// Run the renderer, verify every frame, pack the webp and write the manifest.
pub fn run(job: &SplatJob, cancel: &std::sync::atomic::AtomicBool) -> Result<Value, SplatError> {
    let (presets, cfg, frames) = prepare(job, &job.output_dir)?;
    let args = vec![
        "--headless".to_owned(),
        "1".to_owned(),
        "--size".to_owned(),
        job.width.to_string(),
        job.height.to_string(),
        "--benchmark".to_owned(),
        "1".to_owned(),
        "--sequencefile".to_owned(),
        cfg.display().to_string(),
        "--loadCameraPresets".to_owned(),
        presets.display().to_string(),
        job.ply.display().to_string(),
    ];
    let request = RunRequest {
        binary: job.binary.clone(),
        args,
        cwd: job.output_dir.clone(),
        deadline: std::time::Duration::from_mins(15),
        cancel: Some(job.output_dir.join("cancel")),
    };
    let rendered = run_process(&request, cancel)?;
    if !rendered.ok() {
        return Err(SplatError::Process(format!(
            "vkgs exit {:?}: {}",
            rendered.status,
            crate::recipe::tail(&rendered.stderr, 8)
        )));
    }
    let records = check_frames(job, &frames)?;
    let (_webp, webp_bytes, packed_argv) = pack_webp(job, cancel)?;
    let vkgs_pin = crate::sidecar_pin::pin_or(
        "vkgs",
        &job.binary,
        rendered.stdout.lines().next().unwrap_or_default(),
        SplatError::Unavailable,
        |reason| SplatError::Process(format!("floating pin: {reason}")),
        SplatError::Io,
    )?;
    let mut manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "input": {
            "ply": job.ply.file_name().and_then(|n| n.to_str()).unwrap_or_default(),
            "sha256": sha256_hex(&std::fs::read(&job.ply).map_err(|e| SplatError::Io(e.to_string()))?),
        },
        "tool": {
            "binary": job.binary.display().to_string(),
            "version": rendered.stdout.lines().next().unwrap_or_default(),
            "binary_sha256": vkgs_pin.binary_sha256,
            "determinism_class": vkgs_pin.determinism_class,
            "license": VKGS_LICENSE,
            "argv": rendered.argv,
        },
        "pack": {
            "binary": job.ffmpeg.display().to_string(),
            "license": FFMPEG_LICENSE,
            "argv": packed_argv,
        },
        "frames": records,
        "turntable": {
            "name": "output_turntable.webp",
            "sha256": sha256_hex(&webp_bytes),
            "bytes": webp_bytes.len(),
        },
        "progress": { "frames": frames.len(), "total": frames.len() },
    });
    // The pack step reuses the shared FFmpeg sidecar pin (`external_edit`
    // records it for concat renders); record it here whenever the packer
    // proves an immutable version, without making FFmpeg a CI dependency.
    pin_pack_step(&mut manifest, &job.ffmpeg);
    let path = job.output_dir.join("manifest.json");
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(&manifest).expect("manifest serializes"),
    )
    .map_err(|e| SplatError::Io(e.to_string()))?;
    Ok(manifest)
}

/// Encode the rendered frames into the turntable WebP under the supervisor
/// and verify the container header.
fn pack_webp(
    job: &SplatJob,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(PathBuf, Vec<u8>, Vec<String>), SplatError> {
    let webp = job.output_dir.join("output_turntable.webp");
    let pack_args = vec![
        "-y".to_owned(),
        "-framerate".to_owned(),
        FPS.to_string(),
        "-i".to_owned(),
        job.output_dir.join("frame_%03d.png").display().to_string(),
        "-c:v".to_owned(),
        "libwebp".to_owned(),
        webp.display().to_string(),
    ];
    let packed = run_process(
        &RunRequest {
            binary: job.ffmpeg.clone(),
            args: pack_args,
            cwd: job.output_dir.clone(),
            deadline: std::time::Duration::from_secs(120),
            cancel: None,
        },
        cancel,
    )?;
    if !packed.ok() {
        return Err(SplatError::Process(format!(
            "ffmpeg: {}",
            packed.status.unwrap_or(-1)
        )));
    }
    let webp_bytes = std::fs::read(&webp).map_err(|e| SplatError::Io(e.to_string()))?;
    if webp_bytes.len() < 12 || &webp_bytes[..4] != b"RIFF" || &webp_bytes[8..12] != b"WEBP" {
        return Err(SplatError::Frames("output_turntable.webp".to_owned()));
    }
    Ok((webp, webp_bytes, packed.argv))
}

/// Pin the `FFmpeg` pack step into the manifest whenever the packer proves an
/// immutable version (exact version + binary SHA-256, class `contract`).
/// Best effort by design: `FFmpeg` stays a runtime dependency, never a CI one.
fn pin_pack_step(manifest: &mut Value, ffmpeg: &Path) {
    let Ok(version) = crate::probe_version(ffmpeg, std::time::Duration::from_secs(15)) else {
        return;
    };
    let Ok(pin) = crate::sidecar_pin::pin_or(
        "ffmpeg",
        ffmpeg,
        version.trim(),
        |reason| reason,
        |reason| reason,
        |reason| reason,
    ) else {
        return;
    };
    if let Some(pack) = manifest.get_mut("pack").and_then(Value::as_object_mut) {
        pack.insert("version".into(), version.trim().into());
        pack.insert("binary_sha256".into(), pin.binary_sha256.into());
        pack.insert("determinism_class".into(), pin.determinism_class.into());
    }
}

/// Check count, PNG header, exact dimensions and per-frame digest.
fn check_frames(job: &SplatJob, frames: &[PathBuf]) -> Result<Vec<FrameRecord>, SplatError> {
    if frames.len() != job.views as usize {
        return Err(SplatError::Frames("count".to_owned()));
    }
    frames
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let bytes = std::fs::read(path).map_err(|e| SplatError::Io(e.to_string()))?;
            if crate::recipe::png_dimensions(&bytes) != Some((job.width, job.height)) {
                return Err(SplatError::Frames(format!("frame {index} dimensions")));
            }
            Ok(FrameRecord {
                name: path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default()
                    .to_owned(),
                width: job.width,
                height: job.height,
                sha256: sha256_hex(&bytes),
            })
        })
        .collect()
}

#[cfg(test)]
#[path = "splat_turntable/tests.rs"]
mod tests;
