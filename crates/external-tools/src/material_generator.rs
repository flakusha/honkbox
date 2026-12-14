//! External PBR material-generator spike (`TASK-material-generator-spike`).
//!
//! One operator-installed Material Maker CLI is probed for a version, then
//! driven through the shared process supervisor to export a PBR map set from
//! a staged graph file. The map set is written into a per-job *staging*
//! directory, screened structurally (every required role present, every map
//! a decodable PNG, all maps the same dimensions), and only then published
//! next to the sidecar. A failed or timed-out run removes staging and
//! reports a named error, so no partial map set is advertised. Cancel
//! kills the process group like the deadline does (SIGTERM grace, then
//! SIGKILL): the supervisor also writes a `material.cancel` marker into
//! staging, but Material Maker does not read it — the kill is what stops
//! a cancelled export, well before the job deadline. No orphan survives
//! past the kill grace.
//! Nothing is linked: the argv is fixed by this module, the binary is the
//! probed operator binary, and no shell string reaches the command line.
//!
//! Structural validity only; no byte-equality claim is made.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use serde::Serialize;

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use crate::recipe::tail as stderr_tail;
use crate::recipe::{png_dimensions, sha256_hex};
use crate::texture_postprocess::MapRole;
// ponytail: capability claim lives solely in lib probe_materialmaker; no duplicate probe here.

/// Sidecar schema.
pub const MATERIAL_GENERATOR_SCHEMA: &str = "material-generator/v1";
/// Default binary looked up on `PATH` (the operator may configure another).
pub const DEFAULT_BINARY: &str = "materialmaker";
/// Largest accepted graph file, in bytes.
pub const MAX_GRAPH_BYTES: u64 = 64 * 1024 * 1024;
/// Largest accepted generated map, in bytes.
pub const MAX_MAP_BYTES: u64 = 64 * 1024 * 1024;
/// The canonical complete PBR set this spike requires.
pub const REQUIRED_ROLES: [MapRole; 5] = [
    MapRole::Albedo,
    MapRole::Normal,
    MapRole::Rough,
    MapRole::Metal,
    MapRole::Ao,
];
/// Directory the maps are generated into before they are published.
pub const STAGING_NAME: &str = "staging";
/// Sidecar file name inside the published job directory.
pub const SIDECAR_NAME: &str = "material.sidecar.json";
/// License note. The binary is operator-installed; honkbox never links it.
pub const LICENSE_NOTE: &str = "Material Maker CLI, operator-installed (never \
linked); MIT upstream, verify the local build";

/// A probed binary, before any job runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MaterialGeneratorStatus {
    /// Binary path as configured by the operator.
    pub binary: PathBuf,
    /// Version string the binary printed.
    pub version: String,
    /// License note.
    pub license: &'static str,
}

/// One bounded export request. The graph is staged by the caller; the maps
/// are generated into a staging directory inside `output_dir` and published
/// only after validation, so a failed run leaves `output_dir` untouched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialJob {
    /// Staged graph file the CLI exports from.
    pub graph: PathBuf,
    /// Per-job directory that receives the published maps and the sidecar.
    pub output_dir: PathBuf,
    /// Seed recorded in the sidecar and handed to the CLI verbatim.
    pub seed: u64,
    /// Wall-clock deadline for the supervised process.
    pub deadline: Duration,
}

impl MaterialJob {
    /// The staging directory the maps are generated into.
    #[must_use]
    pub fn staging(&self) -> PathBuf {
        self.output_dir.join(STAGING_NAME)
    }

    /// The published sidecar path.
    #[must_use]
    pub fn sidecar(&self) -> PathBuf {
        self.output_dir.join(SIDECAR_NAME)
    }
}

/// A named failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaterialGeneratorError {
    /// The named binary is not installed.
    Unavailable(String),
    /// Bounds or staged inputs are invalid.
    Job(String),
    /// A supervised process failed (deadline or cancel kill — see module doc).
    Process(String),
    /// Output verification failed (incomplete set, bad PNG, dimensions).
    Output(String),
    /// A file operation failed.
    Io(String),
}

impl fmt::Display for MaterialGeneratorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "external tool {name} unavailable: not installed"),
            Self::Job(reason) => write!(f, "material job invalid: {reason}"),
            Self::Process(reason) => write!(f, "material process failed: {reason}"),
            Self::Output(reason) => write!(f, "material output invalid: {reason}"),
            Self::Io(reason) => write!(f, "material io error: {reason}"),
        }
    }
}

impl std::error::Error for MaterialGeneratorError {}

fn map_process(error: ProcessError) -> MaterialGeneratorError {
    match error {
        ProcessError::Unavailable(name) => MaterialGeneratorError::Unavailable(name),
        ProcessError::Spawn(reason) | ProcessError::Io(reason) => {
            MaterialGeneratorError::Process(reason)
        }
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
/// a binary whose probe output does not name Material Maker is unavailable.
/// Version-only sanity for `run()`; the `MaterialMakerExport` capability claim
/// lives solely in lib `probe_materialmaker`.
pub fn probe(binary: &Path) -> Result<MaterialGeneratorStatus, MaterialGeneratorError> {
    if !crate::external_process::binary_available(binary) {
        return Err(MaterialGeneratorError::Unavailable(
            binary.display().to_string(),
        ));
    }
    let result = run_process(
        &RunRequest {
            binary: binary.to_path_buf(),
            args: vec!["--version".to_owned()],
            cwd: probe_cwd(binary),
            deadline: Duration::from_secs(15),
            cancel: None,
        },
        &AtomicBool::new(false),
    )
    .map_err(map_process)?;
    if !result.ok() {
        return Err(MaterialGeneratorError::Unavailable(
            binary.display().to_string(),
        ));
    }
    let version = result
        .stdout
        .lines()
        .find(|line| line.contains("Material Maker"))
        .map_or_else(|| result.stdout.trim().to_owned(), str::to_owned);
    if !version.contains("Material Maker") {
        return Err(MaterialGeneratorError::Unavailable(format!(
            "{}: no Material Maker version in probe output",
            binary.display()
        )));
    }
    Ok(MaterialGeneratorStatus {
        binary: binary.to_path_buf(),
        version,
        license: LICENSE_NOTE,
    })
}

/// Validate bounds and the staged graph before a process starts.
pub fn check_job(job: &MaterialJob) -> Result<(), MaterialGeneratorError> {
    let meta = std::fs::metadata(&job.graph)
        .map_err(|_| MaterialGeneratorError::Job("graph missing".to_owned()))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(MaterialGeneratorError::Job("graph empty".to_owned()));
    }
    if meta.len() > MAX_GRAPH_BYTES {
        return Err(MaterialGeneratorError::Job(format!(
            "graph is {} bytes; maximum is {MAX_GRAPH_BYTES}",
            meta.len()
        )));
    }
    if job.output_dir == job.staging() {
        return Err(MaterialGeneratorError::Job(
            "output dir is the staging dir".to_owned(),
        ));
    }
    Ok(())
}

/// The exact argv handed to the Material Maker binary. Every element is
/// built here from the typed request: no shell, no caller-chosen string.
#[must_use]
pub fn argv(job: &MaterialJob) -> Vec<String> {
    vec![
        "--export-material".to_owned(),
        "--seed".to_owned(),
        job.seed.to_string(),
        "--output".to_owned(),
        job.staging().display().to_string(),
        job.graph.display().to_string(),
    ]
}

/// Remove the staging directory, ignoring a missing one.
fn discard_staging(job: &MaterialJob) {
    let _ = std::fs::remove_dir_all(job.staging());
}

/// A validated staged map set: dimensions plus the per-role SHA-256 digests.
type StagedMaps = (u32, u32, Vec<(MapRole, String)>);

/// Validate the generated staging directory: every required role present as
/// a decodable PNG, all maps the same dimensions, none over the byte cap.
/// Returns `(width, height, per-role digests)` on success.
fn validate_staging(job: &MaterialJob) -> Result<StagedMaps, MaterialGeneratorError> {
    let mut dimensions: Option<(u32, u32)> = None;
    let mut digests = Vec::with_capacity(REQUIRED_ROLES.len());
    for role in REQUIRED_ROLES {
        let path = job.staging().join(format!("{}.png", role.as_str()));
        let meta = std::fs::metadata(&path).map_err(|_| {
            MaterialGeneratorError::Output(format!("incomplete map set: {} missing", role.as_str()))
        })?;
        if meta.len() > MAX_MAP_BYTES {
            return Err(MaterialGeneratorError::Output(format!(
                "{} map over the byte cap",
                role.as_str()
            )));
        }
        let bytes = std::fs::read(&path).map_err(|_| {
            MaterialGeneratorError::Output(format!("incomplete map set: {} missing", role.as_str()))
        })?;
        let (width, height) = png_dimensions(&bytes).ok_or_else(|| {
            MaterialGeneratorError::Output(format!("{} map is not a PNG", role.as_str()))
        })?;
        match dimensions {
            None => dimensions = Some((width, height)),
            Some((first_w, first_h)) if (first_w, first_h) != (width, height) => {
                return Err(MaterialGeneratorError::Output(format!(
                    "{} map is {width}x{height} but albedo is {first_w}x{first_h}",
                    role.as_str()
                )));
            }
            Some(_) => {}
        }
        digests.push((role, sha256_hex(&bytes)));
    }
    let (width, height) = dimensions.unwrap_or_default();
    Ok((width, height, digests))
}

/// Probe, run under the supervisor, validate the staged map set, publish it
/// and write a sidecar recording the binary, version, license, argv, seed,
/// input SHA-256 and per-map SHA-256. On any failure the staging directory
/// is removed and the published directory stays untouched: an error is
/// never advertised as a complete set.
pub fn run(
    binary: &Path,
    job: &MaterialJob,
    cancel: &AtomicBool,
) -> Result<serde_json::Value, MaterialGeneratorError> {
    check_job(job)?;
    let status = probe(binary)?;
    let input = std::fs::read(&job.graph).map_err(|e| MaterialGeneratorError::Io(e.to_string()))?;
    std::fs::create_dir_all(job.staging())
        .map_err(|e| MaterialGeneratorError::Io(e.to_string()))?;
    let result = run_process(
        &RunRequest {
            binary: binary.to_path_buf(),
            args: argv(job),
            cwd: job.staging(),
            deadline: job.deadline,
            cancel: Some(job.staging().join("material.cancel")),
        },
        cancel,
    )
    .map_err(|error| {
        discard_staging(job);
        map_process(error)
    })?;
    if !result.ok() {
        discard_staging(job);
        return Err(MaterialGeneratorError::Process(format!(
            "exit {:?}: {}",
            result.status,
            stderr_tail(&result.stderr, 8)
        )));
    }
    let (width, height, digests) = match validate_staging(job) {
        Ok(valid) => valid,
        Err(error) => {
            discard_staging(job);
            return Err(error);
        }
    };
    let mut maps = Vec::with_capacity(digests.len());
    // Track this run's published paths so a late failure can roll them back.
    // Rename onto an existing file replaces it on unix; rollback removes the
    // published name but cannot restore overwritten bytes.
    let mut published_paths: Vec<PathBuf> = Vec::with_capacity(digests.len());
    for (role, digest) in digests {
        let staged = job.staging().join(format!("{}.png", role.as_str()));
        let published = job.output_dir.join(format!("{}.png", role.as_str()));
        if let Err(e) = std::fs::rename(&staged, &published) {
            for path in &published_paths {
                let _ = std::fs::remove_file(path);
            }
            discard_staging(job);
            return Err(MaterialGeneratorError::Io(e.to_string()));
        }
        published_paths.push(published.clone());
        maps.push(serde_json::json!({
            "role": role.as_str(),
            "path": published.display().to_string(),
            "width": width,
            "height": height,
            "sha256": digest,
        }));
    }
    discard_staging(job);
    let pin = crate::sidecar_pin::pin_or(
        "material-maker",
        &status.binary,
        &status.version,
        MaterialGeneratorError::Unavailable,
        |reason| MaterialGeneratorError::Process(format!("floating pin: {reason}")),
        MaterialGeneratorError::Io,
    )?;
    let manifest = serde_json::json!({
        "schema": MATERIAL_GENERATOR_SCHEMA,
        "tool": {
            "binary": status.binary.display().to_string(),
            "version": status.version,
            "binary_sha256": pin.binary_sha256,
            "determinism_class": pin.determinism_class,
            "license": status.license,
            "argv": result.argv,
        },
        "request": { "seed": job.seed },
        "input": {
            "path": job.graph.display().to_string(),
            "sha256": sha256_hex(&input),
        },
        "maps": maps,
        "dimensions": { "width": width, "height": height },
        "verdict": "complete",
        "byte_equality_claim": false,
    });
    if let Err(e) = std::fs::write(
        job.sidecar(),
        serde_json::to_vec_pretty(&manifest).expect("sidecar serializes"),
    ) {
        for path in &published_paths {
            let _ = std::fs::remove_file(path);
        }
        discard_staging(job);
        return Err(MaterialGeneratorError::Io(e.to_string()));
    }
    Ok(manifest)
}

#[cfg(test)]
#[path = "material_generator/tests.rs"]
mod tests;
