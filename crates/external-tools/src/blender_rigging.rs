//! Blender rigging and skinning jobs (`FEAT-blender-rigging`).
//!
//! OSS-first: Rigify metarig generation, Blender's built-in automatic weights
//! (`parent_set(type='ARMATURE_AUTO')`) and high→low weight transfer
//! (`data_transfer(data_type='VGROUP_WEIGHTS')`). Rigify is opt-in and probed
//! by the existing add-on probe before any paid face/retargeting tool is
//! considered. The report is structural (bone names/count, unweighted
//! vertices, preserved weight groups), never a raw-float equality claim.
//! Automatic rigs are always labelled base meshes: hand-tweaking is owed.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use crate::recipe::{RecipeFiles, sha256_hex, write_recipe};

/// The embedded headless recipe.
pub const RECIPE: &str = include_str!("blender_rigging.py");
/// Recipe version recorded in every manifest.
pub const RECIPE_VERSION: &str = "1";
/// Rigging sidecar schema.
pub const REPORT_SCHEMA: &str = "blender-rigging/v1";
/// Maximum staged source bytes per job.
pub const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
/// Maximum bones/weight groups in one report.
pub const MAX_BONES: usize = 512;

/// One closed rigging stage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RigStage {
    /// Generate a Rigify metarig (requires the probed Rigify add-on).
    Metarig,
    /// Bind the mesh to the armature with automatic weights.
    AutoWeights,
    /// Transfer vertex groups from a staged high-poly source.
    TransferWeights {
        /// Artifact-store id of the high-poly source mesh.
        source_id: String,
        /// Staged path of that mesh.
        source: PathBuf,
    },
}

/// A rigging job. Mesh paths are operator/artifact-store paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RigJob {
    /// Staged mesh to rig.
    pub mesh: PathBuf,
    /// Where the report and exported rig land.
    pub output_dir: PathBuf,
    /// Ordered stages.
    pub stages: Vec<RigStage>,
    /// Whether Rigify is enabled by a passing add-on probe.
    pub rigify: bool,
    /// Headless Blender binary.
    pub binary: PathBuf,
    /// Derived seed for deterministic naming.
    pub seed: u64,
}

/// One structural rigging finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigReport {
    /// Schema identifier.
    pub schema: String,
    /// Recipe version.
    pub recipe_version: String,
    /// Tool version Blender reported.
    pub tool_version: String,
    /// Bone names in stable order.
    pub bones: Vec<String>,
    /// Vertex groups that kept weights.
    pub weight_groups: Vec<String>,
    /// Vertices with no weight group.
    pub unweighted_vertices: usize,
    /// Non-fatal notes, including the mandatory base-rig warning.
    pub warnings: Vec<String>,
    /// Artifact name of the exported rig.
    pub output_rig: String,
}

/// A named rigging failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RigError {
    /// The binary is absent.
    Unavailable(String),
    /// The job is out of bounds or malformed.
    Job(String),
    /// The recipe failed with its own message.
    Recipe(String),
    /// The report failed a structural check.
    Report(String),
    /// A file operation failed.
    Io(String),
}

impl fmt::Display for RigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "external tool {name} unavailable: not installed"),
            Self::Job(reason) => write!(f, "rig job invalid: {reason}"),
            Self::Recipe(reason) => write!(f, "rig recipe failed: {reason}"),
            Self::Report(reason) => write!(f, "rig report invalid: {reason}"),
            Self::Io(reason) => write!(f, "rig io error: {reason}"),
        }
    }
}

impl std::error::Error for RigError {}

/// Reject empty stage lists, unstaged inputs and oversized artifacts before
/// a process starts. Rigify must be probed to be used.
pub fn check_job(job: &RigJob) -> Result<(), RigError> {
    if job.stages.is_empty() || job.stages.len() > 3 {
        return Err(RigError::Job("stages".to_owned()));
    }
    if !job.mesh.is_file() {
        return Err(RigError::Io(job.mesh.display().to_string()));
    }
    if usize::try_from(
        std::fs::metadata(&job.mesh)
            .map_err(|e| RigError::Io(e.to_string()))?
            .len(),
    )
    .unwrap_or(usize::MAX)
        > MAX_INPUT_BYTES
    {
        return Err(RigError::Job("input bytes".to_owned()));
    }
    for stage in &job.stages {
        if let RigStage::TransferWeights { source, .. } = stage
            && !source.is_file()
        {
            return Err(RigError::Job(source.display().to_string()));
        }
        if matches!(stage, RigStage::Metarig) && !job.rigify {
            return Err(RigError::Job("rigify addon not probed".to_owned()));
        }
    }
    Ok(())
}

/// Validate a recipe report: closed schema, nonempty bones/groups, zero
/// unweighted vertices and the mandatory base-rig warning.
pub fn check_report(report: &RigReport) -> Result<(), RigError> {
    if report.schema != REPORT_SCHEMA || report.recipe_version != RECIPE_VERSION {
        return Err(RigError::Report("schema".to_owned()));
    }
    if report.bones.is_empty()
        || report.bones.len() > MAX_BONES
        || report.weight_groups.is_empty()
        || report.unweighted_vertices != 0
    {
        return Err(RigError::Report("bones or weights".to_owned()));
    }
    if !report
        .warnings
        .iter()
        .any(|warning| warning.contains("base mesh"))
    {
        return Err(RigError::Report("base-rig warning".to_owned()));
    }
    let name = report.output_rig.as_str();
    let plain = std::path::Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        == Some(name);
    if name.is_empty() || name == "." || name == ".." || !plain {
        return Err(RigError::Report("output_rig".to_owned()));
    }
    Ok(())
}

/// Write the recipe inputs and return the exact files handed to Blender.
pub fn prepare(job: &RigJob) -> Result<RecipeFiles, RigError> {
    std::fs::create_dir_all(&job.output_dir).map_err(|e| RigError::Io(e.to_string()))?;
    let job_value = serde_json::json!({
        "mesh": job.mesh,
        "stages": job.stages,
        "rigify": job.rigify,
        "seed": job.seed,
        "recipe_version": RECIPE_VERSION,
        "output_dir": job.output_dir,
    });
    write_recipe(
        &job.output_dir,
        Some(("blender_rigging.py", RECIPE)),
        |_| {
            serde_json::to_vec(&job_value)
                .map_err(|e| crate::recipe::RecipeError::InvalidJob(e.to_string()))
        },
    )
    .map_err(|e| RigError::Recipe(e.to_string()))
}

/// Run the stages, verify the report and publish a hashed manifest.
pub fn run(job: &RigJob, cancel: &AtomicBool) -> Result<serde_json::Value, RigError> {
    check_job(job)?;
    let files = prepare(job)?;
    let mut args = vec![
        "--background".to_owned(),
        "--factory-startup".to_owned(),
        "-noaudio".to_owned(),
        "--python".to_owned(),
        files
            .script
            .clone()
            .expect("recipe path")
            .display()
            .to_string(),
        "--python-exit-code".to_owned(),
        "1".to_owned(),
    ];
    args.extend(crate::recipe::recipe_tail(&files));
    let executed = run_process(
        &RunRequest {
            binary: job.binary.clone(),
            args,
            cwd: job.output_dir.clone(),
            deadline: std::time::Duration::from_mins(10),
            cancel: Some(files.cancel.clone()),
        },
        cancel,
    )
    .map_err(|error| match error {
        ProcessError::Unavailable(name) => RigError::Unavailable(name),
        ProcessError::Spawn(reason) | ProcessError::Io(reason) => RigError::Recipe(reason),
    })?;
    if !executed.ok() {
        return Err(RigError::Recipe(format!(
            "exit {:?}: {}",
            executed.status,
            crate::recipe::tail(&executed.stderr, 8)
        )));
    }
    let bytes = std::fs::read(&files.result).map_err(|e| RigError::Io(e.to_string()))?;
    let report: RigReport =
        serde_json::from_slice(&bytes).map_err(|e| RigError::Report(e.to_string()))?;
    check_report(&report)?;
    let rig_path = job.output_dir.join(&report.output_rig);
    let rig_bytes = std::fs::read(&rig_path).map_err(|e| RigError::Io(e.to_string()))?;
    let pin = crate::sidecar_pin::pin_or(
        "blender",
        &job.binary,
        &report.tool_version,
        RigError::Unavailable,
        |reason| RigError::Recipe(format!("floating pin: {reason}")),
        RigError::Io,
    )?;
    let manifest = serde_json::json!({
        "schema": REPORT_SCHEMA,
        "recipe_version": RECIPE_VERSION,
        "recipe_sha256": sha256_hex(RECIPE.as_bytes()),
        "tool": {
            "binary": job.binary.display().to_string(),
            "version": report.tool_version,
            "binary_sha256": pin.binary_sha256,
            "determinism_class": pin.determinism_class,
            "license": "Blender GPL-3.0-or-later; Rigify bundled GPL; subprocess only, never linked",
            "argv": executed.argv,
        },
        "stages": job.stages,
        "report": report,
        "artifacts": [{
            "name": report.output_rig,
            "bytes": rig_bytes.len(),
            "sha256": sha256_hex(&rig_bytes),
        }],
        "base_rig_only": true,
    });
    std::fs::write(
        job.output_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).expect("manifest serializes"),
    )
    .map_err(|e| RigError::Io(e.to_string()))?;
    Ok(manifest)
}

#[cfg(test)]
#[path = "blender_rigging/tests.rs"]
mod tests;
