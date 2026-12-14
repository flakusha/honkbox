//! Export-bundle validation gate (`TASK-model-bundle-validation`).
//!
//! A bundle is a directory with a hashed `manifest.json` and a GLB. It is
//! marked ready only after a structural GLB check and an external
//! `gltf-transform` inspect/validate run. The extension allowlist starts from
//! Bevy's baseline; Draco, meshopt and splat payloads are rejected unless the
//! caller explicitly allowlists them. The manifest stays the single source of
//! truth for names and digests; nothing is added to `Cargo.toml`.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use crate::recipe::sha256_hex;

/// Sidecar schema written for a validated bundle.
pub const VALIDATION_SCHEMA: &str = "model-bundle-validation/v1";
/// Upstream `gltf-transform` license (recorded, never linked).
pub const VALIDATOR_LICENSE: &str = "MIT (gltf-transform; verify local install)";
/// Baseline extensions accepted for the Bevy target.
pub const BEVY_BASELINE: [&str; 10] = [
    "KHR_texture_transform",
    "KHR_materials_unlit",
    "KHR_materials_emissive_strength",
    "KHR_materials_specular",
    "KHR_materials_ior",
    "KHR_materials_volume",
    "KHR_materials_transmission",
    "KHR_materials_clearcoat",
    "KHR_materials_sheen",
    "EXT_mesh_gpu_instancing",
];
/// Extensions that are never accepted implicitly.
pub const DENIED_BY_DEFAULT: [&str; 3] = [
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_gaussian_splatting",
];

/// One file in the bundle manifest.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BundleFile {
    /// Safe bundle-relative name.
    pub name: String,
    /// Exact byte length.
    pub bytes: usize,
    /// Lowercase hex sha256 of the bytes.
    pub sha256: String,
    /// Semantic role (`glb`, `texture`, `report`, ...).
    pub role: String,
}

/// The hashed bundle manifest.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BundleManifest {
    /// Manifest schema, `bundle/v1`.
    pub schema: String,
    /// Files whose digests are the source of truth.
    pub files: Vec<BundleFile>,
}

/// Validation request. The validator binary is operator-supplied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationJob {
    /// Directory holding the manifest and the GLB.
    pub bundle_dir: PathBuf,
    /// `gltf-transform` binary.
    pub validator: PathBuf,
    /// Baseline extensions, extendable by the caller.
    pub allowlist: Vec<String>,
    /// Bundle-relative GLB name (defaults to `output.glb`).
    pub glb: String,
}

/// A named validation rejection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    /// The validator binary could not be found.
    Unavailable(String),
    /// The bundle shape or a digest is wrong.
    Bundle(String),
    /// A GLB extension is outside the allowlist.
    Extension(String),
    /// The external validator failed with its own message.
    Validator(String),
    /// A file operation failed.
    Io(String),
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => {
                write!(f, "external tool {name} unavailable: not installed")
            }
            Self::Bundle(reason) => write!(f, "bundle_invalid: {reason}"),
            Self::Extension(name) => write!(f, "extension_not_allowlisted: {name}"),
            Self::Validator(reason) => write!(f, "validator_failed: {reason}"),
            Self::Io(reason) => write!(f, "bundle io error: {reason}"),
        }
    }
}

impl std::error::Error for ValidationError {}

impl From<ProcessError> for ValidationError {
    fn from(error: ProcessError) -> Self {
        match error {
            ProcessError::Unavailable(name) => Self::Unavailable(name),
            ProcessError::Spawn(reason) | ProcessError::Io(reason) => Self::Validator(reason),
        }
    }
}

/// The default Bevy allowlist, extendable by the caller.
#[must_use]
pub fn bevy_allowlist() -> Vec<String> {
    BEVY_BASELINE
        .iter()
        .map(|name| (*name).to_owned())
        .collect()
}

/// Read the manifest and re-hash every named file from disk.
pub fn check_manifest(job: &ValidationJob) -> Result<BundleManifest, ValidationError> {
    let bytes = std::fs::read(job.bundle_dir.join("manifest.json"))
        .map_err(|e| ValidationError::Io(e.to_string()))?;
    if bytes.len() > 1024 * 1024 {
        return Err(ValidationError::Bundle("manifest too large".to_owned()));
    }
    let manifest: BundleManifest = serde_json::from_slice(&bytes)
        .map_err(|e| ValidationError::Bundle(format!("manifest: {e}")))?;
    if manifest.schema != "bundle/v1" || manifest.files.is_empty() {
        return Err(ValidationError::Bundle("manifest schema".to_owned()));
    }
    let mut seen = Vec::new();
    for file in &manifest.files {
        let path = Path::new(&file.name);
        if path.file_name().and_then(|n| n.to_str()) != Some(file.name.as_str())
            || file.name.contains("..")
            || file.sha256.len() != 64
            || seen.contains(&file.name)
        {
            return Err(ValidationError::Bundle(file.name.clone()));
        }
        let content = std::fs::read(job.bundle_dir.join(&file.name))
            .map_err(|e| ValidationError::Io(e.to_string()))?;
        if content.len() != file.bytes || sha256_hex(&content) != file.sha256 {
            return Err(ValidationError::Bundle(file.name.clone()));
        }
        seen.push(file.name.clone());
    }
    if !seen.contains(&job.glb) {
        return Err(ValidationError::Bundle(job.glb.clone()));
    }
    Ok(manifest)
}

/// Parse the GLB header and its JSON chunk, returning declared extensions.
pub fn glb_extensions(job: &ValidationJob) -> Result<Vec<String>, ValidationError> {
    let bytes = std::fs::read(job.bundle_dir.join(&job.glb))
        .map_err(|e| ValidationError::Io(e.to_string()))?;
    if bytes.len() < 20 || &bytes[..4] != b"glTF" {
        return Err(ValidationError::Bundle("glb magic".to_owned()));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let json_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if version != 2 || total_len != bytes.len() || json_len == 0 || bytes.len() < 20 + json_len {
        return Err(ValidationError::Bundle("glb header".to_owned()));
    }
    if &bytes[16..20] != b"JSON" {
        return Err(ValidationError::Bundle("glb json chunk".to_owned()));
    }
    let value: Value = serde_json::from_slice(&bytes[20..20 + json_len])
        .map_err(|e| ValidationError::Bundle(format!("glb json: {e}")))?;
    let mut extensions = Vec::new();
    for key in ["extensionsUsed", "extensionsRequired"] {
        if let Some(names) = value.get(key).and_then(Value::as_array) {
            for name in names.iter().filter_map(Value::as_str) {
                if !extensions.iter().any(|known: &String| known == name) {
                    extensions.push(name.to_owned());
                }
            }
        }
    }
    Ok(extensions)
}

/// Reject extensions outside the allowlist; default-denied ones always need
/// an explicit caller opt-in.
pub fn check_extensions(job: &ValidationJob, found: &[String]) -> Result<(), ValidationError> {
    for name in found {
        let explicit = job.allowlist.iter().any(|allowed| allowed == name);
        let baseline = BEVY_BASELINE.contains(&name.as_str());
        let denied = DENIED_BY_DEFAULT.contains(&name.as_str());
        if denied && !explicit {
            return Err(ValidationError::Extension(name.clone()));
        }
        if !baseline && !explicit {
            return Err(ValidationError::Extension(name.clone()));
        }
    }
    Ok(())
}

/// Run inspect + validate, verify the manifest and extensions, then write
/// `validation.json`. The bundle is ready only when this returns `Ok`.
pub fn validate(job: &ValidationJob, cancel: &AtomicBool) -> Result<Value, ValidationError> {
    if !crate::external_process::binary_available(&job.validator) {
        return Err(ValidationError::Unavailable(
            job.validator.display().to_string(),
        ));
    }
    let manifest = check_manifest(job)?;
    let extensions = glb_extensions(job)?;
    check_extensions(job, &extensions)?;
    let glb = job.bundle_dir.join(&job.glb);
    let deadline = std::time::Duration::from_mins(5);
    let version = run_process(
        &RunRequest {
            binary: job.validator.clone(),
            args: vec!["--version".to_owned()],
            cwd: job.bundle_dir.clone(),
            deadline,
            cancel: None,
        },
        cancel,
    )?;
    if !version.ok() {
        return Err(ValidationError::Validator("version probe".to_owned()));
    }
    let pin = crate::sidecar_pin::pin_or(
        "gltf-transform",
        &job.validator,
        version.stdout.trim(),
        ValidationError::Unavailable,
        |reason| ValidationError::Validator(format!("floating validator pin: {reason}")),
        ValidationError::Io,
    )?;
    let mut commands = Vec::new();
    for (subcommand, args) in [
        ("inspect", vec!["--format".to_owned(), "json".to_owned()]),
        ("validate", vec!["--format".to_owned(), "json".to_owned()]),
    ] {
        let mut request_args = vec![subcommand.to_owned(), glb.display().to_string()];
        request_args.extend(args);
        let result = run_process(
            &RunRequest {
                binary: job.validator.clone(),
                args: request_args,
                cwd: job.bundle_dir.clone(),
                deadline,
                cancel: Some(job.bundle_dir.join("cancel")),
            },
            cancel,
        )?;
        if !result.ok() {
            return Err(ValidationError::Validator(format!(
                "{subcommand}: {}",
                crate::recipe::tail(&result.stderr, 8)
            )));
        }
        commands.push(json!({
            "subcommand": subcommand,
            "argv": result.argv,
            "status": result.status,
            "stdout": crate::recipe::tail(&result.stdout, 40),
        }));
    }
    let sidecar = json!({
        "schema": VALIDATION_SCHEMA,
        "bundle_manifest_sha256": sha256_hex(
            &std::fs::read(job.bundle_dir.join("manifest.json"))
                .map_err(|e| ValidationError::Io(e.to_string()))?
        ),
        "glb": job.glb,
        "manifest_files": manifest.files.len(),
        "extensions": extensions,
        "allowlist": job.allowlist,
        "validator": {
            "binary": job.validator.display().to_string(),
            "version": version.stdout.trim(),
            "binary_sha256": pin.binary_sha256,
            "determinism_class": pin.determinism_class,
            "license": VALIDATOR_LICENSE,
            "commands": commands,
        },
        "ready": true,
    });
    std::fs::write(
        job.bundle_dir.join("validation.json"),
        serde_json::to_vec_pretty(&sidecar).expect("sidecar serializes"),
    )
    .map_err(|e| ValidationError::Io(e.to_string()))?;
    Ok(sidecar)
}

#[cfg(test)]
#[path = "model_bundle/tests.rs"]
mod tests;
