//! `PolyHaven` CC0 texture/HDRI seed library (`FEAT-polyhaven-cc0-seed-library`).
//!
//! A seed is an explicit, caller-pinned URL + sha256 pair. Honkbox never
//! discovers downloads itself, never ships assets and never gates licenses in
//! app scope: the operator/company owns that decision. Fetching runs `curl`
//! as a supervised external process into a `.part` file; the bytes are
//! verified before promotion into `<data_dir>/models`/assets, and the
//! manifest records the source URL and the CC0-1.0 license claim.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use crate::recipe::sha256_hex;

/// Manifest schema written per promoted seed.
pub const SEED_SCHEMA: &str = "polyhaven-seed/v1";
/// License claimed by the `PolyHaven` catalog for its assets.
pub const ASSET_LICENSE: &str = "CC0-1.0";
/// `curl` license note (libcurl is MIT-like; the binary is operator-supplied).
pub const CURL_LICENSE: &str = "MIT-style libcurl license; verify the local curl build";
/// Largest single seed accepted (128 MiB).
pub const MAX_SEED_BYTES: usize = 128 * 1024 * 1024;
/// Hosts a seed URL may name. No arbitrary endpoints.
pub const ALLOWED_HOSTS: [&str; 4] = [
    "polyhaven.com",
    "www.polyhaven.com",
    "dl.polyhaven.org",
    "cdn.polyhaven.com",
];

/// Seed category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedKind {
    /// Base-colour/PBR texture pack.
    Texture,
    /// HDR environment image.
    Hdri,
}

impl SeedKind {
    /// Stable directory name under the assets root.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Texture => "textures",
            Self::Hdri => "hdris",
        }
    }
}

/// One curated, pinned seed entry. The digest is supplied by the catalog
/// owner; this crate never invents one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedEntry {
    /// Safe seed id (`[a-z0-9_-]`, 1..=64).
    pub id: String,
    /// Asset category.
    pub kind: SeedKind,
    /// HTTPS source URL, restricted to [`ALLOWED_HOSTS`].
    pub url: String,
    /// Lowercase hex sha256 of the expected bytes.
    pub sha256: String,
}

/// One fetch request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedFetch {
    /// The pinned seed.
    pub entry: SeedEntry,
    /// Assets root (`<data_dir>/models` or equivalent).
    pub assets_dir: PathBuf,
    /// Operator-supplied `curl` binary.
    pub curl: PathBuf,
}

/// A named fetch failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeedError {
    /// The named binary is not installed.
    Unavailable(String),
    /// The seed description is unsafe or malformed.
    Seed(String),
    /// The download failed or the process was killed.
    Fetch(String),
    /// The bytes do not match the pinned digest or bound.
    Digest(String),
    /// A file operation failed.
    Io(String),
}

impl fmt::Display for SeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "external tool {name} unavailable: not installed"),
            Self::Seed(reason) => write!(f, "seed invalid: {reason}"),
            Self::Fetch(reason) => write!(f, "seed fetch failed: {reason}"),
            Self::Digest(reason) => write!(f, "seed digest mismatch: {reason}"),
            Self::Io(reason) => write!(f, "seed io error: {reason}"),
        }
    }
}

impl std::error::Error for SeedError {}

/// Validate the id, URL and digest before any process starts.
pub fn check_entry(entry: &SeedEntry) -> Result<(), SeedError> {
    if entry.id.is_empty()
        || entry.id.len() > 64
        || !entry
            .id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
    {
        return Err(SeedError::Seed("id".to_owned()));
    }
    if entry.sha256.len() != 64
        || !entry
            .sha256
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(SeedError::Seed("sha256".to_owned()));
    }
    let url = entry
        .url
        .strip_prefix("https://")
        .ok_or_else(|| SeedError::Seed("https only".to_owned()))?;
    let host = url.split('/').next().unwrap_or_default();
    if !ALLOWED_HOSTS.contains(&host) {
        return Err(SeedError::Seed(host.to_owned()));
    }
    Ok(())
}

/// Download one pinned seed, verify it and write its source/license manifest.
pub fn fetch(request: &SeedFetch, cancel: &AtomicBool) -> Result<serde_json::Value, SeedError> {
    fetch_with_cap(request, cancel, MAX_SEED_BYTES)
}

fn fetch_with_cap(
    request: &SeedFetch,
    cancel: &AtomicBool,
    cap: usize,
) -> Result<serde_json::Value, SeedError> {
    check_entry(&request.entry)?;
    if !crate::external_process::binary_available(&request.curl) {
        return Err(SeedError::Unavailable(request.curl.display().to_string()));
    }
    let dir = request.assets_dir.join(request.entry.kind.as_str());
    std::fs::create_dir_all(&dir).map_err(|e| SeedError::Io(e.to_string()))?;
    let suffix = Path::new(&request.entry.url)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("bin");
    if suffix.len() > 8 || !suffix.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(SeedError::Seed("extension".to_owned()));
    }
    let final_name = format!("{}.{}", request.entry.id, suffix);
    let part = dir.join(format!("{final_name}.part"));
    let version = run_process(
        &RunRequest {
            binary: request.curl.clone(),
            args: vec!["--version".to_owned()],
            cwd: dir.clone(),
            deadline: std::time::Duration::from_secs(30),
            cancel: None,
        },
        cancel,
    )
    .map_err(map_process)?;
    if !version.ok() {
        return Err(SeedError::Fetch("version probe".to_owned()));
    }
    let args = vec![
        "--fail".to_owned(),
        "--location".to_owned(),
        "--silent".to_owned(),
        "--show-error".to_owned(),
        "--max-time".to_owned(),
        "300".to_owned(),
        "--max-filesize".to_owned(),
        cap.to_string(),
        "--output".to_owned(),
        part.display().to_string(),
        request.entry.url.clone(),
    ];
    let result = run_process(
        &RunRequest {
            binary: request.curl.clone(),
            args,
            cwd: dir.clone(),
            deadline: std::time::Duration::from_mins(6),
            cancel: Some(dir.join(format!("{}.cancel", request.entry.id))),
        },
        cancel,
    )
    .map_err(map_process)?;
    if !result.ok() {
        let _ = std::fs::remove_file(&part);
        return Err(SeedError::Fetch(format!(
            "curl exit {:?}: {}",
            result.status,
            crate::recipe::tail(&result.stderr, 8)
        )));
    }
    let size = match std::fs::metadata(&part) {
        Ok(meta) => meta.len(),
        Err(error) => {
            let _ = std::fs::remove_file(&part);
            return Err(SeedError::Io(error.to_string()));
        }
    };
    if size == 0 || size > cap as u64 {
        let _ = std::fs::remove_file(&part);
        return Err(SeedError::Digest(request.entry.id.clone()));
    }
    let mut bytes = Vec::new();
    let read = std::fs::File::open(&part)
        .and_then(|file| file.take(cap as u64 + 1).read_to_end(&mut bytes));
    if let Err(error) = read {
        let _ = std::fs::remove_file(&part);
        return Err(SeedError::Io(error.to_string()));
    }
    let digest = sha256_hex(&bytes);
    if bytes.is_empty() || bytes.len() > cap || digest != request.entry.sha256 {
        let _ = std::fs::remove_file(&part);
        return Err(SeedError::Digest(request.entry.id.clone()));
    }
    let target = dir.join(&final_name);
    std::fs::rename(&part, &target).map_err(|e| SeedError::Io(e.to_string()))?;
    write_seed_manifest(
        request,
        &dir,
        &final_name,
        &version.stdout,
        &result.argv,
        bytes.len(),
        &digest,
    )
}

/// Pin curl and write the seed manifest (source, license, digests, tool pin).
fn write_seed_manifest(
    request: &SeedFetch,
    dir: &Path,
    final_name: &str,
    version: &str,
    argv: &[String],
    byte_count: usize,
    digest: &str,
) -> Result<serde_json::Value, SeedError> {
    let pin = crate::sidecar_pin::pin_or(
        "curl",
        &request.curl,
        version.trim(),
        SeedError::Unavailable,
        |reason| SeedError::Fetch(format!("floating pin: {reason}")),
        SeedError::Io,
    )?;
    let manifest = serde_json::json!({
        "schema": SEED_SCHEMA,
        "id": request.entry.id,
        "kind": request.entry.kind,
        "source": { "url": request.entry.url, "license": ASSET_LICENSE },
        "artifact": {
            "name": final_name, "bytes": byte_count, "sha256": digest,
        },
        "tool": {
            "binary": request.curl.display().to_string(),
            "version": version.trim(),
            "binary_sha256": pin.binary_sha256,
            "determinism_class": pin.determinism_class,
            "license": CURL_LICENSE,
            "argv": argv,
        },
        "license_note": "CC0 by upstream claim; operator/company remains responsible",
    });
    std::fs::write(
        dir.join(format!("{}.seed.json", request.entry.id)),
        serde_json::to_vec_pretty(&manifest).expect("manifest serializes"),
    )
    .map_err(|e| SeedError::Io(e.to_string()))?;
    Ok(manifest)
}

fn map_process(error: ProcessError) -> SeedError {
    match error {
        ProcessError::Unavailable(name) => SeedError::Unavailable(name),
        ProcessError::Spawn(reason) | ProcessError::Io(reason) => SeedError::Fetch(reason),
    }
}

#[cfg(test)]
#[path = "polyhaven/tests.rs"]
mod tests;
