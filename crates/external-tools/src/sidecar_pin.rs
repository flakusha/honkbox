//! Immutable binary pins for adopted sidecar manifests
//! (`TASK-sidecar-pin-version-and-digest-in-manifest`).
//!
//! Every adopted sidecar records *which* binary produced its artifact: the
//! exact version string the tool printed (never a floating tag) and the
//! SHA-256 of the resolved executable file. The pinned unit is the immutable
//! artefact on disk; a floating tag like `latest` is refused before any
//! manifest carries it.
//!
//! Determinism claim: sidecar paths are tool outputs, so the strongest honest
//! class is [`SIDECAR_DETERMINISM_CLASS`] (`contract`), never `bitexact`.
//!
//! Hashing is bounded: the binary is streamed in 64 KiB chunks, never read
//! into memory whole (a Blender binary is hundreds of megabytes).

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The determinism class recorded for every sidecar pin. Sidecar outputs are
/// tool artifacts, so the honest claim is `contract` — never `bitexact`.
pub const SIDECAR_DETERMINISM_CLASS: &str = "contract";

/// Streaming hash buffer size (64 KiB; never read a whole binary into RAM).
const CHUNK_BYTES: usize = 64 * 1024;

/// Floating tags that never pin an immutable artefact. Matched
/// case-insensitively, whole-string or as a delimiter-separated token.
// `beta-latest` needs no entry: `-` is a split delimiter, so `latest` matches.
const FLOATING_TAGS: [&str; 14] = [
    "latest", "nightly", "main", "master", "head", "canary", "edge", "dev", "rolling", "snapshot",
    "stable", "current", "tip", "unstable",
];

/// One sidecar binary, pinned to an immutable artefact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarPin {
    /// Stable tool name (`blender`, `gltf-transform`, `oiiotool`, ...).
    pub tool: String,
    /// Exact trimmed version the binary reported — never a floating tag.
    pub version: String,
    /// Lowercase hex SHA-256 of the resolved binary file on disk.
    pub binary_sha256: String,
    /// Always [`SIDECAR_DETERMINISM_CLASS`]; sidecars never claim `bitexact`.
    pub determinism_class: String,
}

/// Why a sidecar binary could not be pinned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PinError {
    /// The binary cannot be resolved on `PATH`, or the explicit path does not
    /// name a file.
    Unavailable(String),
    /// The version is empty or a floating tag (`latest`, `nightly`, ...).
    FloatingPin(String),
    /// Reading or hashing the resolved binary failed.
    Io(String),
}

impl fmt::Display for PinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "sidecar binary {name} unavailable"),
            Self::FloatingPin(version) => {
                write!(
                    f,
                    "floating pin refused: {version:?} is not an immutable artefact"
                )
            }
            Self::Io(reason) => write!(f, "sidecar binary hash failed: {reason}"),
        }
    }
}

impl std::error::Error for PinError {}

/// Map a pin failure onto a module's existing error taxonomy: `Unavailable`
/// keeps its variant, a floating tag lands on the module's named reject
/// variant, and IO on the module's IO variant. No new taxonomy anywhere.
pub fn pin_or<E>(
    tool: &str,
    binary: &Path,
    version: &str,
    unavailable: impl FnOnce(String) -> E,
    floating: impl FnOnce(String) -> E,
    io: impl FnOnce(String) -> E,
) -> Result<SidecarPin, E> {
    pin_sidecar(tool, binary, version).map_err(|error| match error {
        PinError::Unavailable(name) => unavailable(name),
        PinError::FloatingPin(reason) => floating(reason),
        PinError::Io(reason) => io(reason),
    })
}

/// Pin one sidecar binary: validate the version, resolve the real executable
/// (following symlinks) and hash it with a bounded streaming reader.
pub fn pin_sidecar(tool: &str, binary: &Path, version: &str) -> Result<SidecarPin, PinError> {
    let version = validate_immutable_version(version)?;
    let resolved = resolve_binary(binary)?;
    let binary_sha256 = hash_binary_streaming(&resolved)?;
    Ok(SidecarPin {
        tool: tool.to_owned(),
        version,
        binary_sha256,
        determinism_class: SIDECAR_DETERMINISM_CLASS.to_owned(),
    })
}

/// Trim a version string and refuse empty or floating pins.
pub fn validate_immutable_version(version: &str) -> Result<String, PinError> {
    let trimmed = version.trim();
    if trimmed.is_empty() {
        return Err(PinError::FloatingPin(version.to_owned()));
    }
    let lowered = trimmed.to_ascii_lowercase();
    let floating = lowered == "*"
        || lowered == "x"
        || lowered
            .split(['-', '+', '.', '_', '/', ' '])
            .any(|token| FLOATING_TAGS.contains(&token));
    if floating {
        return Err(PinError::FloatingPin(trimmed.to_owned()));
    }
    Ok(trimmed.to_owned())
}

/// Resolve a binary to the real executable file: an explicit path must exist
/// (canonicalized so symlinks resolve to the artefact actually run); a bare
/// name is looked up on `PATH`.
pub fn resolve_binary(binary: &Path) -> Result<PathBuf, PinError> {
    let unavailable = || PinError::Unavailable(binary.display().to_string());
    let explicit = binary.is_absolute()
        || binary.components().count() > 1
        || binary
            .parent()
            .is_some_and(|parent| !parent.as_os_str().is_empty());
    if explicit {
        return if binary.is_file() {
            std::fs::canonicalize(binary)
                .map_err(|e| PinError::Io(format!("{}: {e}", binary.display())))
        } else {
            Err(unavailable())
        };
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(binary);
            if candidate.is_file() {
                return std::fs::canonicalize(&candidate)
                    .map_err(|e| PinError::Io(format!("{}: {e}", candidate.display())));
            }
        }
    }
    Err(unavailable())
}

/// SHA-256 of a file, streamed in 64 KiB chunks (never `fs::read`).
pub fn hash_binary_streaming(path: &Path) -> Result<String, PinError> {
    let mut file =
        File::open(path).map_err(|e| PinError::Io(format!("{}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut chunk = vec![0u8; CHUNK_BYTES];
    loop {
        let read = file
            .read(&mut chunk)
            .map_err(|e| PinError::Io(format!("{}: {e}", path.display())))?;
        if read == 0 {
            break;
        }
        hasher.update(&chunk[..read]);
    }
    let mut hex = String::with_capacity(64);
    for byte in hasher.finalize() {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
#[path = "sidecar_pin/tests.rs"]
mod tests;
