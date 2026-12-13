//! The artifact sidecar written beside a completed download.
//!
//! The server download commit persists `<file>.sha256.json` — the digest
//! of the streamed bytes plus the content stamp (size + mtime) of the file
//! it was taken from. A scan can reuse that digest instead of re-hashing a
//! multi-GB weight, but only while the stamp still describes the file on
//! disk; a replaced file must never inherit the old bytes' digest. This
//! module mirrors that shape in `std + serde` terms so the registry stays
//! independent of the server crate.
//!
//! Known limit, deliberately not closed here: a same-path replacement that
//! preserves BOTH length and mtime (within filesystem timestamp
//! granularity) keeps a stale-looking stamp and would reuse the old digest.
//! The server documents the same gap (`downloads/artifact_digest.rs`).

use std::path::{Path, PathBuf};

/// Suffix of the download-commit sidecar of an artifact.
pub const ARTIFACT_META_SUFFIX: &str = ".sha256.json";

/// The sidecar fields the server writes; unknown fields are ignored so a
/// newer sidecar still parses, malformed JSON parses as absent.
#[derive(serde::Deserialize)]
struct ArtifactSidecar {
    sha256: String,
    /// `source` = publisher-verified at download time, `local` = computed
    /// by honkbox from bytes on disk. Absent on legacy sidecars (treated
    /// as verified); only a `local` origin is excluded from reuse.
    #[serde(default)]
    origin: Option<String>,
    #[serde(default)]
    bytes: Option<u64>,
    #[serde(default)]
    mtime_secs: Option<u64>,
    #[serde(default)]
    mtime_nanos: Option<u32>,
}

/// The verified SHA-256 recorded beside `target`, if any. `None` = unknown:
/// no sidecar, malformed JSON, not 64 lowercase hex characters, a `local`
/// origin, or a sidecar whose recorded stamp no longer matches the file on
/// disk (same-path replacement). A legacy sidecar without stamp fields is
/// returned as-is. Sync read of a tiny file plus (when stamp fields are
/// present) one metadata probe of the target; never hashes the weight.
#[must_use]
pub fn sidecar_sha256(target: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(sidecar_path(target)).ok()?;
    let meta: ArtifactSidecar = serde_json::from_str(&raw).ok()?;
    if meta.origin.as_deref() == Some("local") {
        return None;
    }
    let looks_like_sha = meta.sha256.len() == 64
        && meta
            .sha256
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
    if !looks_like_sha {
        return None;
    }
    let stamped = meta.bytes.is_some() || meta.mtime_secs.is_some() || meta.mtime_nanos.is_some();
    if stamped {
        let stamp = target.metadata().ok()?;
        let (secs, nanos) = match stamp.modified().ok()?.duration_since(std::time::UNIX_EPOCH) {
            Ok(age) => (age.as_secs(), age.subsec_nanos()),
            Err(_) => (0, 0),
        };
        if meta.bytes != Some(stamp.len())
            || meta.mtime_secs != Some(secs)
            || meta.mtime_nanos != Some(nanos)
        {
            return None;
        }
    }
    Some(meta.sha256)
}

/// Path of `target`'s sidecar.
fn sidecar_path(target: &Path) -> PathBuf {
    let mut name = target.as_os_str().to_owned();
    name.push(ARTIFACT_META_SUFFIX);
    PathBuf::from(name)
}

#[cfg(test)]
mod tests;
