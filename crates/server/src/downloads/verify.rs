//! The `POST /v1/downloads/verify` re-hash (FEAT-downloads-verify-verb):
//! recompute the SHA-256 of one managed file and record the verdict —
//! nothing is ever deleted or repaired here.

use std::fmt;
use std::path::Path;

use honkbox_api_types::DownloadVerificationState;

use super::artifact_digest::{FileStamp, hash_file, read_artifact_meta};
use super::hex_lower;

/// Why a verify re-hash produced no verdict. `Missing` maps to 404, `Io`
/// to 500 (the host path stays server-side, like the fetch errors).
#[derive(Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// The named file does not exist (or cannot be stat'd as a file).
    Missing,
    /// Read/stat failure while hashing; the message carries the host path
    /// (server-side diagnostics only, never client-facing).
    Io(String),
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => write!(f, "managed file not found"),
            Self::Io(msg) => write!(f, "verify re-hash failed: {msg}"),
        }
    }
}

impl std::error::Error for VerifyError {}

/// What one synchronous re-hash concluded (route runs it on the blocking
/// pool). `expected_sha256` is the recorded claim BEFORE the hash — read
/// first, so the returned pair is always claim vs fresh bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VerifyVerdict {
    pub(crate) state: DownloadVerificationState,
    pub(crate) sha256: String,
    pub(crate) expected_sha256: Option<String>,
    pub(crate) bytes: u64,
}

/// Synchronously re-hash one managed file. The recorded sidecar claim is
/// read first; the bytes are then streamed fresh in 1 MiB chunks
/// (`hash_file` — no sidecar is consulted and none is rewritten, so a
/// mismatch never "repairs" the recorded provenance). `verified`: the
/// fresh digest matches the claim, or no well-formed claim existed (then
/// the fresh digest is the only recorded truth). `failed`: a claim exists
/// and disagrees.
pub(crate) fn verify_managed_file(target: &Path) -> Result<VerifyVerdict, VerifyError> {
    // One stat: a missing path and a directory both map to 404 `Missing`
    // (hashing a directory would fail with EISDIR and surface as a 500).
    let meta = match std::fs::metadata(target) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(VerifyError::Missing);
        }
        Err(err) => return Err(VerifyError::Io(err.to_string())),
    };
    if !meta.is_file() {
        return Err(VerifyError::Missing);
    }
    let stamp = FileStamp::from_metadata(&meta).map_err(|err| VerifyError::Io(err.to_string()))?;
    let expected_sha256 = read_artifact_meta(target).and_then(|meta| meta.claim());
    let sha256 = match hash_file(target, &stamp) {
        Ok(digest) => hex_lower(&digest),
        Err(super::artifact_digest::ArtifactDigestError::ChangedDuringHash) => {
            // The file moved under the hash; the verdict is not usable.
            return Err(VerifyError::Io(
                "artifact changed while being hashed".to_owned(),
            ));
        }
        Err(super::artifact_digest::ArtifactDigestError::Io(msg)) => {
            return Err(VerifyError::Io(msg));
        }
    };
    let state = if expected_sha256
        .as_deref()
        .is_some_and(|claim| claim != sha256)
    {
        DownloadVerificationState::Failed
    } else {
        DownloadVerificationState::Verified
    };
    Ok(VerifyVerdict {
        state,
        sha256,
        expected_sha256,
        bytes: stamp.bytes,
    })
}
