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

#[cfg(test)]
mod tests {
    use super::super::artifact_digest::write_artifact_meta;
    use super::super::{ARTIFACT_META_SUFFIX, hex_lower, with_suffix};
    use super::*;

    use std::fs;
    use std::path::{Path, PathBuf};

    use sha2::{Digest, Sha256};

    /// Per-test scratch directory under the system temp dir, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(tag: &str) -> Scratch {
        let pid = std::process::id();
        let dir = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!("honkbox-verify-{tag}-{pid}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("scratch dir created");
        Scratch(dir)
    }

    fn digest_of(bytes: &[u8]) -> String {
        hex_lower(&Sha256::digest(bytes))
    }

    fn sidecar_of(target: &Path) -> PathBuf {
        with_suffix(target, ARTIFACT_META_SUFFIX)
    }

    /// A managed file with the sidecar a download commit leaves beside it.
    fn committed(dir: &Path, bytes: &[u8]) -> (PathBuf, String) {
        let target = dir.join("model.gguf");
        fs::write(&target, bytes).expect("model written");
        let digest = digest_of(bytes);
        write_artifact_meta(&target, &digest);
        (target, digest)
    }

    fn failed(sha256: String, expected_sha256: String, bytes: u64) -> VerifyVerdict {
        VerifyVerdict {
            state: DownloadVerificationState::Failed,
            sha256,
            expected_sha256: Some(expected_sha256),
            bytes,
        }
    }

    /// A missing path and a directory are both `Missing` (the 404 mapping):
    /// hashing a directory would fail with `EISDIR` and must never surface
    /// as a 500.
    #[test]
    fn missing_path_and_directory_map_to_missing() {
        let dir = scratch("missing");
        assert_eq!(
            verify_managed_file(&dir.path().join("absent.gguf")),
            Err(VerifyError::Missing)
        );
        fs::create_dir(dir.path().join("weights")).expect("directory");
        assert_eq!(
            verify_managed_file(&dir.path().join("weights")),
            Err(VerifyError::Missing)
        );
    }

    /// Intact bytes under a publisher-verified sidecar: claim and fresh
    /// digest agree, the verdict is `verified`, and the byte count is the
    /// file's length.
    #[test]
    fn intact_bytes_with_a_publisher_sidecar_verify() {
        let dir = scratch("intact");
        let (target, digest) = committed(dir.path(), b"weights-v1");
        assert_eq!(
            verify_managed_file(&target),
            Ok(VerifyVerdict {
                state: DownloadVerificationState::Verified,
                sha256: digest.clone(),
                expected_sha256: Some(digest),
                bytes: 10,
            })
        );
    }

    /// Tampered bytes fail against the recorded claim, and the mismatch
    /// never "repairs" provenance: the sidecar is left byte-for-byte as it
    /// was, so the disagreement stays on record.
    #[test]
    fn tampered_bytes_fail_and_leave_the_recorded_claim_untouched() {
        let dir = scratch("tampered");
        let (target, publisher_digest) = committed(dir.path(), b"weights-v1");
        let sidecar_before = fs::read(sidecar_of(&target)).expect("sidecar readable");
        // Same length, different bytes: only hashing can tell.
        fs::write(&target, b"weights-v2").expect("tampered");
        let verdict = verify_managed_file(&target).expect("re-hash");
        assert_eq!(
            verdict,
            failed(digest_of(b"weights-v2"), publisher_digest, 10)
        );
        assert_eq!(
            fs::read(sidecar_of(&target)).expect("sidecar after"),
            sidecar_before
        );
    }

    /// A truncated file no longer matches the sidecar's stamp, but the
    /// verify verb compares the claim against the bytes regardless: the
    /// truncation is a `failed` verdict carrying the truncated length, not
    /// a silent pass.
    #[test]
    fn truncated_file_fails_against_the_claim_despite_the_stale_stamp() {
        let dir = scratch("truncated");
        let (target, publisher_digest) = committed(dir.path(), b"0123456789");
        let file = fs::OpenOptions::new()
            .write(true)
            .open(&target)
            .expect("reopen");
        file.set_len(4).expect("truncated");
        drop(file);
        let verdict = verify_managed_file(&target).expect("re-hash");
        assert_eq!(verdict, failed(digest_of(b"0123"), publisher_digest, 4));
    }

    /// Without a well-formed claim the fresh digest is the only recorded
    /// truth: the verdict is `verified` with no expectation. A malformed
    /// sidecar and an uppercase (not well-formed) claim both count as no
    /// claim.
    #[test]
    fn no_well_formed_claim_verifies_with_a_fresh_digest_only() {
        let dir = scratch("no-claim");
        let target = dir.0.join("model.gguf");
        fs::write(&target, b"weights-v1").expect("model written");
        let expected = VerifyVerdict {
            state: DownloadVerificationState::Verified,
            sha256: digest_of(b"weights-v1"),
            expected_sha256: None,
            bytes: 10,
        };
        assert_eq!(verify_managed_file(&target), Ok(expected.clone()));
        fs::write(sidecar_of(&target), "not json").expect("malformed sidecar");
        assert_eq!(verify_managed_file(&target), Ok(expected.clone()));
        let uppercase = "ABCDEF0123456789".repeat(4);
        fs::write(
            sidecar_of(&target),
            format!(r#"{{"sha256":"{uppercase}","origin":"source"}}"#),
        )
        .expect("uppercase sidecar");
        assert_eq!(verify_managed_file(&target), Ok(expected));
    }

    /// The claim is compared whatever its origin: a `local` sidecar that
    /// disagrees with the bytes is a `failed` verdict too.
    #[test]
    fn a_local_sidecar_claim_is_compared_like_a_publisher_one() {
        let dir = scratch("local-claim");
        let target = dir.0.join("model.gguf");
        fs::write(&target, b"weights-v1").expect("model written");
        let other = digest_of(b"something else");
        fs::write(
            sidecar_of(&target),
            format!(
                r#"{{"sha256":"{other}","origin":"local","bytes":10,"mtime_secs":1,"mtime_nanos":1}}"#
            ),
        )
        .expect("local sidecar");
        let verdict = verify_managed_file(&target).expect("re-hash");
        assert_eq!(verdict, failed(digest_of(b"weights-v1"), other, 10));
    }

    /// Error text is part of the operator surface.
    #[test]
    fn verify_errors_display_their_documented_text() {
        assert_eq!(VerifyError::Missing.to_string(), "managed file not found");
        assert_eq!(
            VerifyError::Io("boom".to_owned()).to_string(),
            "verify re-hash failed: boom"
        );
    }

    /// A symlink loop cannot be stat'd, and the failure is not `NotFound`:
    /// it maps to 500 `Io`, never to 404 `Missing`.
    #[cfg(unix)]
    #[test]
    fn an_unstatable_path_is_an_io_error_not_missing() {
        let dir = scratch("unstatable");
        std::os::unix::fs::symlink("loop", dir.path().join("loop")).expect("symlink loop");
        assert!(matches!(
            verify_managed_file(&dir.path().join("loop")),
            Err(VerifyError::Io(_))
        ));
    }
}
