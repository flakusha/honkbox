//! The artifact sidecar written beside a completed download or a loose-file
//! admission.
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
//!
//! Hash throughput and second-pass cost are **measurements to run** (not
//! asserted here): measure admitted-bytes/s and the stamp-match second pass
//! over a representative local model root.

use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// Suffix of the download-commit sidecar of an artifact.
pub const ARTIFACT_META_SUFFIX: &str = ".sha256.json";

/// Named rejection code for a publisher-declared digest mismatch (fail closed).
pub const PUBLISHER_DIGEST_MISMATCH: &str = "checksum_mismatch";

/// Fixed read buffer for admission hashing: streamed, bounded, never whole-file.
const HASH_BUF: usize = 1024 * 1024;

/// Checksum state of a loose model file's sidecar.
///
/// Derived only from the sidecar and the file stamp: a well-formed sidecar
/// whose stamp still describes the bytes on disk is [`Self::Verified`]; an
/// explicit mismatch marker (bytes differ from the recorded digest) is
/// [`Self::Mismatch`]; a missing, malformed, stale or unreadable sidecar is
/// [`Self::Unknown`] and is never treated as verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChecksumState {
    /// Sidecar is well-formed and its recorded stamp still describes the file
    /// on disk (the recorded digest is the admitted digest of these bytes).
    Verified,
    /// Bytes differ from a recorded sidecar digest; inference must refuse and
    /// the bytes are kept (repair is never automatic).
    Mismatch,
    /// No usable sidecar (absent, malformed, stale) or hashing was not
    /// performed / failed.
    Unknown,
}

/// Outcome of admitting a loose model file (sidecar ensured).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Admission {
    /// The file's SHA-256 (lowercase hex), computed or reused. On
    /// [`ChecksumState::Mismatch`] this is the recorded sidecar digest the
    /// bytes disagreed with (never claimed as the hash of the bytes on disk).
    pub sha256: String,
    /// Observed checksum state.
    pub state: ChecksumState,
}

/// Admission failed: IO or an explicit digest mismatch (named code).
#[derive(Debug, PartialEq, Eq)]
pub enum AdmissionError {
    /// File could not be read/statted/hashed.
    Io(String),
    /// A trusted (publisher-declared, source/legacy) digest disagrees with the
    /// bytes on disk. Fail closed; bytes are kept; sidecar is marked mismatch.
    /// The string is the named code (`PUBLISHER_DIGEST_MISMATCH`).
    PublisherDigestMismatch {
        /// Named machine code (`PUBLISHER_DIGEST_MISMATCH`).
        code: &'static str,
        /// The publisher-declared digest that was expected.
        expected: String,
        /// The digest actually computed from the bytes on disk, or empty when
        /// the mismatch marker already describes the current bytes and the
        /// file was deliberately not re-hashed.
        actual: String,
    },
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "artifact admission read failed: {msg}"),
            Self::PublisherDigestMismatch {
                code,
                expected,
                actual,
            } => {
                if actual.is_empty() {
                    write!(
                        f,
                        "{code}: publisher-declared digest mismatch (expected {expected})"
                    )
                } else {
                    write!(
                        f,
                        "{code}: publisher-declared digest mismatch (expected {expected}, got {actual})"
                    )
                }
            }
        }
    }
}

impl std::error::Error for AdmissionError {}

/// Content fingerprint of a file: length plus modification time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStamp {
    bytes: u64,
    mtime_secs: u64,
    mtime_nanos: u32,
}

impl FileStamp {
    fn of(path: &Path) -> std::io::Result<Self> {
        Self::from_metadata(&std::fs::metadata(path)?)
    }
    fn from_metadata(meta: &std::fs::Metadata) -> std::io::Result<Self> {
        let (mtime_secs, mtime_nanos) = match meta.modified()?.duration_since(std::time::UNIX_EPOCH)
        {
            Ok(age) => (age.as_secs(), age.subsec_nanos()),
            Err(_) => (0, 0),
        };
        Ok(Self {
            bytes: meta.len(),
            mtime_secs,
            mtime_nanos,
        })
    }
    fn matches(&self, meta: &ArtifactSidecar) -> bool {
        meta.bytes == Some(self.bytes)
            && meta.mtime_secs == Some(self.mtime_secs)
            && meta.mtime_nanos == Some(self.mtime_nanos)
    }
}

/// The sidecar fields the server/registry write; unknown fields are ignored so a
/// newer sidecar still parses, malformed JSON parses as absent.
#[derive(serde::Serialize, serde::Deserialize)]
struct ArtifactSidecar {
    sha256: String,
    /// `source` = publisher-verified at download time, `local` = computed
    /// by honkbox from bytes on disk. Absent on legacy sidecars (treated
    /// as verified); only a `local` origin is excluded from provenance reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mtime_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mtime_nanos: Option<u32>,
    /// `mismatch` when the bytes do not match a trusted declared digest.
    /// Absent means no mismatch recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checksum_state: Option<String>,
}

impl ArtifactSidecar {
    fn looks_like_sha(&self) -> bool {
        self.sha256.len() == 64
            && self
                .sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    }
    fn stamped(&self) -> bool {
        self.bytes.is_some() || self.mtime_secs.is_some() || self.mtime_nanos.is_some()
    }
    fn is_mismatch(&self) -> bool {
        self.checksum_state.as_deref() == Some("mismatch")
    }
    /// Publisher-declared / trusted digest: `source` or legacy (no origin).
    /// A `local` sidecar is our own admission record, not a publisher claim.
    fn is_trusted_publisher_digest(&self) -> bool {
        self.origin.as_deref() != Some("local")
    }
}

/// The verified SHA-256 recorded beside `target`, if any. `None` = unknown:
/// no sidecar, malformed JSON, not 64 lowercase hex characters, a `local`
/// origin, a mismatch-marked sidecar, or a sidecar whose recorded stamp no
/// longer matches the file on disk (same-path replacement). A legacy sidecar
/// without stamp fields is returned as-is. Sync read of a tiny file plus
/// (when stamp fields are present) one metadata probe of the target; never
/// hashes the weight.
#[must_use]
pub fn sidecar_sha256(target: &Path) -> Option<String> {
    let meta = read_sidecar(target)?;
    if meta.origin.as_deref() == Some("local") || meta.is_mismatch() {
        return None;
    }
    if !meta.looks_like_sha() {
        return None;
    }
    if meta.stamped() {
        let stamp = FileStamp::of(target).ok()?;
        if !stamp.matches(&meta) {
            return None;
        }
    }
    Some(meta.sha256)
}

/// Checksum state recorded for `target`. `Mismatch` when a sidecar is marked
/// mismatch (the marker stays authoritative until admission re-hashes the
/// bytes and clears it). `Verified` when a well-formed sidecar's stamp still
/// describes the file on disk (a legacy unstamped publisher sidecar is trusted
/// as verified, matching [`sidecar_sha256`]). A missing, malformed, stale or
/// unreadable sidecar is `Unknown` — never `Verified`.
#[must_use]
pub fn checksum_state(target: &Path) -> ChecksumState {
    let Some(meta) = read_sidecar(target) else {
        return ChecksumState::Unknown;
    };
    if meta.is_mismatch() {
        return ChecksumState::Mismatch;
    }
    if !meta.looks_like_sha() {
        return ChecksumState::Unknown;
    }
    if meta.stamped() {
        let Ok(stamp) = FileStamp::of(target) else {
            return ChecksumState::Unknown;
        };
        if !stamp.matches(&meta) {
            return ChecksumState::Unknown;
        }
        return ChecksumState::Verified;
    }
    if meta.is_trusted_publisher_digest() {
        ChecksumState::Verified
    } else {
        ChecksumState::Unknown
    }
}

/// Admit a loose model file: ensure a `<file>.sha256.json` sidecar exists
/// and is consistent. A stamp-matching well-formed sidecar is reused (no
/// rehash, no whole-file read) and reported [`ChecksumState::Verified`].
/// Otherwise the file is streamed through SHA-256 with a bounded buffer
/// (`HASH_BUF`) and the sidecar is reconciled with the observed state.
///
/// - No sidecar / malformed sidecar => hash and write a local-origin sidecar
///   (`Verified`).
/// - A sidecar whose digest disagrees with the freshly hashed bytes: a
///   trusted publisher-declared digest (`source` or legacy) **fails closed**
///   with named code [`PUBLISHER_DIGEST_MISMATCH`]; an operator-placed
///   `local` sidecar records [`ChecksumState::Mismatch`]. In both cases the
///   sidecar is marked `checksum_state: "mismatch"`, bytes are kept, and
///   repair is never automatic.
/// - A stale sidecar whose bytes now match the recorded digest (restored file
///   or only mtime touched) clears any mismatch marker and is rewritten.
///
/// Admission hashing is deliberately NOT part of the registry catalog
/// scan (that would stream-hash every unstamped multi-GB weight before
/// the server listens). The server runs [`admit_shared`] over pending
/// entries in a background fill pass after startup; until then an
/// unstamped file honestly reports [`ChecksumState::Unknown`].
pub fn admit(target: &Path) -> Result<Admission, AdmissionError> {
    let mut no_cache: Option<
        &mut std::collections::HashMap<
            DigestCacheKey,
            String,
            std::collections::hash_map::RandomState,
        >,
    > = None;
    admit_inner(target, &mut no_cache)
}

/// [`admit`] with a caller-owned cross-call digest cache keyed by file
/// identity (`(dev, inode, size, mtime)` on Unix): hardlinked copies of
/// one blob (HF cache snapshots) are hashed once and reconciled per
/// path. A cached digest is reused only while size+mtime still match,
/// so a same-inode rewrite rehashes. Non-Unix: no dedupe, == [`admit`].
pub fn admit_shared<S: std::hash::BuildHasher>(
    target: &Path,
    cache: &mut std::collections::HashMap<DigestCacheKey, String, S>,
) -> Result<Admission, AdmissionError> {
    admit_inner(target, &mut Some(cache))
}

fn admit_inner<S: std::hash::BuildHasher>(
    target: &Path,
    cache: &mut Option<&mut std::collections::HashMap<DigestCacheKey, String, S>>,
) -> Result<Admission, AdmissionError> {
    let stamp = FileStamp::of(target).map_err(|e| AdmissionError::Io(io_err(&e)))?;
    if let Some(meta) = read_sidecar(target) {
        let well_formed = meta.looks_like_sha();
        if well_formed && meta.is_mismatch() {
            if meta.stamped() && stamp.matches(&meta) {
                if meta.is_trusted_publisher_digest() {
                    return Err(AdmissionError::PublisherDigestMismatch {
                        code: PUBLISHER_DIGEST_MISMATCH,
                        expected: meta.sha256,
                        actual: String::new(),
                    });
                }
                return Ok(Admission {
                    sha256: meta.sha256,
                    state: ChecksumState::Mismatch,
                });
            }
            // Stale mismatch marker: fall through to re-hash; only bytes
            // matching the recorded digest clear the marker.
        } else if well_formed && meta.stamped() && stamp.matches(&meta) {
            return Ok(Admission {
                sha256: meta.sha256,
                state: ChecksumState::Verified,
            });
        }
        // Stale/malformed/unusable: fall through to rehash (admission).
        let actual = hash_cached(target, &stamp, cache)?;
        if well_formed && meta.sha256 != actual {
            write_mismatch_sidecar(target, &meta.sha256, &stamp, meta.origin.as_deref());
            if meta.is_trusted_publisher_digest() {
                return Err(AdmissionError::PublisherDigestMismatch {
                    code: PUBLISHER_DIGEST_MISMATCH,
                    expected: meta.sha256,
                    actual,
                });
            }
            return Ok(Admission {
                sha256: meta.sha256,
                state: ChecksumState::Mismatch,
            });
        }
        // Re-confirmed publisher digest keeps source origin; otherwise local.
        if well_formed && meta.is_trusted_publisher_digest() {
            write_source_sidecar(target, &actual, &stamp);
        } else {
            write_local_sidecar(target, &actual, &stamp);
        }
        return Ok(Admission {
            sha256: actual,
            state: ChecksumState::Verified,
        });
    }
    // No sidecar: admission hash.
    let actual = hash_cached(target, &stamp, cache)?;
    write_local_sidecar(target, &actual, &stamp);
    Ok(Admission {
        sha256: actual,
        state: ChecksumState::Verified,
    })
}

#[cfg(unix)]
type DigestCacheKey = (u64, u64, u64, u64, u32);
#[cfg(not(unix))]
type DigestCacheKey = ();

/// Hash `target`, reusing the fill-pass cache when this exact file
/// identity was already hashed. Reconcile stays per-path in `admit_inner`.
fn hash_cached<S: std::hash::BuildHasher>(
    target: &Path,
    stamp: &FileStamp,
    cache: &mut Option<&mut std::collections::HashMap<DigestCacheKey, String, S>>,
) -> Result<String, AdmissionError> {
    #[cfg(unix)]
    if let Some(cache) = cache.as_mut()
        && let Some(key) = digest_key(target, stamp)
    {
        if let Some(digest) = cache.get(&key) {
            return Ok(digest.clone());
        }
        let digest = hash_file_bounded(target, stamp)?;
        cache.insert(key, digest.clone());
        return Ok(digest);
    }
    #[cfg(not(unix))]
    let _ = cache;
    hash_file_bounded(target, stamp)
}

#[cfg(unix)]
fn digest_key(target: &Path, stamp: &FileStamp) -> Option<DigestCacheKey> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(target).ok()?;
    Some((
        meta.dev(),
        meta.ino(),
        stamp.bytes,
        stamp.mtime_secs,
        stamp.mtime_nanos,
    ))
}

/// Read and parse the sidecar; malformed JSON or a missing file is absent.
fn read_sidecar(target: &Path) -> Option<ArtifactSidecar> {
    let raw = std::fs::read_to_string(sidecar_path(target)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Path of `target`'s sidecar.
fn sidecar_path(target: &Path) -> PathBuf {
    let mut name = target.as_os_str().to_owned();
    name.push(ARTIFACT_META_SUFFIX);
    PathBuf::from(name)
}

fn io_err(err: &std::io::Error) -> String {
    err.to_string()
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Stream `target` through SHA-256 in fixed-size chunks (`HASH_BUF`), never
/// reading the whole file into memory. Re-stats after hashing so a file that
/// changed mid-hash is not recorded as a digest of either version.
fn hash_file_bounded(target: &Path, stamp: &FileStamp) -> Result<String, AdmissionError> {
    let mut file = std::fs::File::open(target).map_err(|e| AdmissionError::Io(io_err(&e)))?;
    let digest = hash_reader(&mut file).map_err(|e| AdmissionError::Io(io_err(&e)))?;
    let after = FileStamp::of(target).map_err(|e| AdmissionError::Io(io_err(&e)))?;
    if &after != stamp {
        return Err(AdmissionError::Io(
            "artifact changed while being hashed".to_owned(),
        ));
    }
    Ok(hex_lower(&digest))
}

/// Hash a stream with a bounded buffer. Exposed for tests that prove the
/// buffer bound.
fn hash_reader(reader: &mut dyn Read) -> std::io::Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_BUF];
    loop {
        let read = reader.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hasher.finalize().into())
}

fn write_local_sidecar(target: &Path, sha256: &str, stamp: &FileStamp) {
    let meta = ArtifactSidecar {
        sha256: sha256.to_owned(),
        origin: Some("local".to_owned()),
        bytes: Some(stamp.bytes),
        mtime_secs: Some(stamp.mtime_secs),
        mtime_nanos: Some(stamp.mtime_nanos),
        checksum_state: None,
    };
    write_sidecar(target, &meta);
}

fn write_source_sidecar(target: &Path, sha256: &str, stamp: &FileStamp) {
    let meta = ArtifactSidecar {
        sha256: sha256.to_owned(),
        origin: Some("source".to_owned()),
        bytes: Some(stamp.bytes),
        mtime_secs: Some(stamp.mtime_secs),
        mtime_nanos: Some(stamp.mtime_nanos),
        checksum_state: None,
    };
    write_sidecar(target, &meta);
}

/// Persist a mismatch marker. Keeps the expected digest (publisher-declared or
/// the operator file's recorded local digest) and the file's current stamp so
/// the mismatch is observable and stable until the file changes; preserves a
/// `local` origin so it is never mistaken for a publisher claim, and never
/// writes the actual mismatched hash as trusted.
fn write_mismatch_sidecar(
    target: &Path,
    expected_sha256: &str,
    stamp: &FileStamp,
    prior_origin: Option<&str>,
) {
    let origin = if prior_origin == Some("local") {
        "local"
    } else {
        "source"
    };
    let meta = ArtifactSidecar {
        sha256: expected_sha256.to_owned(),
        origin: Some(origin.to_owned()),
        bytes: Some(stamp.bytes),
        mtime_secs: Some(stamp.mtime_secs),
        mtime_nanos: Some(stamp.mtime_nanos),
        checksum_state: Some("mismatch".to_owned()),
    };
    write_sidecar(target, &meta);
}

fn write_sidecar(target: &Path, meta: &ArtifactSidecar) {
    let path = sidecar_path(target);
    match serde_json::to_string(meta) {
        Ok(json) => {
            if let Err(err) = std::fs::write(&path, json) {
                tracing::warn!(path = %path.display(), %err, "artifact sidecar write failed");
            }
        }
        Err(err) => tracing::warn!(%err, "artifact sidecar encode failed"),
    }
}

#[cfg(test)]
mod tests;
