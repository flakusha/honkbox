use super::*;

/// Sidecar of a COMPLETED download (`<final>.sha256.json`): the digest of
/// the bytes that were streamed, plus the fingerprint of the file it was
/// taken from. Legacy sidecars carry only the digest. Digests written by
/// the download commit ([`write_artifact_meta`]) are verified against the
/// source's published checksum (an `origin` of [`ArtifactOrigin::Source`]);
/// digests honkbox recomputed from bytes on disk are recorded `local`.
/// Only download commits are unconditionally trustworthy — an unverified
/// download leaves no digest anywhere — while `local` digests are
/// deliberately excluded from bundle provenance by [`artifact_sha256`].
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct ArtifactMeta {
    sha256: String,
    /// Where the digest's authority comes from (`source` = publisher
    /// checksum verified at download time; `local` = recomputed by
    /// honkbox from the bytes on disk). Absent on legacy sidecars, which
    /// is treated as `source`: those were only ever written after
    /// verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<ArtifactOrigin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mtime_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mtime_nanos: Option<u32>,
}

/// Where a recorded artifact digest's authority comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ArtifactOrigin {
    /// Digest verified against the publisher's checksum at download time.
    Source,
    /// Digest honkbox computed from the bytes on disk.
    Local,
}

/// Content fingerprint of a file: length plus modification time. Catches
/// a same-path replacement as long as length or mtime changes; the known
/// limit is that a replacement preserving both (within filesystem
/// timestamp granularity) is not detected. The sidecar records this stamp;
/// [`StampDigestMemo`] adds the identity a replacement cannot preserve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileStamp {
    pub(crate) bytes: u64,
    pub(crate) mtime_secs: u64,
    pub(crate) mtime_nanos: u32,
}

impl FileStamp {
    /// Stamp `path` from its metadata; a modified time before the epoch
    /// stamps as `0/0`.
    pub(crate) fn stamp_of(path: &Path) -> std::io::Result<FileStamp> {
        Self::from_metadata(&std::fs::metadata(path)?)
    }

    /// Stamp already-fetched metadata, so a caller holding it does not
    /// stat the file twice.
    pub(crate) fn from_metadata(meta: &std::fs::Metadata) -> std::io::Result<FileStamp> {
        let (secs, nanos) = match meta.modified()?.duration_since(std::time::UNIX_EPOCH) {
            Ok(age) => (age.as_secs(), age.subsec_nanos()),
            Err(_) => (0, 0),
        };
        Ok(FileStamp {
            bytes: meta.len(),
            mtime_secs: secs,
            mtime_nanos: nanos,
        })
    }
}

impl ArtifactMeta {
    /// The recorded digest claim as written, `Some` only when it is a
    /// well-formed 64-lowercase-hex digest, whatever its origin. The verify
    /// verb compares this claim against freshly hashed bytes; the sidecar
    /// fields stay private to this module.
    pub(crate) fn claim(&self) -> Option<String> {
        let looks_like_sha = self.sha256.len() == 64
            && self
                .sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
        looks_like_sha.then(|| self.sha256.clone())
    }

    /// True when every stamp field is recorded in the sidecar and equal
    /// to the current file's — i.e. the recorded digest is plausibly
    /// still a digest of *these* bytes.
    pub(crate) fn describes(&self, stamp: &FileStamp) -> bool {
        self.bytes == Some(stamp.bytes)
            && self.mtime_secs == Some(stamp.mtime_secs)
            && self.mtime_nanos == Some(stamp.mtime_nanos)
    }
}

/// Persist the verified digest beside the completed artifact (tiny file,
/// sync write; failure only loses provenance and is logged). Download
/// commits record `origin = Source` plus the file's current stamp (stamp
/// fields omitted when the stamp probe fails).
pub(crate) fn write_artifact_meta(target: &Path, sha256: &str) {
    let path = with_suffix(target, ARTIFACT_META_SUFFIX);
    let stamp = FileStamp::stamp_of(target).ok();
    let meta = ArtifactMeta {
        sha256: sha256.to_owned(),
        origin: Some(ArtifactOrigin::Source),
        bytes: stamp.as_ref().map(|s| s.bytes),
        mtime_secs: stamp.as_ref().map(|s| s.mtime_secs),
        mtime_nanos: stamp.as_ref().map(|s| s.mtime_nanos),
    };
    match serde_json::to_string(&meta) {
        Ok(json) => {
            if let Err(err) = std::fs::write(&path, json) {
                tracing::warn!(path = %path.display(), %err, "artifact meta write failed");
            }
        }
        Err(err) => tracing::warn!(%err, "artifact meta encode failed"),
    }
}

/// The verified digest recorded beside a completed download, if any.
/// `None` = unknown (no sidecar, malformed JSON, not 64 lowercase hex
/// characters, a `local`-origin sidecar, or a sidecar whose recorded
/// stamp no longer matches the file on disk — e.g. after a same-path
/// replacement). A legacy sidecar without stamp fields is returned
/// exactly as before this fingerprinting existed. Callers record null,
/// never a fabricated hash. Sync read of a tiny file plus (when stamp
/// fields are present) a metadata probe of the target; safe from the
/// request path.
#[must_use]
pub fn artifact_sha256(target: &Path) -> Option<String> {
    let meta = read_artifact_meta(target)?;
    if meta.origin == Some(ArtifactOrigin::Local) {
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
        let stamp = FileStamp::stamp_of(target).ok()?;
        if !meta.describes(&stamp) {
            return None;
        }
    }
    Some(meta.sha256)
}

/// Read and parse the sidecar; malformed JSON or a missing file is
/// treated as absent.
pub(crate) fn read_artifact_meta(target: &Path) -> Option<ArtifactMeta> {
    let raw = std::fs::read_to_string(with_suffix(target, ARTIFACT_META_SUFFIX)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Digest read failures of [`verified_artifact_sha256`].
#[derive(Debug, PartialEq, Eq)]
pub enum ArtifactDigestError {
    /// The artifact could not be opened or stat'd; the message carries
    /// the host path (server-side diagnostics only, never client-facing).
    Io(String),
    /// The file changed while it was being hashed; no digest was
    /// recorded.
    ChangedDuringHash,
}

impl fmt::Display for ArtifactDigestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "artifact digest read failed: {msg}"),
            Self::ChangedDuringHash => write!(f, "artifact changed while being hashed"),
        }
    }
}

impl Error for ArtifactDigestError {}

/// The verified SHA-256 of `target`, synchronously (callers run this on
/// the blocking pool). Reuses the sidecar digest when the sidecar is
/// well-formed 64-lowercase-hex and its recorded stamp describes the
/// current file, whatever its origin — a fingerprint-matching digest is
/// a digest of these bytes. Otherwise the file is streamed through
/// SHA-256 in 1 MiB chunks; if the file changes mid-hash the digest is
/// discarded and [`ArtifactDigestError::ChangedDuringHash`] is returned
/// with nothing recorded. A freshly computed digest is persisted
/// best-effort through the same sidecar: `origin = Source` only when a
/// prior publisher-verified sidecar (`Source` or a legacy sidecar
/// without an origin field) carried the same digest — the bytes were
/// just re-confirmed against a value verified at download time; a prior
/// `Local` sidecar, even with the same digest, stays `Local`. A failed
/// sidecar write is logged at debug level and the digest is still
/// returned.
pub fn verified_artifact_sha256(target: &Path) -> Result<String, ArtifactDigestError> {
    let stamp =
        FileStamp::stamp_of(target).map_err(|err| ArtifactDigestError::Io(err.to_string()))?;
    sidecar_or_hash(target, &stamp)
}

/// The sidecar digest when it describes `stamp` (the reuse rule of
/// [`verified_artifact_sha256`]); otherwise [`hash_and_persist`].
pub(crate) fn sidecar_or_hash(
    target: &Path,
    stamp: &FileStamp,
) -> Result<String, ArtifactDigestError> {
    if let Some(meta) = read_artifact_meta(target) {
        let looks_like_sha = meta.sha256.len() == 64
            && meta
                .sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
        if looks_like_sha && meta.describes(stamp) {
            return Ok(meta.sha256);
        }
    }
    hash_and_persist(target, stamp)
}

/// Stream `target` through SHA-256 against `stamp` — no sidecar is
/// consulted — and record the digest beside it.
pub(crate) fn hash_and_persist(
    target: &Path,
    stamp: &FileStamp,
) -> Result<String, ArtifactDigestError> {
    let digest = hex_lower(&hash_file(target, stamp)?);
    // Best-effort persistence; `Source` survives only when the fresh
    // digest re-confirms a publisher-verified sidecar — a matching
    // `Local` sidecar proves nothing about the publisher.
    let prior = read_artifact_meta(target);
    let verified_before = prior.as_ref().is_some_and(|m| {
        m.sha256 == digest && m.origin.is_none_or(|o| o == ArtifactOrigin::Source)
    });
    let origin = if verified_before {
        ArtifactOrigin::Source
    } else {
        ArtifactOrigin::Local
    };
    let path = with_suffix(target, ARTIFACT_META_SUFFIX);
    let meta = ArtifactMeta {
        sha256: digest.clone(),
        origin: Some(origin),
        bytes: Some(stamp.bytes),
        mtime_secs: Some(stamp.mtime_secs),
        mtime_nanos: Some(stamp.mtime_nanos),
    };
    match serde_json::to_string(&meta) {
        Ok(json) => {
            if let Err(err) = std::fs::write(&path, json) {
                tracing::debug!(path = %path.display(), %err, "artifact meta refresh skipped");
            }
        }
        Err(err) => tracing::debug!(%err, "artifact meta refresh encode failed"),
    }
    Ok(digest)
}

/// Stream `target` through SHA-256 in 1 MiB chunks, verifying the stamp
/// afterwards so a file replaced mid-hash never yields a mixed digest.
pub(crate) fn hash_file(target: &Path, stamp: &FileStamp) -> Result<[u8; 32], ArtifactDigestError> {
    let mut file =
        std::fs::File::open(target).map_err(|err| ArtifactDigestError::Io(err.to_string()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let read = std::io::Read::read(&mut file, &mut buf)
            .map_err(|err| ArtifactDigestError::Io(err.to_string()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let after =
        FileStamp::stamp_of(target).map_err(|err| ArtifactDigestError::Io(err.to_string()))?;
    if &after != stamp {
        return Err(ArtifactDigestError::ChangedDuringHash);
    }
    Ok(hasher.finalize().into())
}

/// What tells the memo an unchanged file from a replaced one: the sidecar
/// [`FileStamp`] plus the [`FileIdentity`] a replacement cannot inherit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileVersion {
    stamp: FileStamp,
    identity: FileIdentity,
}

impl FileVersion {
    pub(crate) fn of(path: &Path) -> std::io::Result<Self> {
        let meta = std::fs::metadata(path)?;
        Ok(Self {
            stamp: FileStamp::from_metadata(&meta)?,
            identity: FileIdentity::of(&meta),
        })
    }
}

/// Inode and status-change time on Unix. `cp -p`, `rsync -a` and
/// `touch -r` carry length and mtime over to a copy; the copy still gets
/// its own ctime, and an in-place rewrite always bumps it. Where std
/// exposes no ctime (Windows) this is empty and the stamp's known limit
/// stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileIdentity {
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime_secs: u64,
    #[cfg(unix)]
    ctime_nanos: u32,
}

impl FileIdentity {
    #[cfg(unix)]
    pub(crate) fn of(meta: &std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt as _;
        Self {
            ino: meta.ino(),
            ctime_secs: u64::try_from(meta.ctime()).unwrap_or(0),
            ctime_nanos: u32::try_from(meta.ctime_nsec()).unwrap_or(0),
        }
    }

    #[cfg(not(unix))]
    pub(crate) fn of(_meta: &std::fs::Metadata) -> Self {
        Self {}
    }
}

/// Version-keyed memo around [`verified_artifact_sha256`]: the digest of a
/// file whose [`FileVersion`] is unchanged is reused instead of
/// re-streaming multi-GB weights on every request. A warm lookup therefore
/// pays one metadata probe. The first verification of a path in this
/// process may reuse a sidecar that describes the file; every later
/// change of version falls through to a full hash and never back to the
/// sidecar, which may still describe the previous bytes (a same-stamp
/// replacement, or a refresh that could not be written). `swap.rs` keeps
/// its own per-resolver memos of the same shape; they are not migrated
/// here.
#[derive(Debug, Default)]
pub struct StampDigestMemo {
    entries: Mutex<HashMap<PathBuf, (FileVersion, String)>>,
}

impl StampDigestMemo {
    /// An empty memo.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The verified digest of `path`, memoized by file version.
    /// Synchronous — callers hash on the blocking pool.
    ///
    /// # Errors
    ///
    /// [`ArtifactDigestError::Io`] when the file cannot be stamped, read
    /// or hashed, and [`ArtifactDigestError::ChangedDuringHash`] when the
    /// file changed while it was being hashed.
    pub fn verified(&self, path: &Path) -> Result<String, ArtifactDigestError> {
        let version =
            FileVersion::of(path).map_err(|err| ArtifactDigestError::Io(err.to_string()))?;
        let seen_before = {
            let entries = self.lock();
            if let Some((_, digest)) = entries.get(path).filter(|(seen, _)| *seen == version) {
                return Ok(digest.clone());
            }
            entries.contains_key(path)
        };
        let digest = if seen_before {
            hash_and_persist(path, &version.stamp)?
        } else {
            sidecar_or_hash(path, &version.stamp)?
        };
        self.lock()
            .insert(path.to_path_buf(), (version, digest.clone()));
        Ok(digest)
    }

    /// Like [`Self::verified`], but a memo miss always streams the file: no
    /// sidecar is consulted or written, and the whole file version is
    /// re-checked afterwards. For pins that must be a digest of the bytes on
    /// disk now, whatever a sidecar claims.
    ///
    /// # Errors
    ///
    /// [`ArtifactDigestError::Io`] when the file cannot be stamped, read or
    /// hashed, and [`ArtifactDigestError::ChangedDuringHash`] when the file
    /// changed while it was being hashed.
    pub fn verified_from_bytes(&self, path: &Path) -> Result<String, ArtifactDigestError> {
        let version =
            FileVersion::of(path).map_err(|err| ArtifactDigestError::Io(err.to_string()))?;
        if let Some((_, digest)) = self.lock().get(path).filter(|(seen, _)| *seen == version) {
            return Ok(digest.clone());
        }
        let digest = hex_lower(&hash_file(path, &version.stamp)?);
        if FileVersion::of(path).ok().as_ref() != Some(&version) {
            return Err(ArtifactDigestError::ChangedDuringHash);
        }
        self.lock()
            .insert(path.to_path_buf(), (version, digest.clone()));
        Ok(digest)
    }

    pub(crate) fn lock(
        &self,
    ) -> std::sync::MutexGuard<'_, HashMap<PathBuf, (FileVersion, String)>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Delete the provenance sidecar of `target` (best effort) — used when the
/// model file itself is deleted so the sidecar never outlives its file.
pub async fn remove_artifact_meta(target: &Path) {
    let _ = tokio::fs::remove_file(with_suffix(target, ARTIFACT_META_SUFFIX)).await;
}
