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

#[cfg(test)]
mod tests {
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
            .join(format!("honkbox-artifact-digest-{tag}-{pid}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("scratch dir created");
        Scratch(dir)
    }

    fn write_file(path: &Path, bytes: &[u8]) {
        fs::write(path, bytes).expect("file written");
    }

    fn sidecar_of(target: &Path) -> PathBuf {
        with_suffix(target, ARTIFACT_META_SUFFIX)
    }

    /// An unstamped sidecar record with the given digest claim and origin.
    fn meta(sha256: &str, origin: Option<ArtifactOrigin>) -> ArtifactMeta {
        ArtifactMeta {
            sha256: sha256.to_owned(),
            origin,
            bytes: None,
            mtime_secs: None,
            mtime_nanos: None,
        }
    }

    /// Deterministic pseudo-random bytes (xorshift64*), no RNG dependency.
    fn deterministic_bytes(len: usize) -> Vec<u8> {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            out.extend_from_slice(&state.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    /// The claim is offered only for a well-formed 64-lowercase-hex digest,
    /// whatever its origin: the verify verb compares that claim against
    /// fresh bytes.
    #[test]
    fn claim_requires_a_well_formed_lowercase_digest_whatever_its_origin() {
        let valid = "0123456789abcdef".repeat(4);
        for origin in [
            Some(ArtifactOrigin::Source),
            Some(ArtifactOrigin::Local),
            None,
        ] {
            assert_eq!(
                meta(&valid, origin).claim().as_deref(),
                Some(valid.as_str())
            );
        }
        let malformed = [
            "ABCDEF0123456789".repeat(4),
            valid[..63].to_owned(),
            format!("{valid}0"),
            "g".repeat(64),
            String::new(),
        ];
        for claim in malformed {
            assert_eq!(
                meta(&claim, Some(ArtifactOrigin::Source)).claim(),
                None,
                "{claim}"
            );
        }
    }

    /// A recorded digest describes a file only when every stamp field is
    /// recorded and equal: any drifted field, a missing field, or a legacy
    /// sidecar without stamp fields describes nothing.
    #[test]
    fn describes_requires_every_stamp_field_to_be_recorded_and_equal() {
        let stamp = FileStamp {
            bytes: 10,
            mtime_secs: 1_700_000_000,
            mtime_nanos: 7,
        };
        let full = ArtifactMeta {
            sha256: "0".repeat(64),
            origin: Some(ArtifactOrigin::Source),
            bytes: Some(10),
            mtime_secs: Some(1_700_000_000),
            mtime_nanos: Some(7),
        };
        assert!(full.describes(&stamp));
        for drifted in [
            FileStamp { bytes: 11, ..stamp },
            FileStamp {
                mtime_secs: stamp.mtime_secs + 1,
                ..stamp
            },
            FileStamp {
                mtime_nanos: 8,
                ..stamp
            },
        ] {
            assert!(!full.describes(&drifted), "{drifted:?}");
        }
        assert!(!meta(&"0".repeat(64), None).describes(&stamp));
        let partially_stamped = ArtifactMeta {
            bytes: None,
            ..full
        };
        assert!(!partially_stamped.describes(&stamp));
    }

    /// Bundle provenance never carries a malformed claim: uppercase hex, a
    /// sidecar whose stamp is only partially recorded, and an origin that
    /// cannot be named are all `None` — never a fabricated hash.
    #[test]
    fn artifact_sha256_refuses_malformed_and_partially_stamped_sidecars() {
        let dir = scratch("provenance-refusals");
        let target = dir.path().join("model.gguf");
        write_file(&target, b"weights-v1");
        let digest = hex_lower(&Sha256::digest(b"weights-v1"));
        let uppercase = "ABCDEF0123456789".repeat(4);

        fs::write(
            sidecar_of(&target),
            format!(r#"{{"sha256":"{uppercase}"}}"#),
        )
        .expect("uppercase sidecar");
        assert_eq!(artifact_sha256(&target), None);

        fs::write(
            sidecar_of(&target),
            format!(r#"{{"sha256":"{digest}","origin":"source","bytes":10}}"#),
        )
        .expect("partially stamped sidecar");
        assert_eq!(artifact_sha256(&target), None);

        fs::write(
            sidecar_of(&target),
            format!(r#"{{"sha256":"{digest}","origin":"publisher"}}"#),
        )
        .expect("unknown-origin sidecar");
        assert_eq!(artifact_sha256(&target), None);

        // The same digest, fully stamped by a download commit, is returned.
        write_artifact_meta(&target, &digest);
        assert_eq!(artifact_sha256(&target).as_deref(), Some(digest.as_str()));
    }

    /// `Source` survives a refresh only when the fresh digest re-confirms a
    /// publisher-verified sidecar; a publisher claim the bytes contradict is
    /// rewritten as `local` and stops feeding bundle provenance.
    #[test]
    fn refresh_keeps_source_only_when_the_fresh_digest_reconfirms_it() {
        let dir = scratch("refresh-origin");
        let reconfirmed = dir.path().join("reconfirmed.gguf");
        write_file(&reconfirmed, b"weights-v1");
        let digest = hex_lower(&Sha256::digest(b"weights-v1"));
        // A publisher-verified sidecar whose stamp drifted off the file.
        fs::write(
            sidecar_of(&reconfirmed),
            format!(
                r#"{{"sha256":"{digest}","origin":"source","bytes":1,"mtime_secs":1,"mtime_nanos":1}}"#
            ),
        )
        .expect("drifted source sidecar");
        let stamp = FileStamp::stamp_of(&reconfirmed).expect("stamp");
        assert_eq!(sidecar_or_hash(&reconfirmed, &stamp), Ok(digest.clone()));
        let refreshed = read_artifact_meta(&reconfirmed).expect("refreshed sidecar");
        assert_eq!(refreshed.origin, Some(ArtifactOrigin::Source));
        assert!(refreshed.describes(&stamp));

        let contradicted = dir.path().join("contradicted.gguf");
        write_file(&contradicted, b"weights-v2");
        write_artifact_meta(&contradicted, &digest);
        let true_digest = hex_lower(&Sha256::digest(b"weights-v2"));
        let stamp = FileStamp::stamp_of(&contradicted).expect("stamp");
        assert_eq!(
            hash_and_persist(&contradicted, &stamp),
            Ok(true_digest.clone())
        );
        let rewritten = read_artifact_meta(&contradicted).expect("rewritten sidecar");
        assert_eq!(rewritten.origin, Some(ArtifactOrigin::Local));
        assert_eq!(rewritten.sha256, true_digest);
        assert_eq!(artifact_sha256(&contradicted), None);
    }

    /// Files are streamed in 1 MiB chunks: the digest equals SHA-256 of the
    /// whole input whether it fills exactly one chunk, spills 3 bytes into
    /// the next, or crosses two boundaries.
    #[test]
    fn hashing_is_correct_across_1_mib_chunk_boundaries() {
        const MIB: usize = 1024 * 1024;
        let dir = scratch("chunk-boundaries");
        for (name, len) in [
            ("exact.bin", MIB),
            ("spill.bin", MIB + 3),
            ("two.bin", 2 * MIB + 1),
        ] {
            let bytes = deterministic_bytes(len);
            let target = dir.path().join(name);
            write_file(&target, &bytes);
            let expected: [u8; 32] = Sha256::digest(&bytes).into();
            let stamp = FileStamp::stamp_of(&target).expect("stamp");
            assert_eq!(hash_file(&target, &stamp), Ok(expected), "{name}");
            assert_eq!(
                verified_artifact_sha256(&target),
                Ok(hex_lower(&expected)),
                "{name}"
            );
        }
    }

    /// The stamp is re-checked after the last chunk: a file that no longer
    /// matches the stamp it was opened under yields no digest at all, while
    /// a stamp taken after the change hashes normally.
    #[test]
    fn hash_file_refuses_bytes_that_changed_under_its_stamp() {
        let dir = scratch("changed-under-hash");
        let target = dir.path().join("model.gguf");
        write_file(&target, b"0123456789");
        let opened_under = FileStamp::stamp_of(&target).expect("stamp before");
        write_file(&target, b"01234567890");
        assert_eq!(
            hash_file(&target, &opened_under),
            Err(ArtifactDigestError::ChangedDuringHash)
        );
        assert_eq!(
            verified_artifact_sha256(&target),
            Ok(hex_lower(&Sha256::digest(b"01234567890")))
        );
    }

    /// A download commit for a target that cannot be stamped still records
    /// the verified digest and its `source` origin, with the stamp fields
    /// omitted rather than invented.
    #[test]
    fn write_artifact_meta_omits_stamp_fields_when_the_target_cannot_be_stamped() {
        let dir = scratch("unstamped-commit");
        let target = dir.path().join("absent.gguf");
        let digest = "a".repeat(64);
        write_artifact_meta(&target, &digest);
        let recorded = read_artifact_meta(&target).expect("sidecar written");
        assert_eq!(recorded.sha256, digest);
        assert_eq!(recorded.origin, Some(ArtifactOrigin::Source));
        assert_eq!(
            (recorded.bytes, recorded.mtime_secs, recorded.mtime_nanos),
            (None, None, None)
        );
    }

    /// The direct probe and the already-fetched-metadata constructor stamp a
    /// file identically; an absent file cannot be stamped.
    #[test]
    fn stamping_a_path_equals_stamping_its_fetched_metadata() {
        let dir = scratch("stamp-probe");
        let target = dir.path().join("model.gguf");
        write_file(&target, b"0123456789");
        let probed = FileStamp::stamp_of(&target).expect("stamped");
        let fetched = fs::metadata(&target).expect("metadata");
        assert_eq!(
            FileStamp::from_metadata(&fetched).expect("stamped from metadata"),
            probed
        );
        assert_eq!(probed.bytes, 10);
        assert!(FileStamp::stamp_of(&dir.path().join("absent.gguf")).is_err());
    }

    /// Error text is part of the operator surface.
    #[test]
    fn digest_errors_display_their_documented_text() {
        assert_eq!(
            ArtifactDigestError::Io("boom".to_owned()).to_string(),
            "artifact digest read failed: boom"
        );
        assert_eq!(
            ArtifactDigestError::ChangedDuringHash.to_string(),
            "artifact changed while being hashed"
        );
    }

    /// Deleting a model removes its provenance sidecar with it and never
    /// the model; an absent sidecar is not an error.
    #[tokio::test]
    async fn remove_artifact_meta_deletes_only_the_digest_sidecar() {
        let dir = scratch("remove-meta");
        let target = dir.path().join("model.gguf");
        write_file(&target, b"weights-v1");
        write_artifact_meta(&target, &"a".repeat(64));
        assert!(sidecar_of(&target).is_file());
        remove_artifact_meta(&target).await;
        assert!(!sidecar_of(&target).exists());
        assert_eq!(fs::read(&target).expect("model kept"), b"weights-v1");
        remove_artifact_meta(&target).await;
        remove_artifact_meta(&dir.path().join("never-existed.gguf")).await;
    }
}
