//! Content-addressed blob storage, manifest persistence, and upload helpers.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use honkbox_api_types::{ArtifactChunk, ArtifactInfo, ArtifactManifest};
use salvo::http::HeaderMap;
use sha2::{Digest as _, Sha256};
use tokio::sync::Mutex;
use tokio_stream::StreamExt as _;

use super::error::ArtifactError;
use super::layout::{
    ACTIVE_CONTENT_TYPES, CHUNK_COUNT_HEADER, CHUNK_MAX_BYTES, CONTENT_TYPE_HEADER, ChunkRecord,
    ChunkStream, MAX_CHUNK_COUNT, PartGuard, STREAM_BUF, SavedManifest, Streamed, UPLOAD_ID_HEADER,
    UPLOAD_SESSION_TTL, UploadState,
};
/// Upload/blob storage. Cheap to share (`Arc` in `AppConfig`). Every live
/// upload serializes on its own `Arc<Mutex<UploadState>>`: chunk appends and
/// finalize are read-modify-write cycles over the manifest, so the lock IS
/// the correctness story for concurrent chunk posts. Unlike `downloads.rs`
/// it is deliberately held across finalize IO — the finalize `.part` name is
/// derived from the upload id and two racing finalizes would otherwise
/// collide on it.
pub struct Registry {
    /// `<data_dir>/artifacts` root, or `None` when the server has no data
    /// dir (both routes degrade honestly: uploads 500, downloads 404).
    pub(super) root: Option<PathBuf>,
    /// Total artifact byte cap (`[artifacts] max_artifact_bytes`).
    pub(super) max_artifact_bytes: u64,
    /// Live uploads by id (mirror of the on-disk manifests for resumption
    /// within this process; disk is the fallback after a restart).
    uploads: Mutex<HashMap<String, Arc<Mutex<UploadState>>>>,
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registry")
            .field("root", &self.root)
            .field("max_artifact_bytes", &self.max_artifact_bytes)
            .finish_non_exhaustive()
    }
}

impl Registry {
    /// Build the registry over `<data_dir>/artifacts`; `None` disables
    /// storage (routes degrade honestly).
    #[must_use]
    pub fn new(data_dir: Option<PathBuf>, max_artifact_bytes: u64) -> Self {
        Self {
            root: data_dir.map(|base| base.join("artifacts")),
            max_artifact_bytes,
            uploads: Mutex::new(HashMap::new()),
        }
    }

    /// Directory of one in-progress upload (`artifacts/uploads/<id>`).
    pub(super) fn upload_dir(&self, id: &str) -> Option<PathBuf> {
        self.root.as_ref().map(|root| root.join("uploads").join(id))
    }

    /// The configured total artifact cap (the router body-limit sizing for
    /// the POST route).
    #[must_use]
    pub fn max_artifact_bytes(&self) -> u64 {
        self.max_artifact_bytes
    }

    /// Store raw `bytes` as a content-addressed artifact — the synchronous
    /// counterpart to the streaming upload routes, for callers that already
    /// hold the bytes in memory (e.g. generated images).
    ///
    /// The id is the lowercase sha256 of `bytes`. The blob and its sidecar are
    /// published under `blobs/<aa>/<sha256>` exactly as the upload path
    /// publishes them, so identical bytes dedup to a single immutable blob.
    /// Only the [`ArtifactInfo`] descriptor is returned — no filesystem path
    /// ever crosses this API.
    ///
    /// Returns [`ArtifactError::StorageUnavailable`] with no data dir and
    /// [`ArtifactError::ArtifactTooLarge`] past the configured cap.
    pub fn put_bytes(
        &self,
        bytes: &[u8],
        content_type: &str,
    ) -> Result<ArtifactInfo, ArtifactError> {
        let root = self
            .root
            .as_ref()
            .ok_or(ArtifactError::StorageUnavailable)?;
        if bytes.len() as u64 > self.max_artifact_bytes {
            return Err(ArtifactError::ArtifactTooLarge(self.max_artifact_bytes));
        }
        let sha256 = hex_lower(&Sha256::digest(bytes));
        let target = Self::blob_path(root, &sha256);

        let blobs = root.join("blobs");
        std::fs::create_dir_all(&blobs)
            .map_err(|err| ArtifactError::Storage(format!("create blobs dir: {err}")))?;
        // One token for both `.part` paths: parallel callers never share a
        // temp name, so a concurrent rename cannot steal another's part.
        let token = ulid::Ulid::new();
        let part = blobs.join(format!("{token}.part"));
        std::fs::write(&part, bytes)
            .map_err(|err| ArtifactError::Storage(format!("write {}: {err}", part.display())))?;
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|err| {
                ArtifactError::Storage(format!("create {}: {err}", parent.display()))
            })?;
        }
        // Same dedup rule as `publish_blob`: an existing blob is immutable,
        // so discard our `.part` instead of rewriting the target.
        if target.exists() {
            let _ = std::fs::remove_file(&part);
        } else {
            std::fs::rename(&part, &target).map_err(|err| {
                ArtifactError::Storage(format!("rename {}: {err}", part.display()))
            })?;
        }

        let info = ArtifactInfo {
            id: sha256.clone(),
            sha256,
            size_bytes: bytes.len() as u64,
            chunk_count: 1,
            content_type: content_type.to_owned(),
        };
        let sidecar = Self::sidecar_path(root, &info.sha256);
        let sidecar_part = sidecar.with_extension(format!("json.{token}.part"));
        let raw = serde_json::to_vec(&info).map_err(|err| {
            ArtifactError::Storage(format!("serialize {}: {err}", sidecar.display()))
        })?;
        std::fs::write(&sidecar_part, &raw).map_err(|err| {
            ArtifactError::Storage(format!("write {}: {err}", sidecar_part.display()))
        })?;
        std::fs::File::open(&sidecar_part)
            .and_then(|file| file.sync_all())
            .map_err(|err| {
                ArtifactError::Storage(format!("fsync {}: {err}", sidecar_part.display()))
            })?;
        std::fs::rename(&sidecar_part, &sidecar).map_err(|err| {
            ArtifactError::Storage(format!("rename {}: {err}", sidecar_part.display()))
        })?;
        Ok(info)
    }

    /// The stored blob for an artifact id (its sha256) with its size.
    /// `None` when the id is malformed or nothing is stored under it — the
    /// only way a job route can hand a file to an external engine without
    /// ever accepting a filesystem path from the caller.
    #[must_use]
    pub fn stored_blob(&self, id: &str) -> Option<(PathBuf, u64)> {
        let id = normalize_artifact_id(id)?;
        let root = self.root.as_ref()?;
        let path = Self::blob_path(root, &id);
        let size = std::fs::metadata(&path).ok()?.len();
        Some((path, size))
    }

    /// Content-addressed blob path for a digest (`blobs/<aa>/<sha256>`).
    pub(super) fn blob_path(root: &Path, sha256: &str) -> PathBuf {
        root.join("blobs").join(&sha256[..2]).join(sha256)
    }

    /// Completed-artifact sidecar path (`blobs/<aa>/<sha256>.json`).
    pub(super) fn sidecar_path(root: &Path, sha256: &str) -> PathBuf {
        let mut path = Self::blob_path(root, sha256);
        path.set_extension("json");
        path
    }

    /// Fetch (or restore from disk) the live upload for `id`; `Ok(None)`
    /// means unknown/malformed id → 404.
    async fn upload(&self, id: &str) -> Result<Option<Arc<Mutex<UploadState>>>, ArtifactError> {
        if ulid::Ulid::from_string(id).is_err() {
            return Ok(None);
        }
        let mut live = self.uploads.lock().await;
        if let Some(found) = live.get(id) {
            return Ok(Some(Arc::clone(found)));
        }
        let Some(dir) = self.upload_dir(id) else {
            return Ok(None);
        };
        let raw = match tokio::fs::read(dir.join("manifest.json")).await {
            Ok(raw) => raw,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(ArtifactError::Storage(format!("read manifest: {err}"))),
        };
        let saved: SavedManifest = serde_json::from_slice(&raw)
            .map_err(|err| ArtifactError::Storage(format!("corrupt upload manifest: {err}")))?;
        // Rebuild the free-index cursor once on resume (BTreeMap lookup per
        // slot); every subsequent append advances it incrementally.
        let lowest_free = (0..saved.chunk_count)
            .find(|index| !saved.chunks.contains_key(index))
            .unwrap_or(saved.chunk_count);
        let state = Arc::new(Mutex::new(UploadState {
            id: saved.upload_id,
            chunk_count: saved.chunk_count,
            content_type: saved.content_type,
            chunks: saved.chunks,
            total_bytes: saved.total_bytes,
            lowest_free,
        }));
        live.insert(id.to_owned(), Arc::clone(&state));
        Ok(Some(state))
    }

    /// Drop a finished upload from the live map (after its directory was
    /// removed).
    pub(super) async fn forget(&self, id: &str) {
        self.uploads.lock().await.remove(id);
    }

    /// Lazily reclaim stale, non-live upload directories. O(directory
    /// entries), all IO failures ignored — housekeeping must never fail an
    /// upload. `protect` is the id being resumed right now: it may be old
    /// and disk-only after a restart, but the client still owns it.
    // ponytail: lazy TTL sweep ceiling; periodic reaper if upload volume grows.
    async fn sweep_abandoned_uploads(&self, protect: Option<&str>) {
        let Some(root) = self.root.as_ref() else {
            return;
        };
        let uploads = root.join("uploads");
        let Ok(mut entries) = tokio::fs::read_dir(&uploads).await else {
            return;
        };
        let live: HashSet<String> = self.uploads.lock().await.keys().cloned().collect();
        while let Ok(Some(entry)) = entries.next_entry().await {
            let name = entry.file_name().to_string_lossy().into_owned();
            if protect == Some(name.as_str()) || live.contains(&name) {
                continue;
            }
            let Ok(kind) = entry.file_type().await else {
                continue;
            };
            if !kind.is_dir() {
                continue;
            }
            let stale = entry
                .metadata()
                .await
                .ok()
                .and_then(|meta| meta.modified().ok())
                .and_then(|mtime| mtime.elapsed().ok())
                .is_some_and(|age| age >= UPLOAD_SESSION_TTL);
            if stale {
                let _ = tokio::fs::remove_dir_all(entry.path()).await;
            }
        }
    }
}
/// Artifact ids are sha256 digests: exactly 64 hex chars (case-normalized).
/// This is the whole path-safety story for the GET route — anything else
/// (including `..`, separators, percent tricks) never reaches the
/// filesystem.
pub(super) fn normalize_artifact_id(id: &str) -> Option<String> {
    let lowered = id.to_ascii_lowercase();
    (lowered.len() == 64 && lowered.bytes().all(|b| b.is_ascii_hexdigit())).then_some(lowered)
}

/// sha256 digest → 64-char lowercase hex.
pub(crate) fn hex_lower(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Atomic tiny-JSON write (`.part` + fsync + rename), shared by the upload
/// manifest and the completed sidecar.
async fn write_json_atomic(
    path: &Path,
    value: &impl serde::Serialize,
) -> Result<(), ArtifactError> {
    let raw = serde_json::to_vec(value)
        .map_err(|err| ArtifactError::Storage(format!("serialize {}: {err}", path.display())))?;
    let part = path.with_extension("json.part");
    tokio::fs::write(&part, &raw)
        .await
        .map_err(|err| ArtifactError::Storage(format!("write {}: {err}", part.display())))?;
    sync_file(&part).await?;
    tokio::fs::rename(&part, path)
        .await
        .map_err(|err| ArtifactError::Storage(format!("rename {}: {err}", part.display())))?;
    Ok(())
}

/// fsync one file by path (downloads.rs discipline: durable bytes before
/// the rename makes them visible).
async fn sync_file(path: &Path) -> Result<(), ArtifactError> {
    let file = tokio::fs::File::open(path).await.map_err(|err| {
        ArtifactError::Storage(format!("open {} for fsync: {err}", path.display()))
    })?;
    file.sync_all()
        .await
        .map_err(|err| ArtifactError::Storage(format!("fsync {}: {err}", path.display())))
}
/// Stream `chunks` into `part_path`, hashing and capping as bytes flow —
/// one pass over caller-provided pieces, nothing buffered whole. Any cap
/// breach (or IO failure) deletes the `.part` before returning the named
/// error, so a rejected chunk leaves no debris.
async fn stream_to_file(
    mut chunks: ChunkStream<'_>,
    part_path: &Path,
    chunk_cap: Option<u64>,
    total_base: u64,
    total_cap: u64,
) -> Result<Streamed, ArtifactError> {
    use tokio::io::AsyncWriteExt as _;
    let mut file = tokio::fs::File::create(part_path)
        .await
        .map_err(|err| ArtifactError::Storage(format!("create {}: {err}", part_path.display())))?;
    let mut hasher = Sha256::new();
    let mut written: u64 = 0;
    let mut failure: Option<ArtifactError> = None;
    while let Some(item) = chunks.as_mut().next().await {
        let chunk = match item {
            Ok(chunk) => chunk,
            Err(err) => {
                failure = Some(ArtifactError::Storage(format!("request body read: {err}")));
                break;
            }
        };
        if let Some(cap) = chunk_cap
            && written.saturating_add(chunk.len() as u64) > cap
        {
            failure = Some(ArtifactError::ChunkTooLarge(cap));
            break;
        }
        if total_base
            .saturating_add(written)
            .saturating_add(chunk.len() as u64)
            > total_cap
        {
            failure = Some(ArtifactError::ArtifactTooLarge(total_cap));
            break;
        }
        hasher.update(&chunk);
        written += chunk.len() as u64;
        if let Err(err) = file.write_all(&chunk).await {
            failure = Some(ArtifactError::Storage(format!(
                "write {}: {err}",
                part_path.display()
            )));
            break;
        }
    }
    let _ = file.shutdown().await;
    if let Some(err) = failure {
        let _ = tokio::fs::remove_file(part_path).await;
        return Err(err);
    }
    let sha256 = hex_lower(&hasher.finalize());
    sync_file(part_path).await?;
    Ok(Streamed {
        sha256,
        bytes: written,
    })
}
/// Register an accepted chunk: dedupe/conflict-check against the manifest,
/// rename the `.part` into its final `<index>-<digest8>.chunk` name, and
/// persist the on-disk manifest (the resume record). `Ok(false)` = an
/// idempotent duplicate (identical bytes, no state change).
async fn accept_chunk(
    state: &mut UploadState,
    manifest_path: &Path,
    index: u32,
    record: ChunkRecord,
    part_path: &Path,
    final_path: &Path,
) -> Result<bool, ArtifactError> {
    if let Some(existing) = state.chunks.get(&index) {
        if *existing == record {
            // Idempotent re-POST: the caller's part guard discards the
            // duplicate `.part`; no state change.
            return Ok(false);
        }
        // The caller's part guard discards the streamed bytes on conflict.
        return Err(ArtifactError::UploadConflict(format!(
            "chunk {index} already received with a different digest"
        )));
    }
    tokio::fs::rename(part_path, final_path)
        .await
        .map_err(|err| ArtifactError::Storage(format!("rename {}: {err}", part_path.display())))?;
    let bytes = record.bytes;
    state.chunks.insert(index, record);
    state.total_bytes = state.total_bytes.saturating_add(bytes);
    while state.lowest_free < state.chunk_count && state.chunks.contains_key(&state.lowest_free) {
        state.lowest_free += 1;
    }
    write_json_atomic(manifest_path, &SavedManifest::from(&*state)).await?;
    Ok(true)
}

/// Concatenate the received chunks (in index order) into the
/// content-addressed blob, hashing as it streams; publish the sidecar; then
/// remove the upload directory. Called with the upload lock held (see
/// [`Registry`]).
pub(super) async fn finalize_upload(
    reg: &Registry,
    state: &UploadState,
) -> Result<ArtifactInfo, ArtifactError> {
    debug_assert_eq!(
        state.chunks.values().map(|r| r.bytes).sum::<u64>(),
        state.total_bytes,
        "chunk registry byte accounting"
    );
    let Some(root) = reg.root.clone() else {
        return Err(ArtifactError::StorageUnavailable);
    };
    let dir = reg
        .upload_dir(&state.id)
        .ok_or(ArtifactError::StorageUnavailable)?;
    tokio::fs::create_dir_all(root.join("blobs"))
        .await
        .map_err(|err| ArtifactError::Storage(format!("create blobs dir: {err}")))?;
    // The `.part` lives IN the blobs tree: same filesystem as the rename
    // target (the downloads.rs discipline).
    let part = root.join("blobs").join(format!("{}.part", state.id));
    let mut file = tokio::fs::File::create(&part)
        .await
        .map_err(|err| ArtifactError::Storage(format!("create {}: {err}", part.display())))?;
    let sha256 = {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; STREAM_BUF];
        for (&index, record) in &state.chunks {
            let chunk_path = dir.join(format!(
                "{index}-{}.chunk",
                record.sha256.get(..8).unwrap_or("chunk")
            ));
            let mut chunk_file = tokio::fs::File::open(&chunk_path).await.map_err(|err| {
                ArtifactError::Storage(format!("open {}: {err}", chunk_path.display()))
            })?;
            loop {
                let n = chunk_file.read(&mut buf).await.map_err(|err| {
                    ArtifactError::Storage(format!("read {}: {err}", chunk_path.display()))
                })?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                file.write_all(&buf[..n]).await.map_err(|err| {
                    ArtifactError::Storage(format!("write {}: {err}", part.display()))
                })?;
            }
        }
        file.flush()
            .await
            .map_err(|err| ArtifactError::Storage(format!("flush {}: {err}", part.display())))?;
        file.sync_all()
            .await
            .map_err(|err| ArtifactError::Storage(format!("fsync {}: {err}", part.display())))?;
        hex_lower(&hasher.finalize())
    };
    let target = Registry::blob_path(&root, &sha256);
    publish_blob(&root, &part, &target).await?;
    let info = ArtifactInfo {
        id: sha256.clone(),
        sha256,
        size_bytes: state.total_bytes,
        chunk_count: state.chunk_count,
        content_type: state.content_type.clone(),
    };
    write_json_atomic(&Registry::sidecar_path(&root, &info.sha256), &info).await?;
    let _ = tokio::fs::remove_dir_all(&dir).await;
    Ok(info)
}

/// Land a finalized `.part` at its content-addressed target. Identical
/// bytes always map to the same path, so an existing blob is deduplicated
/// (the new `.part` is discarded) rather than rewritten.
async fn publish_blob(_root: &Path, part: &Path, target: &Path) -> Result<(), ArtifactError> {
    if let Some(parent) = target.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|err| ArtifactError::Storage(format!("create {}: {err}", parent.display())))?;
    }
    if tokio::fs::try_exists(target).await.unwrap_or(false) {
        let _ = tokio::fs::remove_file(part).await;
    } else {
        tokio::fs::rename(part, target)
            .await
            .map_err(|err| ArtifactError::Storage(format!("rename {}: {err}", part.display())))?;
    }
    Ok(())
}

/// Wire the manifest DTO for the current upload state; `artifact` is set
/// exactly when the upload finalized (flipping `status` to `complete`).
pub(super) fn manifest_dto(
    state: &UploadState,
    artifact: Option<ArtifactInfo>,
) -> ArtifactManifest {
    ArtifactManifest {
        upload_id: state.id.clone(),
        chunk_count: state.chunk_count,
        received: state.chunks.keys().copied().collect(),
        chunks: state
            .chunks
            .iter()
            .map(|(&index, record)| ArtifactChunk {
                index,
                sha256: record.sha256.clone(),
                bytes: record.bytes,
            })
            .collect(),
        status: if artifact.is_some() {
            "complete".to_owned()
        } else {
            "uploading".to_owned()
        },
        artifact,
    }
}

/// Single-shot raw-body upload: the whole body is the artifact. Streams to
/// a `.part` in the blobs tree, hashes along the way, renames into its
/// digest path, publishes the sidecar. Returns the artifact descriptor.
pub(super) async fn store_single_shot(
    reg: &Registry,
    content_type: String,
    body: Bytes,
) -> Result<ArtifactInfo, ArtifactError> {
    let Some(root) = reg.root.clone() else {
        return Err(ArtifactError::StorageUnavailable);
    };
    tokio::fs::create_dir_all(root.join("blobs"))
        .await
        .map_err(|err| ArtifactError::Storage(format!("create blobs dir: {err}")))?;
    let token = ulid::Ulid::new().to_string();
    let part = root.join("blobs").join(format!("{token}.part"));
    let mut guard = PartGuard::new(part.clone());
    // The adapter hands over the body as one `Bytes`; the shared write loop
    // still hashes and caps the bytes before they land on disk.
    let chunks: ChunkStream<'static> = Box::pin(tokio_stream::iter(std::iter::once(Ok(body))));
    let streamed = stream_to_file(chunks, &part, None, 0, reg.max_artifact_bytes).await?;
    let target = Registry::blob_path(&root, &streamed.sha256);
    publish_blob(&root, &part, &target).await?;
    guard.disarm(); // renamed, or dedup-discarded by publish_blob
    let info = ArtifactInfo {
        id: streamed.sha256.clone(),
        sha256: streamed.sha256,
        size_bytes: streamed.bytes,
        chunk_count: 1,
        content_type,
    };
    write_json_atomic(&Registry::sidecar_path(&root, &info.sha256), &info).await?;
    Ok(info)
}
/// Declared content type: a single visible-ASCII `type/subtype` value
/// (commas/parameters rejected — the value is echoed into response headers
/// later); default `application/octet-stream`. Active content types are
/// refused here, and GET forces attachment + nosniff as a second layer.
pub(super) fn declared_content_type(headers: &HeaderMap) -> Result<String, ArtifactError> {
    let Some(value) = headers.get(CONTENT_TYPE_HEADER) else {
        return Ok("application/octet-stream".to_owned());
    };
    let raw = value
        .to_str()
        .map_err(|_| ArtifactError::InvalidContentType("not visible ASCII".to_owned()))?
        .trim();
    if raw.is_empty()
        || raw.len() > 100
        || !raw.contains('/')
        || raw.contains(',')
        || raw.contains(';')
    {
        return Err(ArtifactError::InvalidContentType(format!(
            "unusable content type {raw:?}: want a single type/subtype value"
        )));
    }
    let lowered = raw.to_ascii_lowercase();
    if ACTIVE_CONTENT_TYPES.contains(&lowered.as_str())
        || (lowered.starts_with("text/") && lowered.ends_with("+xml"))
    {
        return Err(ArtifactError::InvalidContentType(format!(
            "active content type {raw:?} is not allowed for artifacts"
        )));
    }
    Ok(raw.to_owned())
}

/// Parse `X-Chunk-Count`: required when starting a chunked upload, in
/// `1..=MAX_CHUNK_COUNT`. The bound keeps index space and finalize work finite.
fn declared_chunk_count(headers: &HeaderMap) -> Result<u32, ArtifactError> {
    let raw = headers
        .get(CHUNK_COUNT_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|raw| !raw.is_empty())
        .ok_or_else(|| {
            ArtifactError::InvalidChunkCount(
                "chunked uploads require X-Chunk-Count: the total number of chunks".to_owned(),
            )
        })?;
    raw.parse::<u32>()
        .ok()
        .filter(|&count| (1..=MAX_CHUNK_COUNT).contains(&count))
        .ok_or_else(|| {
            ArtifactError::InvalidChunkCount(format!(
                "X-Chunk-Count {raw:?} is not an integer in 1..={MAX_CHUNK_COUNT}"
            ))
        })
}
/// Create a fresh upload session (directory + on-disk manifest + live map
/// entry).
async fn create_upload_session(
    reg: &Registry,
    chunk_count: u32,
    content_type: String,
) -> Result<Arc<Mutex<UploadState>>, ArtifactError> {
    let id = ulid::Ulid::new().to_string();
    let dir = reg
        .upload_dir(&id)
        .ok_or(ArtifactError::StorageUnavailable)?;
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|err| ArtifactError::Storage(format!("create {}: {err}", dir.display())))?;
    let fresh = SavedManifest {
        upload_id: id.clone(),
        chunk_count,
        content_type: content_type.clone(),
        total_bytes: 0,
        chunks: BTreeMap::new(),
    };
    write_json_atomic(&dir.join("manifest.json"), &fresh).await?;
    let state = Arc::new(Mutex::new(UploadState {
        id: id.clone(),
        chunk_count,
        content_type,
        chunks: BTreeMap::new(),
        total_bytes: 0,
        lowest_free: 0,
    }));
    reg.uploads.lock().await.insert(id, Arc::clone(&state));
    Ok(state)
}

/// Resolve (or create) the upload session for a chunked request; everything
/// downstream serializes on the returned state's lock. The flag is true only
/// when THIS request created the session, so only then is cleanup on error
/// required — a resumed session must stay available for a later retry.
pub(super) async fn resolve_upload_session(
    reg: &Registry,
    headers: &HeaderMap,
    content_type: String,
) -> Result<(Arc<Mutex<UploadState>>, bool), ArtifactError> {
    let resume_id = headers
        .get(UPLOAD_ID_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|raw| !raw.is_empty());
    reg.sweep_abandoned_uploads(resume_id).await;
    if let Some(id) = resume_id {
        let state = reg
            .upload(id)
            .await?
            .ok_or_else(|| ArtifactError::UploadNotFound(id.to_owned()))?;
        Ok((state, false))
    } else {
        let chunk_count = declared_chunk_count(headers)?;
        let state = create_upload_session(reg, chunk_count, content_type).await?;
        Ok((state, true))
    }
}

/// A resumed request re-declaring a different count is a conflict, not a
/// silent redefinition.
pub(super) fn check_declared_count(
    state: &UploadState,
    headers: &HeaderMap,
) -> Result<(), ArtifactError> {
    if let Some(raw) = headers
        .get(CHUNK_COUNT_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        && raw != state.chunk_count
    {
        return Err(ArtifactError::UploadConflict(format!(
            "X-Chunk-Count {raw} does not match the session's declared {}",
            state.chunk_count
        )));
    }
    Ok(())
}

/// Chunk index for one incoming part: the explicit `X-Chunk-Index` wins,
/// otherwise the lowest unreceived index — insertion order never matters.
pub(super) fn chunk_index_for(
    state: &UploadState,
    explicit: Option<u32>,
) -> Result<u32, ArtifactError> {
    match explicit {
        Some(index) => Ok(index),
        None if state.lowest_free < state.chunk_count => Ok(state.lowest_free),
        None => Err(ArtifactError::UploadConflict(
            "all chunks received; no free index for an untagged part".to_owned(),
        )),
    }
}

/// Stream one multipart part to its `.part`, then register it (dedupe /
/// conflict check + rename + manifest persistence).
pub(super) async fn store_one_chunk(
    reg: &Registry,
    state: &mut UploadState,
    dir: &Path,
    index: u32,
    data: Bytes,
) -> Result<(), ArtifactError> {
    let token = ulid::Ulid::new().to_string();
    let part_path = dir.join(format!("{index}-{token}.chunk.part"));
    let mut part = PartGuard::new(part_path.clone());
    // Per-chunk cap + remaining artifact budget; the stream aborts at
    // whichever trips first, naming the right cap.
    let chunks: ChunkStream<'_> = Box::pin(tokio_stream::iter(std::iter::once(Ok(data))));
    let streamed = stream_to_file(
        chunks,
        &part_path,
        Some(CHUNK_MAX_BYTES),
        state.total_bytes,
        reg.max_artifact_bytes,
    )
    .await?;
    if streamed.bytes == 0 {
        return Err(ArtifactError::EmptyChunk(index));
    }
    let chunk_suffix = streamed.sha256.get(..8).unwrap_or("chunk").to_owned();
    let final_path = dir.join(format!("{index}-{chunk_suffix}.chunk"));
    let committed = accept_chunk(
        state,
        &dir.join("manifest.json"),
        index,
        ChunkRecord {
            sha256: streamed.sha256,
            bytes: streamed.bytes,
        },
        &part_path,
        &final_path,
    )
    .await?;
    if committed {
        // Renamed into place; the guard has nothing left to remove.
        part.disarm();
    }
    Ok(())
}
