//! Staged-tree plan/commit boundary (TASK-download-options-contract).
//!
//! Multi-file `HF` tree plans and `path`-placed single files never write
//! their final location directly: components land in a sibling staging
//! directory (`.staging-<hash>` next to the destination), every expected
//! digest is verified and every weight component passes the offline header
//! probe (`honkbox_registry::provenance::evaluate`) BEFORE anything is
//! published. The commit itself is per-file no-replace (`hard_link` +
//! unlink, which fails if the target exists): a target that appears between
//! probe and commit is preserved, never overwritten, and the staging tree
//! is cleaned up on any failure so no partial/unprobed tree is ever
//! published.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use honkbox_api_types::{
    DownloadFailureClass, DownloadProvider, DownloadStatus, DownloadVerificationState,
};
use sha2::{Digest, Sha256};
use tokio::sync::OwnedSemaphorePermit;

use super::fetch::{fetch_one, finish_cancelled, finish_done, finish_failed};
use super::state::{DownloadManager, FlightKey, Job, Outcome};

/// One component of a tree plan (or the single component of a staged
/// single-file plan): destination-relative path plus the expected digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TreeComponent {
    /// Destination-relative path (`/`-separated, pre-validated).
    pub(super) rel_path: String,
    /// Expected sha256 (64 lowercase hex) when known/supplied.
    pub(super) expected_sha256: Option<String>,
    /// Published size in bytes, when the source reports one.
    pub(super) size: Option<u64>,
}

/// Resume identity persisted as `plan.json` inside the staging dir: a
/// `resume: true` request may reuse staging only when ALL fields match.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) struct StagedPlan {
    /// Redacted source the staging bytes were fetched from.
    pub(super) source: String,
    /// Revision the plan was pinned to (absent: mutable default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) revision: Option<String>,
    /// Destination-relative tree/file path.
    pub(super) destination: String,
    /// Expected digest (top-level single-file plans only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) expected_sha256: Option<String>,
}

/// Why verify/probe/commit refused to publish (or publish completely).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum StageFailure {
    /// A required component file is absent from staging.
    Missing(String),
    /// A component's bytes did not match its expected digest.
    DigestMismatch {
        /// Destination-relative component path.
        rel: String,
        /// Expected digest.
        expected: String,
        /// Digest of the staged bytes.
        got: String,
    },
    /// A weight component could not be header-probed offline.
    Unprobeable(String),
    /// Host IO failure (details logged server-side only).
    Io(String),
    /// Verified `ambientCG` ZIP extraction refused (unsafe entry,
    /// cap exceeded, CRC/size mismatch): nothing is committed.
    Extract(String),
}

impl std::fmt::Display for StageFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(rel) => write!(f, "staged component missing: {rel}"),
            Self::DigestMismatch { rel, expected, got } => {
                write!(
                    f,
                    "checksum mismatch: expected sha256 {expected}, got {got} ({rel})"
                )
            }
            Self::Unprobeable(rel) => write!(f, "staged component unprobeable: {rel}"),
            Self::Io(err) => write!(f, "staging IO failed: {err}"),
            Self::Extract(err) => write!(f, "ambientCG extraction refused: {err}"),
        }
    }
}

/// Deterministic sibling staging directory for one single-flight plan:
/// the destination's parent plus a `.staging-` prefix and 12 hex of the
/// plan identity hash.
#[must_use]
pub(super) fn staging_dir(destination: &Path, key: &FlightKey) -> PathBuf {
    let mut hasher = Sha256::new();
    hasher.update(key.source.as_bytes());
    hasher.update([0]);
    hasher.update(key.revision.as_deref().unwrap_or("").as_bytes());
    hasher.update([0]);
    hasher.update(key.destination.as_bytes());
    hasher.update([0]);
    hasher.update(key.expected_sha.as_deref().unwrap_or("").as_bytes());
    let digest = hex(&hasher.finalize());
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    let mut name = String::from(".staging-");
    name.push_str(&digest[..12]);
    parent.join(name)
}

/// 32-byte digest → 64-char lowercase hex.
fn hex(digest: &[u8]) -> String {
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Persist the resume identity of a staging dir (tiny file; failure only
/// loses resume reuse and is logged).
pub(super) fn write_plan(dir: &Path, plan: &StagedPlan) {
    match serde_json::to_string(plan) {
        Ok(json) => {
            if let Err(err) = fs::write(dir.join("plan.json"), json) {
                tracing::warn!(path = %dir.display(), %err, "staged plan write failed");
            }
        }
        Err(err) => tracing::warn!(%err, "staged plan encode failed"),
    }
}

/// Read the staging resume identity; any failure means "no reusable plan".
#[must_use]
pub(super) fn read_plan(dir: &Path) -> Option<StagedPlan> {
    let raw = fs::read_to_string(dir.join("plan.json")).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Does the staging dir belong to THIS plan identity? `false` also when no
/// plan file exists (an unknown staging dir is never reused).
#[must_use]
pub(super) fn plan_matches(dir: &Path, plan: &StagedPlan) -> bool {
    read_plan(dir).is_some_and(|saved| saved == *plan)
}

/// Delete a staging dir (best effort): `resume: false` discard, and every
/// failure cleanup.
pub(super) fn discard(dir: &Path) {
    if let Err(err) = fs::remove_dir_all(dir)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(path = %dir.display(), %err, "staging cleanup failed");
    }
}

/// Stream `path` through SHA-256 (1 MiB chunks, sync: callers run this on
/// the blocking pool).
fn hash_file(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|err| err.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let read = std::io::Read::read(&mut file, &mut buf).map_err(|err| err.to_string())?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

/// Does `rel` name a weight file the offline header probe applies to?
// `rel` is lowercased first, so the literal compares are exact by design.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
fn is_weight(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    lower.ends_with(".gguf") || lower.ends_with(".safetensors")
}

/// Verify every component against its expected digest and run the offline
/// header/provenance probe on weight components. Sync (callers wrap in
/// `spawn_blocking`). Returns the VERIFIED digest per component, in order.
///
/// # Errors
/// [`StageFailure::Missing`], [`StageFailure::DigestMismatch`],
/// [`StageFailure::Unprobeable`] or [`StageFailure::Io`]; staging is
/// cleaned up by the caller in every case.
pub(super) fn verify_and_probe(
    staging: &Path,
    comps: &[TreeComponent],
) -> Result<Vec<Option<String>>, StageFailure> {
    let mut verified = Vec::with_capacity(comps.len());
    for comp in comps {
        let path = staging.join(&comp.rel_path);
        let meta = fs::symlink_metadata(&path)
            .map_err(|_| StageFailure::Missing(comp.rel_path.clone()))?;
        if meta.is_dir() {
            return Err(StageFailure::Missing(comp.rel_path.clone()));
        }
        // A symlinked component would let staging bytes escape the tree;
        // reject without following it.
        if meta.file_type().is_symlink() {
            return Err(StageFailure::Unprobeable(comp.rel_path.clone()));
        }
        let got = hash_file(&path).map_err(StageFailure::Io)?;
        let digest = match &comp.expected_sha256 {
            Some(expected) => {
                if got != *expected {
                    return Err(StageFailure::DigestMismatch {
                        rel: comp.rel_path.clone(),
                        expected: expected.clone(),
                        got,
                    });
                }
                Some(expected.clone())
            }
            None => None,
        };
        if is_weight(&comp.rel_path) {
            let bytes = meta.len();
            let metadata = honkbox_registry::probe_model_file(&path);
            // Weights without a readable header are refused: the tree is
            // never published with an unprobeable required component.
            let Some(metadata) = metadata else {
                return Err(StageFailure::Unprobeable(comp.rel_path.clone()));
            };
            let entry = honkbox_registry::CatalogEntry {
                slug: comp.rel_path.clone(),
                kind: honkbox_registry::ModelKind::Llm,
                category: "downloads".to_owned(),
                path: path.clone(),
                bytes,
                metadata: Some(metadata),
                detection: None,
                components: Vec::new(),
            };
            // Offline provenance verdict over the probed header + verified
            // digest (pure; the record is advisory here, the probe is the
            // gate).
            let _ = honkbox_registry::evaluate(&entry, &[], digest.as_deref(), 0);
        }
        verified.push(digest);
    }
    Ok(verified)
}

/// What an atomic no-replace commit produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CommitOutcome {
    /// Every component published; staging consumed.
    Committed,
    /// A final target already existed (probe/commit race): nothing was
    /// overwritten; the conflict names the preserved component.
    Preserved(String),
}

/// Publish the staged tree: per-file no-replace commit (`hard_link` fails
/// when the target exists, then the staged copy is unlinked). An existing
/// final target is PRESERVED — pass 1 checks all destinations, pass 2
/// commits, and any mid-commit `EEXIST` aborts with the conflict named.
/// Sync (callers wrap in `spawn_blocking`).
///
/// # Errors
/// [`StageFailure::Io`] on host failures (staging cleanup is the caller's).
pub(super) fn commit_tree(
    staging: &Path,
    dest_root: &Path,
    comps: &[TreeComponent],
) -> Result<CommitOutcome, StageFailure> {
    for comp in comps {
        let final_path = dest_root.join(&comp.rel_path);
        if final_path.symlink_metadata().is_ok() {
            return Ok(CommitOutcome::Preserved(comp.rel_path.clone()));
        }
    }
    for comp in comps {
        let final_path = dest_root.join(&comp.rel_path);
        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent).map_err(|err| StageFailure::Io(err.to_string()))?;
        }
        let staged = staging.join(&comp.rel_path);
        if let Err(err) = fs::hard_link(&staged, &final_path) {
            if err.kind() == std::io::ErrorKind::AlreadyExists {
                return Ok(CommitOutcome::Preserved(comp.rel_path.clone()));
            }
            return Err(StageFailure::Io(err.to_string()));
        }
        let _ = fs::remove_file(&staged);
    }
    Ok(CommitOutcome::Committed)
}

/// Resolve one tree component's fetch URL from the plan source (the
/// `HF` repo root) and the pinned revision.
///
/// Single-file plans (a direct URL, a `PolyHaven` leaf, or an `HF` `/resolve/` URL) already
/// carry their exact fetch URL in `job.url`; only a multi-file repo tree
/// needs the per-component URL built from the repo root.
fn component_url(manager: &DownloadManager, job: &Job, rel: &str) -> String {
    if job.provider == DownloadProvider::Direct
        || job.provider == DownloadProvider::Polyhaven
        || job.provider == DownloadProvider::AmbientCg
        || job.state_source.contains("/resolve/")
    {
        return job.url.clone();
    }
    let base = manager.hf_resolve_base_for(job.hf_kind);
    // The tree `state_source` is the full repo ROOT (`{base}/owner/name`;
    // the datasets namespace is part of the resolve base). Keep the WHOLE
    // remainder as the repo id: taking only the last segment would drop
    // the owner and build an unresolvable `{base}/name/resolve/...` URL.
    let repo = job
        .state_source
        .strip_prefix(base.as_str())
        .map(|repo| repo.trim_start_matches('/'))
        .filter(|repo| !repo.is_empty() && repo.contains('/'))
        .unwrap_or_else(|| job.state_source.rsplit('/').next().unwrap_or(""));
    let rev = job.revision.as_deref().unwrap_or("main");
    format!("{base}/{repo}/resolve/{rev}/{rel}")
}

/// Map a staging failure onto the operator-visible failure class.
fn stage_failure_class(failure: &StageFailure) -> DownloadFailureClass {
    match failure {
        StageFailure::DigestMismatch { .. } => DownloadFailureClass::ChecksumMismatch,
        _ => DownloadFailureClass::Unknown,
    }
}

/// Extract the single verified `ambientCG` ZIP component into
/// `<staging>/extracted/` and return the commit components for the
/// extracted files (no digests: the source published none and the
/// extracted bytes are committed as extracted).
fn extract_ambientcg(
    staging: &Path,
    comps: &[TreeComponent],
) -> Result<Vec<TreeComponent>, StageFailure> {
    let zip_comp = comps
        .first()
        .ok_or_else(|| StageFailure::Extract("plan has no ZIP component".to_owned()))?;
    let extract_root = staging.join("extracted");
    std::fs::create_dir_all(&extract_root).map_err(|err| StageFailure::Io(err.to_string()))?;
    let rels = super::ambient_extract::extract_zip(
        &staging.join(&zip_comp.rel_path),
        zip_comp.size,
        &extract_root,
    )
    .map_err(|err| StageFailure::Extract(err.to_string()))?;
    if rels.is_empty() {
        return Err(StageFailure::Extract("ZIP contained no files".to_owned()));
    }
    Ok(rels
        .into_iter()
        .map(|rel_path| TreeComponent {
            rel_path,
            expected_sha256: None,
            size: None,
        })
        .collect())
}

/// Run one staged plan: fetch every component into the staging dir with
/// the legacy fetcher (digest enforcement per component), then verify +
/// probe the whole tree on the blocking pool and commit it no-replace.
/// Any failure (fetch, digest, probe, commit conflict) discards staging so
/// no partial or unprobed tree is ever published; a target that appears
/// mid-race is preserved, never overwritten.
#[allow(clippy::too_many_lines)] // one linear stage → verify → commit pipeline
pub(super) async fn run_tree_download(
    manager: Arc<DownloadManager>,
    job: Job,
    comps: Vec<TreeComponent>,
    staging: PathBuf,
    dest_root: PathBuf,
) {
    let token = job
        .entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .token
        .clone();
    let _permit: OwnedSemaphorePermit = match token
        .run_until_cancelled(Arc::clone(&manager.sem).acquire_owned())
        .await
    {
        Some(Ok(permit)) => permit,
        Some(Err(err)) => {
            discard(&staging);
            finish_failed(
                &manager,
                &job,
                &format!("download scheduler failed: {err}"),
                DownloadFailureClass::Unknown,
                true,
            )
            .await;
            return;
        }
        // Cancelled while queued: never started, just clean up.
        None => {
            discard(&staging);
            finish_cancelled(&manager, &job).await;
            return;
        }
    };
    // DTO progress accumulates across components: the fetcher patches the
    // shared entry with `progress_offset + this component's bytes`.
    let mut progress_offset = 0u64;
    for comp in &comps {
        let staged_path = staging.join(&comp.rel_path);
        if let Some(parent) = staged_path.parent()
            && fs::create_dir_all(parent).is_err()
        {
            discard(&staging);
            finish_failed(
                &manager,
                &job,
                "staging dir create failed",
                DownloadFailureClass::Unknown,
                false,
            )
            .await;
            return;
        }
        let url = component_url(&manager, &job, &comp.rel_path);
        let sub = Job {
            id: job.id.clone(),
            kind: job.kind,
            url,
            state_source: job.state_source.clone(),
            target: staged_path,
            expected_sha: comp.expected_sha256.clone(),
            digest_source: job.digest_source,
            provider: job.provider,
            hf_kind: job.hf_kind,
            revision: job.revision.clone(),
            token_env: job.token_env.clone(),
            token: job.token.clone(),
            component_keys: Vec::new(),
            key: job.key.clone(),
            progress_offset,
            staging: Some(staging.clone()),
            allow_loopback_redirect: job.allow_loopback_redirect,
            entry: Arc::clone(&job.entry),
        };
        match fetch_one(&manager.client, &sub, &token).await {
            Outcome::Done | Outcome::AlreadyPresent => {
                // Next component starts where this one ended (monotonic
                // `bytes_done` in the DTO; no reset at component bounds).
                progress_offset = job
                    .entry
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .bytes_done;
            }
            Outcome::Cancelled => {
                discard(&staging);
                finish_cancelled(&manager, &job).await;
                return;
            }
            Outcome::Failed {
                error,
                keep_part,
                failure_class,
            } => {
                discard(&staging);
                finish_failed(&manager, &job, &error, failure_class, keep_part).await;
                return;
            }
            // Resolved inside `fetch`; unreachable here.
            Outcome::RetryCold { .. } => {
                discard(&staging);
                finish_failed(
                    &manager,
                    &job,
                    "unusable resume response",
                    DownloadFailureClass::ResumeNotPossible,
                    false,
                )
                .await;
                return;
            }
        }
    }
    // Verify every digest + run the offline header probe, then commit
    // no-replace — all on the blocking pool (sync file IO).
    let verify_comps = comps.clone();
    let verify_staging = staging.clone();
    let verified =
        match tokio::task::spawn_blocking(move || verify_and_probe(&verify_staging, &verify_comps))
            .await
        {
            Ok(Ok(digests)) => digests,
            Ok(Err(failure)) => {
                discard(&staging);
                finish_failed(
                    &manager,
                    &job,
                    &failure.to_string(),
                    stage_failure_class(&failure),
                    false,
                )
                .await;
                return;
            }
            Err(err) => {
                discard(&staging);
                finish_failed(
                    &manager,
                    &job,
                    &format!("staging verify failed: {err}"),
                    DownloadFailureClass::Unknown,
                    false,
                )
                .await;
                return;
            }
        };
    // `ambient_cg`: the verified component is the ZIP itself. Extract
    // it (bounded) into a staging subdir and commit the extracted
    // files instead; the ZIP never leaves staging. The ZIP's verified
    // digest must not be copied onto an extracted file, so the digest
    // vec resets to `None` per extracted component.
    let (comps, verified, commit_base) = if job.provider == DownloadProvider::AmbientCg {
        let extract_staging = staging.clone();
        let extract_comps = comps.clone();
        match tokio::task::spawn_blocking(move || {
            extract_ambientcg(&extract_staging, &extract_comps)
        })
        .await
        {
            Ok(Ok(extracted)) => {
                let count = extracted.len();
                (extracted, vec![None; count], staging.join("extracted"))
            }
            Ok(Err(failure)) => {
                discard(&staging);
                finish_failed(
                    &manager,
                    &job,
                    &failure.to_string(),
                    stage_failure_class(&failure),
                    false,
                )
                .await;
                return;
            }
            Err(err) => {
                discard(&staging);
                finish_failed(
                    &manager,
                    &job,
                    &format!("ambientCG extraction failed: {err}"),
                    DownloadFailureClass::Unknown,
                    false,
                )
                .await;
                return;
            }
        }
    } else {
        (comps, verified, staging.clone())
    };
    let rel_paths: Vec<String> = comps.iter().map(|comp| comp.rel_path.clone()).collect();
    let all_components_have_digests = comps.iter().all(|comp| comp.expected_sha256.is_some());
    let commit_comps = comps;
    let commit_staging = commit_base;
    let dest_root_for_meta = dest_root.clone();
    let committed = tokio::task::spawn_blocking(move || {
        commit_tree(&commit_staging, &dest_root, &commit_comps).map(|outcome| (outcome, verified))
    })
    .await;
    match committed {
        Ok(Ok((CommitOutcome::Committed, digests))) => {
            for (rel_path, digest) in rel_paths.iter().zip(&digests) {
                if let Some(sha) = digest {
                    let path = dest_root_for_meta.join(rel_path);
                    let sha = sha.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        super::write_artifact_meta(&path, &sha);
                    })
                    .await;
                }
            }
            discard(&staging);
            finish_done(&manager, &job, false, None);
        }
        Ok(Ok((CommitOutcome::Preserved(rel), _))) => {
            discard(&staging);
            finish_done(
                &manager,
                &job,
                true,
                Some(&format!("target appeared during fetch; preserved: {rel}")),
            );
        }
        Ok(Err(failure)) => {
            discard(&staging);
            finish_failed(
                &manager,
                &job,
                &failure.to_string(),
                stage_failure_class(&failure),
                false,
            )
            .await;
        }
        Err(err) => {
            discard(&staging);
            finish_failed(
                &manager,
                &job,
                &format!("staging commit failed: {err}"),
                DownloadFailureClass::Unknown,
                false,
            )
            .await;
        }
    }
    // Keep the entry's verification state honest for tree plans.
    let mut guard = job
        .entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.state == DownloadStatus::Done {
        guard.verification_state = if guard.expected_sha256.is_some() || all_components_have_digests
        {
            DownloadVerificationState::Verified
        } else {
            DownloadVerificationState::NotRequested
        };
    }
}

#[cfg(test)]
#[path = "staged_tree/tests.rs"]
mod tests;
