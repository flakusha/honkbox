//! Named curated bootstrap profiles over the existing per-artifact download
//! plan/enqueue contract. The table is small, explicit and pinned: every role
//! carries an immutable 40-hex revision and a 64-hex sha256 digest; no
//! discovery and no user-supplied profile definitions live here.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use honkbox_api_types::{
    DownloadAccepted, DownloadBootstrapItemState, DownloadBootstrapPlanItem,
    DownloadBootstrapUnknownSize, DownloadDryRunPlan, DownloadKind, DownloadProfileAccepted,
    DownloadProvider, DownloadRequest, DownloadStatus,
};

use crate::downloads::{DownloadManager, EnqueueError};

/// Named error code: the requested profile is not in the curated table.
pub(crate) const ERROR_CODE_UNKNOWN_PROFILE: &str = "bootstrap_unknown_profile";
/// Named error code: a profile request also carried artifact fields.
pub(crate) const ERROR_CODE_MIXED_REQUEST: &str = "bootstrap_mixed_request";
/// Named error code: a curated row lacks an immutable revision or digest.
pub(crate) const ERROR_CODE_UNPINNED_ARTIFACT: &str = "bootstrap_unpinned_artifact";
/// Named error code: a destination conflict was found before enqueue.
pub(crate) const ERROR_CODE_DESTINATION_CONFLICT: &str = "bootstrap_destination_conflict";
/// Named error code: planning through the existing download manager failed.
pub(crate) const ERROR_CODE_PLAN_FAILED: &str = "bootstrap_plan_failed";
/// Named error code: enqueue through the existing download path failed.
pub(crate) const ERROR_CODE_ENQUEUE_FAILED: &str = "bootstrap_enqueue_failed";
/// Named error code: a profile request also carried ordinary artifact fields.
pub(crate) const ERROR_CODE_MIXED_REQUEST: &str = "bootstrap_mixed_request";

/// One curated role row: expands to exactly one pinned `DownloadRequest`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CuratedRole {
    /// Stable role name referenced by profiles.
    pub(crate) role: &'static str,
    /// Hugging Face repo id (`owner/name`).
    pub(crate) repo: &'static str,
    /// Repo-relative file path (or exact `path` request when `use_path`).
    pub(crate) file: &'static str,
    /// Managed download kind/destination.
    pub(crate) kind: DownloadKind,
    /// Immutable 40-lowercase-hex commit revision.
    pub(crate) revision: &'static str,
    /// Published 64-lowercase-hex sha256 digest.
    pub(crate) sha256: &'static str,
    /// True to request `path` (subdirectory/relative destination) instead of
    /// legacy `file` (basename destination).
    pub(crate) use_path: bool,
}

/// Curated bootstrap roles. Keep this table small, explicit and reviewable.
pub(crate) const CURATED_ROLES: &[CuratedRole] = &[
    CuratedRole {
        role: "chat-tiny",
        repo: "ggml-org/models",
        file: "tinyllamas/stories260K.gguf",
        kind: DownloadKind::Llm,
        revision: "499bc8821c6b12b4e53c5bffcb21ec206f212d81",
        sha256: "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d",
        use_path: false,
    },
    CuratedRole {
        role: "tts-kokoro-weights",
        repo: "hexgrad/Kokoro-82M",
        file: "kokoro-v1_0.pth",
        kind: DownloadKind::Tts,
        revision: "f3ff3571791e39611d31c381e3a41a3af07b4987",
        sha256: "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4",
        use_path: false,
    },
    CuratedRole {
        role: "tts-kokoro-voice",
        repo: "hexgrad/Kokoro-82M",
        file: "voices/af_heart.pt",
        kind: DownloadKind::Tts,
        revision: "f3ff3571791e39611d31c381e3a41a3af07b4987",
        sha256: "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff",
        use_path: true,
    },
];

/// One named bootstrap profile: an ordered list of curated role names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProfileDef {
    /// Profile name accepted by expand/dry-run/submit.
    pub(crate) name: &'static str,
    /// Curated role names in expansion order.
    pub(crate) roles: &'static [&'static str],
}

/// Curated bootstrap profiles. Keep this table small, explicit and reviewable.
pub(crate) const PROFILES: &[ProfileDef] = &[
    ProfileDef {
        name: "starter",
        roles: &["chat-tiny", "tts-kokoro-weights", "tts-kokoro-voice"],
    },
    ProfileDef {
        name: "tts-kokoro",
        roles: &["tts-kokoro-weights", "tts-kokoro-voice"],
    },
    ProfileDef {
        name: "chat-tiny",
        roles: &["chat-tiny"],
    },
];

/// One expanded profile item: role label + exact pinned download request.
#[derive(Debug, Clone)]
pub(crate) struct BootstrapItem {
    /// Role label reported in dry-run/submission results.
    pub(crate) role: String,
    /// Exact request submitted through the existing download path.
    pub(crate) request: DownloadRequest,
}

/// Per-item aggregate dry-run state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BootstrapItemState {
    /// Artifact is missing and would be transferred.
    Transfer,
    /// Every file already exists and its bytes match the pinned digest.
    AlreadyPresent,
    /// Exact duplicate of an earlier item's verified identity.
    Duplicate,
}

/// One item in an aggregate bootstrap dry-run report.
#[derive(Debug, Clone)]
pub(crate) struct BootstrapItemReport {
    /// Role label from the expanded item.
    pub(crate) role: String,
    /// Request that produced this plan (used by submit to loop the existing
    /// enqueue path).
    pub(crate) request: DownloadRequest,
    /// Existing per-item dry-run plan.
    pub(crate) dry_run: DownloadDryRunPlan,
    /// Aggregate state for this item.
    pub(crate) state: BootstrapItemState,
    /// First role carrying the same verified identity, when duplicate.
    pub(crate) duplicate_of: Option<String>,
}

/// One artifact path whose source reported no byte size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BootstrapUnknownSize {
    /// Role owning the file.
    pub(crate) role: String,
    /// File path as reported by the per-item dry-run plan.
    pub(crate) path: String,
}

/// Aggregate dry-run report for one profile/request list.
#[derive(Debug, Clone)]
pub(crate) struct BootstrapDryRun {
    /// Profile label or caller-provided batch name.
    pub(crate) profile: String,
    /// Per-item plans, duplicates retained with `Duplicate` state.
    pub(crate) items: Vec<BootstrapItemReport>,
    /// Known bytes that would transfer (excludes already-present files and
    /// unknown-size files).
    pub(crate) bytes_to_transfer: u64,
    /// Actual bytes already present and verified (never transfer bytes).
    pub(crate) bytes_already_present: u64,
    /// Files whose size is unknown; never coerced to zero.
    pub(crate) unknown_sizes: Vec<BootstrapUnknownSize>,
}

/// One accepted download from submit mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BootstrapAccepted {
    /// Role label whose request was accepted.
    pub(crate) role: String,
    /// Acceptance from the existing download manager.
    pub(crate) accepted: honkbox_api_types::DownloadAccepted,
}

/// Result of submit mode: one accepted entry per unique artifact.
#[derive(Debug, Clone)]
pub(crate) struct BootstrapSubmission {
    /// Profile label or caller-provided batch name.
    pub(crate) profile: String,
    /// Accepted downloads (duplicates collapsed before enqueue).
    pub(crate) accepted: Vec<BootstrapAccepted>,
}

/// Named bootstrap planning/submission errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BootstrapError {
    /// The requested profile or role is absent from the curated table.
    UnknownProfile(String),
    /// A curated row lacks an immutable revision or digest.
    UnpinnedArtifact {
        /// Offending role.
        role: String,
        /// Why the row was refused.
        reason: String,
    },
    /// A destination already exists with a different digest, is a directory,
    /// or collides with another item's different identity.
    DestinationConflict {
        /// Offending role.
        role: String,
        /// Destination path (or relative file path).
        path: String,
        /// Conflict detail.
        reason: String,
    },
    /// Per-item planning through the existing download manager failed.
    Plan {
        /// Offending role.
        role: String,
        /// Underlying manager rejection.
        source: EnqueueError,
    },
    /// Enqueue through the existing download path failed.
    Enqueue {
        /// Offending role.
        role: String,
        /// Underlying manager rejection.
        source: EnqueueError,
        /// Downloads already accepted before this failure (side effects not lost).
        accepted: Vec<BootstrapAccepted>,
    },
}

impl BootstrapError {
    /// Stable machine-readable error code.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::UnknownProfile(_) => ERROR_CODE_UNKNOWN_PROFILE,
            Self::UnpinnedArtifact { .. } => ERROR_CODE_UNPINNED_ARTIFACT,
            Self::DestinationConflict { .. } => ERROR_CODE_DESTINATION_CONFLICT,
            Self::Plan { .. } => ERROR_CODE_PLAN_FAILED,
            Self::Enqueue { .. } => ERROR_CODE_ENQUEUE_FAILED,
        }
    }
}

impl fmt::Display for BootstrapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownProfile(name) => write!(f, "unknown bootstrap profile {name:?}"),
            Self::UnpinnedArtifact { role, reason } => {
                write!(f, "bootstrap artifact {role:?} is unpinned: {reason}")
            }
            Self::DestinationConflict { role, path, reason } => write!(
                f,
                "bootstrap destination conflict for {role:?} at {path:?}: {reason}"
            ),
            Self::Plan { role, source } => {
                write!(f, "bootstrap plan failed for {role:?}: {source}")
            }
            Self::Enqueue { role, source, .. } => {
                write!(f, "bootstrap enqueue failed for {role:?}: {source}")
            }
        }
    }
}

impl Error for BootstrapError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Plan { source, .. } | Self::Enqueue { source, .. } => Some(source),
            Self::UnknownProfile(_)
            | Self::UnpinnedArtifact { .. }
            | Self::DestinationConflict { .. } => None,
        }
    }
}

fn is_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Validate one curated role's immutable revision + digest and build its
/// exact request. `use_path` chooses `path` (subdirectory destination)
/// instead of legacy `file` (basename destination).
pub(crate) fn pinned_request(
    role_label: &str,
    repo: &str,
    file: &str,
    kind: DownloadKind,
    revision: &str,
    sha256: &str,
    use_path: bool,
) -> Result<DownloadRequest, BootstrapError> {
    if repo.is_empty() || file.is_empty() {
        return Err(BootstrapError::UnpinnedArtifact {
            role: role_label.to_owned(),
            reason: "missing repo or file".to_owned(),
        });
    }
    if !is_hex(revision, 40) {
        return Err(BootstrapError::UnpinnedArtifact {
            role: role_label.to_owned(),
            reason: format!("revision must be 40 lowercase hex characters, got {revision:?}"),
        });
    }
    if !is_hex(sha256, 64) {
        return Err(BootstrapError::UnpinnedArtifact {
            role: role_label.to_owned(),
            reason: format!("sha256 must be 64 lowercase hex characters, got {sha256:?}"),
        });
    }
    Ok(DownloadRequest {
        hf_kind: None,
        repo: Some(repo.to_owned()),
        file: if use_path {
            None
        } else {
            Some(file.to_owned())
        },
        url: None,
        kind,
        provider: Some(DownloadProvider::Hf),
        revision: Some(revision.to_owned()),
        path: if use_path {
            Some(file.to_owned())
        } else {
            None
        },
        allow_patterns: Vec::new(),
        ignore_patterns: Vec::new(),
        destination_root: None,
        token_env: None,
        token: None,
        expected_sha256: Some(sha256.to_owned()),
        dry_run: None,
        resume: None,
        profile: None,
    })
}

fn role_by_name(name: &str) -> Option<&'static CuratedRole> {
    CURATED_ROLES.iter().find(|role| role.role == name)
}

/// Expand a named profile into its exact pinned download requests.
pub(crate) fn expand_profile(name: &str) -> Result<Vec<BootstrapItem>, BootstrapError> {
    let profile = PROFILES
        .iter()
        .find(|profile| profile.name == name)
        .ok_or_else(|| BootstrapError::UnknownProfile(name.to_owned()))?;
    let mut items = Vec::with_capacity(profile.roles.len());
    for role_name in profile.roles {
        let role = role_by_name(role_name).ok_or_else(|| {
            BootstrapError::UnknownProfile(format!("{name}: missing role {role_name}"))
        })?;
        let request = pinned_request(
            role.role,
            role.repo,
            role.file,
            role.kind,
            role.revision,
            role.sha256,
            role.use_path,
        )?;
        items.push(BootstrapItem {
            role: role.role.to_owned(),
            request,
        });
    }
    Ok(items)
}

struct PlannedFile {
    dest: PathBuf,
    display: String,
    bytes_total: Option<u64>,
    expected_sha256: Option<String>,
}

/// Resolve the destination of one dry-run file by reusing the manager's
/// existing confined path helper (same validation as enqueue).
fn resolve_dest(
    manager: &DownloadManager,
    role: &str,
    request: &DownloadRequest,
    dry: &DownloadDryRunPlan,
) -> Result<Vec<PlannedFile>, BootstrapError> {
    let tree = !request.allow_patterns.is_empty() || !request.ignore_patterns.is_empty();
    let base = request.destination_root.as_deref();
    let mut out = Vec::with_capacity(dry.files.len());
    for file in &dry.files {
        let rel = if tree {
            file.path.clone()
        } else if let Some(path) = request.path.as_deref() {
            path.to_owned()
        } else if let Some(name) = request.file.as_deref() {
            name.rsplit('/').next().unwrap_or(name).to_owned()
        } else {
            file.path.clone()
        };
        let joined = match base {
            Some(root) => format!("{root}/{rel}"),
            None => rel,
        };
        let dest = manager
            .managed_file(request.kind, &joined)
            .map_err(|source| BootstrapError::Plan {
                role: role.to_owned(),
                source,
            })?;
        out.push(PlannedFile {
            dest,
            display: file.path.clone(),
            bytes_total: file.bytes_total,
            expected_sha256: file.expected_sha256.clone(),
        });
    }
    Ok(out)
}

fn plan_identity(
    provider: DownloadProvider,
    revision: Option<&str>,
    files: &[PlannedFile],
) -> String {
    let mut identity = format!("{provider:?}|{}|", revision.unwrap_or(""));
    for file in files {
        identity.push_str(&file.dest.display().to_string());
        identity.push('=');
        identity.push_str(file.expected_sha256.as_deref().unwrap_or(""));
        identity.push(';');
    }
    identity
}

/// Aggregate dry-run: reuse the existing per-item `prepare`/dry-run plan,
/// dedupe by verified identity, refuse destination conflicts before any
/// enqueue, and report transfer/present/unknown byte accounting explicitly.
#[allow(clippy::too_many_lines)] // one linear pass keeps conflict/dedupe/byte accounting reviewable together
pub(crate) async fn dry_run_items(
    manager: &Arc<DownloadManager>,
    profile: &str,
    items: &[BootstrapItem],
) -> Result<BootstrapDryRun, BootstrapError> {
    let mut seen_identity: HashMap<String, String> = HashMap::new();
    let mut seen_dest: HashMap<PathBuf, String> = HashMap::new();
    let mut reports = Vec::with_capacity(items.len());
    let mut bytes_to_transfer = 0_u64;
    let mut bytes_already_present = 0_u64;
    let mut unknown_sizes = Vec::new();

    for item in items {
        let dry_run = manager
            .dry_run(item.request.clone())
            .await
            .map_err(|source| BootstrapError::Plan {
                role: item.role.clone(),
                source,
            })?;
        if dry_run.provider == DownloadProvider::Hf
            && !dry_run
                .revision
                .as_deref()
                .is_some_and(|revision| is_hex(revision, 40))
        {
            return Err(BootstrapError::UnpinnedArtifact {
                role: item.role.clone(),
                reason: "resolved plan has no immutable 40-hex revision".to_owned(),
            });
        }
        let files = resolve_dest(manager, &item.role, &item.request, &dry_run)?;
        for file in &files {
            if !file
                .expected_sha256
                .as_deref()
                .is_some_and(|sha| is_hex(sha, 64))
            {
                return Err(BootstrapError::UnpinnedArtifact {
                    role: item.role.clone(),
                    reason: format!("resolved file {:?} has no pinned digest", file.display),
                });
            }
        }
        let identity = plan_identity(dry_run.provider, dry_run.revision.as_deref(), &files);
        if let Some(first_role) = seen_identity.get(&identity) {
            reports.push(BootstrapItemReport {
                role: item.role.clone(),
                request: item.request.clone(),
                dry_run,
                state: BootstrapItemState::Duplicate,
                duplicate_of: Some(first_role.clone()),
            });
            continue;
        }
        seen_identity.insert(identity.clone(), item.role.clone());

        for file in &files {
            if let Some(other_role) = seen_dest.get(&file.dest) {
                return Err(BootstrapError::DestinationConflict {
                    role: item.role.clone(),
                    path: file.dest.display().to_string(),
                    reason: format!(
                        "also claimed by role {other_role:?} with a different identity"
                    ),
                });
            }
            seen_dest.insert(file.dest.clone(), item.role.clone());
        }

        let mut all_present = true;
        for file in &files {
            let expected_sha = file.expected_sha256.as_deref().unwrap_or_default();
            match file.dest.symlink_metadata() {
                Ok(meta) if meta.is_dir() => {
                    return Err(BootstrapError::DestinationConflict {
                        role: item.role.clone(),
                        path: file.dest.display().to_string(),
                        reason: "destination exists as a directory".to_owned(),
                    });
                }
                Ok(meta) if meta.is_file() => {
                    let got = manager.hash_existing(&file.dest).await.map_err(|source| {
                        BootstrapError::Plan {
                            role: item.role.clone(),
                            source,
                        }
                    })?;
                    if got.as_deref() != Some(expected_sha) {
                        return Err(BootstrapError::DestinationConflict {
                            role: item.role.clone(),
                            path: file.dest.display().to_string(),
                            reason: format!(
                                "existing file digest {} does not match pinned {expected_sha}",
                                got.as_deref().unwrap_or("<unreadable>")
                            ),
                        });
                    }
                    bytes_already_present = bytes_already_present.saturating_add(meta.len());
                }
                Ok(_) => {
                    return Err(BootstrapError::DestinationConflict {
                        role: item.role.clone(),
                        path: file.dest.display().to_string(),
                        reason: "destination exists but is not a regular file".to_owned(),
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    all_present = false;
                    match file.bytes_total {
                        Some(bytes) => {
                            bytes_to_transfer = bytes_to_transfer.saturating_add(bytes);
                        }
                        None => unknown_sizes.push(BootstrapUnknownSize {
                            role: item.role.clone(),
                            path: file.display.clone(),
                        }),
                    }
                }
                Err(err) => {
                    return Err(BootstrapError::DestinationConflict {
                        role: item.role.clone(),
                        path: file.dest.display().to_string(),
                        reason: format!("cannot inspect destination: {err}"),
                    });
                }
            }
        }
        reports.push(BootstrapItemReport {
            role: item.role.clone(),
            request: item.request.clone(),
            dry_run,
            state: if all_present {
                BootstrapItemState::AlreadyPresent
            } else {
                BootstrapItemState::Transfer
            },
            duplicate_of: None,
        });
    }

    Ok(BootstrapDryRun {
        profile: profile.to_owned(),
        items: reports,
        bytes_to_transfer,
        bytes_already_present,
        unknown_sizes,
    })
}

/// Aggregate dry-run for one named curated profile.
pub(crate) async fn dry_run_profile(
    manager: &Arc<DownloadManager>,
    profile: &str,
) -> Result<BootstrapDryRun, BootstrapError> {
    let items = expand_profile(profile)?;
    dry_run_items(manager, profile, &items).await
}

/// Submit one pinned item list after re-running the aggregate dry-run, so a
/// destination conflict refuses before the first enqueue. Every unique item
/// loops [`DownloadManager::enqueue`], the exact call the existing
/// `POST /v1/downloads` handler makes: no second downloader or extra route.
pub(crate) async fn submit_items(
    manager: &Arc<DownloadManager>,
    profile: &str,
    items: &[BootstrapItem],
) -> Result<BootstrapSubmission, BootstrapError> {
    let plan = dry_run_items(manager, profile, items).await?;
    let mut accepted = Vec::new();
    for item in plan.items {
        if item.state == BootstrapItemState::Duplicate {
            continue;
        }
        let role = item.role;
        let outcome =
            manager
                .enqueue(item.request)
                .await
                .map_err(|source| BootstrapError::Enqueue {
                    role: role.clone(),
                    source,
                    accepted: accepted.clone(),
                })?;
        accepted.push(BootstrapAccepted {
            role,
            accepted: outcome,
        });
    }
    Ok(BootstrapSubmission {
        profile: profile.to_owned(),
        accepted,
    })
}

/// Submit one named curated profile through [`submit_items`].
pub(crate) async fn submit_profile(
    manager: &Arc<DownloadManager>,
    profile: &str,
) -> Result<BootstrapSubmission, BootstrapError> {
    let items = expand_profile(profile)?;
    submit_items(manager, profile, &items).await
}

impl BootstrapDryRun {
    /// Project the aggregate report onto the existing HTTP dry-run DTO using
    /// additive optional fields; no new route or response family is added.
    pub(crate) fn to_download_plan(&self) -> DownloadDryRunPlan {
        let mut files = Vec::new();
        let mut notes = Vec::new();
        let mut items = Vec::with_capacity(self.items.len());
        for item in &self.items {
            if item.state == BootstrapItemState::Duplicate {
                notes.push(format!(
                    "{}: duplicate of {}",
                    item.role,
                    item.duplicate_of.as_deref().unwrap_or("<unknown>")
                ));
            } else {
                files.extend(item.dry_run.files.iter().cloned());
                for note in &item.dry_run.notes {
                    notes.push(format!("{}: {note}", item.role));
                }
            }
            items.push(DownloadBootstrapPlanItem {
                role: item.role.clone(),
                state: match item.state {
                    BootstrapItemState::Transfer => DownloadBootstrapItemState::Transfer,
                    BootstrapItemState::AlreadyPresent => {
                        DownloadBootstrapItemState::AlreadyPresent
                    }
                    BootstrapItemState::Duplicate => DownloadBootstrapItemState::Duplicate,
                },
                duplicate_of: item.duplicate_of.clone(),
            });
        }
        DownloadDryRunPlan {
            provider: self
                .items
                .first()
                .map_or(DownloadProvider::Hf, |item| item.dry_run.provider),
            revision: None,
            files,
            notes,
            profile: Some(self.profile.clone()),
            bytes_to_transfer: Some(self.bytes_to_transfer),
            bytes_already_present: Some(self.bytes_already_present),
            unknown_sizes: self
                .unknown_sizes
                .iter()
                .map(|unknown| DownloadBootstrapUnknownSize {
                    role: unknown.role.clone(),
                    path: unknown.path.clone(),
                })
                .collect(),
            items,
        }
    }
}

impl BootstrapSubmission {
    /// Project the submission onto the additive profile acceptance DTO.
    pub(crate) fn to_download_accepted(&self) -> DownloadAccepted {
        let downloads: Vec<DownloadProfileAccepted> = self
            .accepted
            .iter()
            .map(|item| DownloadProfileAccepted {
                role: item.role.clone(),
                id: item.accepted.id.clone(),
                state: item.accepted.state,
            })
            .collect();
        let first = downloads.first();
        DownloadAccepted {
            id: first.map_or_else(String::new, |item| item.id.clone()),
            state: first.map_or(DownloadStatus::Queued, |item| item.state),
            profile: Some(self.profile.clone()),
            downloads,
        }
    }
}
