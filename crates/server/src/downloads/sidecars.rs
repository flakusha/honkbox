use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use super::resume::Negotiated;
use super::state::{Job, META_SUFFIX, PART_SUFFIX, PartMeta};

/// Delete `.part` + meta sidecar (best effort; used on cancel and commit).
pub(super) async fn remove_sidecars(target: &Path) {
    let _ = tokio::fs::remove_file(with_suffix(target, PART_SUFFIX)).await;
    let _ = tokio::fs::remove_file(with_suffix(target, META_SUFFIX)).await;
}

/// `<final><suffix>` sibling path (same directory → same filesystem).
pub(super) fn with_suffix(target: &Path, suffix: &str) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Persist/refresh the meta sidecar after the headers land (so a crash
/// mid-body is resumable against the negotiated validator + total).
pub(super) async fn record_meta(
    meta_path: &Path,
    job: &Job,
    negotiated: &Negotiated,
    resolved_url: &str,
    auth_dropped: Option<&str>,
) {
    // The resolved CDN URL is provenance only, and still query-stripped:
    // signed URLs rotate, so resume identity stays the redacted source plus
    // the pinned validator.
    let resolved_url = (resolved_url != job.url).then(|| super::options::strip_query(resolved_url));
    write_meta(
        meta_path,
        &PartMeta {
            // The REDACTED source (query/fragment stripped): sidecars never
            // carry the internal query. Resume identity compares against
            // the same redacted form.
            url: job.state_source.clone(),
            etag: negotiated.etag.clone(),
            bytes_total: negotiated.total,
            sha256: negotiated.expected_sha.clone(),
            resolved_url,
            auth_dropped: auth_dropped.map(str::to_owned),
        },
    )
    .await;
}

/// Read + parse the meta sidecar; any failure means "no usable resume
/// state" (a cold restart overwrites it).
pub(super) async fn read_meta(path: &Path) -> Option<PartMeta> {
    let raw = tokio::fs::read_to_string(path).await.ok()?;
    serde_json::from_str(&raw).ok()
}

/// Persist the meta sidecar (tiny file, sync write; failure only loses
/// resumability of a *future* crash and is logged).
pub(super) async fn write_meta(path: &Path, meta: &PartMeta) {
    match serde_json::to_string(meta) {
        Ok(json) => {
            if let Err(err) = tokio::fs::write(path, json).await {
                tracing::warn!(path = %path.display(), %err, "download meta write failed");
            }
        }
        Err(err) => tracing::warn!(%err, "download meta encode failed"),
    }
}

/// Count stale `*.part` files under the managed models root (startup log;
/// the age-bounded sweep is [`sweep_stale_parts`]).
#[must_use]
pub fn count_stale_parts(root: Option<&Path>) -> usize {
    parts_under(root).len()
}

/// Startup sweep age for orphaned `.part` partials: one week. The threshold
/// is an explicit policy constant, not an implicit default: nothing is ever
/// removed when [`sweep_stale_parts`] is given `None`.
pub const STALE_PART_MAX_AGE: Duration = Duration::from_hours(7 * 24);

/// Outcome of one [`sweep_stale_parts`] pass.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SweepReport {
    /// Removed `.part` targets (the final path; its meta sibling went too).
    pub removed: Vec<PathBuf>,
    /// Partials kept because a live job owns their destination.
    pub kept_live: usize,
    /// Partials kept because they are younger than the threshold, or their
    /// age could not be read (an unprovable age never deletes bytes).
    pub kept_young: usize,
}

/// Sweep orphaned `.part` + `.part.meta.json` pairs under the managed models
/// root. `max_age = None` disables the sweep entirely (no file is removed);
/// a partial whose destination is claimed by a live job always survives,
/// whatever its age. Destination identity is the lexical target path, the
/// same key `DownloadManager`'s destination claims use.
pub fn sweep_stale_parts(
    root: Option<&Path>,
    max_age: Option<Duration>,
    live: &HashSet<PathBuf>,
    now: SystemTime,
) -> SweepReport {
    let mut report = SweepReport::default();
    let (Some(root), Some(max_age)) = (root, max_age) else {
        return report;
    };
    for part in parts_under(Some(root)) {
        let Some(target) = part
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .and_then(|name| name.strip_suffix(PART_SUFFIX))
            .map(|stem| part.with_file_name(stem))
        else {
            continue;
        };
        if live.contains(&target) {
            report.kept_live += 1;
            continue;
        }
        let aged = std::fs::metadata(&part)
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_some_and(|age| age >= max_age);
        if !aged {
            report.kept_young += 1;
            continue;
        }
        if std::fs::remove_file(&part).is_ok() {
            let _ = std::fs::remove_file(with_suffix(&target, META_SUFFIX));
            report.removed.push(target);
        }
    }
    report
}

/// Every `*.part` file under `root` (bounded depth).
fn parts_under(root: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(root) = root {
        walk_parts(root, 0, &mut out);
    }
    out
}

/// Recursive `*.part` collector (bounded depth; `models/{kind}/file.part`).
fn walk_parts(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_parts(&path, depth + 1, out);
        } else if path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|name| name.ends_with(PART_SUFFIX))
        {
            out.push(path);
        }
    }
}
