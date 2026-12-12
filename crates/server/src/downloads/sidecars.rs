use std::path::{Path, PathBuf};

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
pub(super) async fn record_meta(meta_path: &Path, job: &Job, negotiated: &Negotiated) {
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

/// Count stale `*.part` files under the managed models root (startup log
/// only — they are deliberately kept for resume, never swept).
pub fn count_stale_parts(root: Option<&Path>) -> usize {
    let Some(root) = root else {
        return 0;
    };
    let mut count = 0;
    walk_parts(root, 0, &mut count);
    count
}

/// Recursive `*.part` counter (bounded depth; `models/{kind}/file.part`).
fn walk_parts(dir: &Path, depth: usize, out: &mut usize) {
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
            *out += 1;
        }
    }
}
