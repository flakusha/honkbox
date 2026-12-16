//! Machine-temp root for every honkbox scratch path.
//!
//! Precedence: `$HONKBOX_TMP_ROOT` (non-blank), else `$LOOP_LORE_TMP_ROOT`
//! (non-blank), else the process temp dir. The `honkbox` app folder always
//! sits below the base — never a bare entry directly under the temp dir, so
//! one host-wide sweep can reason about the whole tree.
//!
//! Two shapes, both under `<root>/<subsystem>`:
//! - [`bucket_dir`] — the shared parent for files the caller names itself
//!   (decode PNGs, spill files, staged images).
//! - [`scratch_dir`] — a unique leaf directory the caller owns and removes.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// The honkbox scratch root: `<base>/honkbox`.
#[must_use]
pub fn tmp_root() -> PathBuf {
    let base = std::env::var("HONKBOX_TMP_ROOT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            std::env::var("LOOP_LORE_TMP_ROOT")
                .ok()
                .filter(|v| !v.trim().is_empty())
        })
        .map_or_else(std::env::temp_dir, PathBuf::from);
    base.join("honkbox")
}

/// Create `<root>/<subsystem>` (mode `0700`) and return it. The caller names
/// the entries inside, so nothing here is unique.
///
/// # Errors
/// When the directory cannot be created.
pub fn bucket_dir(subsystem: &str) -> std::io::Result<PathBuf> {
    let root = tmp_root();
    std::fs::create_dir_all(&root)?;
    restrict(&root);
    let dir = root.join(subsystem);
    std::fs::create_dir_all(&dir)?;
    restrict(&dir);
    Ok(dir)
}

/// A unique scratch directory: `<root>/<subsystem>/<pid>-<nanos>`.
///
/// `subsystem` is one path segment. The parents are created with mode
/// `0700`; the leaf uses `create_dir` (fail-if-exists, a few nanos retries)
/// so two processes can never share it. The caller owns cleanup.
///
/// # Errors
/// When no unique leaf can be created.
pub fn scratch_dir(subsystem: &str) -> std::io::Result<PathBuf> {
    let parent = bucket_dir(subsystem)?;
    let pid = std::process::id();
    for attempt in 0..8u32 {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let leaf = if attempt == 0 {
            format!("{pid}-{stamp}")
        } else {
            format!("{pid}-{stamp}-{attempt}")
        };
        let dir = parent.join(leaf);
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                restrict(&dir);
                return Ok(dir);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("no unique scratch dir under {}", parent.display()),
    ))
}

/// Best-effort `0700` on a directory this process just created.
#[cfg(unix)]
fn restrict(dir: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
}

#[cfg(not(unix))]
fn restrict(_dir: &std::path::Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_is_the_app_folder_and_leaves_are_unique() {
        let root = tmp_root();
        assert_eq!(root.file_name().and_then(|n| n.to_str()), Some("honkbox"));
        let bucket = bucket_dir("tmp-selftest").expect("bucket");
        assert!(bucket.starts_with(&root));
        let a = scratch_dir("tmp-selftest").expect("leaf a");
        let b = scratch_dir("tmp-selftest").expect("leaf b");
        assert_ne!(a, b);
        assert_eq!(a.parent(), Some(bucket.as_path()));
        let _ = std::fs::remove_dir_all(&bucket);
    }
}
