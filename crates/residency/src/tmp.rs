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
    create_private(&root, true)?;
    let dir = root.join(subsystem);
    create_private(&dir, true)?;
    Ok(dir)
}

/// A unique scratch directory: `<root>/<subsystem>/<pid>-<nanos>`.
///
/// `subsystem` is one path segment. The parents are created with mode
/// `0700`; the leaf is created non-recursively with mode `0700` and
/// fail-if-exists (a few nanos retries) so two processes can never share
/// it. The caller owns cleanup.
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
        // Fail-if-exists is preserved: a non-recursive `DirBuilder::create`
        // is `create_dir` under the hood and errors on an existing leaf.
        match create_private(&dir, false) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("no unique scratch dir under {}", parent.display()),
    ))
}

/// Create a directory with mode `0700` applied by the creating syscall
/// itself (no umask-wide window between `create` and `chmod`). Existing
/// directories keep their mode; `restrict` below still clamps those
/// best-effort. Non-recursive (`recursive = false`) preserves the
/// fail-if-exists contract of the scratch leaf.
#[cfg(unix)]
fn create_private(dir: &std::path::Path, recursive: bool) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    let mut builder = std::fs::DirBuilder::new();
    builder.mode(0o700);
    if recursive {
        builder.recursive(true);
    }
    builder.create(dir)?;
    restrict(dir);
    Ok(())
}

/// Non-Unix std cannot set a creation mode; the post-create chmod remains
/// the best available option there.
#[cfg(not(unix))]
fn create_private(dir: &std::path::Path, recursive: bool) -> std::io::Result<()> {
    if recursive {
        std::fs::create_dir_all(dir)?;
    } else {
        std::fs::create_dir(dir)?;
    }
    restrict(dir);
    Ok(())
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
