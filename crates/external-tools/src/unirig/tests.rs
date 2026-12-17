use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn scratch(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("external-tools-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-unirig-{}-{}-{tag}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

#[cfg(unix)]
fn fake_binary(tag: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = scratch(tag);
    let path = dir.join("unirig");
    let staged = dir.join("unirig.staged");
    std::fs::write(&staged, script).expect("fake binary");
    let mut perms = std::fs::metadata(&staged).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&staged, perms).expect("chmod");
    std::fs::rename(staged, &path).expect("rename");
    path
}

#[test]
fn a_missing_rigger_is_a_named_not_installed_status() {
    let bin = scratch("missing").join("no-such-unirig");
    let status = status(&bin, Duration::from_secs(2));
    assert_eq!(status.id, ToolId::Unirig);
    assert_eq!(status.unavailable, Some(Unavailable::NotInstalled));
    assert_eq!(status.capabilities, Vec::new());
}

#[cfg(unix)]
#[test]
fn a_versioned_rigger_is_available() {
    let bin = fake_binary("versioned", "#!/bin/sh\necho 'UniRig 0.3.1'\n");
    let status = status(&bin, Duration::from_secs(2));
    assert!(status.is_available(), "{status:?}");
    assert_eq!(status.version.as_deref(), Some("0.3.1"));
    assert_eq!(status.capabilities, vec![Capability::AutoRig]);
}

#[cfg(unix)]
#[test]
fn a_broken_rigger_is_a_probe_failed_status() {
    let bin = fake_binary(
        "broken",
        "#!/bin/sh\necho 'unirig: bad weights' >&2\nexit 5\n",
    );
    let status = status(&bin, Duration::from_secs(2));
    assert!(
        matches!(status.unavailable, Some(Unavailable::ProbeFailed(_))),
        "{status:?}"
    );
}
