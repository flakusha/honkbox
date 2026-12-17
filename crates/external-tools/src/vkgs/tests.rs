use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

/// Unique per-test scratch directory; nothing is shared between tests.
fn scratch(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("external-tools-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-vkgs-{}-{}-{tag}",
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
    let path = dir.join("vkgs");
    let staged = dir.join("vkgs.staged");
    std::fs::write(&staged, script).expect("fake binary");
    let mut perms = std::fs::metadata(&staged).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&staged, perms).expect("chmod");
    std::fs::rename(staged, &path).expect("rename");
    path
}

#[cfg(unix)]
#[test]
fn a_versioned_binary_reports_the_sequencefile_contract() {
    let bin = fake_binary(
        "versioned",
        "#!/bin/sh\necho 'vk_gaussian_splatting 1.4.0'\n",
    );
    let status = status(&bin, Duration::from_secs(2));
    assert!(status.is_available(), "{status:?}");
    assert_eq!(status.version.as_deref(), Some("1.4.0"));
    assert!(status.capabilities.contains(&Capability::SplatRender));
    assert!(status.capabilities.contains(&Capability::Sequencefile));
    let details: Vec<&str> = status.capabilities.iter().map(Capability::as_str).collect();
    let contract = details
        .iter()
        .find(|detail| detail.contains("SEQUENCE"))
        .expect("contract detail");
    for flag in ["--activateCameraPreset", "--pipeline", "--screenshot"] {
        assert!(contract.contains(flag), "{contract}");
    }
}

#[cfg(unix)]
#[test]
fn help_output_is_an_honest_version_fallback() {
    let bin = fake_binary(
        "help-only",
        "#!/bin/sh\nif [ \"$1\" = \"--help\" ]; then echo 'vk_gaussian_splatting 0.9'; exit 0; fi\nexit 2\n",
    );
    let version = probe(&bin, Duration::from_secs(2)).expect("probe").0;
    assert_eq!(version, "0.9");
}

#[test]
fn a_missing_binary_is_a_named_not_installed_status() {
    let bin = scratch("missing").join("no-such-vkgs");
    let status = status(&bin, Duration::from_secs(2));
    assert_eq!(status.id, ToolId::SplatRenderer);
    assert_eq!(status.unavailable, Some(Unavailable::NotInstalled));
    assert!(status.version.is_none());
    assert_eq!(status.capabilities, Vec::new());
}

#[cfg(unix)]
#[test]
fn a_broken_binary_is_a_probe_failed_status() {
    let bin = fake_binary("broken", "#!/bin/sh\necho 'vk: no device' >&2\nexit 3\n");
    let status = status(&bin, Duration::from_secs(2));
    assert!(
        matches!(status.unavailable, Some(Unavailable::ProbeFailed(_))),
        "{status:?}"
    );
}
