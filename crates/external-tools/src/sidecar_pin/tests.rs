//! Deterministic unit tests for the sidecar pin (fake binaries only; no
//! real external tool is ever downloaded or required in CI).

use std::fs::Permissions;
use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A tiny fake executable in a fresh temp dir; returns its path.
///
/// Every call gets a unique path (counter suffix) even for an identical body:
/// callers may rewrite their file, and tests run in parallel.
fn fake_binary(body: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = honkbox_residency::bucket_dir("external-tools-tests")
        .expect("tmp bucket")
        .join(format!("sidecar-pin-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join(format!(
        "tool-{:x}-{}",
        sha_fingerprint(body),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, body).expect("write fake binary");
    std::fs::set_permissions(&path, Permissions::from_mode(0o755)).expect("chmod");
    path
}

fn sha_fingerprint(body: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in body.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[test]
fn a_real_file_yields_its_own_sha256_and_the_contract_class() {
    let body = "#!/bin/sh\necho 1.2.3\n";
    let path = fake_binary(body);
    let pin = pin_sidecar("blender", &path, "4.5.0").expect("pin");
    assert_eq!(pin.version, "4.5.0");
    assert_eq!(
        pin.binary_sha256,
        crate::recipe::sha256_hex(body.as_bytes())
    );
    assert_eq!(pin.determinism_class, "contract");
    assert_ne!(pin.determinism_class, "bitexact");
    assert_eq!(pin.tool, "blender");
}

#[test]
fn a_symlink_resolves_to_the_real_artefact() {
    let body = "#!/bin/sh\nexit 0\n";
    let real = fake_binary(body);
    let link = real.with_extension("link");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");
    let resolved = resolve_binary(&link).expect("resolved");
    assert_eq!(resolved, std::fs::canonicalize(&real).expect("canonical"));
}

#[test]
fn flipping_one_byte_changes_the_digest() {
    let path = fake_binary("#!/bin/sh\necho 1.2.3\n");
    let before = pin_sidecar("tool", &path, "1.2.3")
        .expect("pin")
        .binary_sha256;
    std::fs::write(&path, "#!/bin/sh\necho 1.2.4\n").expect("rewrite");
    let after = pin_sidecar("tool", &path, "1.2.3")
        .expect("pin")
        .binary_sha256;
    assert_ne!(before, after);
    assert_eq!(before.len(), 64);
}

#[test]
fn floating_tags_are_refused_cleanly() {
    for tag in [
        "latest",
        "nightly",
        "main",
        "canary",
        "",
        "  ",
        "beta-latest",
        "stable",
        "*",
        "x",
        "1.0-nightly",
        "snapshot",
        "rolling",
        "tip",
        "unstable",
    ] {
        let error = validate_immutable_version(tag).expect_err(tag);
        assert!(matches!(error, PinError::FloatingPin(_)), "{tag:?}");
    }
}

#[test]
fn exact_versions_pass_validation() {
    for version in ["4.5.0", "v2.10.1", "7.1.1-38", "2026.1.2", "0.5.0"] {
        validate_immutable_version(version).expect(version);
    }
}

#[test]
fn an_explicit_missing_path_is_unavailable() {
    let error = resolve_binary(Path::new("/nonexistent/tool-bin")).expect_err("missing");
    assert!(matches!(error, PinError::Unavailable(_)));
}

#[test]
fn a_bare_name_missing_from_path_is_unavailable() {
    let error = resolve_binary(Path::new("definitely-not-on-path-honkbox")).expect_err("missing");
    assert!(matches!(error, PinError::Unavailable(_)));
}

#[test]
fn pin_or_maps_each_failure_onto_the_callers_taxonomy() {
    let mapped = pin_or(
        "tool",
        Path::new("/nonexistent/bin"),
        "1.0",
        |name| format!("unavailable {name}"),
        |reason| format!("floating {reason}"),
        |reason| format!("io {reason}"),
    )
    .expect_err("unavailable");
    assert_eq!(mapped, "unavailable /nonexistent/bin");

    let floating = pin_or(
        "tool",
        Path::new("/bin/sh"),
        "latest",
        |name| format!("unavailable {name}"),
        |reason| format!("floating {reason}"),
        |reason| format!("io {reason}"),
    )
    .expect_err("floating");
    assert_eq!(floating, "floating latest");
}
