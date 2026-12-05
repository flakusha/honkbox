use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn fixture_dir() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("honkbox-link-source-negative-{nanos}"));
    fs::create_dir_all(dir.join("lib")).expect("fixture lib dir");
    fs::create_dir_all(dir.join("include")).expect("fixture include dir");
    dir
}

#[test]
fn invalid_identity_stops_before_command_execution() {
    let dir = fixture_dir();
    // A manifest missing target_triple: the gate must reject it before the
    // wrapped command (a stand-in for cargo's C++ build) ever runs.
    fs::write(
        dir.join("honkbox-lib-identity.toml"),
        "source_rev = 0123456789abcdef\npatch_hashes = \nkind = static\n",
    )
    .expect("fixture manifest");
    let marker = dir.join("COMMAND_RAN");
    let fake_cargo = dir.join("fake-cargo");
    fs::write(
        &fake_cargo,
        format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
    )
    .expect("fixture command");
    fs::set_permissions(&fake_cargo, fs::Permissions::from_mode(0o755)).expect("fixture mode");

    let output = Command::new(env!("CARGO_BIN_EXE_native-lib-source"))
        .args(["ort", "--", fake_cargo.to_str().expect("utf8 path")])
        .env(
            "HONKBOX_ORT_LINK_SOURCE",
            format!("system:{}", dir.display()),
        )
        .output()
        .expect("gate runs");

    assert!(!output.status.success(), "invalid identity was accepted");
    assert!(!marker.exists(), "command ran before identity validation");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("target_triple"),
        "unhelpful error: {stderr}"
    );
}
