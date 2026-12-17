//! Unit coverage for the staging plan/commit boundary (sync, tmpdir only).

use super::*;
use std::fs;

fn key(source: &str, destination: &str) -> FlightKey {
    FlightKey {
        provider: honkbox_api_types::DownloadProvider::Hf,
        source: source.to_owned(),
        revision: None,
        destination: destination.to_owned(),
        expected_sha: None,
    }
}

fn comp(rel: &str, sha: Option<&str>) -> TreeComponent {
    TreeComponent {
        rel_path: rel.to_owned(),
        expected_sha256: sha.map(str::to_owned),
        size: None,
    }
}

#[test]
fn staging_dir_is_sibling_and_deterministic() {
    let dest = "/tmp/whatever/models/llm/tree".to_owned();
    let dir = staging_dir(Path::new(&dest), &key("s", "d"));
    assert_eq!(dir.parent(), Some(Path::new("/tmp/whatever/models/llm")));
    assert!(
        dir.file_name()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|name| name.starts_with(".staging-"))
    );
    assert_eq!(dir, staging_dir(Path::new(&dest), &key("s", "d")));
    assert_ne!(dir, staging_dir(Path::new(&dest), &key("other", "d")));
}

#[test]
fn plan_identity_is_persisted_and_compared() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("hb-staged-plan-test");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("dir");
    let plan = StagedPlan {
        source: "https://example.com/r".to_owned(),
        revision: Some("a".repeat(40)),
        destination: "tree".to_owned(),
        expected_sha256: None,
    };
    write_plan(&root, &plan);
    assert!(plan_matches(&root, &plan));
    let different = StagedPlan {
        source: "https://example.com/other".to_owned(),
        ..plan.clone()
    };
    assert!(!plan_matches(&root, &different));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn verify_refuses_missing_and_mismatched_components() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("hb-staged-verify-test");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("dir");
    // Missing component.
    assert_eq!(
        verify_and_probe(&root, &[comp("a.bin", None)]),
        Err(StageFailure::Missing("a.bin".to_owned()))
    );
    // Digest mismatch.
    fs::write(root.join("a.bin"), b"hello").expect("file");
    assert!(matches!(
        verify_and_probe(&root, &[comp("a.bin", Some(&"a".repeat(64)))]),
        Err(StageFailure::DigestMismatch { .. })
    ));
    // A symlinked component is rejected without following it.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("/etc/hostname", root.join("link.bin")).expect("symlink");
        assert!(matches!(
            verify_and_probe(&root, &[comp("link.bin", None)]),
            Err(StageFailure::Unprobeable(_))
        ));
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn unprobeable_weights_are_refused() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("hb-staged-probe-test");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("dir");
    fs::write(root.join("model.gguf"), b"not a gguf").expect("file");
    assert!(matches!(
        verify_and_probe(&root, &[comp("model.gguf", None)]),
        Err(StageFailure::Unprobeable(_))
    ));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn commit_is_no_replace_and_preserves_existing_targets() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("hb-staged-commit-test");
    let staging = root.join(".staging-x");
    let dest = root.join("tree");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&staging).expect("staging");
    fs::create_dir_all(&dest).expect("dest");
    fs::write(staging.join("a.bin"), b"aaa").expect("staged");
    let comps = [comp("a.bin", None)];
    assert_eq!(
        commit_tree(&staging, &dest, &comps),
        Ok(CommitOutcome::Committed)
    );
    assert_eq!(fs::read(dest.join("a.bin")).expect("final"), b"aaa");
    assert!(!staging.join("a.bin").exists(), "staged copy consumed");
    // A pre-existing target is preserved (probe/commit race): staged bytes
    // replace nothing.
    fs::write(staging.join("a.bin"), b"NEW").expect("staged2");
    assert_eq!(
        commit_tree(&staging, &dest, &comps),
        Ok(CommitOutcome::Preserved("a.bin".to_owned()))
    );
    assert_eq!(fs::read(dest.join("a.bin")).expect("untouched"), b"aaa");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn discard_removes_the_staging_tree() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("hb-staged-discard-test");
    fs::create_dir_all(&root).expect("dir");
    fs::write(root.join("x"), b"x").expect("file");
    discard(&root);
    assert!(!root.exists());
    discard(&root); // idempotent
}
