use super::{
    ARTIFACT_META_SUFFIX, ArtifactDigestError, STALE_PART_MAX_AGE, StampDigestMemo, SweepReport,
    artifact_sha256, count_stale_parts, sweep_stale_parts, verified_artifact_sha256,
    write_artifact_meta,
};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Unique scratch dir per test: the command line sets `TMPDIR` to the
/// worktree's `.tmp/`, so `std::env::temp_dir()` lands there.
fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("honkbox-downloads-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch dir created");
    dir
}

fn write_model(path: &Path, bytes: &[u8]) {
    let mut file = fs::File::create(path).expect("model file created");
    file.write_all(bytes).expect("model bytes written");
}

fn digest_of(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

fn sidecar_of(target: &Path) -> PathBuf {
    let mut name = target.file_name().expect("named target").to_owned();
    name.push(ARTIFACT_META_SUFFIX);
    target.with_file_name(name)
}

fn read_sidecar(target: &Path) -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(sidecar_of(target)).expect("sidecar readable"))
        .expect("sidecar valid JSON")
}

#[test]
fn no_sidecar_hashes_and_records_local() {
    let dir = scratch_dir("no-sidecar");
    let target = dir.join("model.gguf");
    write_model(&target, b"weights-v1");
    let digest = verified_artifact_sha256(&target).expect("digest computed");
    assert_eq!(digest, digest_of(b"weights-v1"));
    let sidecar = read_sidecar(&target);
    assert_eq!(sidecar["sha256"], serde_json::json!(digest));
    assert_eq!(sidecar["origin"], "local");
    assert_eq!(sidecar["bytes"], serde_json::json!(10u64));
    assert!(sidecar["mtime_secs"].is_u64() && sidecar["mtime_nanos"].is_u64());
}

#[test]
fn same_length_replacement_changes_digest() {
    let dir = scratch_dir("replacement");
    let target = dir.join("model.gguf");
    write_model(&target, b"weights-v1");
    let before = verified_artifact_sha256(&target).expect("first digest");
    write_model(&target, b"weights-v2");
    fs::File::options()
        .write(true)
        .open(&target)
        .expect("reopen")
        .set_modified(SystemTime::now() + Duration::from_secs(3600))
        .expect("mtime bumped");
    let after = verified_artifact_sha256(&target).expect("second digest");
    assert_eq!(after, digest_of(b"weights-v2"));
    assert_ne!(before, after);
}

#[test]
fn legacy_sidecar_is_upgraded_in_place() {
    let dir = scratch_dir("legacy");
    let target = dir.join("model.gguf");
    write_model(&target, b"weights-v1");
    let true_digest = digest_of(b"weights-v1");
    fs::write(
        sidecar_of(&target),
        format!("{{\"sha256\":\"{true_digest}\"}}"),
    )
    .expect("legacy sidecar written");
    assert_eq!(
        artifact_sha256(&target).as_deref(),
        Some(true_digest.as_str())
    );
    let got = verified_artifact_sha256(&target).expect("digest");
    assert_eq!(got, true_digest);
    let sidecar = read_sidecar(&target);
    assert_eq!(sidecar["origin"], "source");
    assert!(sidecar["bytes"].is_u64());
    assert_eq!(
        artifact_sha256(&target).as_deref(),
        Some(true_digest.as_str())
    );
}

#[test]
fn stale_sidecar_yields_none_then_true_digest() {
    let dir = scratch_dir("stale");
    let target = dir.join("model.gguf");
    write_model(&target, b"weights-v1");
    assert_eq!(
        verified_artifact_sha256(&target).ok().as_deref(),
        Some(digest_of(b"weights-v1").as_str())
    );
    write_model(&target, b"weights-v2");
    fs::File::options()
        .write(true)
        .open(&target)
        .expect("reopen")
        .set_modified(SystemTime::now() + Duration::from_secs(3600))
        .expect("mtime bumped");
    assert_eq!(artifact_sha256(&target), None);
    let got = verified_artifact_sha256(&target).expect("true digest");
    assert_eq!(got, digest_of(b"weights-v2"));
    let sidecar = read_sidecar(&target);
    assert_eq!(sidecar["sha256"], serde_json::json!(got));
    assert_eq!(sidecar["origin"], "local");
}

#[test]
fn local_sidecar_is_invisible_to_artifact_sha256() {
    let dir = scratch_dir("local-sidecar");
    let target = dir.join("model.gguf");
    write_model(&target, b"weights-v1");
    let digest = verified_artifact_sha256(&target).expect("digest computed");
    assert_eq!(artifact_sha256(&target), None);
    // Still reusable through the verified reader: the stamp matches.
    assert_eq!(verified_artifact_sha256(&target).expect("again"), digest);
}

/// A pin digest is a digest of the bytes on disk: no sidecar is consulted
/// or written, and a replaced file is re-hashed.
#[test]
fn verified_from_bytes_ignores_sidecars_and_follows_replacement() {
    let dir = scratch_dir("pin-digest");
    let target = dir.join("model.gguf");
    write_model(&target, b"weights-v1");
    // A publisher-style sidecar claiming other bytes must not win.
    write_artifact_meta(&target, "0".repeat(64).as_str());
    let memo = StampDigestMemo::new();
    assert_eq!(
        memo.verified_from_bytes(&target).expect("digest"),
        digest_of(b"weights-v1")
    );
    assert_eq!(read_sidecar(&target)["sha256"], "0".repeat(64));

    write_model(&target, b"weights-v2");
    fs::File::options()
        .write(true)
        .open(&target)
        .expect("reopen")
        .set_modified(SystemTime::now() + Duration::from_secs(3600))
        .expect("mtime bumped");
    assert_eq!(
        memo.verified_from_bytes(&target).expect("re-hashed"),
        digest_of(b"weights-v2")
    );
    assert_eq!(
        memo.verified_from_bytes(&target).expect("memoized"),
        digest_of(b"weights-v2")
    );
}

#[test]
fn download_commit_sidecar_round_trips() {
    let dir = scratch_dir("commit");
    let target = dir.join("model.gguf");
    write_model(&target, b"weights-v1");
    let digest = digest_of(b"weights-v1");
    write_artifact_meta(&target, &digest);
    assert_eq!(artifact_sha256(&target).as_deref(), Some(digest.as_str()));
    assert_eq!(verified_artifact_sha256(&target).expect("digest"), digest);
    let sidecar = read_sidecar(&target);
    assert_eq!(sidecar["origin"], "source");
}

#[test]
fn missing_file_is_io_error() {
    let dir = scratch_dir("missing");
    let target = dir.join("absent.gguf");
    assert!(matches!(
        verified_artifact_sha256(&target),
        Err(ArtifactDigestError::Io(_))
    ));
}

#[test]
fn malformed_sidecar_is_treated_as_absent() {
    let dir = scratch_dir("malformed");
    let target = dir.join("model.gguf");
    write_model(&target, b"weights-v1");
    fs::write(sidecar_of(&target), "not json at all").expect("junk sidecar written");
    let digest = verified_artifact_sha256(&target).expect("digest computed");
    assert_eq!(digest, digest_of(b"weights-v1"));
    assert_eq!(read_sidecar(&target)["sha256"], serde_json::json!(digest));
}

#[test]
fn matching_local_sidecar_stays_local() {
    let dir = scratch_dir("local-stays-local");
    let target = dir.join("model.gguf");
    write_model(&target, b"weights-v1");
    let digest = digest_of(b"weights-v1");
    // A `local` sidecar whose stamp no longer matches but whose digest
    // equals the freshly computed one must NOT promote to `source`:
    // it was never publisher-verified.
    let stale = serde_json::json!({
        "sha256": digest,
        "origin": "local",
        "bytes": 1u64,
        "mtime_secs": 1u64,
        "mtime_nanos": 1u64,
    });
    fs::write(sidecar_of(&target), stale.to_string()).expect("local sidecar written");
    assert_eq!(verified_artifact_sha256(&target).expect("digest"), digest);
    assert_eq!(read_sidecar(&target)["origin"], "local");
}

fn set_mtime(path: &Path, mtime: SystemTime) {
    fs::File::options()
        .write(true)
        .open(path)
        .expect("reopen")
        .set_modified(mtime)
        .expect("mtime set");
}

/// Once the memo has verified a path it never goes back to the sidecar:
/// a replacement wearing the first stamp — here because the previous
/// refresh could not be written — matches the stale sidecar, so only a
/// full hash can tell.
#[test]
fn memo_hashes_once_a_path_has_changed() {
    let dir = scratch_dir("memo-changed");
    let target = dir.join("model.gguf");
    let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000);
    write_model(&target, b"weights-v1");
    set_mtime(&target, base);
    let memo = StampDigestMemo::new();
    assert_eq!(
        memo.verified(&target).expect("first"),
        digest_of(b"weights-v1")
    );
    let first_sidecar = fs::read_to_string(sidecar_of(&target)).expect("sidecar readable");
    write_model(&target, b"weights-v2");
    set_mtime(&target, base + Duration::from_secs(60));
    assert_eq!(
        memo.verified(&target).expect("second"),
        digest_of(b"weights-v2")
    );
    fs::write(sidecar_of(&target), first_sidecar).expect("stale sidecar restored");
    write_model(&target, b"weights-v3");
    set_mtime(&target, base);
    assert_eq!(
        memo.verified(&target).expect("third"),
        digest_of(b"weights-v3")
    );
}

/// A replacement that keeps length and mtime — an in-place rewrite
/// (new ctime) or a preserving copy renamed over the path (new inode)
/// — is still told apart from the verified bytes.
#[cfg(unix)]
#[test]
fn memo_rejects_a_same_stamp_replacement() {
    let dir = scratch_dir("memo-same-stamp");
    let target = dir.join("model.gguf");
    let mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000);
    write_model(&target, b"weights-v1");
    set_mtime(&target, mtime);
    let memo = StampDigestMemo::new();
    assert_eq!(
        memo.verified(&target).expect("first"),
        digest_of(b"weights-v1")
    );
    // The kernel stamps ctime on coarse clock ticks: step past one so
    // the rewrite gets a ctime distinct from the one before it.
    std::thread::sleep(Duration::from_millis(50));
    write_model(&target, b"weights-v2");
    set_mtime(&target, mtime);
    assert_eq!(
        memo.verified(&target).expect("rewritten"),
        digest_of(b"weights-v2")
    );
    let staged = dir.join("staged.gguf");
    write_model(&staged, b"weights-v3");
    set_mtime(&staged, mtime);
    fs::rename(&staged, &target).expect("rename over the path");
    assert_eq!(
        memo.verified(&target).expect("replaced"),
        digest_of(b"weights-v3")
    );
}

/// Aged orphan partials are reclaimed with their meta sidecar; the sweep
/// reports exactly what it removed.
#[test]
fn aged_orphan_partial_is_swept_with_its_meta() {
    let dir = scratch_dir("sweep-aged");
    let target = dir.join("model.gguf");
    let part = dir.join("model.gguf.part");
    let meta = dir.join("model.gguf.part.meta.json");
    write_model(&part, b"partial");
    write_model(&meta, b"{}");
    set_mtime(&part, SystemTime::now() - Duration::from_hours(8 * 24));
    let report = sweep_stale_parts(
        Some(&dir),
        Some(STALE_PART_MAX_AGE),
        &HashSet::new(),
        SystemTime::now(),
    );
    assert_eq!(report.removed, vec![target]);
    assert!(!part.exists() && !meta.exists());
}

/// A partial owned by a live job survives whatever its age.
#[test]
fn live_job_partial_survives_any_age() {
    let dir = scratch_dir("sweep-live");
    let target = dir.join("model.gguf");
    let part = dir.join("model.gguf.part");
    write_model(&part, b"partial");
    set_mtime(&part, SystemTime::now() - Duration::from_hours(8 * 24));
    let live: HashSet<PathBuf> = [target].into_iter().collect();
    let report = sweep_stale_parts(
        Some(&dir),
        Some(Duration::from_secs(1)),
        &live,
        SystemTime::now(),
    );
    assert_eq!(report.kept_live, 1);
    assert_eq!(report.removed, Vec::<PathBuf>::new());
    assert!(part.exists());
}

/// No configured threshold disables the sweep: nothing is removed silently.
#[test]
fn no_age_threshold_removes_nothing() {
    let dir = scratch_dir("sweep-none");
    let part = dir.join("model.gguf.part");
    let meta = dir.join("model.gguf.part.meta.json");
    write_model(&part, b"partial");
    write_model(&meta, b"{}");
    set_mtime(&part, SystemTime::now() - Duration::from_hours(8 * 24));
    let report = sweep_stale_parts(Some(&dir), None, &HashSet::new(), SystemTime::now());
    assert_eq!(report, SweepReport::default());
    assert!(part.exists() && meta.exists());
}

/// A young orphan stays: only partials past the threshold are reclaimed.
#[test]
fn young_orphan_partial_survives() {
    let dir = scratch_dir("sweep-young");
    let part = dir.join("model.gguf.part");
    write_model(&part, b"partial");
    let report = sweep_stale_parts(
        Some(&dir),
        Some(STALE_PART_MAX_AGE),
        &HashSet::new(),
        SystemTime::now(),
    );
    assert_eq!(report.kept_young, 1);
    assert!(part.exists());
}

/// The startup counter still sees every `.part` (meta sidecars excluded).
#[test]
fn count_sees_parts_but_not_meta_sidecars() {
    let dir = scratch_dir("sweep-count");
    write_model(&dir.join("model.gguf.part"), b"partial");
    write_model(&dir.join("model.gguf.part.meta.json"), b"{}");
    assert_eq!(count_stale_parts(Some(&dir)), 1);
}
