//! Durable inference job journal regression tests.
#[path = "../src/job_journal.rs"]
// Each test owns a unique temp directory (pid + timestamp + atomic counter).
// The only shared state is the atomic directory-name counter; teardown removes
// that test's directory even after an assertion failure.
mod job_journal;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use job_journal::{ExternalState, Journal, Status, hash_parts, plan_bytes, stages};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!(
                "honkbox-job-journal-{}-{nonce}-{}",
                std::process::id(),
                NEXT_DIR.fetch_add(1, Ordering::Relaxed)
            ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn plan() -> String {
    hash_parts(&[b"deterministic-plan"])
}

fn create(dir: &TempDir) -> Journal {
    Journal::create(
        &dir.0,
        "job-1",
        "bundle-1",
        &plan(),
        &[("prepare", true), ("blender", true)],
    )
    .unwrap()
}

fn commit_prepare(journal: &mut Journal) {
    journal.start_stage("prepare").unwrap();
    journal
        .complete_stage("prepare", &hash_parts(&[b"recipe"]), &[b"recipe"])
        .unwrap();
}

#[test]
fn atomic_commit_ignores_partial_temp_files() {
    let dir = TempDir::new();
    let journal = create(&dir);
    assert_eq!(journal.bundle_id(), "bundle-1");
    let root = dir.0.join("job-journal");
    std::fs::write(root.join(".job-1.123.0.part"), b"{partial").unwrap();
    drop(journal);

    let loaded = Journal::load(&dir.0, "job-1").unwrap();
    assert_eq!(loaded.status(), Status::Running);
    assert_eq!(loaded.attempt(), 1);
    assert_eq!(job_journal::reconcile(&dir.0).len(), 0);
    assert_eq!(
        Journal::load(&dir.0, "job-1").unwrap().status(),
        Status::Interrupted
    );
}

#[test]
fn crash_after_submission_is_interrupted_and_never_blindly_resubmitted() {
    let dir = TempDir::new();
    let mut journal = create(&dir);
    commit_prepare(&mut journal);
    journal.start_stage("blender").unwrap();
    journal.set_external(ExternalState::Submitted).unwrap();
    drop(journal);

    assert_eq!(job_journal::reconcile(&dir.0).len(), 0);
    let mut loaded = Journal::load(&dir.0, "job-1").unwrap();
    assert_eq!(loaded.status(), Status::Interrupted);
    let err = loaded.resume(&plan(), |_, _| Ok(())).unwrap_err();
    assert!(err.contains("not reconciled"));
}

#[test]
fn durable_done_bundle_wins_over_a_running_journal() {
    let dir = TempDir::new();
    let mut journal = create(&dir);
    commit_prepare(&mut journal);
    let bundle = dir.0.join("jobs/bundle-1");
    std::fs::create_dir_all(&bundle).unwrap();
    std::fs::write(bundle.join("status.json"), br#"{"status":"done"}"#).unwrap();
    std::fs::write(bundle.join("manifest.json"), br#"{"artifacts":[]}"#).unwrap();
    drop(journal);

    assert_eq!(job_journal::reconcile(&dir.0).len(), 0);
    assert_eq!(
        Journal::load(&dir.0, "job-1").unwrap().status(),
        Status::Succeeded
    );
}

/// A `done` status whose manifest never landed is partial output: restart
/// never promotes it to success, and the journal keeps the diagnostic.
#[test]
fn done_status_without_a_published_manifest_is_never_success() {
    let dir = TempDir::new();
    let journal = create(&dir);
    drop(journal);
    let bundle = dir.0.join("jobs/bundle-1");
    std::fs::create_dir_all(&bundle).unwrap();
    std::fs::write(bundle.join("status.json"), br#"{"status":"done"}"#).unwrap();

    assert_eq!(job_journal::reconcile(&dir.0).len(), 0);
    let mut recovered = Journal::load(&dir.0, "job-1").unwrap();
    assert_eq!(recovered.status(), Status::Failed);
    let bytes = std::fs::read(dir.0.join("job-journal/job-1.json")).unwrap();
    let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        record["diagnostic"],
        "bundle status is done without a published manifest"
    );
    assert!(recovered.resume(&plan(), |_, _| Ok(())).is_ok());
}

/// The public terminal record wins over a running journal on restart: a
/// durable `failed` or `cancelled` bundle is mirrored, never `interrupted`.
#[test]
fn restart_mirrors_a_durable_failed_or_cancelled_terminal_record() {
    let dir = TempDir::new();
    for (job_id, status, expected) in [
        ("job-failed", "failed", Status::Failed),
        ("job-cancelled", "cancelled", Status::Cancelled),
    ] {
        let journal = Journal::create(
            &dir.0,
            job_id,
            job_id,
            &plan(),
            &[("prepare", true), ("blender", true)],
        )
        .unwrap();
        drop(journal);
        let bundle = dir.0.join("jobs").join(job_id);
        std::fs::create_dir_all(&bundle).unwrap();
        let status = format!(r#"{{"status":"{status}"}}"#);
        std::fs::write(bundle.join("status.json"), status).unwrap();

        assert_eq!(job_journal::reconcile(&dir.0).len(), 0);
        assert_eq!(Journal::load(&dir.0, job_id).unwrap().status(), expected);
    }
}

/// The journal settles `succeeded` strictly after the bundle's terminal
/// publication: never before the manifest and the terminal record are both
/// durable, and the journal write is the last one.
#[test]
fn journal_success_is_the_last_write_after_manifest_and_status() {
    let dir = TempDir::new();
    let mut journal = create(&dir);
    commit_prepare(&mut journal);
    journal.start_stage("blender").unwrap();
    journal
        .complete_stage("blender", &hash_parts(&[b"result"]), &[b"result"])
        .unwrap();
    let bundle = dir.0.join("jobs/bundle-1");
    std::fs::create_dir_all(&bundle).unwrap();
    let record = dir.0.join("job-journal/job-1.json");
    let modified = |path: &std::path::Path| std::fs::metadata(path).unwrap().modified().unwrap();

    assert!(
        journal
            .finish_published(&bundle)
            .unwrap_err()
            .contains("no published done terminal record")
    );
    assert_eq!(
        Journal::load(&dir.0, "job-1").unwrap().status(),
        Status::Running
    );
    std::fs::write(bundle.join("status.json"), br#"{"status":"done"}"#).unwrap();
    assert!(journal.finish_published(&bundle).is_err());

    std::fs::write(bundle.join("manifest.json"), br#"{"artifacts":[]}"#).unwrap();
    let manifest_time = modified(&bundle.join("manifest.json"));
    std::fs::write(bundle.join("status.json"), br#"{"status":"done"}"#).unwrap();
    let status_time = modified(&bundle.join("status.json"));
    journal.finish_published(&bundle).unwrap();
    assert_eq!(journal.status(), Status::Succeeded);
    assert!(manifest_time <= status_time);
    assert!(modified(&record) >= status_time);
}

#[test]
fn resume_requires_matching_plan_and_verified_stage_outputs() {
    let dir = TempDir::new();
    let mut journal = create(&dir);
    commit_prepare(&mut journal);
    journal.start_stage("blender").unwrap();
    journal.set_external(ExternalState::Submitted).unwrap();
    journal.set_external(ExternalState::Reaped).unwrap();
    journal.fail("timeout after process-group reap").unwrap();

    assert!(
        journal
            .resume(&hash_parts(&[b"changed"]), |_, _| Ok(()))
            .unwrap_err()
            .contains("plan hash mismatch")
    );
    assert!(
        journal
            .resume(&plan(), |id, hash| {
                assert_eq!(id, "prepare");
                assert_eq!(hash, hash_parts(&[b"recipe"]));
                Err("tampered output".to_owned())
            })
            .unwrap_err()
            .contains("tampered output")
    );

    let resumed = journal
        .resume(&plan(), |id, hash| {
            assert_eq!(id, "prepare");
            assert_eq!(hash, hash_parts(&[b"recipe"]));
            Ok(())
        })
        .unwrap();
    assert_eq!(resumed.attempt, 1);
    assert_eq!(resumed.completed_stages, vec!["prepare".to_owned()]);
    let reloaded = Journal::load(&dir.0, "job-1").unwrap();
    assert_eq!(reloaded.status(), Status::Failed);
    assert_eq!(reloaded.attempt(), 1);
}

#[test]
fn failed_submission_without_reap_blocks_resume() {
    let dir = TempDir::new();
    let mut journal = create(&dir);
    journal.start_stage("blender").unwrap();
    journal.set_external(ExternalState::Submitted).unwrap();
    journal.fail("ambiguous launch").unwrap();
    assert!(
        journal
            .resume(&plan(), |_, _| Ok(()))
            .unwrap_err()
            .contains("not reconciled")
    );
}

#[test]
fn diagnostics_are_bounded_and_records_contain_no_prompt_fields() {
    let dir = TempDir::new();
    let mut journal = create(&dir);
    journal.fail(&"x".repeat(2_000)).unwrap();
    let bytes = std::fs::read(dir.0.join("job-journal/job-1.json")).unwrap();
    let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let diagnostic = record["diagnostic"].as_str().unwrap();
    assert_eq!(diagnostic.chars().count(), 512);
    let object = record.as_object().unwrap();
    assert!(!object.contains_key("prompt"));
    assert!(!object.contains_key("api_key"));
}

#[test]
fn unsafe_ids_and_malformed_hashes_are_rejected() {
    let dir = TempDir::new();
    assert!(Journal::create(&dir.0, "../escape", "bundle-1", &plan(), &[]).is_err());
    assert!(Journal::create(&dir.0, "job-1", "bundle-1", "bad", &[]).is_err());
    assert!(
        Journal::create(
            &dir.0,
            "job-1",
            "bundle-1",
            &plan(),
            &[("same", true), ("same", true)]
        )
        .is_err()
    );
    assert!(!dir.0.join("job-journal").exists());
}

#[test]
fn terminal_transitions_and_plan_hashing_are_deterministic() {
    let dir = TempDir::new();
    let first = job_journal::hash_json(&serde_json::json!({ "input": "abc", "seed": 7 })).unwrap();
    let second = job_journal::hash_json(&serde_json::json!({ "seed": 7, "input": "abc" })).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.len(), 64);

    let mut journal = create(&dir);
    commit_prepare(&mut journal);
    journal.start_stage("blender").unwrap();
    journal
        .complete_stage("blender", &hash_parts(&[b"result"]), &[b"result"])
        .unwrap();
    journal.set_external(ExternalState::Reaped).unwrap();
    journal.finish().unwrap();
    assert_eq!(journal.status(), Status::Succeeded);

    let mut cancelled =
        Journal::create(&dir.0, "job-2", "bundle-2", &plan(), &[("prepare", true)]).unwrap();
    cancelled.start_stage("prepare").unwrap();
    cancelled.cancel().unwrap();
    assert_eq!(cancelled.status(), Status::Cancelled);
}

#[test]
fn every_transition_leaves_a_loadable_journal() {
    let dir = TempDir::new();
    let mut journal = create(&dir);
    assert_eq!(
        Journal::load(&dir.0, "job-1").unwrap().status(),
        Status::Running
    );

    journal.start_stage("prepare").unwrap();
    assert_eq!(
        Journal::load(&dir.0, "job-1").unwrap().status(),
        Status::Running
    );
    journal
        .complete_stage("prepare", &hash_parts(&[b"recipe"]), &[b"recipe"])
        .unwrap();
    journal.start_stage("blender").unwrap();
    journal.set_external(ExternalState::Submitted).unwrap();
    journal.set_external(ExternalState::Reaped).unwrap();
    journal.fail("deadline after reap").unwrap();
    assert_eq!(
        Journal::load(&dir.0, "job-1").unwrap().status(),
        Status::Failed
    );

    journal.resume(&plan(), |_, _| Ok(())).unwrap();
    let reloaded = Journal::load(&dir.0, "job-1").unwrap();
    assert_eq!(reloaded.status(), Status::Failed);
    assert_eq!(reloaded.attempt(), 1);
}

#[test]
fn resume_uses_durable_evidence_after_bundle_cleanup() {
    let dir = TempDir::new();
    let mut journal = create(&dir);
    commit_prepare(&mut journal);
    let bundle = dir.0.join("jobs/bundle-1/.staging");
    std::fs::create_dir_all(&bundle).unwrap();
    journal.start_stage("blender").unwrap();
    journal.set_external(ExternalState::Reaped).unwrap();
    journal.fail("after reap").unwrap();
    std::fs::remove_dir_all(&bundle).unwrap();

    let evidence = job_journal::stage_evidence(&dir.0, "job-1", "prepare").unwrap();
    let slices: Vec<&[u8]> = evidence.iter().map(Vec::as_slice).collect();
    assert_eq!(hash_parts(&slices), hash_parts(&[b"recipe"]));
    let plan = journal
        .resume(&plan(), |stage, expected| {
            let parts = job_journal::stage_evidence(&dir.0, "job-1", stage)?;
            let slices: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
            if hash_parts(&slices) == expected {
                Ok(())
            } else {
                Err("hash mismatch".to_owned())
            }
        })
        .unwrap();
    assert_eq!(plan.completed_stages, vec!["prepare".to_owned()]);
    assert_eq!(
        Journal::load(&dir.0, "job-1").unwrap().status(),
        Status::Failed
    );
}

#[test]
fn image_and_chat_share_one_stage_vocabulary_and_terminal_outcome() {
    let dir = TempDir::new();
    let (plan_bytes, hash) = plan_bytes(&serde_json::json!({ "kind": "images" })).unwrap();
    assert_eq!(stages::BLENDER, "blender");
    let image = job_journal::admit(Some(&dir.0), "job-image", &hash, stages::IMAGE)
        .unwrap()
        .unwrap();
    let chat = job_journal::admit(Some(&dir.0), "job-chat", &hash, stages::CHAT)
        .unwrap()
        .unwrap();
    assert_ne!(plan_bytes.len(), 0);

    for (job_id, expected) in [
        ("job-image", [stages::PREPARE, stages::RENDER]),
        ("job-chat", [stages::INFER, ""]),
    ] {
        let bytes = std::fs::read(dir.0.join(format!("job-journal/{job_id}.json"))).unwrap();
        let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(record["status"], "running");
        assert_eq!(record["stages"][0]["id"], expected[0]);
        if expected[1].is_empty() {
            assert_eq!(record["stages"].as_array().unwrap().len(), 1);
        } else {
            assert_eq!(record["stages"][1]["id"], expected[1]);
        }
    }

    drop((image, chat));
    for job_id in ["job-image", "job-chat"] {
        let journal = Journal::load(&dir.0, job_id).unwrap();
        assert_eq!(journal.status(), Status::Failed);
        assert_eq!(journal.attempt(), 1);
    }
}

#[test]
fn image_journal_keeps_verified_evidence_across_restart_and_resume() {
    let dir = TempDir::new();
    let (plan, hash) = plan_bytes(&serde_json::json!({ "kind": "images", "seed": 42 })).unwrap();
    let image = b"durable-image-bytes";

    let mut done = Journal::create(&dir.0, "job-done", "job-done", &hash, stages::IMAGE).unwrap();
    done.start_stage(stages::PREPARE).unwrap();
    done.complete_stage(stages::PREPARE, &hash, &[&plan])
        .unwrap();
    done.start_stage(stages::RENDER).unwrap();
    done.complete_stage(stages::RENDER, &hash_parts(&[image]), &[image])
        .unwrap();
    done.finish().unwrap();

    let mut crashed =
        Journal::create(&dir.0, "job-crash", "job-crash", &hash, stages::IMAGE).unwrap();
    crashed.start_stage(stages::PREPARE).unwrap();
    crashed
        .complete_stage(stages::PREPARE, &hash, &[&plan])
        .unwrap();
    crashed.start_stage(stages::RENDER).unwrap();
    drop(crashed);

    assert_eq!(job_journal::reconcile(&dir.0).len(), 0);
    assert_eq!(
        Journal::load(&dir.0, "job-done").unwrap().status(),
        Status::Succeeded
    );
    let mut recovered = Journal::load(&dir.0, "job-crash").unwrap();
    assert_eq!(recovered.status(), Status::Interrupted);
    let parts = job_journal::stage_evidence(&dir.0, "job-crash", stages::PREPARE).unwrap();
    let slices: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    assert_eq!(hash_parts(&slices), hash);
    let resume = recovered
        .resume(&hash, |stage, expected| {
            assert_eq!(stage, stages::PREPARE);
            let parts = job_journal::stage_evidence(&dir.0, "job-crash", stage)?;
            let slices: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
            if hash_parts(&slices) == expected {
                Ok(())
            } else {
                Err("plan evidence mismatch".to_owned())
            }
        })
        .unwrap();
    assert_eq!(resume.completed_stages, vec![stages::PREPARE]);
}
