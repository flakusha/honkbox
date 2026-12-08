//! Test-only durable-stage journal contract tests.
//!
//! The landed `job_journal.rs` remains the only implementation. `main.rs`
//! declares this module under `#[cfg(test)]`; it exercises recovery invariants
//! without a second implementation or HTTP route. Canonical integration
//! coverage lives in `tests/inference_job_journal.rs`.

#![cfg(test)]

#[allow(dead_code)] // This isolated harness exercises only the recovery surface.
#[path = "job_journal.rs"]
mod journal;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use journal::{ExternalState, Journal, Status, hash_parts, reconcile, stage_evidence};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "honkbox-journal-stub-{}-{nonce}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn plan() -> String {
    hash_parts(&[b"deterministic-plan"])
}

fn create(dir: &TempDir, job_id: &str, bundle_id: &str) -> Journal {
    Journal::create(
        &dir.0,
        job_id,
        bundle_id,
        &plan(),
        &[("prepare", true), ("render", false)],
    )
    .unwrap()
}

#[test]
fn orphan_becomes_interrupted_without_losing_verified_stage_evidence() {
    let dir = TempDir::new();
    let recipe_parts: [&[u8]; 2] = [b"prepare:", b"recipe"];
    let recipe_hash = hash_parts(&recipe_parts);
    let mut journal = create(&dir, "job-orphan", "bundle-orphan");
    journal.start_stage("prepare").unwrap();
    journal
        .complete_stage("prepare", &recipe_hash, &recipe_parts)
        .unwrap();
    journal.start_stage("render").unwrap();
    journal.set_external(ExternalState::Submitted).unwrap();
    drop(journal);

    assert_eq!(reconcile(&dir.0).len(), 0);
    let record_path = dir.0.join("job-journal/job-orphan.json");
    let bytes = fs::read(&record_path).unwrap();
    let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(record["schema"], "honkbox.job-journal.v1");
    assert_eq!(record["status"], "interrupted");
    assert_eq!(record["external_state"], "unknown");
    assert_eq!(record["stages"][0]["state"], "done");
    assert_eq!(record["stages"][0]["output_sha256"], recipe_hash);
    assert_eq!(record["stages"][1]["state"], "running");
    assert!(record["stages"][1]["output_sha256"].is_null());

    assert_eq!(reconcile(&dir.0).len(), 0);
    assert_eq!(fs::read(&record_path).unwrap(), bytes);

    let mut recovered = Journal::load(&dir.0, "job-orphan").unwrap();
    assert_eq!(recovered.status(), Status::Interrupted);
    assert_eq!(recovered.attempt(), 1);
    assert!(
        recovered
            .resume(&plan(), |_, _| Ok(()))
            .unwrap_err()
            .contains("not reconciled")
    );
    recovered.set_external(ExternalState::Reaped).unwrap();
    let resume = recovered
        .resume(&plan(), |stage, expected| {
            assert_eq!(stage, "prepare");
            let evidence = stage_evidence(&dir.0, "job-orphan", stage)?;
            let parts: Vec<&[u8]> = evidence.iter().map(Vec::as_slice).collect();
            if hash_parts(&parts) == expected {
                Ok(())
            } else {
                Err("stage evidence hash mismatch".to_owned())
            }
        })
        .unwrap();
    assert_eq!(resume.attempt, 1);
    assert_eq!(resume.completed_stages, vec!["prepare".to_owned()]);
    assert!(
        recovered
            .finish()
            .unwrap_err()
            .contains("incomplete stages")
    );
    assert_eq!(
        Journal::load(&dir.0, "job-orphan").unwrap().status(),
        Status::Interrupted
    );
}

#[test]
fn only_a_durable_done_bundle_overrides_orphan_recovery() {
    let dir = TempDir::new();
    for (job_id, bundle_id, status) in [
        ("job-running", "bundle-running", Some("running")),
        ("job-corrupt", "bundle-corrupt", None),
    ] {
        let journal = create(&dir, job_id, bundle_id);
        drop(journal);
        let bundle = dir.0.join("jobs").join(bundle_id);
        fs::create_dir_all(&bundle).unwrap();
        let status = status.map_or_else(
            || b"{broken".to_vec(),
            |status| format!(r#"{{"status":"{status}"}}"#).into_bytes(),
        );
        fs::write(bundle.join("status.json"), status).unwrap();
    }
    let completed = create(&dir, "job-done", "bundle-done");
    drop(completed);
    let bundle = dir.0.join("jobs/bundle-done");
    fs::create_dir_all(&bundle).unwrap();
    fs::write(bundle.join("status.json"), br#"{"status":"done"}"#).unwrap();
    fs::write(bundle.join("manifest.json"), br#"{"artifacts":[]}"#).unwrap();
    let unpublished = create(&dir, "job-unpublished", "bundle-unpublished");
    drop(unpublished);
    let bundle = dir.0.join("jobs/bundle-unpublished");
    fs::create_dir_all(&bundle).unwrap();
    fs::write(bundle.join("status.json"), br#"{"status":"done"}"#).unwrap();

    assert_eq!(reconcile(&dir.0).len(), 0);
    for job_id in ["job-running", "job-corrupt"] {
        assert_eq!(
            Journal::load(&dir.0, job_id).unwrap().status(),
            Status::Interrupted
        );
    }
    assert_eq!(
        Journal::load(&dir.0, "job-unpublished").unwrap().status(),
        Status::Failed,
        "a done status without its manifest is not a published result"
    );
    assert_eq!(
        Journal::load(&dir.0, "job-done").unwrap().status(),
        Status::Succeeded
    );
}
