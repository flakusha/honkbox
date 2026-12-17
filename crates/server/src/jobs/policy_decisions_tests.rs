use super::*;

fn dir(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-policy-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn draft(reason: &str) -> PolicyDecisionDraft {
    PolicyDecisionDraft::new("minors_prompt_gate", "deny", reason)
}

#[test]
fn trail_is_hash_chained_and_verifies() {
    let mut log = PolicyDecisionLog::new("job_a".to_owned()).at(1_000);
    let first = log.append(draft("minors_facing_prompt_refused"));
    let second = log.append(PolicyDecisionDraft::new(
        "nsfw_score_gate",
        "allow",
        "nsfw_allowed",
    ));
    assert_eq!(first.seq, 1);
    assert_eq!(first.prev_hash, "0".repeat(64));
    assert_eq!(second.seq, 2);
    assert_eq!(second.prev_hash, first.hash);
    assert_eq!((first.wall_time_ms, second.wall_time_ms), (1_000, 1_000));
    assert_eq!(second.job_id, "job_a");
    let count = verify(&log.render()).expect("valid trail");
    assert_eq!(count, 2);
}

#[test]
fn verify_rejects_a_modified_record_and_a_broken_chain() {
    let mut log = PolicyDecisionLog::new("job_a".to_owned());
    log.append(draft("minors_facing_prompt_refused"));
    log.append(PolicyDecisionDraft::new(
        "face_path",
        "deny",
        "face_consent_required",
    ));
    let rendered = log.render();
    let text = String::from_utf8(rendered).expect("utf8");
    // One accepted byte changed: the hash no longer recomputes.
    let tampered = text.replace("face_consent_required", "face_consent_acceptedd");
    assert!(
        verify(tampered.as_bytes())
            .expect_err("tamper must be caught")
            .contains("modified after acceptance")
    );
    // A reordered trail does not chain.
    let mut lines: Vec<&str> = text.lines().collect();
    lines.swap(0, 1);
    assert!(verify(lines.join("\n").as_bytes()).is_err());
}

#[test]
fn flush_appends_only_new_records_and_the_pointer_matches_the_file() {
    let dir = dir("flush");
    let mut log = PolicyDecisionLog::new("job_a".to_owned());
    log.append(draft("minors_facing_prompt_refused"));
    log.flush(&dir).expect("first flush");
    let path = dir.join(POLICY_FILE);
    let first = std::fs::read(&path).expect("trail");
    assert_eq!(verify(&first), Ok(1));
    log.append(PolicyDecisionDraft::new(
        "nsfw_score_gate",
        "allow",
        "nsfw_allowed",
    ));
    log.flush(&dir).expect("second flush");
    let second = std::fs::read(&path).expect("trail");
    assert!(
        second.starts_with(&first),
        "accepted records are never rewritten"
    );
    assert_eq!(verify(&second), Ok(2));
    let pointer = log.pointer().expect("non-empty trail");
    assert_eq!(pointer.records, 2);
    assert_eq!(pointer.sha256, sha256_hex(&second));
    assert_eq!(pointer.file, POLICY_FILE);
    // A re-read of the same bytes is byte-identical to the in-memory trail.
    assert_eq!(log.render(), second);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn policy_only_bundle_points_manifest_and_sidecar_at_the_trail() {
    let data = dir("bundle");
    let mut log = PolicyDecisionLog::new(UNADMITTED.to_owned());
    log.append(draft("minors_facing_prompt_refused"));
    let dir = write_policy_only_bundle(&data, "comfy:checkpoints/a.safetensors", "stub", &mut log)
        .expect("bundle");
    let trail = std::fs::read(dir.join(POLICY_FILE)).expect("trail");
    let pointer = log.pointer().expect("pointer");
    assert_eq!(pointer.sha256, sha256_hex(&trail));
    let sidecar: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(
        sidecar["policy_decisions"]["sha256"],
        pointer.sha256.as_str()
    );
    assert_eq!(sidecar["policy_decisions"]["records"], 1);
    // An empty image writes no C2PA manifest; the sidecar is the pointer.
    assert!(
        !dir.join(super::super::image_metadata::MANIFEST_NAME)
            .exists()
    );
    assert_eq!(verify(&trail), Ok(1));
    std::fs::remove_dir_all(&data).ok();
}
