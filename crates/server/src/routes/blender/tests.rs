use honkbox_api_types::{
    BlenderEngine, BlenderJobInput, BlenderJobParams, BlenderMeshFormat, BlenderOutput,
};

use super::*;

/// A request with the shape the route accepts. The mesh is NOT stored,
/// so every rejection below is one the route answers BEFORE it looks
/// at the store.
fn request() -> BlenderJobRequest {
    BlenderJobRequest {
        input: BlenderJobInput {
            asset_id: "a".repeat(64),
            format: BlenderMeshFormat::Glb,
            sha256: "a".repeat(64),
        },
        stages: vec![BlenderStage::ExportGlb],
        params: None,
        engine: BlenderEngine {
            blender_version: "4.5.15".to_owned(),
            script_version: None,
        },
        output: BlenderOutput {
            format: "glb".to_owned(),
            max_bytes: 1024,
        },
        manifest: 1,
    }
}

/// An empty store: nothing is stored, so every lookup misses.
fn store() -> crate::artifacts::Registry {
    crate::artifacts::Registry::new(None, 1024)
}

/// The code of the named rejection the request earns.
fn code(req: &BlenderJobRequest) -> &'static str {
    plan_job(req, Arc::new(store())).unwrap_err().2
}

#[test]
fn the_request_shape_is_checked_before_the_store() {
    let mut req = request();
    req.manifest = 2;
    assert_eq!(code(&req), "blender_manifest_version");
    let mut req = request();
    req.output.format = "obj".to_owned();
    assert_eq!(code(&req), "blender_output_format");
    let mut req = request();
    req.output.max_bytes = 0;
    assert_eq!(code(&req), "blender_output_bytes");
    let mut req = request();
    req.stages.clear();
    assert_eq!(code(&req), "blender_stages_empty");
    let mut req = request();
    req.input.sha256 = "c".repeat(64);
    assert_eq!(code(&req), "blender_input_sha256_mismatch");
    let mut req = request();
    req.params = Some(BlenderJobParams {
        seed: 0,
        prefix: Some("../escape".to_owned()),
        timeout_secs: Some(0),
    });
    assert_eq!(code(&req), "blender_timeout");
}

#[test]
fn an_unstored_mesh_is_a_404() {
    assert_eq!(code(&request()), "blender_input_not_found");
}

fn gate_dir(name: &str) -> std::path::PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-blender-gate-{name}-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create gate test dir");
    dir
}

#[test]
fn model_formats_gate_rejects_truncated_input_before_planning() {
    let dir = gate_dir("reject");
    let input = dir.join("truncated.glb");
    std::fs::write(
        &input,
        include_bytes!("../../../tests/fixtures/model_formats/glb.truncated"),
    )
    .expect("write fixture");
    let err = validate_input_artifact(&input, BlenderMeshFormat::Glb).unwrap_err();
    assert_eq!(err.0, StatusCode::BAD_REQUEST);
    assert_eq!(err.2, "model_truncated");
    assert!(
        !dir.join("truncated.glb.validation.json").exists(),
        "a rejected artifact gets no sidecar"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn model_formats_gate_writes_sidecar_beside_valid_input() {
    let dir = gate_dir("accept");
    let input = dir.join("valid.glb");
    std::fs::write(
        &input,
        include_bytes!("../../../tests/fixtures/model_formats/glb.valid"),
    )
    .expect("write fixture");
    validate_input_artifact(&input, BlenderMeshFormat::Glb).expect("valid mesh accepted");
    let sidecar: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("valid.glb.validation.json")).expect("sidecar written"),
    )
    .expect("sidecar json");
    assert_eq!(sidecar["format"], "glb");
    assert_eq!(sidecar["format_version"], 2);
    assert_eq!(sidecar["validator_version"], "model-formats/1");
    let _ = std::fs::remove_dir_all(&dir);
}

fn accepted(job_id: &str) -> BlenderJobAccepted {
    BlenderJobAccepted {
        job_id: job_id.to_owned(),
        status: "queued".to_owned(),
        bundle: Some("bundle".to_owned()),
    }
}

fn settled(accepted: BlenderJobAccepted) -> BlenderSettled {
    BlenderSettled::from(Ok::<_, Rejection>(accepted))
}

#[test]
fn ledger_replays_the_first_response() {
    let mut ledger = BlenderDedup::default();
    let BlenderReservation::Execute(entry) = ledger.reserve("consumer", "key", "hash".to_owned())
    else {
        panic!("a fresh key must execute")
    };
    assert!(entry.outcome.set(settled(accepted("job-1"))).is_ok());
    match ledger.reserve("consumer", "key", "hash".to_owned()) {
        BlenderReservation::Replay(entry) => {
            let replayed = entry.outcome.get().expect("settled");
            assert!(replayed.succeeded);
            let response = replayed.response();
            assert_eq!(response.status_code, Some(StatusCode::ACCEPTED));
            assert_eq!(
                response
                    .headers()
                    .get("X-Job-Id")
                    .unwrap()
                    .to_str()
                    .unwrap(),
                "job-1"
            );
        }
        _ => panic!("same consumer, key and command must replay"),
    }
}

#[test]
fn ledger_names_a_changed_command_as_a_conflict() {
    let mut ledger = BlenderDedup::default();
    assert!(matches!(
        ledger.reserve("consumer", "key", "first".to_owned()),
        BlenderReservation::Execute(_)
    ));
    assert!(matches!(
        ledger.reserve("consumer", "key", "second".to_owned()),
        BlenderReservation::Conflict
    ));
    assert!(matches!(
        ledger.reserve("other", "key", "second".to_owned()),
        BlenderReservation::Execute(_)
    ));
}

#[test]
fn ledger_forgets_a_failed_attempt() {
    let mut ledger = BlenderDedup::default();
    let BlenderReservation::Execute(entry) = ledger.reserve("consumer", "key", "hash".to_owned())
    else {
        panic!("a fresh key must execute")
    };
    let failed = BlenderSettled {
        succeeded: false,
        outcome: SettledOutcome::Rejected {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: "boom".to_owned(),
            code: None,
        },
    };
    assert!(!failed.succeeded);
    assert!(entry.outcome.set(failed).is_ok());
    ledger.forget("consumer", "key");
    match ledger.reserve("consumer", "key", "hash".to_owned()) {
        BlenderReservation::Execute(fresh) => {
            assert!(fresh.outcome.get().is_none());
        }
        _ => panic!("a failed attempt must be retriable"),
    }
}

/// Every outcome is settled before the cap overflows, so plain
/// oldest-first eviction applies: `key-0` is gone after 257 keys.
#[test]
fn ledger_evicts_oldest_at_256_entries() {
    let mut ledger = BlenderDedup::default();
    for i in 0..=BLENDER_DEDUP_MAX_ENTRIES {
        let BlenderReservation::Execute(entry) =
            ledger.reserve("consumer", &format!("key-{i}"), "hash".to_owned())
        else {
            panic!("a fresh key must execute");
        };
        assert!(
            entry
                .outcome
                .set(settled(accepted(&format!("job-{i}"))))
                .is_ok()
        );
    }
    assert_eq!(ledger.map.len(), BLENDER_DEDUP_MAX_ENTRIES);
    assert!(matches!(
        ledger.reserve("consumer", "key-0", "hash".to_owned()),
        BlenderReservation::Execute(_)
    ));
}

/// An in-flight entry is never evicted: with `key-0` still unsettled,
/// the cap overflow takes the oldest SETTLED entry (`key-1`) instead,
/// `key-0` survives, and replaying its key replays rather than
/// re-executes a submission that is in flight.
#[test]
fn ledger_keeps_unsettled_entries_and_evicts_the_next_settled_one() {
    let mut ledger = BlenderDedup::default();
    let BlenderReservation::Execute(in_flight) =
        ledger.reserve("consumer", "key-0", "hash".to_owned())
    else {
        panic!("a fresh key must execute");
    };
    assert!(in_flight.outcome.get().is_none());
    for i in 1..=BLENDER_DEDUP_MAX_ENTRIES {
        let BlenderReservation::Execute(entry) =
            ledger.reserve("consumer", &format!("key-{i}"), "hash".to_owned())
        else {
            panic!("a fresh key must execute");
        };
        assert!(
            entry
                .outcome
                .set(settled(accepted(&format!("job-{i}"))))
                .is_ok()
        );
    }
    let key0 = ("consumer".to_owned(), "key-0".to_owned());
    let key1 = ("consumer".to_owned(), "key-1".to_owned());
    assert!(ledger.map.contains_key(&key0), "in-flight key survives");
    assert!(
        !ledger.map.contains_key(&key1),
        "oldest settled key evicted"
    );
    assert!(matches!(
        ledger.reserve("consumer", "key-0", "hash".to_owned()),
        BlenderReservation::Replay(_)
    ));
}

/// N concurrent callers of one key share one entry: the first caller
/// holds `Execute`, and the outcome initializes exactly once no matter
/// how the runtime interleaves the tasks. Local ledger only — never the
/// process-global static.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ledger_single_flights_concurrent_reserves() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut ledger = BlenderDedup::default();
    let BlenderReservation::Execute(entry) = ledger.reserve("consumer", "key", "hash".to_owned())
    else {
        panic!("a fresh key must execute");
    };
    let runs = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::new();
    for _ in 0..8 {
        let entry = Arc::clone(&entry);
        let runs = Arc::clone(&runs);
        tasks.push(tokio::spawn(async move {
            entry
                .outcome
                .get_or_init(|| async {
                    runs.fetch_add(1, Ordering::SeqCst);
                    tokio::task::yield_now().await;
                    settled(accepted("once"))
                })
                .await
                .response()
                .status_code
                .expect("status")
        }));
    }
    for task in tasks {
        assert_eq!(task.await.expect("task joins"), StatusCode::ACCEPTED);
    }
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}
