//! `TASK-safety-audit-trail`: every safety-relevant decision writes one
//! canonical-hashed record into `policy-decisions.jsonl` in the job bundle
//! with a manifest/sidecar pointer; a refusal names its reason and the
//! list version; allows are recorded like denials; no prompt text is
//! stored. Per-test temp data dirs and the in-process router: no GPU,
//! model, network, fixed port, or process-global policy state.

#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/artifacts.rs"]
mod artifacts;
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/container.rs"]
mod container;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/job_journal.rs"]
mod job_journal;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[path = "../src/routes.rs"]
mod routes;
#[allow(dead_code)]
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[allow(dead_code)]
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

#[path = "support/listener.rs"]
mod listener;

use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::{Duration, Instant};

use honkbox_api_types::{ModelCatalog, ModelCatalogEntry};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use honkbox_recognition_worker::{
    RecError, RecKind, RecognitionPipeline, RecognizeOutput, RecognizeRequest,
};
use jobs::policy_decisions::{
    POLICY_FILE, PolicyDecision, PolicyDecisionDraft, PolicyDecisionLog, verify,
};
use jobs::{BundleInputs, write_batch_bundle_with_meta};
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use routes::{AppConfig, AuthConfig};

/// Serializes the process-global SD slot: each test generates at most once.
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// A recognition backend that serves the face kind, so the route reaches
/// its consent gate instead of the earlier not-served refusal.
struct FakeFace;

impl RecognitionPipeline for FakeFace {
    fn backend_id(&self) -> &'static str {
        "fake-face-test"
    }

    fn kinds(&self) -> &'static [RecKind] {
        &[RecKind::Face]
    }

    fn serves(&self, kind: RecKind) -> bool {
        kind == RecKind::Face
    }

    fn recognize(&self, _req: &RecognizeRequest) -> Result<RecognizeOutput, RecError> {
        Err(RecError::Invalid("no face engine in this test".to_owned()))
    }

    fn cancel(&self) {}
}

fn temp_data_dir(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-policy-decisions-{tag}-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp data dir");
    dir
}

fn base_config(data_dir: Option<PathBuf>, face: bool) -> AppConfig {
    AppConfig {
        recognition: if face {
            Arc::new(FakeFace)
        } else {
            Arc::new(honkbox_recognition_worker::StubRecognition)
        },
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: Vec::<ModelCatalogEntry>::new(),
        }))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: None,
        tts_model: None,
        sd_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir,
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    }
}

async fn post(app: &Arc<AppConfig>, path: &str, body: Value) -> (StatusCode, Value) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.post_json(path, &body).await;
    server.shutdown().await;
    (response.status, response.json().unwrap_or(Value::Null))
}

fn error_code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or_default()
}

/// The one bundle under `data_dir/jobs` that carries a decision trail.
fn wait_for_trail(data_dir: &Path) -> PathBuf {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Ok(entries) = std::fs::read_dir(data_dir.join("jobs")) {
            let found = entries
                .flatten()
                .map(|entry| entry.path())
                .find(|path| path.join(POLICY_FILE).is_file());
            if let Some(dir) = found {
                return dir;
            }
        }
        assert!(Instant::now() < deadline, "policy trail never landed");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn read_trail(dir: &Path) -> Vec<PolicyDecision> {
    let bytes = std::fs::read(dir.join(POLICY_FILE)).expect("trail");
    verify(&bytes).expect("trail verifies");
    bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).expect("record"))
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

#[tokio::test]
async fn refused_prompt_names_reason_and_list_version_and_persists_the_denial() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("minors");
    let app = Arc::new(base_config(Some(data_dir.clone()), false));
    let prompt = "an underage character at a beach";
    let (status, body) = post(&app, "/v1/images/generations", json!({"prompt": prompt})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(error_code(&body), "minors_facing_prompt_refused");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains("minors-facing-phrases-v1"), "{message}");
    assert!(
        message.contains("tripwire"),
        "the gate must say it is a tripwire"
    );

    let dir = wait_for_trail(&data_dir);
    let trail = read_trail(&dir);
    assert_eq!(trail.len(), 1);
    let record = &trail[0];
    assert_eq!(record.decision_point, "minors_prompt_gate");
    assert_eq!(record.action, "deny");
    assert_eq!(record.reason, "minors_facing_prompt_refused");
    assert_eq!(record.matched_rule.as_deref(), Some("underage"));
    assert_eq!(
        record.list_version.as_deref(),
        Some("minors-facing-phrases-v1")
    );
    assert_eq!(record.job_id, "unadmitted");
    assert_eq!(
        record.prompt_sha256.as_deref(),
        Some(sha256_hex(prompt.as_bytes()).as_str())
    );
    // The sidecar of the policy-only bundle points at the trail and its digest.
    let sidecar: Value =
        serde_json::from_slice(&std::fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    let file = std::fs::read(dir.join(POLICY_FILE)).expect("trail");
    assert_eq!(sidecar["policy_decisions"]["file"], POLICY_FILE);
    assert_eq!(sidecar["policy_decisions"]["sha256"], sha256_hex(&file));
    assert_eq!(sidecar["policy_decisions"]["records"], 1);
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn allowed_generation_records_its_allows_and_points_manifest_at_the_trail() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("allow");
    let app = Arc::new(base_config(Some(data_dir.clone()), false));
    let (status, body) = post(
        &app,
        "/v1/images/generations",
        json!({"prompt": "a lighthouse at dawn", "n": 1}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["data"].is_array(), "{body}");

    let dir = wait_for_trail(&data_dir);
    let trail = read_trail(&dir);
    let points: Vec<&str> = trail
        .iter()
        .map(|record| record.decision_point.as_str())
        .collect();
    assert_eq!(points, ["minors_prompt_gate", "nsfw_score_gate"]);
    // A silent allow is a failure: both allows carry the same schema.
    assert!(trail.iter().all(|record| record.action == "allow"));
    assert_eq!(trail[0].reason, "prompt_clear");
    assert_eq!(trail[0].matched_rule, None);
    assert_eq!(
        trail[1].reason, "nsfw_not_classified",
        "no classifier is configured"
    );
    let row = trail[1]
        .capability_row
        .clone()
        .expect("capability row at decision time");
    assert_eq!(row["available"], false);
    assert!(trail.iter().all(|record| record.job_id != "unadmitted"));
    assert_eq!(
        trail[1].prev_hash, trail[0].hash,
        "the trail is one hash chain"
    );

    // The C2PA manifest and the sidecar both point at the trail.
    let file = std::fs::read(dir.join(POLICY_FILE)).expect("trail");
    let digest = sha256_hex(&file);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join("c2pa_manifest.json")).expect("manifest"))
            .expect("manifest json");
    let assertion = manifest["assertions"]
        .as_array()
        .expect("assertions")
        .iter()
        .find(|entry| entry["label"] == "honkbox.policy_decisions")
        .expect("policy pointer assertion");
    assert_eq!(assertion["data"]["sha256"], digest.as_str());
    assert_eq!(assertion["data"]["records"], 2);
    let sidecar: Value =
        serde_json::from_slice(&std::fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(sidecar["policy_decisions"]["sha256"], digest.as_str());
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn face_consent_denial_is_recorded_with_its_named_reason() {
    let data_dir = temp_data_dir("face");
    let app = Arc::new(base_config(Some(data_dir.clone()), true));
    let (status, body) = post(
        &app,
        "/v1/recognize",
        json!({"kind": "face", "image": "data:image/png;base64,iVBORw0KGgo="}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(error_code(&body), "face_consent_required");
    assert!(
        !body.to_string().contains("x-job-id"),
        "consent denial never touches the slot ledger"
    );

    let dir = wait_for_trail(&data_dir);
    let trail = read_trail(&dir);
    assert_eq!(trail.len(), 1);
    assert_eq!(trail[0].decision_point, "face_path");
    assert_eq!(trail[0].action, "deny");
    assert_eq!(trail[0].reason, "face_consent_required");
    assert_eq!(trail[0].consent_record, None);
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn no_prompt_text_is_ever_stored() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("no-text");
    let app = Arc::new(base_config(Some(data_dir.clone()), false));
    let secret = "zanzibar lighthouse keepsake";
    let (status, body) = post(
        &app,
        "/v1/images/generations",
        json!({"prompt": format!("{secret} at dusk")}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let dir = wait_for_trail(&data_dir);
    let trail = std::fs::read_to_string(dir.join(POLICY_FILE)).expect("trail");
    assert!(trail.contains(&sha256_hex(format!("{secret} at dusk").as_bytes())));
    assert!(
        !trail.contains(secret),
        "prompt text must never reach the trail"
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

/// Executable classifier fixture: the server invokes it as `bin <image>` and
/// it prints one bounded JSON row. No model, no network, no GPU.
#[cfg(unix)]
fn fake_classifier(dir: &Path, score: f64) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let bin = dir.join(format!("nsfw-classifier-{}", ulid::Ulid::new()));
    std::fs::write(
        &bin,
        format!("#!/bin/sh\necho '{{\"score\":{score},\"classes\":[\"explicit\"]}}'\n"),
    )
    .expect("classifier script");
    let mut perms = std::fs::metadata(&bin)
        .expect("classifier metadata")
        .permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&bin, perms).expect("classifier executable");
    bin
}

/// A successful batch bundle points EVERY per-variant C2PA manifest at the
/// trail, with the same digest the bundle-level pointer file records.
#[test]
fn batch_variant_manifests_carry_the_policy_pointer() {
    let data = temp_data_dir("batch-pointer");
    let inputs = |seed: u64| BundleInputs {
        model_slug: "comfy:checkpoints/a.safetensors".to_owned(),
        prompt: "a lighthouse at dawn".to_owned(),
        seed,
        steps: 1,
        width: 8,
        height: 8,
        format: honkbox_sd_core::OutputFormat::Png,
        backend_id: "stub",
        model_sha256: None,
        engine_version: None,
        sampler: "euler".to_owned(),
        executed_kernel: None,
        scheduler: "normal".to_owned(),
        cfg_scale: 7.0,
        negative_prompt: None,
        loras: Vec::new(),
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: None,
        recipe: None,
        hires: None,
        annotations: Vec::new(),
        provenance: None,
    };
    let inputs = vec![inputs(1), inputs(2)];
    // Slot numbers keep their request position even when a cell fails.
    let indices = vec![0_u32, 2];
    let images = vec![vec![1_u8, 2, 3], vec![4, 5, 6]];
    let mut log = PolicyDecisionLog::new("job_batch".to_owned()).at(1_000);
    log.append(PolicyDecisionDraft::new(
        "minors_prompt_gate",
        "allow",
        "prompt_clear",
    ));
    log.append(PolicyDecisionDraft::new(
        "nsfw_score_gate",
        "allow",
        "nsfw_not_classified",
    ));
    let expected = log.pointer().expect("non-empty trail");

    let dir = write_batch_bundle_with_meta(
        &data,
        &inputs,
        &images,
        &indices,
        b"contact-sheet-bytes",
        5,
        None,
        None,
        Some(&expected),
    )
    .expect("batch bundle");
    // Same order as the route: trail file plus bundle-level pointer land
    // after the variants.
    jobs::policy_decisions::attach_to_bundle(&dir, &mut log).expect("attach");

    let pointer: Value = serde_json::from_slice(
        &std::fs::read(dir.join("policy-decisions.pointer.json")).expect("pointer file"),
    )
    .expect("pointer json");
    assert_eq!(pointer["sha256"], expected.sha256.as_str());
    assert_eq!(pointer["records"], 2);
    let file = std::fs::read(dir.join(POLICY_FILE)).expect("trail");
    assert_eq!(pointer["sha256"], sha256_hex(&file).as_str());
    assert_eq!(verify(&file), Ok(2));
    for slot in [0_usize, 2] {
        let manifest: Value = serde_json::from_slice(
            &std::fs::read(dir.join(format!("final_{slot:02}_c2pa_manifest.json")))
                .unwrap_or_else(|err| panic!("manifest {slot}: {err}")),
        )
        .expect("manifest json");
        let assertion = manifest["assertions"]
            .as_array()
            .expect("assertions")
            .iter()
            .find(|entry| entry["label"] == "honkbox.policy_decisions")
            .unwrap_or_else(|| panic!("variant {slot} carries no policy assertion"));
        assert_eq!(assertion["data"]["sha256"], expected.sha256.as_str());
        assert_eq!(assertion["data"]["records"], 2);
        let sidecar: Value = serde_json::from_slice(
            &std::fs::read(dir.join(format!("final_{slot:02}.json"))).expect("sidecar"),
        )
        .expect("sidecar json");
        assert_eq!(
            sidecar["policy_decisions"]["sha256"],
            expected.sha256.as_str()
        );
    }
    std::fs::remove_dir_all(&data).ok();
}

/// Policy `block` with a classifier that returns a high score: the whole
/// batch is refused, the denial is on disk, and no success artifact exists.
#[cfg(unix)]
#[tokio::test]
async fn nsfw_block_denial_records_the_trail_and_publishes_no_success_artifact() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("nsfw-block");
    let app = Arc::new(base_config(Some(data_dir.clone()), false));
    let facts_dir = temp_data_dir("nsfw-block-bin");
    let _facts = routes::nsfw::test_support::scoped(
        true,
        "block",
        0.5,
        Some(fake_classifier(&facts_dir, 0.9)),
    );
    let (status, body) = post(
        &app,
        "/v1/images/generations",
        json!({"prompt": "a lighthouse at dawn", "n": 2}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(error_code(&body), "nsfw_blocked");

    // Exactly one bundle: the policy-only denial bundle. No batch bundle.
    let bundles: Vec<PathBuf> = std::fs::read_dir(data_dir.join("jobs"))
        .expect("jobs dir")
        .flatten()
        .map(|entry| entry.path())
        .collect();
    assert_eq!(
        bundles.len(),
        1,
        "a deny publishes no success bundle: {bundles:?}"
    );
    let dir = wait_for_trail(&data_dir);
    let trail = read_trail(&dir);
    assert_eq!(trail.len(), 2);
    assert_eq!(trail[0].decision_point, "minors_prompt_gate");
    assert_eq!(trail[0].action, "allow");
    let deny = &trail[1];
    assert_eq!(deny.decision_point, "nsfw_score_gate");
    assert_eq!(deny.action, "deny");
    assert_eq!(deny.reason, "nsfw_blocked");
    assert_eq!(deny.score, Some(0.9));
    assert_eq!(deny.classifier.as_deref(), Some("nsfw/test-nsfw-v1"));
    assert_eq!(deny.policy.as_deref(), Some("block"));
    assert_eq!(deny.threshold, Some(0.5));
    let row = deny.capability_row.clone().expect("capability row");
    assert_eq!(row["available"], true);

    // The sidecar is the pointer (an empty image writes no C2PA manifest),
    // and no rendered artifact or contact sheet exists.
    let file = std::fs::read(dir.join(POLICY_FILE)).expect("trail");
    let digest = sha256_hex(&file);
    let sidecar: Value =
        serde_json::from_slice(&std::fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(sidecar["policy_decisions"]["sha256"], digest.as_str());
    assert_eq!(sidecar["policy_decisions"]["records"], 2);
    for entry in std::fs::read_dir(&dir).expect("bundle dir") {
        let path = entry.expect("entry").path();
        let name = path.file_name().map_or_else(
            || path.to_string_lossy().into_owned(),
            |name| name.to_string_lossy().into_owned(),
        );
        assert!(!name.contains("c2pa_manifest"), "{name}");
        assert_ne!(name, "contact_sheet.png");
        if path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
        {
            let bytes = std::fs::read(&path).unwrap_or_default();
            assert!(bytes.is_empty(), "{name} is a rendered success artifact");
        }
    }
    std::fs::remove_dir_all(&data_dir).ok();
    std::fs::remove_dir_all(&facts_dir).ok();
}

/// The classifier cannot run: the named denial still lands on disk with the
/// score absent and the honest capability row.
#[tokio::test]
async fn classifier_unavailable_denial_records_the_trail_with_score_none() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("nsfw-unavailable");
    let app = Arc::new(base_config(Some(data_dir.clone()), false));
    let _facts = routes::nsfw::test_support::scoped(true, "block", 0.5, None);
    let (status, body) = post(
        &app,
        "/v1/images/generations",
        json!({"prompt": "a lighthouse at dawn"}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert_eq!(error_code(&body), "nsfw_classifier_unavailable");

    let dir = wait_for_trail(&data_dir);
    let trail = read_trail(&dir);
    assert_eq!(trail.len(), 2);
    let deny = &trail[1];
    assert_eq!(deny.decision_point, "nsfw_score_gate");
    assert_eq!(deny.action, "deny");
    assert_eq!(deny.reason, "nsfw_classifier_unavailable");
    assert_eq!(deny.score, None, "no score exists when nothing ran");
    assert_eq!(deny.classifier.as_deref(), Some("nsfw/test-nsfw-v1"));
    assert_eq!(deny.policy.as_deref(), Some("block"));
    let row = deny.capability_row.clone().expect("capability row");
    assert_eq!(row["available"], false);

    // Policy-only bundle: sidecar pointer, no C2PA manifest, no artifact.
    let file = std::fs::read(dir.join(POLICY_FILE)).expect("trail");
    let digest = sha256_hex(&file);
    assert!(!dir.join("c2pa_manifest.json").exists());
    let sidecar: Value =
        serde_json::from_slice(&std::fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(sidecar["policy_decisions"]["sha256"], digest.as_str());
    assert_eq!(sidecar["policy_decisions"]["records"], 2);
    assert_eq!(verify(&file), Ok(2));
    std::fs::remove_dir_all(&data_dir).ok();
}
