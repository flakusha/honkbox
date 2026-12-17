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
use jobs::policy_decisions::{POLICY_FILE, PolicyDecision, verify};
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
