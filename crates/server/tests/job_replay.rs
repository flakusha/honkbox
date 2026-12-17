//! `TASK-generation-replay-endpoint`: `POST /v1/jobs/{id}/replay` reuses
//! the recorded request with optional bounded overrides, acquires a fresh
//! GPU lease and registry job id, writes a fresh bundle without touching
//! the original, skips the inline response cache by default, and reports
//! old and new output hashes for determinism comparison.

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
#[allow(dead_code)]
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
#[allow(dead_code)]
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

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Duration;

use honkbox_api_types::{ModelCatalog, ModelCatalogEntry};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use honkbox_sd_core::{GeneratedImage, SdError, SdPipeline, StubPipeline, Txt2ImgRequest};
use listener::TestServer;
use reqwest::StatusCode;
use routes::{AppConfig, AuthConfig};
use serde_json::{Value, json};

#[path = "support/listener.rs"]
mod listener;

static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// Counting wrapper over `StubPipeline`: proves every replay invokes the
/// backend (no silent cache hit) while preserving stub seed determinism.
struct CountingSd {
    calls: Arc<AtomicUsize>,
}

impl SdPipeline for CountingSd {
    fn backend_id(&self) -> &'static str {
        "stub"
    }

    fn generate(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
    ) -> Result<GeneratedImage, SdError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        StubPipeline.generate(req, cancel)
    }
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-replay-{tag}-{}-{}",
            std::process::id(),
            ulid::Ulid::new()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("tmp dir");
    dir
}

fn app(data_dir: PathBuf, sd: Arc<dyn SdPipeline>) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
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
        sd,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: Some(data_dir),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    })
}

fn list_bundle_ids(data_dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(data_dir.join("jobs")) else {
        return Vec::new();
    };
    let mut ids: Vec<String> = entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter_map(|entry| entry.file_name().to_str().map(str::to_owned))
        .collect();
    ids.sort();
    ids
}

#[allow(clippy::too_many_lines)] // one end-to-end replay contract
#[tokio::test]
async fn replay_acquires_fresh_lease_and_bundle_and_compares_hashes_without_cache_hit() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = tmp_dir("happy");
    let calls = Arc::new(AtomicUsize::new(0));
    let sd = Arc::new(CountingSd {
        calls: Arc::clone(&calls),
    });
    let server = TestServer::start(salvo_app::router(&app(data_dir.clone(), sd))).await;

    // 1. Produce one original generation bundle via the normal route.
    let gen_resp = server
        .post_json(
            "/v1/images/generations",
            &json!({
                "prompt": "a timber lighthouse",
                "size": "16x16",
                "seed": 1234,
                "steps": 5
            }),
        )
        .await;
    assert_eq!(gen_resp.status, StatusCode::OK, "{}", gen_resp.text());
    let first_job_id = gen_resp
        .headers
        .get("x-job-id")
        .and_then(|v| v.to_str().ok())
        .expect("x-job-id")
        .to_owned();
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let bundles_before = list_bundle_ids(&data_dir);
    assert_eq!(bundles_before.len(), 1);
    let orig_id = bundles_before[0].clone();
    let orig_sidecar_path = data_dir.join("jobs").join(&orig_id).join("final_00.json");
    let orig_png_path = data_dir.join("jobs").join(&orig_id).join("final_00.png");
    let orig_sidecar_before = std::fs::read(&orig_sidecar_path).expect("orig sidecar");
    let orig_png_before = std::fs::read(&orig_png_path).expect("orig png");

    // 2. Replay verbatim (no overrides): must actually re-run (calls -> 2),
    //    mint a fresh job id and bundle id, leave the original untouched,
    //    and report matching output hashes on the deterministic stub.
    let replay_resp = server
        .post_json(&format!("/v1/jobs/{orig_id}/replay"), &json!({}))
        .await;
    assert_eq!(replay_resp.status, StatusCode::OK, "{}", replay_resp.text());
    let replay_job_id = replay_resp
        .headers
        .get("x-job-id")
        .and_then(|v| v.to_str().ok())
        .expect("replay x-job-id")
        .to_owned();
    let body: Value = replay_resp.json().expect("replay json");

    assert_eq!(calls.load(Ordering::SeqCst), 2, "replay must not hit cache");
    assert_eq!(body["cache_hit"], false);
    assert_ne!(replay_job_id, first_job_id);
    assert_eq!(body["job_id"], replay_job_id);
    assert_eq!(body["original_bundle_id"], orig_id);
    let new_bundle_id = body["bundle_id"].as_str().expect("bundle_id").to_owned();
    assert_ne!(new_bundle_id, orig_id);
    assert_eq!(
        body["original_inputs_sha256"],
        body["replayed_inputs_sha256"]
    );
    assert_eq!(
        body["original_output_sha256"],
        body["replayed_output_sha256"]
    );
    assert_eq!(body["output_hash_match"], true);
    assert_eq!(body["determinism_profile"], "seeded");
    assert_eq!(body["replayed_backend_id"], "stub");

    // Original bundle files are byte-for-byte untouched; a second bundle exists.
    assert_eq!(
        std::fs::read(&orig_sidecar_path).expect("orig sidecar after"),
        orig_sidecar_before
    );
    assert_eq!(
        std::fs::read(&orig_png_path).expect("orig png after"),
        orig_png_before
    );
    assert!(
        data_dir
            .join("jobs")
            .join(&new_bundle_id)
            .join("final_00.json")
            .is_file()
    );
    assert_eq!(list_bundle_ids(&data_dir).len(), 2);

    // 3. Replay with a bounded seed override: new hashes differ from original.
    let override_resp = server
        .post_json(
            &format!("/v1/jobs/{orig_id}/replay"),
            &json!({"seed": 5678}),
        )
        .await;
    assert_eq!(
        override_resp.status,
        StatusCode::OK,
        "{}",
        override_resp.text()
    );
    let override_body: Value = override_resp.json().expect("override json");
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_ne!(
        override_body["original_inputs_sha256"],
        override_body["replayed_inputs_sha256"]
    );
    assert_ne!(
        override_body["original_output_sha256"],
        override_body["replayed_output_sha256"]
    );
    assert_eq!(override_body["output_hash_match"], false);

    server.shutdown().await;
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn replay_validates_overrides_and_id_before_touching_gpu_slot() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = tmp_dir("validate");
    let calls = Arc::new(AtomicUsize::new(0));
    let sd = Arc::new(CountingSd {
        calls: Arc::clone(&calls),
    });
    let server = TestServer::start(salvo_app::router(&app(data_dir.clone(), sd))).await;

    // Seed one bundle directly on disk (same layout `job_records` reads).
    let orig_id = ulid::Ulid::new().to_string();
    let orig_dir = data_dir.join("jobs").join(&orig_id);
    std::fs::create_dir_all(&orig_dir).expect("orig dir");
    std::fs::write(
        orig_dir.join("final_00.json"),
        json!({
            "prompt": "a stone arch",
            "seed": 42,
            "steps": 10,
            "size": "16x16",
            "format": "png",
            "sampler": "euler",
            "scheduler": "normal",
            "cfg_scale": 7.0,
            "model_slug": "",
            "backend_id": "stub",
            "inputs_sha256": "deadbeef"
        })
        .to_string(),
    )
    .expect("write sidecar");

    // Invalid ULID -> 400 invalid_job_id, never calls backend.
    let bad_id = server
        .post_json("/v1/jobs/not-a-ulid/replay", &json!({}))
        .await;
    assert_eq!(bad_id.status, StatusCode::BAD_REQUEST);
    assert!(bad_id.headers.get("x-job-id").is_none());

    // Missing bundle -> 404.
    let missing = server
        .post_json("/v1/jobs/01ARZ3NDEKTSV4RRFFQ69G5FAZ/replay", &json!({}))
        .await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert!(missing.headers.get("x-job-id").is_none());

    // Out-of-range steps override -> 400 invalid_steps, rejected not clamped.
    let bad_steps = server
        .post_json(
            &format!("/v1/jobs/{orig_id}/replay"),
            &json!({"steps": 999}),
        )
        .await;
    assert_eq!(bad_steps.status, StatusCode::BAD_REQUEST);
    let err: Value = bad_steps.json().expect("err");
    assert_eq!(err["error"]["code"], "invalid_steps");
    assert!(bad_steps.headers.get("x-job-id").is_none());

    // Unknown sampler override -> 400 unknown_sampler.
    let bad_sampler = server
        .post_json(
            &format!("/v1/jobs/{orig_id}/replay"),
            &json!({"sampler": "not-a-sampler"}),
        )
        .await;
    assert_eq!(bad_sampler.status, StatusCode::BAD_REQUEST);
    let err: Value = bad_sampler.json().expect("err");
    assert_eq!(err["error"]["code"], "unknown_sampler");

    // Minors-facing prompt override -> 400 minors_facing_prompt_refused.
    let bad_prompt = server
        .post_json(
            &format!("/v1/jobs/{orig_id}/replay"),
            &json!({"prompt": "underage scene"}),
        )
        .await;
    assert_eq!(bad_prompt.status, StatusCode::BAD_REQUEST);
    let err: Value = bad_prompt.json().expect("err");
    assert_eq!(err["error"]["code"], "minors_facing_prompt_refused");

    // None of the invalid attempts ever touched the SD backend.
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    server.shutdown().await;
    std::fs::remove_dir_all(&data_dir).ok();
}

#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn replay_respects_busy_gpu_slot_with_429() {
    let _guard = SLOT_LOCK.lock().await;
    // The idol/admission suites reconfigure the process-global ledger under
    // this lock: hold it too (SLOT_LOCK first) so the slot stays busy.
    let _ledger = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let data_dir = tmp_dir("busy");
    let calls = Arc::new(AtomicUsize::new(0));
    let sd = Arc::new(CountingSd {
        calls: Arc::clone(&calls),
    });
    let server = TestServer::start(salvo_app::router(&app(data_dir.clone(), sd))).await;

    let orig_id = ulid::Ulid::new().to_string();
    let orig_dir = data_dir.join("jobs").join(&orig_id);
    std::fs::create_dir_all(&orig_dir).expect("orig dir");
    std::fs::write(
        orig_dir.join("final_00.json"),
        json!({
            "prompt": "a stone arch",
            "seed": 42,
            "steps": 10,
            "size": "16x16",
            "format": "png",
            "sampler": "euler",
            "scheduler": "normal",
            "cfg_scale": 7.0,
            "model_slug": "",
            "backend_id": "stub",
            "inputs_sha256": "deadbeef"
        })
        .to_string(),
    )
    .expect("write sidecar");

    // Hold the shared GPU slot so replay must contend for a fresh lease.
    let held_lease = honkbox_residency::global()
        .try_acquire(honkbox_residency::ResourceKind::Sd)
        .expect("acquire gpu slot");
    let busy = server
        .post_json(&format!("/v1/jobs/{orig_id}/replay"), &json!({}))
        .await;
    drop(held_lease);

    assert_eq!(busy.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    server.shutdown().await;
    std::fs::remove_dir_all(&data_dir).ok();
}
