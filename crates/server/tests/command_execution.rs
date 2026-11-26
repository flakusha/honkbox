//! `POST /v1/commands` first slice: a two-stage linear plan is accepted as
//! one `Command` job, durable before 202, replayed on the same key, and
//! conflicts when the same key carries a different command. No GPU, model,
//! external process, or fixed port; the slot lock is global. Each test owns
//! its data dir.

// No lib target on this binary crate, so include the modules directly.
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

use std::sync::{Arc, RwLock};
use std::time::Duration;

/// The GPU slot is process-global; serialize requests across these tests.
static SLOT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

use base64::Engine as _;
use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

fn fresh_data_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("honkbox-commands-{tag}-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("create data dir");
    dir
}

async fn app_with(data_dir: &std::path::Path) -> TestServer {
    let config = Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: Vec::new(),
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
        data_dir: Some(data_dir.to_owned()),
        artifacts: Arc::new(artifacts::Registry::new(
            Some(data_dir.to_owned()),
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    });
    TestServer::start(salvo_app::router(&config)).await
}

fn png_data_uri(width: u32, height: u32) -> String {
    let bytes = honkbox_sd_core::encode_image(
        honkbox_sd_core::GeneratedImage {
            width,
            height,
            rgba: vec![255; (width * height * 4) as usize],
        },
        honkbox_sd_core::OutputFormat::Png,
    )
    .expect("png encodes");
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn plan(key: &str, second_width: u32) -> Value {
    json!({
        "request_id": key,
        "stages": [
            {
                "block": "image.resize",
                "version": "1",
                "op": {"resize": {"width": 32, "height": 16}},
                "inputs": [{"data_uri": png_data_uri(64, 32)}]
            },
            {
                "block": "image.resize",
                "version": "1",
                "op": {"resize": {"width": second_width, "height": 8}},
                "inputs": [{"stage": {"stage": 0}}]
            }
        ]
    })
}

async fn post(server: &TestServer, body: Value, key: &str) -> (u16, Value) {
    let builder = TestServer::client()
        .post(server.url("/v1/commands"))
        .header("idempotency-key", key)
        .json(&body);
    let response = server.request(builder).await;
    let parsed = serde_json::from_slice(&response.body)
        .unwrap_or_else(|error| panic!("response not JSON: {error}"));
    (response.status.as_u16(), parsed)
}

#[tokio::test]
async fn two_stage_command_is_idempotent_and_conflicts_on_change() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = fresh_data_dir("idem");
    let server = app_with(&data_dir).await;
    let accepted = plan("key-idem", 16);
    let (status, body) = post(&server, accepted.clone(), "key-idem").await;
    assert_eq!(status, 202, "{body}");
    assert_eq!(body["status"], "accepted");
    assert_eq!(body["request_id"], "key-idem");
    assert_eq!(body["stages"], Value::Null);
    let job_id = body["job_id"].as_str().expect("job id").to_owned();
    // The accepted command and resolved plan are durable before 202.
    let claim = data_dir.join("commands");
    assert!(claim.is_dir(), "command ledger written");
    let job_dir = data_dir.join("jobs").join(&job_id);
    assert!(
        job_dir.join("command.json").is_file(),
        "job dir holds the original command + plan"
    );
    // Same key + same command replays the same job without a second run.
    let (status, replay) = post(&server, accepted.clone(), "key-idem").await;
    assert_eq!(status, 202, "{replay}");
    assert_eq!(replay["job_id"], job_id);
    // Same key + different command is a named 409.
    let changed = plan("key-idem", 12);
    let (status, conflict) = post(&server, changed, "key-idem").await;
    assert_eq!(status, 409, "{conflict}");
    assert_eq!(conflict["error"]["code"], "command_idempotency_conflict");
    // A different consumer never replays the first result.
    let (status, other) = post(&server, accepted, "key-other").await;
    assert_eq!(status, 202, "{other}");
    assert_ne!(other["job_id"], job_id);
}

#[tokio::test]
async fn unsupported_shapes_are_named_rejections() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = fresh_data_dir("reject");
    let server = app_with(&data_dir).await;
    let mut branching = plan("key-shape", 16);
    branching["stages"][0]["inputs"] =
        json!([{"data_uri": png_data_uri(8, 8)}, {"data_uri": png_data_uri(8, 8)}]);
    let (status, body) = post(&server, branching, "key-shape").await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["code"], "unsupported_command_shape");
    let mut three = plan("key-shape2", 16);
    let second_stage = three["stages"][1].clone();
    three["stages"]
        .as_array_mut()
        .expect("array")
        .push(second_stage);
    let (status, body) = post(&server, three, "key-shape2").await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["code"], "unsupported_command_shape");
}
