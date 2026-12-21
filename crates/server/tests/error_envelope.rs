//! Error-envelope conformance for the job 404 and the native Salvo
//! extraction 400s (lane wave31-k3): the same failure class answers the
//! same `OpenAI` error JSON everywhere — `{"error":{"message","type","param",
//! "code"}}` — exactly like `/v1/downloads` and `/v1/chat/completions`.
//! Status codes stay 404 / 400; success shapes are pinned unchanged.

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
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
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
#[path = "../src/svg.rs"]
mod svg;
// Included only so `routes.rs`'s `crate::swap` paths resolve in this test
// binary; the swap module itself is not exercised here.
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

#[allow(dead_code)]
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;

#[path = "support/listener.rs"]
mod listener;

use std::sync::{Arc, RwLock};

use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::Value;

use routes::{AppConfig, AuthConfig};

/// No `SLOT_LOCK` here: every route in this file fails at request
/// extraction (or reads the liveness registry) before any GPU admission,
/// so the process-global slot is never contended.
fn test_app() -> Arc<AppConfig> {
    Arc::new(AppConfig {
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
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: None,
        artifacts: Arc::new(crate::artifacts::Registry::new(
            None,
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

/// Assert the shared `OpenAI` envelope: the exact four fields the
/// `/v1/downloads` helper emits, with the status-derived type class.
fn assert_envelope(body: &str, message_contains: &str) {
    let value: Value =
        serde_json::from_str(body).unwrap_or_else(|err| panic!("body is not JSON: {err}: {body}"));
    assert_eq!(value["error"]["type"], "invalid_request_error", "{body}");
    assert_eq!(value["error"]["param"], Value::Null, "{body}");
    assert_eq!(value["error"]["code"], Value::Null, "{body}");
    let message = value["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains(message_contains),
        "message {message:?} lacks {message_contains:?}"
    );
}

/// Unknown job id on the cancel verb answers 404 with the shared envelope
/// (was a bare `text/plain` body).
#[tokio::test]
async fn unknown_job_cancel_is_envelope_404() {
    let app = test_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let url = server.url("/v1/jobs/not-a-real-job/cancel");
    let response = server.request(TestServer::client().post(url)).await;
    assert_eq!(response.status, StatusCode::NOT_FOUND);
    assert_envelope(&response.text(), "unknown job id");
    server.shutdown().await;
}

/// The REST-shaped DELETE spelling answers the same envelope 404.
#[tokio::test]
async fn unknown_job_delete_is_envelope_404() {
    let app = test_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let url = server.url("/v1/jobs/also-not-real");
    let response = server.request(TestServer::client().delete(url)).await;
    assert_eq!(response.status, StatusCode::NOT_FOUND);
    assert_envelope(&response.text(), "unknown job id");
    server.shutdown().await;
}

/// A failed generation-mount JSON extraction (`POST /v1/synthesize` with a
/// non-JSON body) answers 400 with the shared envelope (was plain text via
/// salvo `StatusError`).
#[tokio::test]
async fn generation_mount_bad_json_is_envelope_400() {
    let app = test_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let url = server.url("/v1/synthesize");
    let response = server
        .request(
            TestServer::client()
                .post(url)
                .header("content-type", "application/json")
                .body("this is not json"),
        )
        .await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert!(
        response.headers.get("x-job-id").is_none(),
        "extraction failure takes no GPU slot"
    );
    assert_envelope(&response.text(), "");
    server.shutdown().await;
}

/// A failed external-tools mount extraction (`POST /v1/fizgig/train` with
/// a non-JSON body) answers 400 with the shared envelope (was a rendered
/// salvo `StatusError`).
#[tokio::test]
async fn fizgig_train_bad_json_is_envelope_400() {
    let app = test_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let url = server.url("/v1/fizgig/train");
    let response = server
        .request(
            TestServer::client()
                .post(url)
                .header("content-type", "application/json")
                .body("not json either"),
        )
        .await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert!(
        response.headers.get("x-job-id").is_none(),
        "extraction failure takes no GPU slot"
    );
    // The fizgig handler maps its own JSON failure to a coded envelope
    // (code `fizgig_request_invalid`), unlike the mount-level sites whose
    // code is null; pin the actual coded shape here.
    let body = response.text();
    let value: Value = serde_json::from_str(&body).expect("envelope is JSON");
    assert_eq!(value["error"]["type"], "invalid_request_error", "{body}");
    assert_eq!(value["error"]["param"], Value::Null, "{body}");
    assert_eq!(value["error"]["code"], "fizgig_request_invalid", "{body}");
    server.shutdown().await;
}

/// Success shapes are untouched: `GET /v1/jobs` still answers its exact
/// `{"object":"list","data":[…]}` liveness snapshot (empty registry here).
#[tokio::test]
async fn jobs_list_success_shape_unchanged() {
    let app = test_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let url = server.url("/v1/jobs");
    let response = server.request(TestServer::client().get(url)).await;
    assert_eq!(response.status, StatusCode::OK);
    let value: Value = serde_json::from_str(&response.text()).expect("jobs list is JSON");
    // Shape only: the job registry is process-global and sibling tests in
    // this binary may have registered a job, so `data` need not be empty.
    assert_eq!(value["object"], "list");
    assert!(value["data"].is_array(), "data is a list: {value}");
    assert_eq!(value.as_object().map_or(0, serde_json::Map::len), 2);
    server.shutdown().await;
}
