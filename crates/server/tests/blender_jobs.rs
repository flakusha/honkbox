//! `POST /v1/jobs/blender` (FEAT-blender-job-route): the typed route's
//! contract. The request shape is checked BEFORE the store, an unstored
//! mesh is a 404, and a store-backed request without an installed Blender
//! is a named 501 that leaves NO job in the registry (a rejected request
//! never enters it).
//!
//! The end-to-end bake needs a real Blender; CI has no engine, so what CI
//! proves is the gate: the route refuses honestly instead of pretending.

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
#[path = "../src/svg.rs"]
mod svg;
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

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use reqwest::header::HeaderMap;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

const VALID_GLB: &[u8] = include_bytes!("fixtures/model_formats/glb.valid");
const TRUNCATED_GLB: &[u8] = include_bytes!("fixtures/model_formats/glb.truncated");

/// The on-disk sidecar path for a stored artifact blob.
fn sidecar_path(data_dir: &Path, sha: &str) -> PathBuf {
    let mut path = data_dir
        .join("artifacts")
        .join("blobs")
        .join(&sha[..2])
        .join(sha)
        .into_os_string();
    path.push(routes::model_formats::SIDECAR_SUFFIX);
    PathBuf::from(path)
}

/// One test-scoped data dir (unique per test name + pid; pre-cleaned).
fn tmp_dir(name: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-blender-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test data dir");
    dir
}

/// The app under test: no GPU slot, no engine, a per-test data dir.
fn app_config(data_dir: Option<PathBuf>) -> AppConfig {
    AppConfig {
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
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: data_dir.clone(),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
        artifacts: Arc::new(artifacts::Registry::new(
            data_dir,
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    }
}

/// Start the app under test on its own OS-assigned port.
async fn app_with(data_dir: Option<PathBuf>) -> TestServer {
    TestServer::start(salvo_app::router(&Arc::new(app_config(data_dir)))).await
}

/// The typed request for the mesh with the given digest.
fn job_request(sha: &str) -> Value {
    json!({
        "input": {"asset_id": sha, "format": "glb", "sha256": sha},
        "stages": [{"op": "export_glb"}],
        "params": {"seed": 7},
        "engine": {
            "blender_version": "4.5.15",
            "script_version": honkbox_external_tools::recipe_sha256(),
        },
        "output": {"format": "glb", "max_bytes": 1_048_576},
        "manifest": 1,
    })
}

/// POST the request; returns the status, the decoded body and the headers.
async fn post_job(server: &TestServer, body: Value) -> (StatusCode, Value, HeaderMap) {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/jobs/blender"))
                .header("content-type", "application/json")
                .body(serde_json::to_vec(&body).expect("json")),
        )
        .await;
    let value = serde_json::from_slice(&response.body).unwrap_or(Value::Null);
    (response.status, value, response.headers)
}

/// Upload one artifact; returns its sha256 (the artifact id).
async fn upload(server: &TestServer, bytes: &[u8]) -> String {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/artifacts"))
                .header("content-type", "application/octet-stream")
                .header("x-artifact-content-type", "model/gltf-binary")
                .body(bytes.to_vec()),
        )
        .await;
    assert_eq!(response.status, StatusCode::CREATED, "artifact upload");
    let info: Value = serde_json::from_slice(&response.body).expect("artifact info");
    info["sha256"].as_str().expect("sha256").to_owned()
}

/// GET a JSON document from the app.
async fn get_json(server: &TestServer, uri: &str) -> Value {
    let response = server.get(uri).await;
    assert_eq!(response.status, StatusCode::OK, "GET {uri}");
    serde_json::from_slice(&response.body).expect("json")
}

/// The request shape is checked BEFORE the store: an unsupported manifest
/// version is a named 400 even when the mesh is not stored.
#[tokio::test]
async fn the_request_shape_is_checked_before_the_store() {
    let server = app_with(Some(tmp_dir("shape"))).await;
    let mut request = job_request(&"a".repeat(64));
    request["manifest"] = json!(2);
    let (status, body, headers) = post_job(&server, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "blender_manifest_version");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );
    server.shutdown().await;
}

/// A mesh that is not in the store is a 404, not a 400.
#[tokio::test]
async fn an_unstored_mesh_is_a_404() {
    let server = app_with(Some(tmp_dir("missing"))).await;
    let (status, body, headers) = post_job(&server, job_request(&"a".repeat(64))).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["code"], "blender_input_not_found");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );
    server.shutdown().await;
}

/// The artifact id IS the content digest: a caller naming another digest
/// asks for bytes the store does not hold.
#[tokio::test]
async fn a_digest_mismatch_is_a_400() {
    let server = app_with(Some(tmp_dir("digest"))).await;
    let mut request = job_request(&"a".repeat(64));
    request["input"]["sha256"] = json!("c".repeat(64));
    let (status, body, headers) = post_job(&server, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "blender_input_sha256_mismatch");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );
    server.shutdown().await;
}

/// A truncated mesh is rejected by the model-format gate with its named
/// `ModelReject` code, before the engine check and before any job or
/// validation sidecar exists.
#[tokio::test]
async fn model_formats_gate_rejects_truncated_glb_before_the_engine() {
    let data = tmp_dir("gate-reject");
    let server = app_with(Some(data.clone())).await;
    let sha = upload(&server, TRUNCATED_GLB).await;
    let (status, body, headers) = post_job(&server, job_request(&sha)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "model_truncated");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );
    let jobs = get_json(&server, "/v1/jobs").await;
    assert_eq!(jobs["data"].as_array().map(Vec::len), Some(0));
    assert!(
        !sidecar_path(&data, &sha).exists(),
        "a rejected artifact gets no validation sidecar"
    );
    server.shutdown().await;
}

/// An accepted mesh gets its `<artifact>.validation.json` sidecar beside the
/// blob; the request then reaches the engine check (501 without Blender).
#[tokio::test]
async fn model_formats_gate_writes_sidecar_for_accepted_glb() {
    let data = tmp_dir("gate-accept");
    let server = app_with(Some(data.clone())).await;
    let sha = upload(&server, VALID_GLB).await;
    let (status, body, headers) = post_job(&server, job_request(&sha)).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(body["error"]["code"], "blender_unavailable");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );
    let sidecar: Value = serde_json::from_slice(
        &std::fs::read(sidecar_path(&data, &sha)).expect("validation sidecar"),
    )
    .expect("sidecar json");
    assert_eq!(sidecar["format"], "glb");
    assert_eq!(sidecar["format_version"], 2);
    assert_eq!(sidecar["validator_version"], "model-formats/1");
    assert_eq!(sidecar["sha256"], sha);
    assert_eq!(sidecar["size_bytes"], VALID_GLB.len());
    server.shutdown().await;
}

/// Without an installed Blender the route answers a named 501 and
/// registers NO job: a refused request never enters the registry.
#[tokio::test]
async fn without_an_engine_the_route_is_a_named_501() {
    let server = app_with(Some(tmp_dir("engine"))).await;
    let sha = upload(&server, VALID_GLB).await;
    let (status, body, headers) = post_job(&server, job_request(&sha)).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(body["error"]["code"], "blender_unavailable");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );

    let jobs = get_json(&server, "/v1/jobs").await;
    assert_eq!(jobs["data"].as_array().map(Vec::len), Some(0));
    server.shutdown().await;
}

/// The `OpenAPI` document serves the route.
#[tokio::test]
async fn the_openapi_document_serves_the_route() {
    let server = app_with(Some(tmp_dir("openapi"))).await;
    let doc = get_json(&server, "/v1/openapi.json").await;
    assert!(
        doc["paths"]["/v1/jobs/blender"].is_object(),
        "the path is served"
    );
    server.shutdown().await;
}

/// The capability document agrees with the route: the flag is `false`
/// without an engine, and the blender queue row is CALLABLE (the route
/// exists), so it is no longer reserved capacity.
#[tokio::test]
async fn the_capability_document_agrees_with_the_route() {
    let server = app_with(Some(tmp_dir("caps"))).await;
    let doc = get_json(&server, "/v1/capabilities").await;
    assert_eq!(doc["features"]["blender"], false);
    let kinds = doc["queue"]["kinds"].as_array().expect("queue kinds");
    let blender = kinds
        .iter()
        .find(|row| row["kind"] == "blender")
        .expect("the blender row");
    assert_eq!(blender["reserved"], false);
    server.shutdown().await;
}
