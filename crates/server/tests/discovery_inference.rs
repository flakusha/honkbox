//! E2E discovery + inference: a temp `<data_dir>/models/{llm,sd}` tree
//! holding synthetic-but-scannable fixture weights is found by the real
//! registry scan (`POST /v1/models/refresh` → `GET /v1/models`), and the
//! discovered slugs then round-trip through the stub chat and stub image
//! pipelines. The empty-tree case asserts empty discovery and clean
//! (non-panic) inference errors. No network, no real weights, no GPU:
//! ports are OS-assigned (`TestServer`), temp paths are unique per test.

// `#[path]` includes pull in whole source modules; untested items and
// salvo's generated `#[handler]` futures are dead/async-free in this binary.
#![allow(
    dead_code,
    clippy::unused_async_trait_impl,
    clippy::redundant_closure_for_method_calls
)]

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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// Serializes GPU-slot-reserving tests within this binary (see `chat`).
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Unique temp tree, removed on drop even when an assert panics.
struct TempTree(std::path::PathBuf);

impl Drop for TempTree {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn unique_temp_tree(tag: &str) -> TempTree {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-e2e-disc-{tag}-{}-{nanos}-{seq}",
            std::process::id()
        ));
    std::fs::create_dir_all(&dir).expect("create temp tree");
    TempTree(dir)
}

/// Minimal valid GGUF prologue: magic + version 3 + zero tensors + zero KVs
/// (24 bytes). The registry probe accepts exactly this shape
/// (`crates/registry/src/metadata.rs` `probe_gguf`: `GGUF` magic, version
/// 1..=3, then the two u64 counts), so the file probes as GGUF with no
/// arch/type KV and falls back to the LLM root kind — `llm`, never Unknown.
fn gguf_header() -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out
}

/// Minimal valid safetensors header: u64 LE length prefix + JSON naming one
/// tensor under the SD-positive `diffusion_model.` prefix. The probe reads
/// only that prefix (`read_safetensors_header`) and the classifier's
/// tensor-name cascade maps `diffusion_model.*` to `Sd`
/// (`crates/registry/src/lib.rs` `safetensors_cascade`), so the file
/// classifies as an SD checkpoint without any tensor data following.
fn safetensors_header() -> Vec<u8> {
    let header = br#"{"diffusion_model.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header);
    out
}

const LLM_SLUG: &str = "llm:tiny-chat.gguf";
const SD_SLUG: &str = "comfy:checkpoints/tiny-diffusion.safetensors";

fn test_app(roots: honkbox_registry::ModelRoots, data_dir: std::path::PathBuf) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: Vec::new(),
        }))),
        roots,
        llm_model: None,
        stt_model: None,
        tts_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: Some(data_dir.clone()),
        artifacts: Arc::new(artifacts::Registry::new(
            Some(data_dir),
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

/// `POST /v1/chat` with a JSON body carrying `model`; returns status + body.
async fn chat(app: Arc<AppConfig>, model: &str) -> (StatusCode, String) {
    post_chat(app, "/v1/chat", model).await
}

/// One chat-shaped POST to `path`; returns status + body.
async fn post_chat(app: Arc<AppConfig>, path: &str, model: &str) -> (StatusCode, String) {
    // The GPU slot is process-global; serialize slot-reserving requests or
    // one test's reserve would 429 another's (same contract as `models.rs`).
    let _slot = SLOT_LOCK.lock().await;
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
    })
    .to_string();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(
            TestServer::client()
                .post(server.url(path))
                .header("content-type", "application/json")
                .body(body),
        )
        .await;
    let result = (response.status, response.text());
    server.shutdown().await;
    result
}

/// `POST /v1/images/generations` for `model`; returns status + parsed body.
async fn generate_image(app: Arc<AppConfig>, model: &str) -> (StatusCode, Value) {
    let _slot = SLOT_LOCK.lock().await;
    let server = TestServer::start(salvo_app::router(&app)).await;
    let body = json!({"model": model, "prompt": "a tiny bridge", "size": "64x64", "n": 1});
    let response = server.post_json("/v1/images/generations", &body).await;
    let result = (response.status, response.json().expect("json body"));
    server.shutdown().await;
    result
}

fn managed_roots(data_dir: &std::path::Path) -> honkbox_registry::ModelRoots {
    // Mirrors the managed download roots appended under `<data_dir>/models`
    // (`crates/server/src/config/load.rs` `append_managed_roots`).
    honkbox_registry::ModelRoots {
        llm_dirs: vec![data_dir.join("models").join("llm")],
        comfyui_dirs: vec![data_dir.join("models").join("sd")],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    }
}

/// Discovery end to end: fixture files under a temp managed-models tree are
/// listed by the real scan with the expected slugs/kinds, and both
/// discovered slugs then succeed against the stub inference backends.
#[tokio::test]
async fn discovery_then_stub_inference_round_trip() {
    // Keep the temp-file models out of the real/default cache DB.
    honkbox_registry::db::set_db_override(None);
    let base = unique_temp_tree("disc");
    let data_dir = base.0.join("data");
    let llm_root = data_dir.join("models").join("llm");
    let sd_checkpoints = data_dir.join("models").join("sd").join("checkpoints");
    std::fs::create_dir_all(&llm_root).expect("create llm root");
    std::fs::create_dir_all(&sd_checkpoints).expect("create sd checkpoints");
    std::fs::write(llm_root.join("tiny-chat.gguf"), gguf_header()).expect("write llm fixture");
    std::fs::write(
        sd_checkpoints.join("tiny-diffusion.safetensors"),
        safetensors_header(),
    )
    .expect("write sd fixture");

    let app = test_app(managed_roots(&data_dir), data_dir);
    let server = TestServer::start(salvo_app::router(&app)).await;

    let response = server
        .request(TestServer::client().post(server.url("/v1/models/refresh")))
        .await;
    assert_eq!(
        response.status,
        StatusCode::OK,
        "refresh: {}",
        response.text()
    );

    let response = server.get("/v1/models").await;
    assert_eq!(response.status, StatusCode::OK);
    let body: Value = response.json().expect("json");
    let data = body["data"].as_array().expect("data array");
    assert_eq!(data.len(), 2, "both fixtures discovered: {body}");
    let row_for = |slug: &str| {
        data.iter()
            .find(|row| row["slug"] == slug)
            .unwrap_or_else(|| panic!("row for {slug} in {body}"))
    };
    let llm_row = row_for(LLM_SLUG);
    assert_eq!(llm_row["kind"], "llm", "llm row: {llm_row}");
    assert!(
        llm_row["path"]
            .as_str()
            .is_some_and(|p| p.ends_with("tiny-chat.gguf")),
        "llm row path: {llm_row}"
    );
    let sd_row = row_for(SD_SLUG);
    assert_eq!(sd_row["kind"], "sd", "sd row: {sd_row}");
    assert!(
        sd_row["path"]
            .as_str()
            .is_some_and(|p| p.ends_with("tiny-diffusion.safetensors")),
        "sd row path: {sd_row}"
    );
    server.shutdown().await;

    // Inference via the discovered LLM slug (stub chat pipeline).
    let (status, text) = chat(app.clone(), LLM_SLUG).await;
    assert_eq!(status, StatusCode::OK, "chat: {text}");
    let body: Value = serde_json::from_str(&text).expect("chat json");
    // Native `/v1/chat` shape (not the OpenAI `choices` envelope): the
    // stub reply rides in `text` next to its `backend_id`.
    assert_eq!(body["backend_id"], "stub-llm", "chat body: {text}");
    assert_eq!(body["text"], "stub reply to: hi", "chat body: {text}");

    // Inference via the discovered SD slug (stub image pipeline): the
    // seeded stub renders deterministic RGBA, encoded as a b64 PNG.
    let (status, body) = generate_image(app, SD_SLUG).await;
    assert_eq!(status, StatusCode::OK, "image: {body}");
    let b64 = body["data"][0]["b64_json"].as_str().expect("b64_json");
    let image = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("decode b64_json");
    assert!(
        image.starts_with(&[0x89, b'P', b'N', b'G']),
        "expected PNG magic, got {:02x?}",
        &image[..image.len().min(8)]
    );
}

/// Empty managed tree: discovery is empty and inference attempts against
/// slugs that were never discovered fail cleanly (400 chat / 404 image),
/// never a panic.
#[tokio::test]
async fn empty_models_dir_empty_discovery_and_clean_inference_errors() {
    honkbox_registry::db::set_db_override(None);
    let base = unique_temp_tree("empty");
    let data_dir = base.0.join("data");
    std::fs::create_dir_all(data_dir.join("models").join("llm")).expect("create llm root");
    std::fs::create_dir_all(data_dir.join("models").join("sd")).expect("create sd root");

    let app = test_app(managed_roots(&data_dir), data_dir);
    let server = TestServer::start(salvo_app::router(&app)).await;

    let response = server
        .request(TestServer::client().post(server.url("/v1/models/refresh")))
        .await;
    assert_eq!(
        response.status,
        StatusCode::OK,
        "refresh: {}",
        response.text()
    );
    assert_eq!(response.body.as_slice(), br#"{"object":"list","data":[]}"#);

    let response = server.get("/v1/models").await;
    assert_eq!(response.status, StatusCode::OK);
    assert_eq!(response.body.as_slice(), br#"{"object":"list","data":[]}"#);
    server.shutdown().await;

    let (status, text) = chat(app.clone(), LLM_SLUG).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "chat on empty catalog: {text}"
    );
    assert!(text.contains("unknown model"), "chat body: {text}");

    let (status, body) = generate_image(app, SD_SLUG).await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "image on empty catalog: {body}"
    );
    assert!(
        body.to_string().contains("unknown model"),
        "image body should name the unknown model: {body}"
    );
}

/// Mismatch-marked sidecar: the scan records `checksum_state: "mismatch"`
/// for a deliberately disagreeing publisher digest, and the chat inference
/// path refuses the model with the named 409 while keeping the bytes.
#[tokio::test]
async fn checksum_mismatch_refused_on_inference_and_bytes_kept() {
    honkbox_registry::db::set_db_override(None);
    let base = unique_temp_tree("cksum");
    let data_dir = base.0.join("data");
    let llm_root = data_dir.join("models").join("llm");
    std::fs::create_dir_all(&llm_root).expect("create llm root");
    let model_path = llm_root.join("tiny-chat.gguf");
    let bytes = gguf_header();
    std::fs::write(&model_path, &bytes).expect("write llm fixture");
    let meta = std::fs::metadata(&model_path).expect("fixture metadata");
    let age = meta
        .modified()
        .expect("mtime")
        .duration_since(UNIX_EPOCH)
        .expect("mtime after epoch");
    // A publisher-declared digest that disagrees with the bytes, with a
    // stamp that no longer describes the file: admission must fail closed
    // and mark the sidecar instead of trusting or repairing it.
    let sidecar = llm_root.join("tiny-chat.gguf.sha256.json");
    std::fs::write(
        &sidecar,
        format!(
            "{{\"sha256\":\"{}\",\"origin\":\"source\",\"bytes\":{},\"mtime_secs\":{},\"mtime_nanos\":{}}}",
            "a".repeat(64),
            meta.len() + 1,
            age.as_secs(),
            age.subsec_nanos()
        ),
    )
    .expect("write mismatch sidecar");

    let app = test_app(managed_roots(&data_dir), data_dir);
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(TestServer::client().post(server.url("/v1/models/refresh")))
        .await;
    assert_eq!(
        response.status,
        StatusCode::OK,
        "refresh: {}",
        response.text()
    );
    server.shutdown().await;
    // The registry scan no longer hashes: admission is deferred to the
    // post-listen fill. Run the same fill the server spawns in `main.rs`
    // so the disagreeing publisher digest is marked mismatch first.
    routes::admit_pending_catalog((*app).clone()).await;

    let (status, text) = post_chat(app, "/v1/chat/completions", LLM_SLUG).await;
    assert_eq!(status, StatusCode::CONFLICT, "chat: {text}");
    let body: Value = serde_json::from_str(&text).expect("chat json");
    assert_eq!(
        body["error"]["code"], "checksum_mismatch",
        "named refusal: {text}"
    );

    // Kept: not deleted, not repaired.
    assert_eq!(std::fs::read(&model_path).expect("model kept"), bytes);
    let sidecar_raw = std::fs::read_to_string(&sidecar).expect("sidecar kept");
    assert!(
        sidecar_raw.contains("\"checksum_state\":\"mismatch\""),
        "sidecar not repaired: {sidecar_raw}"
    );
}

/// Stream twin of `checksum_mismatch_refused_on_inference_and_bytes_kept`:
/// `POST /v1/chat/stream` must answer the same named 409 plain-text refusal
/// before admission — the SSE route shares the sync route's checksum gate.
#[tokio::test]
async fn checksum_mismatch_refused_on_chat_stream_and_bytes_kept() {
    honkbox_registry::db::set_db_override(None);
    let base = unique_temp_tree("cksum-stream");
    let data_dir = base.0.join("data");
    let llm_root = data_dir.join("models").join("llm");
    std::fs::create_dir_all(&llm_root).expect("create llm root");
    let model_path = llm_root.join("tiny-chat.gguf");
    let bytes = gguf_header();
    std::fs::write(&model_path, &bytes).expect("write llm fixture");
    let meta = std::fs::metadata(&model_path).expect("fixture metadata");
    let age = meta
        .modified()
        .expect("mtime")
        .duration_since(UNIX_EPOCH)
        .expect("mtime after epoch");
    let sidecar = llm_root.join("tiny-chat.gguf.sha256.json");
    std::fs::write(
        &sidecar,
        format!(
            "{{\"sha256\":\"{}\",\"origin\":\"source\",\"bytes\":{},\"mtime_secs\":{},\"mtime_nanos\":{}}}",
            "a".repeat(64),
            meta.len() + 1,
            age.as_secs(),
            age.subsec_nanos()
        ),
    )
    .expect("write mismatch sidecar");

    let app = test_app(managed_roots(&data_dir), data_dir);
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(TestServer::client().post(server.url("/v1/models/refresh")))
        .await;
    assert_eq!(
        response.status,
        StatusCode::OK,
        "refresh: {}",
        response.text()
    );
    server.shutdown().await;
    // The registry scan no longer hashes: admission is deferred to the
    // post-listen fill. Run the same fill the server spawns in `main.rs`
    // so the disagreeing publisher digest is marked mismatch first.
    routes::admit_pending_catalog((*app).clone()).await;

    let (status, text) = post_chat(app, "/v1/chat/stream", LLM_SLUG).await;
    assert_eq!(status, StatusCode::CONFLICT, "chat stream: {text}");
    assert!(
        text.contains("checksum mismatch"),
        "plain-text refusal names the mismatch: {text}"
    );

    // Kept: not deleted, not repaired.
    assert_eq!(std::fs::read(&model_path).expect("model kept"), bytes);
    let sidecar_raw = std::fs::read_to_string(&sidecar).expect("sidecar kept");
    assert!(
        sidecar_raw.contains("\"checksum_state\":\"mismatch\""),
        "sidecar not repaired: {sidecar_raw}"
    );
}
