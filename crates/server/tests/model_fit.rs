//! Hardware-fit routes (`FEAT-model-hardware-fit-analysis`): `GET
//! /v1/models/fit`, `GET /v1/models/{slug}/fit`, and their contract —
//! stable `snake_case` verdict enums, explicit assumptions, zero network, and
//! no invented throughput claims.

// No lib target on this binary crate, so include the routes module directly.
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
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;
// Included only so `routes.rs`'s `crate::swap` paths resolve in this test
// binary; the swap module itself is not exercised here.
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;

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

#[path = "support/listener.rs"]
mod listener;

use honkbox_api_types::{ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use std::sync::{Arc, RwLock};

use routes::{AppConfig, AuthConfig};

/// One fake LLM entry: served `id` (alias or slug) plus its registry slug.
fn entry_with(id: &str, slug: &str, bytes: u64) -> ModelCatalogEntry {
    ModelCatalogEntry {
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        id: id.to_owned(),
        slug: slug.to_owned(),
        kind: ModelKind::Llm,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        capabilities: honkbox_api_types::ModelCapabilities::for_kind(ModelKind::Llm),
        category: "root".to_owned(),
        path: format!("/models/{slug}"),
        bytes,
        metadata: None,
        provenance: None,
        components: Vec::new(),
    }
}

fn test_app(catalog: ModelCatalog) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(catalog))),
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
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: None,
        artifacts: Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

fn catalog_one() -> ModelCatalog {
    ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry_with(
            "qwen3-8b",
            "llm:models--org--M/snapshots/sha/Q8_0.gguf",
            5_000_000_000,
        )],
    }
}

async fn start(app: &Arc<AppConfig>) -> TestServer {
    TestServer::start(salvo_app::router(app)).await
}

/// `GET /v1/models/fit`: one report per catalog entry, a machine profile
/// with a non-empty arch, explicit assumptions, and no invented speed.
#[tokio::test]
async fn fit_catalog_lists_every_model_with_profile() {
    let app = test_app(catalog_one());
    let server = start(&app).await;
    let response = server.get("/v1/models/fit").await;
    assert_eq!(response.status, StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(&response.body).expect("json");
    let profile = &body["profile"];
    assert!(profile["cpu_arch"].is_string(), "profile arch: {profile}");
    assert!(
        profile["accelerator"].is_string(),
        "profile accelerator: {profile}"
    );
    let models = body["models"].as_array().expect("models array");
    assert_eq!(models.len(), 1);
    let report = &models[0];
    assert_eq!(report["slug"], "llm:models--org--M/snapshots/sha/Q8_0.gguf");
    assert_eq!(report["required_bytes"].as_u64(), Some(6_000_000_000));
    for key in ["fit_level", "run_mode", "confidence"] {
        assert!(report[key].is_string(), "{key} must be a string: {report}");
    }
    assert!(
        report["assumptions"]
            .as_array()
            .is_some_and(|items| !items.is_empty()),
        "assumptions must be explicit: {report}"
    );
    let text = body.to_string();
    assert!(
        !text.contains("tok/s") && !text.contains("tokens_per_second"),
        "{text}"
    );
    server.shutdown().await;
}

/// `GET /v1/models/fit` is deterministic across repeated requests: the
/// analysis is pure, so two snapshots of the same catalog are byte-identical.
#[tokio::test]
async fn fit_catalog_is_deterministic() {
    let app = test_app(catalog_one());
    let server = start(&app).await;
    let first = server.get("/v1/models/fit").await;
    let second = server.get("/v1/models/fit").await;
    assert_eq!(first.status, StatusCode::OK);
    assert_eq!(second.status, StatusCode::OK);
    assert_eq!(first.body, second.body, "fit analysis must be pure");
    server.shutdown().await;
}

/// `GET /v1/models/{slug}/fit` resolves the operator alias AND the raw
/// registry slug, and reports the entry's own slug back.
#[tokio::test]
async fn fit_route_resolves_alias_and_slug() {
    let app = test_app(catalog_one());
    let server = start(&app).await;
    for name in ["qwen3-8b", "llm:models--org--M/snapshots/sha/Q8_0.gguf"] {
        // Slashes inside a registry slug must be percent-encoded: the route
        // parameter is one path segment.
        let encoded = name.replace('/', "%2F");
        let response = server
            .request(TestServer::client().get(server.url(&format!("/v1/models/{encoded}/fit"))))
            .await;
        assert_eq!(response.status, StatusCode::OK, "name {name}");
        let body: serde_json::Value = serde_json::from_slice(&response.body).expect("json");
        assert_eq!(body["slug"], "llm:models--org--M/snapshots/sha/Q8_0.gguf");
        assert_eq!(body["required_bytes"].as_u64(), Some(6_000_000_000));
    }
    server.shutdown().await;
}

/// An unknown name is a named 404 (`model_not_found`), never a guess.
#[tokio::test]
async fn unknown_slug_is_named_404() {
    let app = test_app(catalog_one());
    let server = start(&app).await;
    let response = server.get("/v1/models/llm:nope.gguf/fit").await;
    assert_eq!(response.status, StatusCode::NOT_FOUND);
    let body: serde_json::Value = serde_json::from_slice(&response.body).expect("json");
    assert_eq!(body["error"]["code"], "model_not_found", "{body}");
    server.shutdown().await;
}

/// Wire contract: verdict enums are the stable `snake_case` names the web UI
/// and loop-lore clients parse (`too_tight`, `moe_offload`, `estimated`).
#[tokio::test]
async fn fit_verdict_enums_are_stable_snake_case() {
    let app = test_app(catalog_one());
    let server = start(&app).await;
    let response = server.get("/v1/models/qwen3-8b/fit").await;
    assert_eq!(response.status, StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(&response.body).expect("json");
    let level = body["fit_level"].as_str().expect("fit_level string");
    assert!(
        ["perfect", "good", "marginal", "too_tight", "unknown"].contains(&level),
        "fit_level {level}"
    );
    let mode = body["run_mode"].as_str().expect("run_mode string");
    assert!(
        ["gpu", "moe_offload", "cpu_gpu", "cpu", "unknown"].contains(&mode),
        "run_mode {mode}"
    );
    let confidence = body["confidence"].as_str().expect("confidence string");
    assert!(
        ["measured", "estimated", "unknown"].contains(&confidence),
        "confidence {confidence}"
    );
    // Recommendations are withheld (no header metadata on this fixture) and
    // the reasons say so.
    assert_eq!(body["recommended_quant"], serde_json::Value::Null);
    assert_eq!(body["recommended_context"], serde_json::Value::Null);
    server.shutdown().await;
}
