//! Additive memory-readout byte decomposition: per-entry demand fields,
//! `eviction_reason`, and the top-level `budget` on the existing residency
//! routes. Drain honesty is unchanged ("not listed" is not "drained").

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

use std::sync::{Arc, RwLock};
use std::time::Duration;

use honkbox_api_types::{ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::{KvQuant, LlmPipeline, StubLlm};
use listener::TestServer;
use routes::{AppConfig, AuthConfig};
use salvo::http::StatusCode;
use serde_json::Value;
use swap::{LlmLoader, SwapManager, SwapSettings};

/// Serializes the residency-slot tests in this binary (see the same lock
/// in the sibling residency suites; the global slot is per process).
static SLOT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Stub loader: instant pipelines, no model files, no GPU.
fn stub_loader() -> LlmLoader {
    Arc::new(|_: &str, _: Option<KvQuant>| Ok(Arc::new(StubLlm::default()) as Arc<dyn LlmPipeline>))
}

fn settings(ttl: Duration, max_loaded: usize) -> SwapSettings {
    SwapSettings {
        llm_ttl: ttl,
        llm_max_loaded: max_loaded,
        max_ttl: Duration::from_hours(24),
        pinned: std::collections::HashSet::new(),
        max_resident_bytes: None,
        prefix_layout_diagnostics: false,
        estimator: None,
    }
}

fn entry(id: &str, slug: &str, bytes: u64) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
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
        path: "/dev/null-fake-weights".to_owned(),
        bytes,
        metadata: None,
        components: Vec::new(),
    }
}

fn catalog_with(entries: &[ModelCatalogEntry]) -> ModelCatalog {
    ModelCatalog {
        object: "list".to_owned(),
        data: entries.to_vec(),
    }
}

fn readout_app(catalog: ModelCatalog, vram_budget: Option<u64>) -> Arc<AppConfig> {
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
        sd: std::sync::Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: Some(Arc::new(SwapManager::new(
            settings(Duration::from_secs(3600), 4),
            stub_loader(),
        ))),
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: None,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

/// An embeddings-capable catalog entry (the LLM default is not).
fn embed_entry(id: &str, slug: &str, bytes: u64) -> ModelCatalogEntry {
    let mut entry = entry(id, slug, bytes);
    entry.kind = ModelKind::Embedding;
    entry.capabilities =
        honkbox_api_types::ModelCapabilities::for_kind(honkbox_api_types::ModelKind::Embedding);
    entry
}

/// `GET` a readout route; returns (status, parsed JSON body).
async fn get_json(app: &Arc<AppConfig>, uri: &str) -> (StatusCode, Value) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.get(uri).await;
    let status = response.status;
    let body = response.text();
    server.shutdown().await;
    let parsed = serde_json::from_str(&body).unwrap_or_else(|err| panic!("{uri}: {err}: {body}"));
    (status, parsed)
}

/// `POST /v1/chat` to warm a resident entry; asserts the 200.
async fn warm(app: &Arc<AppConfig>, model: &str) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let response = server.post_json("/v1/chat", &body).await;
    assert_eq!(response.status, StatusCode::OK, "warm {model}");
    server.shutdown().await;
}

/// Per-entry demand fields decompose the catalog estimate: weights carry
/// it, the rest are `null` (unknown, never `0`), the total is the
/// server-side sum, and the estimate is labeled `estimated`/`false`.
#[tokio::test]
async fn demand_fields_decompose_bytes() {
    let _slot = SLOT_LOCK.lock().await;
    let app = readout_app(catalog_with(&[entry("qwen3", "llm:qwen.gguf", 4096)]), None);
    warm(&app, "qwen3").await;

    let (status, memory) = get_json(&app, "/v1/memory").await;
    assert_eq!(status, StatusCode::OK);
    let resident = memory["resident"].as_array().expect("resident array");
    assert_eq!(resident.len(), 1);
    let qwen = &resident[0];
    assert_eq!(qwen["weights_bytes"], 4096);
    assert_eq!(qwen["total_bytes"], 4096, "server-side sum of presents");
    assert!(qwen.get("projector_bytes").is_none());
    assert!(qwen.get("kv_bytes").is_none());
    assert!(qwen.get("scratch_bytes").is_none());
    assert!(qwen.get("ram_bytes").is_none());
    assert_eq!(qwen["measured"], false);
    assert_eq!(qwen["demand_source"], "estimated");
    assert!(
        qwen.get("eviction_reason").is_none(),
        "resident entry has no transition yet"
    );
    // The pre-existing estimate column is untouched.
    assert_eq!(qwen["bytes"], 4096);
    assert_eq!(memory["bytes_reserved"], 4096);
}

/// A catalog miss reads `null`, never `0` (`0` keeps its unmanaged
/// meaning): evict the scan entry after the warm and re-read.
#[tokio::test]
async fn unknown_catalog_means_null_not_zero() {
    let _slot = SLOT_LOCK.lock().await;
    let app = readout_app(catalog_with(&[entry("qwen3", "llm:qwen.gguf", 4096)]), None);
    warm(&app, "qwen3").await;
    *app.catalog.write().expect("catalog lock") = Arc::new(catalog_with(&[]));

    let (status, memory) = get_json(&app, "/v1/memory").await;
    assert_eq!(status, StatusCode::OK);
    let resident = memory["resident"].as_array().expect("resident array");
    assert_eq!(resident.len(), 1, "still resident, scan entry gone");
    let qwen = &resident[0];
    assert!(qwen.get("weights_bytes").is_none());
    assert!(qwen.get("total_bytes").is_none());
    assert!(qwen.get("demand_source").is_none());
    assert!(qwen.get("bytes").is_none());
    assert_eq!(qwen["measured"], false);
    assert!(memory.get("bytes_reserved").is_none());
}

/// `total_bytes` equals the server-side sum across residents, and the
/// budget reports committed/headroom without setting policy.
#[tokio::test]
async fn total_equals_server_sum_with_budget() {
    let _slot = SLOT_LOCK.lock().await;
    let budget: u64 = 1 << 30;
    let app = readout_app(
        catalog_with(&[
            entry("a", "llm:a.gguf", 1000),
            entry("b", "llm:b.gguf", 2000),
        ]),
        Some(budget),
    );
    warm(&app, "a").await;
    warm(&app, "b").await;

    let (status, memory) = get_json(&app, "/v1/memory").await;
    assert_eq!(status, StatusCode::OK);
    let resident = memory["resident"].as_array().expect("resident array");
    let server_total: u64 = resident
        .iter()
        .map(|entry| entry["total_bytes"].as_u64().expect("total present"))
        .fold(0, u64::saturating_add);
    assert_eq!(server_total, 3000);
    let committed = memory["budget"]["vram_committed_bytes"]
        .as_u64()
        .expect("budget committed");
    assert_eq!(committed, server_total, "committed is the server sum");
    assert_eq!(memory["budget"]["vram_budget_bytes"], budget);
    assert_eq!(
        memory["budget"]["vram_headroom_bytes"],
        budget - server_total
    );
    assert_eq!(memory["budget"]["oom_near_misses"], 0);
}

/// No swap manager, no budget object (`null` = unmanaged).
#[tokio::test]
async fn budget_absent_without_swap() {
    let app = readout_app(catalog_with(&[]), Some(1 << 30));
    let no_swap = Arc::new(AppConfig {
        swap: None,
        ..(*app).clone()
    });
    let (status, memory) = get_json(&no_swap, "/v1/memory").await;
    assert_eq!(status, StatusCode::OK);
    assert!(memory.get("budget").is_none(), "unmanaged means no budget");
}

/// Drain honesty is unchanged: an explicit unload depopulates the readout
/// (the entry is "not listed", never claimed "drained") with the same
/// `explicit` reason and drain header as before.
#[tokio::test]
async fn drain_honesty_unchanged() {
    let _slot = SLOT_LOCK.lock().await;
    let app = readout_app(catalog_with(&[entry("qwen3", "llm:qwen.gguf", 4096)]), None);
    warm(&app, "qwen3").await;

    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(TestServer::client().post(server.url("/api/models/unload/qwen3")))
        .await;
    assert_eq!(response.status, StatusCode::OK);
    let drain = response
        .headers
        .get("x-honkbox-drain")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let body = response.text();
    server.shutdown().await;
    let parsed: Value = serde_json::from_str(&body).expect("unload JSON");
    assert_eq!(parsed["unloaded"], true);
    assert_eq!(parsed["reason"], "explicit");
    assert_eq!(drain.as_deref(), Some("drained"));

    let (status, memory) = get_json(&app, "/v1/memory").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(memory["resident"].as_array().expect("array").len(), 0);
}

/// `/running` mirrors the same demand projection as `/v1/memory`.
#[tokio::test]
async fn running_mirrors_demand_fields() {
    let _slot = SLOT_LOCK.lock().await;
    let app = readout_app(catalog_with(&[entry("qwen3", "llm:qwen.gguf", 4096)]), None);
    warm(&app, "qwen3").await;

    let (status, running) = get_json(&app, "/running").await;
    assert_eq!(status, StatusCode::OK);
    let entries = running["running"].as_array().expect("running array");
    assert_eq!(entries.len(), 1);
    let qwen = &entries[0];
    assert_eq!(qwen["model"], "llm:qwen.gguf", "compat key untouched");
    assert_eq!(qwen["weights_bytes"], 4096);
    assert_eq!(qwen["total_bytes"], 4096);
    assert_eq!(qwen["measured"], false);
    assert_eq!(qwen["demand_source"], "estimated");
    assert!(qwen.get("eviction_reason").is_none());
}

/// Embed residents ride the same readout under the `kind: "embed"`
/// discriminator, with the seven projected fields and the same estimate
/// labels the chat entries use (TASK-embed-cache-parity).
#[tokio::test]
async fn embed_resident_appears_with_kind_discriminator() {
    let _slot = SLOT_LOCK.lock().await;
    let app = readout_app(
        catalog_with(&[embed_entry("emb", "llm:embed.gguf", 4096)]),
        None,
    );
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .post_json(
            "/v1/embeddings",
            &serde_json::json!({"model": "emb", "input": "hello"}),
        )
        .await;
    assert_eq!(response.status, StatusCode::OK, "{}", response.text());
    server.shutdown().await;

    let (status, memory) = get_json(&app, "/v1/memory").await;
    assert_eq!(status, StatusCode::OK);
    let resident = memory["resident"].as_array().expect("resident array");
    assert_eq!(resident.len(), 1, "only the embed resident in this app");
    let embed = &resident[0];
    assert_eq!(embed["kind"], "embed");
    assert_eq!(embed["slug"], "llm:embed.gguf");
    assert!(embed["loaded_at"].as_u64().expect("loaded_at") > 0);
    assert_eq!(embed["pinned"], false);
    assert_eq!(embed["in_use"], false, "the request holder is gone");
    assert_eq!(embed["bytes"], 4096);
    assert_eq!(embed["weights_bytes"], 4096);
    assert_eq!(embed["total_bytes"], 4096);
    assert_eq!(embed["measured"], false);
    assert_eq!(embed["demand_source"], "estimated");
    let ttl_secs = embed["ttl_secs"].as_u64().expect("ttl_secs");
    assert!(ttl_secs > 0, "idle budget from the [swap] max_ttl window");
    assert!(embed["expires_at"].as_u64().expect("expires_at") > 0);
    assert_eq!(memory["bytes_reserved"], 4096);
}
