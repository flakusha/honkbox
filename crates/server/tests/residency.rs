//! REQ-5 residency control (explicit unload, `/v1/memory`, llama-swap
//! compat `/running` + `/api/models/unload`) and REQ-6 Option B (streaming
//! busy honesty: a held slot is a real HTTP 429 on both stream routes,
//! never a 200 with an error frame).

// No lib target on this binary crate, so include the modules directly.
// `allow(dead_code)`: each test binary exercises a slice of `routes.rs` /
// `swap.rs`, so the unused remainder must not trip `-D warnings`.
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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use honkbox_api_types::{ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::{
    ChatRequest as WorkerChatRequest, ChatResponse, LlmError, LlmPipeline, SamplerParams, StubLlm,
};
use listener::TestServer;
use routes::{AppConfig, AuthConfig};
use salvo::http::StatusCode;
use serde_json::Value;
use swap::{EvictOutcome, LlmLoader, SwapManager, SwapSettings};

/// Serializes every test in this binary that touches the process-global
/// residency ledger. This is the SAME lock the idol/admission suites take
/// (`admission::TEST_LEDGER_LOCK`): `routes` (and its `idol` tests) compile
/// into this binary too, and idol tests widen the ledger to eight GPU slots
/// and hold real leases - a separate lock let them run concurrently and the
/// busy-429 tests saw a free slot. Restores the default ledger configuration
/// on drop (panic-safe), so capacity is one slot for whoever locks next.
struct LedgerGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Drop for LedgerGuard {
    fn drop(&mut self) {
        honkbox_residency::global().configure(honkbox_residency::LedgerConfig::new());
    }
}

fn ledger_slot() -> LedgerGuard {
    let lock = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    honkbox_residency::global().configure(honkbox_residency::LedgerConfig::new());
    LedgerGuard { _lock: lock }
}

/// Construction/drop counters shared by the pipelines a test builds:
/// `loads` counts constructions, `live` the pipelines not yet dropped
/// (cache entries + in-flight holders).
#[derive(Debug, Default)]
struct Probe {
    loads: AtomicU64,
    live: AtomicU64,
}

/// Test double: canned completions; `Drop` decrements `live` — that drop is
/// the observable "model memory freed".
#[derive(Debug)]
struct CountingLlm {
    probe: Arc<Probe>,
}

impl Drop for CountingLlm {
    fn drop(&mut self) {
        self.probe.live.fetch_sub(1, Ordering::Relaxed);
    }
}

impl LlmPipeline for CountingLlm {
    fn complete(&self, _req: &WorkerChatRequest) -> Result<ChatResponse, LlmError> {
        Ok(ChatResponse {
            backend_id: "counting-llm".to_owned(),
            text: "hello residency".to_owned(),
            tokens: 2,
            prompt_tokens: 0,
            tool_calls: Vec::new(),
            millis: 0,
            ..ChatResponse::default()
        })
    }

    fn complete_stream(
        &self,
        _req: &WorkerChatRequest,
        sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        sink("hello ");
        sink("residency");
        Ok(ChatResponse {
            backend_id: "counting-llm".to_owned(),
            text: "hello residency".to_owned(),
            tokens: 2,
            prompt_tokens: 0,
            tool_calls: Vec::new(),
            millis: 0,
            ..ChatResponse::default()
        })
    }

    fn backend_id(&self) -> &'static str {
        "counting-llm"
    }
}

/// Constructor seam: counts constructions.
fn counting_loader(probe: &Arc<Probe>) -> LlmLoader {
    let probe = Arc::clone(probe);
    Arc::new(move |_slug: &str, _: Option<honkbox_llm_worker::KvQuant>| {
        probe.loads.fetch_add(1, Ordering::Relaxed);
        probe.live.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(CountingLlm {
            probe: Arc::clone(&probe),
        }) as Arc<dyn LlmPipeline>)
    })
}

/// Swap settings from the pieces the tests vary.
fn settings(ttl: Duration, max_loaded: usize, pinned: &[&str]) -> SwapSettings {
    SwapSettings {
        llm_ttl: ttl,
        llm_max_loaded: max_loaded,
        max_ttl: Duration::from_hours(24),
        pinned: pinned.iter().map(|slug| (*slug).to_owned()).collect(),
        max_resident_bytes: None,
        prefix_layout_diagnostics: false,
        estimator: None,
    }
}

/// Catalog entries with distinct served `id` (alias) and registry `slug`.
fn entry(id: &str, slug: &str, kind: ModelKind) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        id: id.to_owned(),
        slug: slug.to_owned(),
        kind,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        capabilities: honkbox_api_types::ModelCapabilities::for_kind(kind),
        category: "root".to_owned(),
        path: "/dev/null-fake-weights".to_owned(),
        bytes: 1,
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

fn residency_app(catalog: ModelCatalog, swap_settings: SwapSettings) -> Arc<AppConfig> {
    let probe = Arc::new(Probe::default());
    residency_app_with(
        catalog,
        SwapManager::new(swap_settings, counting_loader(&probe)),
    )
}

fn residency_app_with(
    catalog: ModelCatalog,
    manager: impl Into<Arc<SwapManager>>,
) -> Arc<AppConfig> {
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
        swap: Some(manager.into()),
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: None,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

/// `POST` a control route with no body; returns (status, body).
async fn post_control(app: &Arc<AppConfig>, uri: &str) -> (StatusCode, String) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server
        .request(TestServer::client().post(server.url(uri)))
        .await;
    let status = response.status;
    let body = response.text();
    server.shutdown().await;
    (status, body)
}

/// Same POST, plus the additive `X-Honkbox-Drain` post-state header.
async fn post_control_drain(
    app: &Arc<AppConfig>,
    uri: &str,
) -> (StatusCode, String, Option<String>) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server
        .request(TestServer::client().post(server.url(uri)))
        .await;
    let status = response.status;
    let drain = response
        .headers
        .get("x-honkbox-drain")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let body = response.text();
    server.shutdown().await;
    (status, body, drain)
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

/// Explicit unload of a resident model evicts it, returns
/// `{unloaded:true, reason:"explicit"}`, and the pipeline's memory frees
/// (the cache `Arc` drop) once the request is done.
#[tokio::test]
async fn unload_resident_evicts_and_frees() {
    let _slot = ledger_slot();
    let probe = Arc::new(Probe::default());
    let app = residency_app_with(
        catalog_with(&[entry("llm:fake.gguf", "llm:fake.gguf", ModelKind::Llm)]),
        SwapManager::new(
            settings(Duration::from_secs(3600), 2, &[]),
            counting_loader(&probe),
        ),
    );
    warm(&app, "llm:fake.gguf").await;
    assert_eq!(probe.live.load(Ordering::Relaxed), 1, "resident after warm");

    let (status, body, drain) = post_control_drain(&app, "/api/models/unload/llm:fake.gguf").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(drain.as_deref(), Some("drained"));
    let parsed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["unloaded"], true);
    assert_eq!(parsed["slug"], "llm:fake.gguf");
    assert_eq!(parsed["reason"], "explicit");
    assert_eq!(
        probe.live.load(Ordering::Relaxed),
        0,
        "cache drop frees the pipeline"
    );

    // The warm set reads empty afterwards.
    let (status, running) = get_json(&app, "/running").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(running["running"].as_array().map(Vec::len), Some(0));
}

/// A non-resident (or unknown) id is an idempotent 200
/// `{unloaded:false, reason:"not_loaded"}` — never a 404.
#[tokio::test]
async fn unload_not_resident_is_idempotent_200() {
    let _slot = ledger_slot();
    let app = residency_app(
        catalog_with(&[entry("llm:fake.gguf", "llm:fake.gguf", ModelKind::Llm)]),
        settings(Duration::from_secs(3600), 2, &[]),
    );
    for uri in [
        "/v1/models/llm:fake.gguf/unload",
        "/v1/models/llm:never-loaded.gguf/unload",
        "/api/models/unload/llm:fake.gguf",
    ] {
        let (status, body, drain) = post_control_drain(&app, uri).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {body}");
        assert!(
            drain.is_none(),
            "no eviction, no drain claim: {uri}: {drain:?}"
        );
        let parsed: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(parsed["unloaded"], false, "{uri}: {body}");
        assert_eq!(parsed["reason"], "not_loaded", "{uri}: {body}");
    }
}

/// llama-swap compat: an unknown model id is a 404 whose body contains the
/// literal `model not found` (loop-lore's classifier substring-matches it).
#[tokio::test]
async fn compat_unload_unknown_is_404_model_not_found() {
    let _slot = ledger_slot();
    let app = residency_app(
        catalog_with(&[entry("llm:fake.gguf", "llm:fake.gguf", ModelKind::Llm)]),
        settings(Duration::from_secs(3600), 2, &[]),
    );
    let (status, body) = post_control(&app, "/api/models/unload/llm:nope.gguf").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(
        body.to_lowercase().contains("model not found"),
        "404 body must contain the classifier phrase: {body}"
    );
}

/// A pinned resident refuses explicit unload with 409 and stays resident;
/// the pinned-but-absent case is the idempotent no-op instead.
#[tokio::test]
async fn unload_pinned_is_409_and_stays_resident() {
    let _slot = ledger_slot();
    let app = residency_app(
        catalog_with(&[
            entry("llm:pinned.gguf", "llm:pinned.gguf", ModelKind::Llm),
            entry("llm:free.gguf", "llm:free.gguf", ModelKind::Llm),
        ]),
        settings(Duration::from_secs(3600), 4, &["llm:pinned.gguf"]),
    );
    warm(&app, "llm:pinned.gguf").await;
    let (status, body, drain) = post_control_drain(&app, "/v1/models/llm:pinned.gguf/unload").await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(drain.is_none(), "refusal never claims a drain: {drain:?}");
    let envelope: Value = serde_json::from_str(&body).expect("openai error envelope");
    assert!(
        envelope["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("pinned")),
        "{body}"
    );

    let (_, running) = get_json(&app, "/running").await;
    let models: Vec<&str> = running["running"]
        .as_array()
        .expect("running array")
        .iter()
        .map(|r| r["model"].as_str().expect("model key"))
        .collect();
    assert_eq!(models, vec!["llm:pinned.gguf"], "pinned stays resident");

    // Pinned but never loaded: idempotent no-op, not a 409.
    let (status, body) = post_control(&app, "/v1/models/llm:free.gguf/unload").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let parsed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["unloaded"], false);
}

/// Unloading a model whose pipeline is held by an in-flight request does
/// not abort it: the holder's `Arc` clone keeps the pipeline alive, and it
/// still completes after eviction.
#[tokio::test]
async fn in_flight_pipeline_survives_eviction() {
    let _slot = ledger_slot();
    let probe = Arc::new(Probe::default());
    let manager = Arc::new(SwapManager::new(
        settings(Duration::from_secs(3600), 2, &[]),
        counting_loader(&probe),
    ));
    let pipe = manager
        .get("llm:a.gguf", None, honkbox_api_types::KeepAlive::Default)
        .await
        .unwrap();
    assert_eq!(
        manager.evict_by_slug("llm:a.gguf", metrics::UnloadReason::Explicit),
        EvictOutcome::Evicted
    );
    // The in-flight holder still completes.
    let req = WorkerChatRequest {
        model: "llm:a.gguf".to_owned(),
        messages: Vec::new(),
        max_tokens: None,
        temperature: None,
        seed: None,
        grammar: None,
        json_schema: None,
        json_object: false,
        tools_json: None,
        tool_choice_none: false,
        sampler: SamplerParams::default(),
        spec_decoding: None,
        prefix_kv_identity: None,
    };
    let reply = pipe.complete(&req).expect("in-flight completion");
    assert_eq!(reply.backend_id, "counting-llm");
    assert_eq!(
        probe.live.load(Ordering::Relaxed),
        1,
        "the holder keeps the pipeline alive"
    );
    drop(pipe);
    assert_eq!(
        probe.live.load(Ordering::Relaxed),
        0,
        "last holder drop frees the model"
    );
    // And the manager can load it again on demand.
    let _reloaded = manager
        .get("llm:a.gguf", None, honkbox_api_types::KeepAlive::Default)
        .await
        .unwrap();
    assert_eq!(probe.loads.load(Ordering::Relaxed), 2);
}

/// `/running` carries exactly the load-bearing envelope: key `running`,
/// entry key `model`, `state: "running"`.
#[tokio::test]
async fn running_envelope_shape() {
    let _slot = ledger_slot();
    let app = residency_app(
        catalog_with(&[
            entry("llm:a.gguf", "llm:a.gguf", ModelKind::Llm),
            entry("llm:b.gguf", "llm:b.gguf", ModelKind::Llm),
        ]),
        settings(Duration::from_secs(3600), 4, &[]),
    );
    warm(&app, "llm:a.gguf").await;
    warm(&app, "llm:b.gguf").await;

    let (status, running) = get_json(&app, "/running").await;
    assert_eq!(status, StatusCode::OK);
    let list = running["running"].as_array().expect("envelope key running");
    assert_eq!(list.len(), 2);
    let mut models: Vec<&str> = list
        .iter()
        .map(|r| {
            assert_eq!(r["state"], "running");
            r["model"].as_str().expect("entry key model")
        })
        .collect();
    models.sort_unstable();
    assert_eq!(models, vec!["llm:a.gguf", "llm:b.gguf"]);
}

/// `/v1/memory` lists the resident entries with `loaded_at`, `expires_at`,
/// `pinned`, `in_use`, plus capacity and GPU slot state; pinned entries
/// carry no `expires_at`.
#[tokio::test]
async fn memory_readout_fields() {
    let _slot = ledger_slot();
    let app = residency_app(
        catalog_with(&[
            entry("qwen3", "llm:qwen.gguf", ModelKind::Llm),
            entry("llm:pinned.gguf", "llm:pinned.gguf", ModelKind::Llm),
        ]),
        settings(Duration::from_secs(600), 4, &["llm:pinned.gguf"]),
    );
    warm(&app, "qwen3").await; // by alias
    warm(&app, "llm:pinned.gguf").await;

    let (status, memory) = get_json(&app, "/v1/memory").await;
    assert_eq!(status, StatusCode::OK);
    let resident = memory["resident"].as_array().expect("resident array");
    assert_eq!(resident.len(), 2);

    let unpinned = resident
        .iter()
        .find(|r| r["slug"] == "llm:qwen.gguf")
        .expect("qwen resident");
    assert_eq!(unpinned["alias"], "qwen3", "served alias reported");
    assert_eq!(unpinned["kind"], "llm");
    assert!(unpinned["loaded_at"].as_u64().is_some_and(|t| t > 0));
    assert!(
        unpinned["expires_at"]
            .as_u64()
            .is_some_and(|e| e > unpinned["loaded_at"].as_u64().unwrap()),
        "expires_at inside the TTL window: {unpinned}"
    );
    assert_eq!(unpinned["pinned"], false);
    assert_eq!(unpinned["in_use"], false, "no request in flight");
    // REQ-12: estimated bytes from the registry scan (an estimate, not a
    // measurement) and the top-level sum.
    assert_eq!(unpinned["bytes"], 1, "registry bytes estimate reported");
    assert_eq!(
        memory["bytes_reserved"], 2,
        "sum of the resident entries' estimates"
    );

    let pinned = resident
        .iter()
        .find(|r| r["slug"] == "llm:pinned.gguf")
        .expect("pinned resident");
    assert_eq!(pinned["pinned"], true);
    assert!(
        pinned.get("expires_at").is_none(),
        "pinned has no TTL: {pinned}"
    );

    let capacity = &memory["capacity"];
    assert_eq!(capacity["llm_max_loaded"], 4);
    assert_eq!(capacity["llm_ttl_secs"], 600);
    assert_eq!(memory["gpu"]["slot_busy"], false);
}

/// Bulk compat unload evicts every resident non-pinned entry and skips
/// pinned ones; one model per call compat unload accepts aliases.
#[tokio::test]
async fn bulk_unload_skips_pinned() {
    let _slot = ledger_slot();
    let probe = Arc::new(Probe::default());
    let app = residency_app_with(
        catalog_with(&[
            entry("qwen3", "llm:qwen.gguf", ModelKind::Llm),
            entry("llm:free.gguf", "llm:free.gguf", ModelKind::Llm),
            entry("llm:pinned.gguf", "llm:pinned.gguf", ModelKind::Llm),
        ]),
        SwapManager::new(
            settings(Duration::from_secs(3600), 4, &["llm:pinned.gguf"]),
            counting_loader(&probe),
        ),
    );
    warm(&app, "qwen3").await;
    warm(&app, "llm:free.gguf").await;
    warm(&app, "llm:pinned.gguf").await;

    let (status, body, drain) = post_control_drain(&app, "/api/models/unload").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(drain.as_deref(), Some("drained"));
    let parsed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["unloaded"], 2, "non-pinned only: {body}");
    assert_eq!(parsed["reason"], "explicit");

    let (_, running) = get_json(&app, "/running").await;
    let models: Vec<&str> = running["running"]
        .as_array()
        .expect("running array")
        .iter()
        .map(|r| r["model"].as_str().expect("model key"))
        .collect();
    assert_eq!(models, vec!["llm:pinned.gguf"], "pinned survivor");

    // Single compat unload through the alias.
    let (status, body) = post_control(&app, "/api/models/unload/llm:free.gguf").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let parsed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["unloaded"], false, "already bulk-evicted: {body}");
}

/// REQ-6 (Option B): with the GPU slot held, `/v1/chat/stream` is a real
/// HTTP 429 with `Retry-After` — never a 200 with an error frame.
#[tokio::test]
async fn native_stream_busy_is_429() {
    let _slot = ledger_slot();
    let _held = honkbox_residency::global()
        .try_reserve()
        .expect("hold the slot");
    let app = residency_app(
        catalog_with(&[entry("llm:fake.gguf", "llm:fake.gguf", ModelKind::Llm)]),
        settings(Duration::from_secs(3600), 2, &[]),
    );
    let server = TestServer::start(salvo_app::router(&app)).await;
    let request = serde_json::json!({
        "model": "llm:fake.gguf",
        "messages": [{"role": "user", "content": "hi"}]
    });
    let response = server.post_json("/v1/chat/stream", &request).await;
    assert_eq!(response.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        response
            .headers
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    let body = response.text();
    assert!(!body.contains("event:"), "plain 429 body, no SSE: {body}");
    server.shutdown().await;
}

/// REQ-6 (Option B): with the GPU slot held, `stream:true` on
/// `/v1/chat/completions` is a real HTTP 429 with the `OpenAI` envelope +
/// `Retry-After` — never a 200 whose only content is `event: error` +
/// `data: [DONE]` (loop-lore's `data:`-only parser would read that as a
/// clean empty completion).
#[tokio::test]
async fn completions_stream_busy_is_429_envelope() {
    let _slot = ledger_slot();
    let _held = honkbox_residency::global()
        .try_reserve()
        .expect("hold the slot");
    let app = residency_app(
        catalog_with(&[entry("llm:fake.gguf", "llm:fake.gguf", ModelKind::Llm)]),
        settings(Duration::from_secs(3600), 2, &[]),
    );
    let server = TestServer::start(salvo_app::router(&app)).await;
    let request = serde_json::json!({
        "model": "llm:fake.gguf",
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let response = server.post_json("/v1/chat/completions", &request).await;
    assert_eq!(response.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        response
            .headers
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    let body = response.text();
    assert!(!body.contains("event:"), "no SSE frames on a 429: {body}");
    let parsed: Value = serde_json::from_str(&body).expect("OpenAI envelope");
    assert_eq!(parsed["error"]["type"], "rate_limit_error");
    assert_eq!(parsed["error"]["code"], "gpu_slot_busy");
    server.shutdown().await;
}

/// REQ-6: the busy-rejection counter renders the bounded `reason` grid; an
/// immediate rejection counts under `no_wait` (the only reachable reason
/// until the FIFO queue lands).
#[tokio::test]
async fn busy_rejection_reason_labels_render() {
    let _slot = ledger_slot();
    let _held = honkbox_residency::global()
        .try_reserve()
        .expect("hold the slot");
    let app = residency_app(
        catalog_with(&[entry("llm:fake.gguf", "llm:fake.gguf", ModelKind::Llm)]),
        settings(Duration::from_secs(3600), 2, &[]),
    );
    let server = TestServer::start(salvo_app::router(&app)).await;
    let request = serde_json::json!({
        "model": "llm:fake.gguf",
        "messages": [{"role": "user", "content": "hi"}]
    });
    let response = server.post_json("/v1/chat", &request).await;
    assert_eq!(response.status, StatusCode::TOO_MANY_REQUESTS);

    let response = server.get("/metrics").await;
    let body = response.text();
    assert!(
        body.contains("honkbox_gpu_slot_busy_rejections_total{reason=\"no_wait\"} "),
        "reason series present: {body}"
    );
    for reason in ["queue_full", "queue_timeout"] {
        assert!(
            body.contains(&format!(
                "honkbox_gpu_slot_busy_rejections_total{{reason=\"{reason}\"}}"
            )),
            "reserved reason series renders: {body}"
        );
    }
    server.shutdown().await;
}

/// Explicit unload with an in-flight holder: the bounded wait expires, the
/// response says `in-flight`, and the holder still finishes — no abort.
#[tokio::test]
async fn drain_timeout_reports_in_flight_without_killing() {
    let _slot = ledger_slot();
    let probe = Arc::new(Probe::default());
    // A direct manager clone stands in for an in-flight request's `Arc`;
    // build the app around that same manager so eviction sees the holder.
    let manager = Arc::new(SwapManager::new(
        settings(Duration::from_secs(3600), 2, &[]),
        counting_loader(&probe),
    ));
    let app = residency_app_with(
        catalog_with(&[entry("llm:a.gguf", "llm:a.gguf", ModelKind::Llm)]),
        Arc::clone(&manager),
    );
    let holder = manager
        .get("llm:a.gguf", None, honkbox_api_types::KeepAlive::Default)
        .await
        .expect("warm");
    assert_eq!(probe.live.load(Ordering::Relaxed), 1);

    let (status, body, drain) = post_control_drain(&app, "/api/models/unload/llm:a.gguf").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(drain.as_deref(), Some("in-flight"));
    let parsed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["unloaded"], true);
    assert_eq!(parsed["reason"], "explicit");
    assert_eq!(
        probe.live.load(Ordering::Relaxed),
        1,
        "in-flight holder survives the eviction"
    );
    let (_, running) = get_json(&app, "/running").await;
    assert_eq!(running["running"].as_array().map(Vec::len), Some(0));

    drop(holder);
    assert_eq!(probe.live.load(Ordering::Relaxed), 0, "last drop frees it");
}

/// Concurrent requests for an uncached slug share one construction (the
/// load gate), so the warm set stays a single resident pipeline.
#[tokio::test]
async fn warm_set_serializes_concurrent_requests() {
    let _slot = ledger_slot();
    let probe = Arc::new(Probe::default());
    // Exercise the manager's load gate directly: two HTTP chat calls would
    // contend for the single GPU slot (a 429), which is a separate gate.
    let manager = Arc::new(SwapManager::new(
        settings(Duration::from_secs(3600), 2, &[]),
        counting_loader(&probe),
    ));
    let (first, second) = tokio::join!(
        manager.get("llm:a.gguf", None, honkbox_api_types::KeepAlive::Default),
        manager.get("llm:a.gguf", None, honkbox_api_types::KeepAlive::Default)
    );
    let first = first.expect("first load");
    let second = second.expect("second load");
    assert_eq!(probe.loads.load(Ordering::Relaxed), 1, "one load");
    assert_eq!(manager.residency().len(), 1, "one resident entry");
    drop((first, second));
}

/// The capability flag follows the fact that makes the control routes real.
#[tokio::test]
async fn residency_control_flag_follows_swap_presence() {
    let app = residency_app(
        catalog_with(&[entry("llm:a.gguf", "llm:a.gguf", ModelKind::Llm)]),
        settings(Duration::from_secs(3600), 2, &[]),
    );
    let (status, doc) = get_json(&app, "/v1/capabilities").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(doc["features"]["residency_control"], true);
    assert_eq!(doc["features"]["rerank"], false, "rerank flag unchanged");
}

/// Readout + unload routes are read-only with respect to the GPU ledger.
#[tokio::test]
async fn control_routes_take_no_gpu_slot() {
    let _slot = ledger_slot();
    let app = residency_app(
        catalog_with(&[entry("llm:fake.gguf", "llm:fake.gguf", ModelKind::Llm)]),
        settings(Duration::from_secs(3600), 2, &[]),
    );
    let ledger = honkbox_residency::global();
    let before = ledger.stats(honkbox_residency::ResourceKind::Llm);

    get_json(&app, "/running").await;
    get_json(&app, "/v1/memory").await;
    post_control(&app, "/api/models/unload").await;
    post_control(&app, "/api/models/unload/llm:fake.gguf").await;

    let after = ledger.stats(honkbox_residency::ResourceKind::Llm);
    assert_eq!(after.admissions, before.admissions);
    assert_eq!(after.running, before.running);
    assert_eq!(after.rejections_busy, before.rejections_busy);
}

/// An over-limit chat body is refused during the bounded read: the shared
/// 413 envelope, never a whole-body buffer or an admission attempt. The
/// slot is held for the request, so an admission attempted before the
/// limit would answer the busy 429 instead; the ledger shows no grant, no
/// busy refusal and no queued waiter for the kind.
#[tokio::test]
async fn chat_body_over_limit_is_413() {
    let _slot = ledger_slot();
    let _held = honkbox_residency::global()
        .try_reserve()
        .expect("hold the slot");
    // Counters only an admission attempt can move (a release touches none).
    let footprint = || {
        let stats = honkbox_residency::global().stats(honkbox_residency::ResourceKind::Llm);
        [
            stats.admissions,
            stats.rejections_busy,
            stats.rejections_queue_full,
            stats.queue_depth,
        ]
    };
    let before = footprint();
    let app = residency_app(
        catalog_with(&[entry("llm:fake.gguf", "llm:fake.gguf", ModelKind::Llm)]),
        settings(Duration::from_secs(3600), 2, &[]),
    );
    let server = TestServer::start(salvo_app::router(&app)).await;
    let request = serde_json::json!({
        "model": "llm:fake.gguf",
        "messages": [{"role": "user", "content": "x".repeat(routes::CHAT_BODY_LIMIT_BYTES)}]
    });
    let response = server.post_json("/v1/chat", &request).await;
    assert_eq!(response.status, StatusCode::PAYLOAD_TOO_LARGE);
    let parsed: Value = response.json().expect("413 envelope");
    assert_eq!(parsed["error"]["code"], "payload_too_large");
    assert_eq!(
        footprint(),
        before,
        "a body-limit 413 never reaches admission"
    );
    server.shutdown().await;
}
