//! `/v1/models` catalog + per-request `model` validation (P0 of the
//! llama-swap parity plan).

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
use serde_json::json;
use std::sync::{Arc, LazyLock, RwLock};

use routes::{AppConfig, AuthConfig};

/// Serializes GPU-slot-reserving tests within this binary (see `chat`).
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// One fake LLM entry per slug; enough shape for the validation checks.
fn catalog_with(slugs: &[&str]) -> ModelCatalog {
    ModelCatalog {
        object: "list".to_owned(),
        data: slugs.iter().map(|slug| entry_with(slug, slug)).collect(),
    }
}

/// One fake LLM entry: served `id` (alias or slug) plus its registry slug.
#[allow(clippy::too_many_arguments)]
/// Three-part split GGUF under a temp LLM root surfaces as ONE `/v1/models`
/// row with three ordered components, summed bytes, part-1 path, and a working
/// slug lookup (`TASK-split-gguf-group-merge`).
#[tokio::test]
async fn split_gguf_probes_as_one_v1_models_entry_with_three_components() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-server-split-gguf-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).expect("temp llm dir");
    let mut header = b"GGUF".to_vec();
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&2u64.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    let names = [
        "family-7b-q4-00001-of-00003.gguf",
        "family-7b-q4-00002-of-00003.gguf",
        "family-7b-q4-00003-of-00003.gguf",
    ];
    for (i, name) in names.iter().enumerate() {
        std::fs::write(llm.join(name), &header[..header.len() - i]).expect("write part");
    }
    let roots = honkbox_registry::ModelRoots {
        llm_dirs: vec![llm.clone()],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let found = honkbox_registry::scan_roots(&roots);
    let catalog = routes::refresh_catalog(&found, None, &[]).expect("refresh_catalog");
    let app = test_app_with_roots(catalog, roots);
    let server = TestServer::start(salvo_app::router(&app)).await;

    let res = server.get("/v1/models").await;
    assert_eq!(res.status, StatusCode::OK);
    let body: serde_json::Value = res.json().expect("json");
    let data = body["data"].as_array().expect("data array");
    assert_eq!(data.len(), 1, "3 parts must group into 1 row: {body}");
    let row = &data[0];
    let slug = "llm:family-7b-q4-00001-of-00003.gguf";
    assert_eq!(row["slug"], slug);
    assert_eq!(row["bytes"], header.len() * 3 - 3);
    let path = row["path"].as_str().expect("path");
    assert!(path.ends_with(names[0]), "part 1 is the load path: {path}");
    let components = row["components"].as_array().expect("components array");
    assert_eq!(components.len(), 3);
    for (idx, comp) in components.iter().enumerate() {
        assert_eq!(comp["part_index"], idx + 1);
        assert_eq!(comp["part_total"], 3);
        assert_eq!(comp["slug"], format!("llm:{}", names[idx]));
    }
    assert_eq!(
        routes::resolve_model_slug(slug, &app.catalog.read().unwrap()),
        Some(slug)
    );

    let _ = std::fs::remove_dir_all(&base);
}

fn entry_with(id: &str, slug: &str) -> ModelCatalogEntry {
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
        path: format!("/models/{slug}"),
        bytes: 1,
        metadata: None,
        components: Vec::new(),
    }
}

fn test_app_with_roots(
    catalog: ModelCatalog,
    roots: honkbox_registry::ModelRoots,
) -> Arc<AppConfig> {
    test_app_with_catalog_and_swap(Arc::new(RwLock::new(Arc::new(catalog))), roots, None)
}

fn test_app_with_catalog_and_swap(
    catalog: Arc<RwLock<Arc<ModelCatalog>>>,
    roots: honkbox_registry::ModelRoots,
    swap_manager: Option<Arc<swap::SwapManager>>,
) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog,
        roots,
        llm_model: None,
        stt_model: None,
        tts_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: std::sync::Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: swap_manager,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: None,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: std::sync::Arc::new(
            downloads::DownloadManager::new(None).expect("download manager"),
        ),
    })
}

fn test_app(catalog: ModelCatalog, llm_model: Option<String>) -> Arc<AppConfig> {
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
        llm_model,
        stt_model: None,
        tts_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: std::sync::Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: None,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: std::sync::Arc::new(
            downloads::DownloadManager::new(None).expect("download manager"),
        ),
    })
}

/// `POST /v1/chat` with a JSON body carrying `model`; returns status + body.
async fn chat(app: Arc<AppConfig>, model: &str) -> (StatusCode, String) {
    // The GPU slot is process-global; cargo runs this binary's tests in
    // parallel threads, so serialize every slot-reserving request here or
    // one chat test's reserve would 429 another's (resource contract: this
    // mutex owns the slot for the whole models.rs test binary). Async-aware
    // Mutex: the guard is intentionally held across `.await`.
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
                .post(server.url("/v1/chat"))
                .header("content-type", "application/json")
                .body(body),
        )
        .await;
    let result = (response.status, response.text());
    server.shutdown().await;
    result
}

#[tokio::test]
async fn models_list_shape() {
    let config = test_app(catalog_with(&["llm:a.gguf"]), None);
    let server = TestServer::start(salvo_app::router(&config)).await;
    let response = server.get("/v1/models").await;
    assert_eq!(response.status, StatusCode::OK);
    assert_eq!(
        response.body.as_slice(),
        br#"{"object":"list","data":[{"id":"llm:a.gguf","slug":"llm:a.gguf","kind":"llm","owned_by":"local","context_length":null,"max_output":null,"thinking":false,"tool_calling":false,"modalities":["text"],"modality":{"input":[],"output":[]},"capabilities":{"chat":true,"completion":true,"tool_calling":false,"vision":false,"embeddings":false},"category":"root","path":"/models/llm:a.gguf","bytes":1}]}"#
    );
    server.shutdown().await;
}

/// REQ-2: an alias (`id` differing from the slug) and the raw registry slug
/// both dispatch; an unknown value is still the native 400.
#[tokio::test]
async fn alias_and_slug_both_resolve() {
    let catalog = ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry_with(
            "qwen3-8b",
            "llm:models--org--M/snapshots/sha/Q8_0.gguf",
        )],
    };
    let (status, _) = chat(test_app(catalog.clone(), None), "qwen3-8b").await;
    assert_eq!(status, StatusCode::OK);
    // The raw slug keeps working alongside the alias.
    let (status, _) = chat(
        test_app(catalog, None),
        "llm:models--org--M/snapshots/sha/Q8_0.gguf",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn unknown_model_is_400() {
    let (status, body) = chat(
        test_app(catalog_with(&["llm:a.gguf"]), None),
        "llm:nope.gguf",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.contains("unknown model"), "body: {body}");
}

#[tokio::test]
async fn catalog_slug_and_empty_model_are_ok() {
    // A catalog slug passes (the startup pipeline still serves it; P1 swaps).
    let (status, _) = chat(test_app(catalog_with(&["llm:a.gguf"]), None), "llm:a.gguf").await;
    assert_eq!(status, StatusCode::OK);
    // Empty model keeps the startup-configured model, as before P0.
    let (status, _) = chat(test_app(catalog_with(&["llm:a.gguf"]), None), "").await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn configured_model_accepted_without_catalog() {
    let (status, _) = chat(
        test_app(catalog_with(&[]), Some("llm:mine.gguf".to_owned())),
        "llm:mine.gguf",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // No catalog entries: only the configured slug is accepted.
    let (status, body) = chat(
        test_app(catalog_with(&[]), Some("llm:mine.gguf".to_owned())),
        "llm:other.gguf",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.contains("unknown model"), "body: {body}");
}

#[tokio::test]
async fn transcribe_validates_model_first() {
    // No content-type: model validation runs before the audio dispatch, so
    // an unknown slug is 400 (not 415).
    let config = test_app(catalog_with(&["llm:a.gguf"]), None);
    let server = TestServer::start(salvo_app::router(&config)).await;
    let response = server
        .request(TestServer::client().post(server.url("/v1/transcribe?model=llm:nope.gguf")))
        .await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    // The model gate runs BEFORE the route registers a job or takes the GPU
    // slot: a gated 400 carries no `X-Job-Id`, so the request never reached
    // the ledger and needs no slot lock (the GPU-slot audit requires that
    // pin).
    assert!(
        response.headers.get("x-job-id").is_none(),
        "a gated 400 must not reach the GPU slot"
    );
    assert!(response.text().contains("unknown model"));
    server.shutdown().await;
}

#[tokio::test]
async fn refresh_rescans_roots_and_updates_snapshot() {
    // Keep the test's temp-file models out of the real/default cache DB.
    honkbox_registry::db::set_db_override(None);
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-refresh-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).expect("create test llm root");
    let app = test_app_with_roots(
        catalog_with(&[]),
        honkbox_registry::ModelRoots {
            llm_dirs: vec![llm.clone()],
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
    );

    let server = TestServer::start(salvo_app::router(&app)).await;
    // Empty before: nothing on disk yet.
    let response = server.get("/v1/models").await;
    assert_eq!(response.body.as_slice(), br#"{"object":"list","data":[]}"#);

    // A model file appears under the configured root.
    std::fs::write(llm.join("new-model.gguf"), b"x").expect("write model file");

    // Refresh re-scans and returns the fresh body.
    let response = server
        .request(TestServer::client().post(server.url("/v1/models/refresh")))
        .await;
    assert_eq!(response.status, StatusCode::OK);
    let body = response.text();
    assert!(body.contains("llm:new-model.gguf"), "refresh body: {body}");

    // GET now serves the refreshed snapshot, and the slug validates.
    let response = server.get("/v1/models").await;
    let body = response.text();
    assert!(body.contains("llm:new-model.gguf"));
    server.shutdown().await;
    let (status, _) = chat(app, "llm:new-model.gguf").await;
    assert_eq!(status, StatusCode::OK);

    std::fs::remove_dir_all(&base).ok();
}

/// Audio roots ride the same scan + refresh machinery: STT/TTS files under the
/// configured roots surface as `stt:`/`tts:` catalog entries with `stt`/`tts`
/// kinds after `POST /v1/models/refresh`.
#[tokio::test]
async fn refresh_picks_up_audio_roots() {
    // Keep the test's temp-file models out of the real/default cache DB.
    honkbox_registry::db::set_db_override(None);
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-audio-refresh-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let stt = base.join("stt");
    let tts = base.join("tts");
    std::fs::create_dir_all(&stt).expect("create test stt root");
    std::fs::create_dir_all(&tts).expect("create test tts root");
    let app = test_app_with_roots(
        catalog_with(&[]),
        honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: vec![stt.clone()],
            tts_dirs: vec![tts.clone()],
            ocr_dirs: Vec::new(),
        },
    );

    // Audio weights appear under the configured roots.
    std::fs::write(stt.join("whisper-base.bin"), b"x").expect("write stt model");
    std::fs::write(tts.join("kokoro.safetensors"), b"yy").expect("write tts model");

    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(TestServer::client().post(server.url("/v1/models/refresh")))
        .await;
    assert_eq!(response.status, StatusCode::OK);
    let body = response.text();
    assert!(
        body.contains("stt:whisper-base.bin"),
        "refresh body: {body}"
    );
    assert!(
        body.contains("tts:kokoro.safetensors"),
        "refresh body: {body}"
    );
    assert!(body.contains("\"kind\":\"stt\""), "refresh body: {body}");
    assert!(body.contains("\"kind\":\"tts\""), "refresh body: {body}");

    // GET serves the refreshed snapshot with the audio entries.
    let body = server.get("/v1/models").await.text();
    assert!(body.contains("stt:whisper-base.bin"));
    assert!(body.contains("tts:kokoro.safetensors"));
    server.shutdown().await;

    std::fs::remove_dir_all(&base).ok();
}

#[tokio::test]
async fn refresh_is_idempotent_on_missing_roots() {
    // Missing roots must refresh to an EMPTY catalog: no cache fallback and
    // no writes to the real/default cache DB.
    honkbox_registry::db::set_db_override(None);
    // A root that does not exist refreshes to an empty catalog, never an error.
    let app = test_app_with_roots(
        catalog_with(&["llm:stale.gguf"]),
        honkbox_registry::ModelRoots {
            llm_dirs: vec![
                honkbox_residency::bucket_dir("server-tests")
                    .expect("tmp bucket")
                    .join(format!("honkbox-refresh-missing-{}", std::process::id())),
            ],
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
    );
    let server = TestServer::start(salvo_app::router(&app)).await;
    for _ in 0..2 {
        let response = server
            .request(TestServer::client().post(server.url("/v1/models/refresh")))
            .await;
        assert_eq!(response.status, StatusCode::OK);
        assert_eq!(response.body.as_slice(), br#"{"object":"list","data":[]}"#);
    }
    server.shutdown().await;
}

/// A delete-test app: `llm_dirs` are the configured LLM scan roots (delete
/// containment requires the weight file live under one), optional swap
/// manager for the residency guard.
fn delete_app(
    catalog: ModelCatalog,
    swap: Option<Arc<swap::SwapManager>>,
    llm_dirs: Vec<std::path::PathBuf>,
) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(catalog))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs,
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
        swap,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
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

/// `DELETE /v1/models/{slug}` against the assembled router; status + body text.
async fn delete_model(app: Arc<AppConfig>, slug: &str) -> (StatusCode, String) {
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(TestServer::client().delete(server.url(&format!("/v1/models/{slug}"))))
        .await;
    let result = (response.status, response.text());
    server.shutdown().await;
    result
}

/// One resident-only swap manager (seeded with a stub pipeline, loader
/// never invoked) for the 409 guardrail test.
fn seeded_swap(slug: &str) -> Arc<swap::SwapManager> {
    let manager = swap::SwapManager::new(
        swap::SwapSettings {
            llm_ttl: std::time::Duration::from_secs(60),
            llm_max_loaded: 1,
            max_ttl: std::time::Duration::from_secs(3600),
            pinned: std::collections::HashSet::new(),
            max_resident_bytes: None,
            prefix_layout_diagnostics: false,
            estimator: None,
        },
        Arc::new(
            |_: &str,
             _: Option<honkbox_llm_worker::KvQuant>|
             -> Result<Arc<dyn honkbox_llm_worker::LlmPipeline>, swap::SwapError> {
                Err(swap::SwapError::Load("loader unused in test".to_owned()))
            },
        ),
    );
    let identity = swap::stub_identity_resolver()(slug, None).expect("stub identity");
    manager.seed(&identity, Arc::new(StubLlm::default()));
    Arc::new(manager)
}

/// Deletion success: the weight file is gone from disk, the response names
/// what was removed, and the catalog no longer carries the entry
/// (permanent — no trash, no undo).
#[tokio::test]
async fn delete_removes_file_and_catalog_entry() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-delete-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dir = std::fs::canonicalize(&dir).expect("canonical tmp dir");
    let file = dir.join("gone.gguf");
    std::fs::write(&file, b"weights").expect("write weight file");

    let mut catalog = catalog_with(&["llm:gone.gguf", "llm:keep.gguf"]);
    catalog.data[0].path = file.display().to_string();
    let app = delete_app(catalog, None, vec![dir.clone()]);

    let (status, body) = delete_model(app.clone(), "llm:gone.gguf").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!file.exists(), "weight file must be gone");
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("delete body");
    assert_eq!(parsed["deleted"], true);
    assert_eq!(parsed["slug"], "llm:gone.gguf");
    assert_eq!(
        parsed["removed"][0].as_str().map(str::to_owned),
        Some(file.display().to_string()),
    );
    std::fs::remove_dir_all(&dir).ok();

    // Catalog entry dropped: the post-delete rescan over the empty roots
    // swapped the snapshot, so GET /v1/models no longer lists the slug.
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server.get("/v1/models").await;
    assert_eq!(response.status, StatusCode::OK);
    let list: serde_json::Value = response.json().expect("catalog list");
    assert_eq!(list["data"].as_array().map(Vec::len), Some(0), "{list}");
    server.shutdown().await;
}

/// Deleting an unknown slug is a 404 `OpenAI` envelope.
#[tokio::test]
async fn delete_unknown_slug_is_404() {
    let (status, body) = delete_model(
        delete_app(catalog_with(&["llm:a.gguf"]), None, Vec::new()),
        "llm:nope.gguf",
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("envelope");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("unknown model")),
        "{parsed}"
    );
}

/// Deleting a resident model is refused with 409: unload first.
#[tokio::test]
async fn delete_resident_model_is_409() {
    let slug = "llm:resident.gguf";
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-delete-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let file = dir.join("resident.gguf");
    std::fs::write(&file, b"weights").expect("write weight file");

    let mut catalog = catalog_with(&[slug]);
    catalog.data[0].path = file.display().to_string();
    let (status, body) = delete_model(
        delete_app(catalog, Some(seeded_swap(slug)), vec![dir.clone()]),
        slug,
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(file.exists(), "resident model's file must survive");
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("envelope");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("resident")),
        "{parsed}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A `mismatch` checksum sidecar refuses model resolution (LLM + embed
/// resolver/loader) and the provenance gate with the named code, keeping
/// the bytes on disk.
#[test]
fn checksum_mismatch_refuses_model_resolution() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-checksum-mismatch-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("mismatch.gguf");
    std::fs::write(&path, b"weights").expect("write weights");
    let sidecar = format!("{}.sha256.json", path.display());
    std::fs::write(
        &sidecar,
        json!({
            "sha256": "0".repeat(64),
            "origin": "source",
            "bytes": 7,
            "mtime_secs": 0,
            "mtime_nanos": 0,
            "checksum_state": "mismatch",
        })
        .to_string(),
    )
    .expect("write mismatch sidecar");

    let slug = "llm:mismatch.gguf";
    let mut entry = entry_with(slug, slug);
    entry.path = path.display().to_string();
    let catalog = Arc::new(RwLock::new(Arc::new(ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry.clone()],
    })));
    let Err(err) = swap::catalog_llm_inputs(&catalog, &swap::CachePolicy::default(), slug, None)
    else {
        panic!("mismatch must refuse resolution")
    };
    assert!(
        err.is_checksum_mismatch(),
        "refusal must carry the mismatch marker"
    );
    let msg = err.to_string();
    assert!(msg.contains("checksum_mismatch"), "{msg}");
    assert!(msg.contains("bytes kept"), "{msg}");
    let Err(embed_err) = swap::catalog_embed_identity_resolver()(&entry) else {
        panic!("mismatch must refuse embed identity")
    };
    assert!(embed_err.contains("checksum_mismatch"), "{embed_err}");
    let Err(loader_err) = swap::catalog_embed_loader()(&entry) else {
        panic!("mismatch must refuse embed load")
    };
    assert!(loader_err.contains("checksum_mismatch"), "{loader_err}");
    let refusal = routes::provenance::require_verified_provenance(&entry)
        .expect_err("mismatch must fail closed at the provenance gate");
    assert_eq!(refusal.code(), "checksum_mismatch");
    assert_eq!(refusal.status(), StatusCode::CONFLICT);
    assert!(path.exists(), "mismatch bytes must be kept");
    std::fs::remove_dir_all(&dir).ok();
}

/// `/v1/chat/stream` with a declared prefix layout resolves through the swap
/// manager; a checksum-mismatch refusal must be a named 409, not a 500 `Load`.
#[tokio::test]
async fn chat_stream_prefix_layout_checksum_mismatch_is_409() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-chat-stream-mismatch-{}",
            ulid::Ulid::new()
        ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("mismatch.gguf");
    std::fs::write(&path, b"weights").expect("write weights");
    let sidecar = format!("{}.sha256.json", path.display());
    std::fs::write(
        &sidecar,
        json!({
            "sha256": "0".repeat(64),
            "origin": "source",
            "bytes": 7,
            "mtime_secs": 0,
            "mtime_nanos": 0,
            "checksum_state": "mismatch",
        })
        .to_string(),
    )
    .expect("write mismatch sidecar");

    let slug = "llm:mismatch.gguf";
    let mut entry = entry_with(slug, slug);
    entry.path = path.display().to_string();
    let catalog = Arc::new(RwLock::new(Arc::new(ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry],
    })));
    let settings = swap::SwapSettings {
        llm_ttl: std::time::Duration::from_secs(60),
        llm_max_loaded: 1,
        max_ttl: std::time::Duration::from_secs(3600),
        pinned: std::collections::HashSet::new(),
        max_resident_bytes: None,
        prefix_layout_diagnostics: false,
        estimator: None,
    };
    let loader = Arc::new(
        |_: &str,
         _: Option<honkbox_llm_worker::KvQuant>|
         -> Result<Arc<dyn honkbox_llm_worker::LlmPipeline>, swap::SwapError> {
            panic!("checksum mismatch must refuse before loading weights")
        },
    );
    let manager = Arc::new(swap::SwapManager::with_identity(
        settings,
        loader,
        swap::catalog_identity_resolver(Arc::clone(&catalog), swap::CachePolicy::default()),
    ));
    let roots = honkbox_registry::ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let app = test_app_with_catalog_and_swap(catalog, roots, Some(manager));
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/chat/stream"))
                .json(&json!({
                    "model": slug,
                    "messages": [{"role": "user", "content": "hi"}],
                    "prefix_layout": {
                        "prefix_tokens": 128,
                        "layers": 8,
                        "kv_dim": 512,
                        "quant": "q8_0"
                    }
                })),
        )
        .await;
    let status = response.status;
    // The checksum gate runs BEFORE the route registers a job or takes the
    // GPU slot (resolution precedes admission): a gated 409
    // carries no job-id header, so the request never reached the
    // ledger and needs no slot lock (the GPU-slot audit requires that pin).
    assert!(
        response.headers.get("x-job-id").is_none(),
        "a gated 409 must not reach the GPU slot"
    );
    let body = response.text();
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(
        body.contains("(code: checksum_mismatch)"),
        "named code expected in refusal: {body}"
    );
    assert!(path.exists(), "mismatch bytes must be kept");
    server.shutdown().await;
    std::fs::remove_dir_all(&dir).ok();
}

/// One `ModelComponent` pointing at `path`, for grouped delete fixtures.
fn split_component(
    path: &std::path::Path,
    index: u32,
    total: u32,
) -> honkbox_api_types::ModelComponent {
    honkbox_api_types::ModelComponent {
        path: path.display().to_string(),
        slug: format!(
            "llm:{}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
        ),
        bytes: 1,
        part_index: index,
        part_total: total,
    }
}

/// A grouped entry whose primary is `primary` and whose components list the
/// given sibling paths (part indices 2..=total).
fn grouped_entry(
    slug: &str,
    primary: &std::path::Path,
    parts: &[std::path::PathBuf],
) -> ModelCatalogEntry {
    let mut entry = entry_with(slug, slug);
    entry.path = primary.display().to_string();
    entry.bytes = parts.len() as u64 + 1;
    entry.components = parts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let index = u32::try_from(i + 2).expect("few parts");
            let total = u32::try_from(parts.len() + 1).expect("few parts");
            split_component(p, index, total)
        })
        .collect();
    entry
}

/// Deleting a complete split-GGUF group removes the primary AND every
/// recorded sibling part with its sidecar, and the post-delete rescan
/// leaves no phantom entry behind (`TASK-split-gguf-group-merge` defect:
/// only part 1 was ever removed).
#[tokio::test]
async fn delete_split_gguf_group_removes_all_parts_and_sidecars() {
    // Keep the test's temp-file models out of the real/default cache DB.
    honkbox_registry::db::set_db_override(None);
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-delete-split-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dir = std::fs::canonicalize(&dir).expect("canonical tmp dir");
    let part1 = dir.join("family-7b-00001-of-00003.gguf");
    let part2 = dir.join("family-7b-00002-of-00003.gguf");
    let part3 = dir.join("family-7b-00003-of-00003.gguf");
    let slug = "llm:family-7b-00001-of-00003.gguf";
    for part in [&part1, &part2, &part3] {
        std::fs::write(part, b"weights").expect("write part");
        let sidecar = format!("{}.sha256.json", part.display());
        std::fs::write(&sidecar, b"{}").expect("write sidecar");
    }

    let mut catalog = catalog_with(&[slug]);
    catalog.data[0] = grouped_entry(slug, &part1, &[part2.clone(), part3.clone()]);
    let app = delete_app(catalog, None, vec![dir.clone()]);

    let (status, body) = delete_model(app.clone(), slug).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    for part in [&part1, &part2, &part3] {
        assert!(!part.exists(), "{} must be gone", part.display());
        let sidecar = format!("{}.sha256.json", part.display());
        assert!(
            !std::path::Path::new(&sidecar).exists(),
            "{sidecar} must be gone"
        );
    }
    // Unrelated files in the same directory are never touched: only the
    // recorded components are candidates, nothing is globbed.
    let bystander = dir.join("bystander.gguf");
    std::fs::write(&bystander, b"keep").expect("write bystander");

    let parsed: serde_json::Value = serde_json::from_str(&body).expect("delete body");
    assert_eq!(parsed["deleted"], true);
    assert_eq!(parsed["slug"], slug);
    let removed = parsed["removed"].as_array().expect("removed list");
    assert_eq!(removed.len(), 3, "{parsed}");
    assert_eq!(
        removed[0].as_str().map(str::to_owned),
        Some(part1.display().to_string()),
        "primary first",
    );
    assert_eq!(
        removed[1].as_str().map(str::to_owned),
        Some(part2.display().to_string()),
    );
    assert_eq!(
        removed[2].as_str().map(str::to_owned),
        Some(part3.display().to_string()),
    );

    // No phantom entry: the rescan over the empty roots swapped in an empty
    // snapshot, so neither the group slug nor a part slug is listed.
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server.get("/v1/models").await;
    assert_eq!(response.status, StatusCode::OK);
    let list: serde_json::Value = response.json().expect("catalog list");
    assert_eq!(list["data"].as_array().map(Vec::len), Some(0), "{list}");
    server.shutdown().await;
    assert!(bystander.exists(), "unrelated file must survive");
    std::fs::remove_dir_all(&dir).ok();
}

/// An entry with no components (single-file model) deletes exactly one file:
/// behaviour is byte-identical to the pre-grouping deletion.
#[tokio::test]
async fn delete_single_file_model_still_removes_exactly_one_path() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-delete-single-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dir = std::fs::canonicalize(&dir).expect("canonical tmp dir");
    let file = dir.join("solo.gguf");
    std::fs::write(&file, b"weights").expect("write weight file");

    let mut catalog = catalog_with(&["llm:solo.gguf"]);
    catalog.data[0].path = file.display().to_string();
    assert!(catalog.data[0].components.is_empty(), "ungrouped entry");
    let app = delete_app(catalog, None, vec![dir.clone()]);

    let (status, body) = delete_model(app, "llm:solo.gguf").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!file.exists(), "weight file must be gone");
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("delete body");
    let removed = parsed["removed"].as_array().expect("removed list");
    assert_eq!(removed.len(), 1, "{parsed}");
    assert_eq!(
        removed[0].as_str().map(str::to_owned),
        Some(file.display().to_string()),
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A stale component path (part already gone) never fails the delete: the
/// remaining parts and the primary are still removed and the request is a
/// 200 listing only what was actually removed.
#[tokio::test]
async fn delete_split_group_with_missing_part_still_succeeds() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-delete-split-missing-{}",
            ulid::Ulid::new()
        ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dir = std::fs::canonicalize(&dir).expect("canonical tmp dir");
    let part1 = dir.join("family-3b-00001-of-00002.gguf");
    let part2 = dir.join("family-3b-00002-of-00002.gguf");
    let slug = "llm:family-3b-00001-of-00002.gguf";
    std::fs::write(&part1, b"weights").expect("write part1");
    // part2 was recorded by the scan but vanished before the delete.

    let mut catalog = catalog_with(&[slug]);
    catalog.data[0] = grouped_entry(slug, &part1, std::slice::from_ref(&part2));
    let app = delete_app(catalog, None, vec![dir.clone()]);

    let (status, body) = delete_model(app, slug).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!part1.exists(), "primary must be gone");
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("delete body");
    let removed = parsed["removed"].as_array().expect("removed list");
    assert_eq!(removed.len(), 1, "only the primary was on disk: {parsed}");
    assert_eq!(
        removed[0].as_str().map(str::to_owned),
        Some(part1.display().to_string()),
    );
    std::fs::remove_dir_all(&dir).ok();
}
