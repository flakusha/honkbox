//! Release-before-mutate model gate (TASK-model-mutation-release-gate):
//! a live residency lease covering a model fails `DELETE /v1/models/{slug}`
//! closed with a typed 409 `model_busy` — file and catalog untouched —
//! and the identical mutation commits once the lease releases.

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
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use std::sync::{Arc, RwLock};

use routes::{AppConfig, AuthConfig};

/// One fake LLM entry: served `id` (alias or slug) plus its registry slug.
fn entry_with(id: &str, slug: &str) -> ModelCatalogEntry {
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
        bytes: 1,
        metadata: None,
        provenance: None,
        components: Vec::new(),
    }
}

/// A delete-test app: `llm_root` is the configured LLM scan root holding the
/// fixture weight file (delete containment requires it live under one), no
/// swap manager — the residency-lease gate is exercised in isolation.
fn delete_app(catalog: ModelCatalog, llm_root: &std::path::Path) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(catalog))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: vec![llm_root.to_path_buf()],
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: None,
        tts_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(honkbox_audio_worker::StubStt),
        tts: Arc::new(honkbox_audio_worker::StubTts),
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

/// Acquire a CPU-only (slot-free) lease bound to `slug` on the process-wide
/// ledger — the same singleton the route handler consults.
fn lease_for(slug: &str) -> honkbox_residency::Lease<'static> {
    honkbox_residency::global()
        .try_acquire_for_model(
            honkbox_residency::ResourceKind::Llm,
            honkbox_residency::Demand {
                gpu_slots: 0,
                ..honkbox_residency::Demand::default()
            },
            slug,
        )
        .expect("slot-free lease always admitted")
}

/// A leased model refuses deletion with a typed 409 `model_busy`: the
/// weight file stays on disk and the catalog still lists the model.
#[tokio::test]
async fn delete_with_live_lease_is_409_model_busy() {
    let slug = "llm:busy.gguf";
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-gate-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let file = dir.join("busy.gguf");
    std::fs::write(&file, b"weights").expect("write weight file");

    let mut catalog = ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry_with(slug, slug)],
    };
    catalog.data[0].path = file.display().to_string();
    let app = delete_app(catalog, &dir);

    let lease = lease_for(slug);
    let (status, body) = delete_model(app.clone(), slug).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("envelope");
    assert_eq!(parsed["error"]["code"], "model_busy", "{parsed}");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains(slug)),
        "{parsed}"
    );
    assert!(file.exists(), "leased model's file must survive");

    // Catalog snapshot untouched: GET /v1/models still lists the model.
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server.get("/v1/models").await;
    assert_eq!(response.status, StatusCode::OK);
    let list: serde_json::Value = response.json().expect("catalog list");
    assert_eq!(
        list["data"]
            .as_array()
            .map(|rows| rows.iter().any(|r| r["slug"] == slug)),
        Some(true),
        "{list}"
    );
    server.shutdown().await;

    drop(lease);
    std::fs::remove_dir_all(&dir).ok();
}

/// After the last lease releases, the IDENTICAL mutation commits: the file
/// is removed and the catalog refreshes cleanly.
#[tokio::test]
async fn delete_after_lease_release_commits() {
    let slug = "llm:released.gguf";
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-gate-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let file = dir.join("released.gguf");
    std::fs::write(&file, b"weights").expect("write weight file");

    let mut catalog = ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry_with(slug, slug)],
    };
    catalog.data[0].path = file.display().to_string();
    let app = delete_app(catalog, &dir);

    let lease = lease_for(slug);
    drop(lease);
    let (status, body) = delete_model(app.clone(), slug).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!file.exists(), "weight file must be gone after release");
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("delete body");
    assert_eq!(parsed["deleted"], true);
    assert_eq!(parsed["slug"], slug);

    // The post-delete rescan swapped the snapshot: the model is gone.
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server.get("/v1/models").await;
    assert_eq!(response.status, StatusCode::OK);
    let list: serde_json::Value = response.json().expect("catalog list");
    assert_eq!(list["data"].as_array().map(Vec::len), Some(0), "{list}");
    server.shutdown().await;
    std::fs::remove_dir_all(&dir).ok();
}

/// An unrelated model with no active lease is still deletable while
/// another model is leased.
#[tokio::test]
async fn unrelated_model_deletable_while_other_leased() {
    let held = "llm:held.gguf";
    let free = "llm:free.gguf";
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-gate-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let file = dir.join("free.gguf");
    std::fs::write(&file, b"weights").expect("write weight file");

    let mut catalog = ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry_with(held, held), entry_with(free, free)],
    };
    catalog.data[1].path = file.display().to_string();
    let app = delete_app(catalog, &dir);

    let lease = lease_for(held);
    let (status, body) = delete_model(app.clone(), free).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!file.exists(), "unleased model's file must be removed");
    let _ = lease; // the held lease lives until the end of the test
    std::fs::remove_dir_all(&dir).ok();
}
