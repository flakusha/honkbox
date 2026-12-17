//! `GET /v1/blocks` contract: registered descriptors, stable hashes, named
//! unknown-id failure. No GPU work, no model roots, no data dir required.

// Binary crate: include the same module graph `routes.rs` expects.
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

use honkbox_api_types::{
    BlockDescriptorList, BlockRequirement, BlockVerificationState, ModelCatalog,
    ScenarioDescriptorList,
};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use routes::{AppConfig, AuthConfig};
use std::sync::{Arc, RwLock};

fn test_app() -> AppConfig {
    AppConfig {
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
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: None,
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    }
}

async fn get(path: &str) -> (StatusCode, String) {
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app()))).await;
    let response = server.get(path).await;
    let status = response.status;
    let body = response.text();
    server.shutdown().await;
    (status, body)
}

#[tokio::test]
async fn blocks_route_returns_sorted_registered_contract() {
    let (status, body) = get("/v1/blocks").await;
    assert_eq!(status, StatusCode::OK);
    let list: BlockDescriptorList = serde_json::from_str(&body).expect("valid catalog body");
    assert_eq!(list.schema_version, 1);
    let ids: Vec<&str> = list.blocks.iter().map(|block| block.id.as_str()).collect();
    assert_eq!(ids, ["image.edit", "image.generate", "image.resize"]);
    for block in &list.blocks {
        assert_eq!(block.sha256.len(), 64, "{}", block.id);
        assert_eq!(block.verification.state, BlockVerificationState::Registered);
        assert_eq!(block.verification.evidence.len(), 0);
    }
}

#[tokio::test]
async fn known_block_returns_one_descriptor() {
    let (status, body) = get("/v1/blocks/image.resize").await;
    assert_eq!(status, StatusCode::OK);
    let value: serde_json::Value = serde_json::from_str(&body).expect("valid block body");
    assert_eq!(value["id"], "image.resize");
    assert_eq!(value["version"], "1");
}

#[tokio::test]
async fn unknown_block_is_a_named_400() {
    let (status, body) = get("/v1/blocks/nope").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let value: serde_json::Value = serde_json::from_str(&body).expect("valid error body");
    assert_eq!(value["error"]["code"], "unknown_block");
}

#[tokio::test]
async fn exact_version_route_rejects_unknown_versions() {
    let (status, body) = get("/v1/blocks/image.resize/1").await;
    assert_eq!(status, StatusCode::OK);
    let value: serde_json::Value = serde_json::from_str(&body).expect("valid block body");
    assert_eq!(value["id"], "image.resize");

    let (status, body) = get("/v1/blocks/image.resize/2").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let value: serde_json::Value = serde_json::from_str(&body).expect("valid error body");
    assert_eq!(value["error"]["code"], "unknown_block_version");
}

#[tokio::test]
async fn scenarios_route_exposes_image_refine_and_rejects_unknown_versions() {
    let (status, body) = get("/v1/scenarios").await;
    assert_eq!(status, StatusCode::OK);
    let list: ScenarioDescriptorList =
        serde_json::from_str(&body).expect("valid scenario catalog body");
    assert_eq!(list.schema_version, 1);
    let ids: Vec<&str> = list.scenarios.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["image.refine"]);
    assert_eq!(list.scenarios[0].version, "1");
    assert_eq!(
        list.scenarios[0].verification.state,
        BlockVerificationState::Registered
    );

    let (status, body) = get("/v1/scenarios/image.refine/1").await;
    assert_eq!(status, StatusCode::OK);
    let value: serde_json::Value = serde_json::from_str(&body).expect("valid scenario body");
    assert_eq!(value["id"], "image.refine");
    assert_eq!(value["version"], "1");

    let (status, body) = get("/v1/scenarios/image.refine/2").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let value: serde_json::Value = serde_json::from_str(&body).expect("valid error body");
    assert_eq!(value["error"]["code"], "unknown_scenario_version");
}

#[tokio::test]
async fn capability_ids_come_from_the_registry() {
    let (status, body) = get("/v1/capabilities").await;
    assert_eq!(status, StatusCode::OK);
    let value: serde_json::Value = serde_json::from_str(&body).expect("valid capabilities body");
    let blocks = value["command_blocks"]["blocks"]
        .as_array()
        .expect("block ids array");
    let ids: Vec<&str> = blocks.iter().map(|id| id.as_str().unwrap_or("")).collect();
    assert_eq!(ids, ["image.edit@1", "image.generate@1", "image.resize@1"]);
    let scenarios = value["command_blocks"]["scenarios"]
        .as_array()
        .expect("scenario ids array");
    let scenario_ids: Vec<&str> = scenarios
        .iter()
        .map(|id| id.as_str().unwrap_or(""))
        .collect();
    assert_eq!(scenario_ids, ["image.refine@1"]);
}

#[tokio::test]
async fn availability_is_reported_separately_from_verification_evidence() {
    let (status, offline_body) = get("/v1/blocks").await;
    assert_eq!(status, StatusCode::OK);
    let offline: BlockDescriptorList =
        serde_json::from_str(&offline_body).expect("offline catalog body");
    for block in &offline.blocks {
        let avail = block.availability.as_ref().expect("availability reported");
        assert!(!avail.available, "{} needs artifact store", block.id);
        assert_eq!(avail.state, BlockVerificationState::Registered);
        assert_eq!(
            avail.missing_requirements,
            [BlockRequirement::ArtifactStore]
        );
        assert_eq!(block.verification.state, BlockVerificationState::Registered);
    }

    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-blocks-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).expect("create temp data dir");
    let mut online_cfg = test_app();
    online_cfg.data_dir = Some(data_dir.clone());
    let server = TestServer::start(salvo_app::router(&Arc::new(online_cfg))).await;
    let response = server.get("/v1/blocks").await;
    assert_eq!(response.status, StatusCode::OK);
    let online: BlockDescriptorList =
        serde_json::from_str(&response.text()).expect("online catalog body");
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(&data_dir);

    for (off, on) in offline.blocks.iter().zip(online.blocks.iter()) {
        assert_eq!(
            off.sha256, on.sha256,
            "contract hash must be invariant to runtime availability"
        );
        let avail = on.availability.as_ref().expect("online availability");
        assert!(avail.available, "{} available with data_dir", on.id);
        assert_eq!(avail.state, BlockVerificationState::RuntimeAvailable);
        assert_eq!(avail.missing_requirements.len(), 0);
        assert_eq!(
            on.verification.state,
            BlockVerificationState::Registered,
            "available requirements must never promote recorded evidence to runtime_verified"
        );
    }
}

#[tokio::test]
async fn registry_routes_are_read_only() {
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app()))).await;
    for request in [
        TestServer::client().post(server.url("/v1/blocks")),
        TestServer::client().put(server.url("/v1/blocks/image.resize/1")),
        TestServer::client().delete(server.url("/v1/blocks/image.resize/1")),
        TestServer::client().post(server.url("/v1/scenarios")),
    ] {
        let response = server.request(request).await;
        assert_eq!(response.status, StatusCode::METHOD_NOT_ALLOWED);
    }
    server.shutdown().await;
}
