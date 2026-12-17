//! `/v1/rag` integration tests over the local deterministic seams: ingest →
//! chunk → embed → hybrid retrieve → cited answer, the versioned on-disk
//! shape, named rejections and the additive capability flag.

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

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use honkbox_api_types::ModelCatalog;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};

use routes::AppConfig;

/// Per-test data dir, removed on drop; no state leaks between tests.
struct DataDir(PathBuf);

impl DataDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let path = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!("honkbox-rag-{tag}-{nanos}"));
        fs::create_dir_all(&path).expect("test data dir");
        Self(path)
    }
}

impl Drop for DataDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone)]
struct TestApp {
    config: Arc<AppConfig>,
}

fn app(dir: &DataDir) -> TestApp {
    TestApp {
        config: Arc::new(AppConfig {
            recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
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
            llm: Arc::new(honkbox_llm_worker::StubLlm::default()),
            stt: Arc::new(honkbox_audio_worker::StubStt),
            tts: Arc::new(honkbox_audio_worker::StubTts),
            sd: Arc::new(honkbox_sd_core::StubPipeline),
            swap: None,
            embed: Arc::new(swap::stub_embed_cache()),
            swap_max_ttl: Duration::from_hours(24),
            data_dir: Some(dir.0.clone()),
            artifacts: Arc::new(crate::artifacts::Registry::new(
                None,
                crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
            )),
            vram_budget: None,
            model_entries: Vec::new(),
            downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
            auth: config::AuthConfig::default(),
        }),
    }
}

async fn post(app: &TestApp, path: &str, body: Value) -> (StatusCode, String) {
    let server = TestServer::start(salvo_app::router(&app.config)).await;
    let response = server.post_json(path, &body).await;
    let status = response.status;
    let text = response.text();
    server.shutdown().await;
    (status, text)
}

async fn get(app: &TestApp, path: &str) -> (StatusCode, String) {
    let server = TestServer::start(salvo_app::router(&app.config)).await;
    let response = server.get(path).await;
    let status = response.status;
    let text = response.text();
    server.shutdown().await;
    (status, text)
}

fn ingest_body(index: &str) -> Value {
    json!({
        "index": index,
        "documents": [
            {
                "id": "ownership",
                "source": "mem://notes/ownership",
                "text": "Ownership moves a value. After a move the original variable cannot be used."
            },
            {
                "id": "borrowing",
                "source": "mem://notes/borrowing",
                "text": "Borrowing lets a function use a value without taking ownership. Shared references allow many readers."
            }
        ]
    })
}

#[tokio::test]
async fn ingest_then_query_returns_cited_answers_with_honest_label() {
    let dir = DataDir::new("roundtrip");
    let app = app(&dir);
    let (status, body) = post(&app, "/v1/rag/ingest", ingest_body("notes")).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let stored: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(stored["index"], "notes");
    assert_eq!(stored["documents"], 2);
    assert_eq!(stored["chunks"], 2);
    let index_dir = dir.0.join("rag").join("notes");
    assert!(index_dir.join("index.json").is_file());
    assert!(
        fs::read_dir(&index_dir)
            .unwrap()
            .filter_map(Result::ok)
            .all(|entry| !entry.file_name().to_string_lossy().ends_with(".part"))
    );

    let query = json!({"index": "notes", "query": "ownership moves a value after a move"});
    let (status, body) = post(&app, "/v1/rag/query", query).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let answer: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(answer["label"], "stub");
    assert_eq!(answer["index"], "notes");
    assert_eq!(answer["answer"]["backend"], "stub-answer");
    assert_eq!(answer["embedding"]["backend"], "stub-embed");
    let citations = answer["citations"].as_array().expect("citations array");
    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0]["rank"], 1);
    assert_eq!(citations[0]["chunk_id"], "ownership#0");
    assert_eq!(citations[0]["source"], "mem://notes/ownership");
    assert_eq!(citations[0]["char_start"], 0);
    assert!(citations[0]["char_end"].as_u64().unwrap() > 0);
    assert!(citations[0]["in_context"].as_bool().unwrap());
    assert_eq!(answer["cited"], json!([1, 2]));
    assert!(
        answer["answer"]["text"]
            .as_str()
            .unwrap()
            .contains("[1] [2]")
    );
}

#[tokio::test]
async fn index_status_names_the_version_and_rejects_a_foreign_version() {
    let dir = DataDir::new("version");
    let app = app(&dir);
    let (status, _) = post(&app, "/v1/rag/ingest", ingest_body("notes")).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = get(&app, "/v1/rag/indexes/notes").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let status_dto: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status_dto["format_version"], 1);
    assert_eq!(status_dto["parser"], "text-v1");
    assert_eq!(status_dto["chunker"], "sentence-v1");
    assert_eq!(status_dto["chunks"], 2);

    let file = dir.0.join("rag").join("notes").join("index.json");
    let mut index: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    index["format_version"] = json!(99);
    fs::write(&file, serde_json::to_vec(&index).unwrap()).unwrap();
    let (status, body) = get(&app, "/v1/rag/indexes/notes").await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(body.contains("rag_unsupported_version"), "{body}");
}

#[tokio::test]
async fn eval_is_stored_and_capability_flag_is_advertised() {
    let dir = DataDir::new("eval");
    let app = app(&dir);
    let (status, body) = post(&app, "/v1/rag/eval", json!({"rerank": true})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let report: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(report["suite"], "honkbox-rag-v1");
    assert_eq!(report["queries"], 30);
    assert_eq!(report["reranker"], "stub-rerank");
    assert!(report["hybrid"]["recall_at_10"].as_f64().unwrap() > 0.5);
    assert!(dir.0.join("rag").join("eval.json").is_file());

    let (status, body) = get(&app, "/v1/capabilities").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let capabilities: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(capabilities["features"]["rag"], true);
}

#[tokio::test]
async fn malformed_input_and_unknown_index_are_named_rejections() {
    let dir = DataDir::new("rejections");
    let app = app(&dir);
    let (status, body) = post(&app, "/v1/rag/ingest", ingest_body("../escape")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("rag_invalid_index_id"), "{body}");
    assert!(!dir.0.join("rag").join("escape").exists());

    let missing = json!({"index": "nowhere", "query": "anything"});
    let (status, body) = post(&app, "/v1/rag/query", missing).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert!(body.contains("rag_index_not_found"), "{body}");

    let (status, body) = post(
        &app,
        "/v1/rag/query",
        json!({
            "index": "nowhere",
            "query": "anything",
            "top_k": 0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("rag_invalid_parameter"), "{body}");
}
