//! Consumer-scoped idempotency and manifest-last multi-artifact ingest for
//! `POST /v1/image-ops`. One binary, two deterministic tests: a foreign bearer
//! must never replay or conflict with another consumer's keyed work, and an
//! ingest of several artifacts must publish every output under a manifest
//! written last (the content gate refuses the bundle before that publish).
//!
//! No lib target on this binary crate, so include the route modules directly.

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

use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use base64::Engine as _;
use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// The job registry is process-global across this binary's parallel tests.
static OP_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn fresh_data_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "honkbox-image-ops-idem-{tag}-{}",
        ulid::Ulid::new()
    ));
    std::fs::create_dir_all(&dir).expect("create data dir");
    dir
}

async fn app_with(data_dir: Option<&PathBuf>) -> TestServer {
    let config = Arc::new(AppConfig {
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
        data_dir: data_dir.map(ToOwned::to_owned),
        artifacts: Arc::new(crate::artifacts::Registry::new(
            data_dir.map(ToOwned::to_owned),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    });
    TestServer::start(salvo_app::router(&config)).await
}

fn png_data_uri(width: u32, height: u32) -> String {
    let png = honkbox_sd_core::encode_image(
        honkbox_sd_core::GeneratedImage {
            width,
            height,
            rgba: vec![255; (width * height * 4) as usize],
        },
        honkbox_sd_core::OutputFormat::Png,
    )
    .expect("png encodes");
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png)
    )
}

async fn post(server: &TestServer, body: Value, auth: Option<&str>) -> (StatusCode, Value) {
    let mut builder = TestServer::client()
        .post(server.url("/v1/image-ops"))
        .json(&body);
    if let Some(auth) = auth {
        builder = builder.header("authorization", auth);
    }
    let response = server.request(builder).await;
    let parsed = serde_json::from_slice(&response.body)
        .unwrap_or_else(|err| panic!("response not JSON: {err}"));
    (response.status, parsed)
}

fn bundle_json(dir: &std::path::Path, name: &str) -> Value {
    let bytes =
        std::fs::read(dir.join(name)).unwrap_or_else(|err| panic!("cannot read {name}: {err}"));
    serde_json::from_slice(&bytes).unwrap_or_else(|err| panic!("{name} not JSON: {err}"))
}

fn is_png_artifact(entry: &Value, sha: &str) -> bool {
    entry["sha256"] == sha
        && entry["name"].as_str().is_some_and(|name| {
            std::path::Path::new(name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        })
}

fn modified(path: &std::path::Path) -> std::time::SystemTime {
    std::fs::metadata(path)
        .expect("metadata")
        .modified()
        .expect("mtime")
}

/// Same key + same command from one bearer replays byte-identically; the same
/// key from a DIFFERENT bearer executes fresh work (and is judged against its
/// own command, not the foreign one). No response handle crosses consumers.
#[tokio::test]
async fn foreign_consumer_never_replays_or_conflicts() {
    let _op = OP_LOCK.lock().await;
    let data_dir = fresh_data_dir("foreign-consumer");
    let app = app_with(Some(&data_dir)).await;
    let resize = json!({
        "command": {"resize": {"width": 2, "height": 2}},
        "inputs": [{"data_uri": png_data_uri(4, 4)}],
        "request_id": "foreign-consumer-1",
    });

    let (status, first) = post(&app, resize.clone(), Some("Bearer alpha-key")).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, replay) = post(&app, resize.clone(), Some("Bearer alpha-key")).await;
    assert_eq!(status, StatusCode::OK, "{replay}");
    assert_eq!(replay, first, "same consumer replays byte-identically");

    // A foreign bearer reusing the key with a DIFFERENT command must not
    // inherit alpha's conflict: the dedup namespace is per consumer.
    let grayscale = json!({
        "command": "grayscale",
        "inputs": [{"data_uri": png_data_uri(4, 4)}],
        "request_id": "foreign-consumer-1",
    });
    let (status, other) = post(&app, grayscale.clone(), Some("Bearer beta-key")).await;
    assert_eq!(status, StatusCode::OK, "{other}");
    assert_ne!(other["job_id"], first["job_id"], "foreign job id replayed");
    assert_ne!(other["bundle"], first["bundle"], "foreign bundle replayed");
    let (status, other_replay) = post(&app, grayscale, Some("Bearer beta-key")).await;
    assert_eq!(status, StatusCode::OK, "{other_replay}");
    assert_eq!(other_replay, other, "beta replays only its own outcome");

    // Each response's bundle carries that consumer's own terminal sidecar.
    for response in [&first, &other] {
        let bundle = response["bundle"].as_str().expect("bundle id");
        let ops = bundle_json(&data_dir.join("jobs").join(bundle), "ops.json");
        assert_eq!(ops["job_id"], response["job_id"], "{bundle} sidecar");
        assert_eq!(ops["request_id"], "foreign-consumer-1", "{bundle} sidecar");
    }

    // Within beta, the original command under the same key is now a conflict.
    let (status, conflict) = post(&app, resize, Some("Bearer beta-key")).await;
    assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
    assert_eq!(conflict["error"]["code"], "idempotency-conflict");
    let hash = |field: &str| conflict[field].as_str().expect("sha256 hex digest");
    assert_ne!(hash("expected_hash"), hash("got_hash"), "{conflict}");

    std::fs::remove_dir_all(&data_dir).ok();
}

/// A multi-input op produces one output per input, records every artifact in
/// its manifest, and ingests all of them in a follow-up op. The manifest is
/// committed last: hiding it makes the content gate answer one named 409,
/// not an empty allowlist that looks like success.
#[tokio::test]
async fn multi_artifact_ingest_is_manifest_last() {
    let _op = OP_LOCK.lock().await;
    let data_dir = fresh_data_dir("multi-artifact");
    let app = app_with(Some(&data_dir)).await;
    let first = json!({
        "command": {"resize": {"width": 2, "height": 2}},
        "inputs": [
            {"data_uri": png_data_uri(4, 4)},
            {"data_uri": png_data_uri(6, 6)}
        ],
        "request_id": "multi-artifact-1",
    });

    let (status, response) = post(&app, first, None).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["outputs"].as_array().map(Vec::len), Some(2));
    let bundle_id = response["bundle"].as_str().expect("bundle id").to_owned();
    let bundle_dir = data_dir.join("jobs").join(&bundle_id);

    let manifest = bundle_json(&bundle_dir, "manifest.json");
    let artifacts = manifest["artifacts"]
        .as_array()
        .expect("manifest artifacts");
    assert!(
        manifest["sources"].as_array().is_some_and(|s| s.len() == 2),
        "{manifest}"
    );
    for output in response["outputs"].as_array().expect("outputs") {
        let sha = output["sha256"].as_str().expect("output digest");
        assert!(
            artifacts.iter().any(|entry| is_png_artifact(entry, sha)),
            "output {sha} missing from manifest: {manifest}"
        );
    }
    let ops = bundle_json(&bundle_dir, "ops.json");
    assert_eq!(ops["outcome"], "done", "{ops}");
    assert!(
        modified(&bundle_dir.join("manifest.json")) >= modified(&bundle_dir.join("ops.json")),
        "manifest committed before ops.json"
    );

    // All manifest roles feed the next op: no asset is orphaned or guessed.
    let ingest = json!({
        "command": "grayscale",
        "inputs": [
            {"artifact": {"bundle": bundle_id, "index": 0}},
            {"artifact": {"bundle": bundle_id, "index": 1}}
        ],
        "request_id": "multi-artifact-2",
    });
    let (status, second) = post(&app, ingest, None).await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(second["outputs"].as_array().map(Vec::len), Some(2));
    let second_dir = data_dir
        .join("jobs")
        .join(second["bundle"].as_str().expect("second bundle id"));
    let second_ops = bundle_json(&second_dir, "ops.json");
    let inputs = second_ops["inputs"].as_array().expect("input records");
    assert_eq!(inputs.len(), 2, "{second_ops}");
    assert_eq!(inputs[0]["source"], format!("artifact:{bundle_id}/0"));
    assert_eq!(inputs[1]["source"], format!("artifact:{bundle_id}/1"));
    let second_manifest = bundle_json(&second_dir, "manifest.json");
    assert_eq!(
        second_manifest["sources"].as_array().map(Vec::len),
        Some(2),
        "{second_manifest}"
    );

    // Publication gate: a terminal bundle without its manifest is one
    // named 409; restoring the manifest makes the same bytes fetchable.
    let first_sha = response["outputs"][0]["sha256"]
        .as_str()
        .expect("output digest");
    let artifact_name = artifacts
        .iter()
        .find(|entry| is_png_artifact(entry, first_sha))
        .and_then(|entry| entry["name"].as_str())
        .expect("first output in manifest")
        .to_owned();
    let content_path = format!("/v1/jobs/{bundle_id}/content/{artifact_name}");
    let hidden = bundle_dir.join("manifest.json.hidden");
    std::fs::rename(bundle_dir.join("manifest.json"), &hidden).expect("hide manifest");
    let incomplete = app.get(&content_path).await;
    assert_eq!(
        incomplete.status,
        StatusCode::CONFLICT,
        "{}",
        incomplete.text()
    );
    let err = serde_json::from_slice::<Value>(&incomplete.body).expect("error JSON");
    assert_eq!(err["error"]["code"], "publication_incomplete", "{err}");

    std::fs::rename(&hidden, bundle_dir.join("manifest.json")).expect("restore manifest");
    let published = app.get(&content_path).await;
    assert_eq!(published.status, StatusCode::OK, "{}", published.text());
    let expected = base64::engine::general_purpose::STANDARD
        .decode(
            response["outputs"][0]["b64_json"]
                .as_str()
                .expect("b64 output"),
        )
        .expect("decode output");
    assert_eq!(published.body, expected, "published bytes changed");

    std::fs::remove_dir_all(&data_dir).ok();
}
