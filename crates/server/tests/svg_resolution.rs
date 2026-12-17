//! SVG rasterization resolution + raw-SVG bundle contract
//! (TASK-svg-artifact-validation).
//!
//! `svg_rejections.rs` pins the unsafe-construct vocabulary; this binary
//! pins the remaining ticket scope: an explicit `resolution` renders the
//! vector geometry at EXACTLY the requested pixels (deterministic preview —
//! the same source and resolution are byte-identical), and the job bundle
//! carries the raw SVG source (`source.svg`) hashed in `ops.json`, written
//! before the manifest.
//!
//! Resource contract: per-test data dirs (unique ULIDs) and one OS-assigned
//! port per `TestServer`; no shared files, no fixed ports.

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

use std::fmt::Write as _;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use base64::Engine as _;
use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};
use sha2::Digest as _;

use routes::{AppConfig, AuthConfig};

const SOURCE: &str = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"3\"><rect width=\"4\" height=\"3\" fill=\"#ff0000\"/></svg>";

fn fresh_data_dir(tag: &str) -> std::path::PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-svg-resolution-{tag}-{}",
            ulid::Ulid::new()
        ));
    std::fs::create_dir_all(&dir).expect("create data dir");
    dir
}

async fn app_with(data_dir: Option<&std::path::PathBuf>) -> TestServer {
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
        swap_max_ttl: Duration::from_hours(24),
        data_dir: data_dir.map(ToOwned::to_owned),
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            data_dir.map(ToOwned::to_owned),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    });
    TestServer::start(salvo_app::router(&config)).await
}

/// POST one svg-resolution request; returns the status, parsed body and
/// the data dir (caller cleans it up).
async fn post_resolution(
    request_id: &str,
    tag: &str,
    resolution: Value,
) -> (StatusCode, Value, std::path::PathBuf) {
    let data_dir = fresh_data_dir(tag);
    let app = app_with(Some(&data_dir)).await;
    let body = json!({
        "command": "grayscale",
        "inputs": [{"data_uri": format!("data:image/svg+xml;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(SOURCE))}],
        "resolution": resolution,
        "request_id": request_id,
    });
    let response = app
        .request(
            TestServer::client()
                .post(app.url("/v1/image-ops"))
                .json(&body),
        )
        .await;
    let parsed: Value = serde_json::from_slice(&response.body).expect("response is JSON");
    (response.status, parsed, data_dir)
}

/// The output PNG bytes plus the IHDR (width, height).
fn decoded_png(entry: &Value) -> (Vec<u8>, u32, u32) {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(entry["b64_json"].as_str().expect("b64_json string"))
        .expect("valid base64");
    assert_eq!(
        &bytes[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "png magic"
    );
    assert_eq!(&bytes[12..16], b"IHDR");
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    (bytes, width, height)
}

/// The single bundle dir under `<data_dir>/jobs/` (fails on 0 or 2+).
fn sole_bundle(data_dir: &std::path::Path) -> std::path::PathBuf {
    let mut entries = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    let first = entries.next().expect("exactly one bundle").unwrap();
    assert!(
        entries.next().is_none(),
        "expected exactly one bundle dir, found more"
    );
    data_dir.join("jobs").join(first.file_name())
}

/// An explicit `resolution` renders the SVG at exactly the requested
/// pixels, deterministically: two identical requests in separate data dirs
/// produce byte-identical outputs sized 64x48 (the 4x3 natural viewport is
/// NOT the render size).
#[tokio::test]
async fn resolution_renders_exactly_and_deterministically() {
    let resolution = json!({"width": 64, "height": 48});
    let (first_status, first, first_dir) =
        post_resolution("svg-res-det-1", "det1", resolution.clone()).await;
    let (second_status, second, second_dir) =
        post_resolution("svg-res-det-2", "det2", resolution).await;
    assert_eq!(first_status, StatusCode::OK, "{first}");
    assert_eq!(second_status, StatusCode::OK, "{second}");
    let (first_png, first_w, first_h) = decoded_png(&first["outputs"][0]);
    let (second_png, second_w, second_h) = decoded_png(&second["outputs"][0]);
    assert_eq!(
        (first_w, first_h),
        (64, 48),
        "render size is the resolution"
    );
    assert_eq!((second_w, second_h), (64, 48));
    assert_eq!(
        first["outputs"][0]["sha256"], second["outputs"][0]["sha256"],
        "same source + resolution = byte-identical output"
    );
    assert_eq!(
        first_png, second_png,
        "the rendered bytes themselves are identical"
    );
    std::fs::remove_dir_all(&first_dir).ok();
    std::fs::remove_dir_all(&second_dir).ok();
}

/// The bundle carries the raw SVG source: `source.svg` holds the exact
/// request bytes, `ops.json` points at it (`svg.file`/`svg.sha256`), and
/// the published manifest is present (the source is written BEFORE it).
#[tokio::test]
async fn bundle_carries_raw_svg_with_hash() {
    let (_, body, data_dir) = post_resolution(
        "svg-res-bundle-1",
        "bundle",
        json!({"width": 32, "height": 24}),
    )
    .await;
    assert!(body["bundle"].is_string(), "{}", body);
    let dir = sole_bundle(&data_dir);
    let stored = std::fs::read(dir.join("source.svg")).expect("source.svg in bundle");
    assert_eq!(stored, SOURCE.as_bytes(), "exact request bytes");
    let ops: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("ops.json")).expect("ops.json"))
            .expect("ops.json is JSON");
    assert_eq!(ops["svg"]["file"], "source.svg", "{ops}");
    let mut hasher = sha2::Sha256::new();
    hasher.update(SOURCE.as_bytes());
    let mut expected = String::new();
    for byte in hasher.finalize() {
        write!(expected, "{byte:02x}").expect("write to String");
    }
    assert_eq!(ops["svg"]["sha256"], expected, "{ops}");
    assert_eq!(
        ops["svg"]["bytes"],
        SOURCE.len() as u64,
        "sidecar byte count matches"
    );
    assert!(dir.join("manifest.json").exists(), "manifest published");
    std::fs::remove_dir_all(&data_dir).ok();
}
