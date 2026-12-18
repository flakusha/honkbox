//! SVG rejection vocabulary at the HTTP layer (TASK-svg-artifact-validation).
//!
//! `svg_safety.rs` pins the `SvgError` variants in-process and `image_ops.rs`
//! pins one malicious SVG end to end. This binary pins the NAMED rejection
//! vocabulary each unsafe construct produces through `POST /v1/image-ops`:
//! every unsafe SVG is a 400 with code `invalid_image_op_inputs` and a
//! message that names the construct (script, external reference with its
//! attribute and value, DOCTYPE/entity declaration, broken limits) — never a
//! generic "invalid input", and never past the validator into the renderer.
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

use std::sync::{Arc, RwLock};
use std::time::Duration;

use base64::Engine as _;
use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

fn fresh_data_dir(tag: &str) -> std::path::PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-svg-rejections-{tag}-{}",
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

async fn post_svg(source: &str, request_id: &str, tag: &str) -> (StatusCode, Value) {
    let data_dir = fresh_data_dir(tag);
    let app = app_with(Some(&data_dir)).await;
    let body = json!({
        "command": {"resize": {"width": 8, "height": 8}},
        "inputs": [{"data_uri": format!("data:image/svg+xml;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(source))}],
        "request_id": request_id,
    });
    let response = server_request(&app, body).await;
    let parsed: Value = serde_json::from_slice(&response.body).expect("response is JSON");
    std::fs::remove_dir_all(&data_dir).ok();
    (response.status, parsed)
}

async fn server_request(server: &TestServer, body: Value) -> listener::ResponseEnvelope {
    server
        .request(
            TestServer::client()
                .post(server.url("/v1/image-ops"))
                .json(&body),
        )
        .await
}

fn assert_named_rejection(body: &Value, fragment: &str) {
    assert_eq!(body["error"]["code"], "invalid_image_op_inputs", "{body}");
    let message = body["error"]["message"].as_str().expect("message string");
    assert!(
        message.contains(fragment),
        "message names the construct: {message}"
    );
}

/// A `<script>` element is a script at the HTTP layer too.
#[tokio::test]
async fn script_svg_reports_script() {
    let source = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"3\"><script>alert(1)</script></svg>";
    let (status, body) = post_svg(source, "svg-vocab-script", "script").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_named_rejection(&body, "script");
}

/// An event handler attribute is a script at the HTTP layer too.
#[tokio::test]
async fn event_handler_svg_reports_script() {
    let source =
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"3\" onload=\"alert(1)\"/>";
    let (status, body) = post_svg(source, "svg-vocab-onload", "onload").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_named_rejection(&body, "script");
}

/// An external reference names the attribute and the offending value.
#[tokio::test]
async fn external_svg_reports_attribute_and_value() {
    let source = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"3\"><image href=\"http://example.invalid/x.png\"/></svg>";
    let (status, body) = post_svg(source, "svg-vocab-external", "external").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_named_rejection(&body, "example.invalid");
    assert_named_rejection(&body, "href");
}

/// A DOCTYPE-led SVG is rejected by magic sniff before SVG validation; the named rejection lists accepted containers.
#[tokio::test]
async fn doctype_svg_reports_doctype() {
    let source = "<!DOCTYPE svg [<!ENTITY x \"y\">]><svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"3\"/>";
    let (status, body) = post_svg(source, "svg-vocab-doctype", "doctype").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_named_rejection(&body, "not a recognizable image");
}

/// An oversized element tree names the broken limit.
#[tokio::test]
async fn oversized_svg_reports_the_limit() {
    let rects = "<a/>".repeat(100_001);
    let source =
        format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"3\">{rects}</svg>");
    let (status, body) = post_svg(&source, "svg-vocab-elements", "elements").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_named_rejection(&body, "elements");
}

/// A pathologically nested element tree names the depth limit.
#[tokio::test]
async fn deeply_nested_svg_reports_the_limit() {
    let groups = format!("{}{}", "<g>".repeat(257), "</g>".repeat(257));
    let source = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"3\">{groups}</svg>"
    );
    let (status, body) = post_svg(&source, "svg-vocab-depth", "depth").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_named_rejection(&body, "depth");
}
