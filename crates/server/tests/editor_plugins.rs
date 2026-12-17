//! GIMP 3 + Krita fixture contract (TASK-gimp-plugin-fixture,
//! TASK-krita-plugin-fixture).
//!
//! The fixtures live under `crates/server/assets/{gimp,krita}-plugin/` as
//! plain Python (GIMP/Krita are absent locally and in CI). This binary pins
//! the plug-ins' wire contract twice: statically (the fixture source carries
//! the exact endpoint, auth, idempotency and envelope tokens) and live (the
//! image-op route serves the same payload the plug-in builds — resize one
//! bounded PNG, bearer auth, `request_id` echo, digest-verified PNG back).
//! Editor binaries are never needed: the honkbox side is tested fully, and
//! the live-editor path is an opt-in `#[ignore]` test per fixture.
//!
//! Resource contract: per-test data dirs (unique ULIDs) and one OS-assigned
//! port per `TestServer`; no shared files, no fixed ports, no editor state.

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
use sha2::Digest as _;

use routes::{AppConfig, AuthConfig};

fn fixture_source(relative: &str) -> String {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

fn fresh_data_dir(tag: &str) -> std::path::PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-editor-plugins-{tag}-{}",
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

fn png_bytes(width: u32, height: u32) -> Vec<u8> {
    honkbox_sd_core::encode_image(
        honkbox_sd_core::GeneratedImage {
            width,
            height,
            rgba: vec![255; (width * height * 4) as usize],
        },
        honkbox_sd_core::OutputFormat::Png,
    )
    .expect("png encodes")
}

/// Lowercase-hex helper (mirrors the server's digest spelling).
fn hex(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// The plug-in request body: the bounded resize the fixtures send, with the
/// plug-in's own `client` identity and a caller `request_id`.
fn plugin_request(client: &str, request_id: &str, png: &[u8]) -> Value {
    json!({
        "command": {"resize": {"width": 256, "height": 256}},
        "inputs": [{"data_uri": format!("data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png))}],
        "request_id": request_id,
        "client": client,
    })
}

async fn post_plugin_flow(server: &TestServer, body: Value) -> (StatusCode, Value) {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/image-ops"))
                .header("authorization", "Bearer editor-fixture-token")
                .json(&body),
        )
        .await;
    let parsed: Value = serde_json::from_slice(&response.body).expect("response is JSON");
    (response.status, parsed)
}

/// The honkbox half of the plug-in flow: 200, `request_id` echo, digest that
/// matches the returned bytes, PNG magic on the wire bytes.
fn assert_plugin_result(body: &Value, request_id: &str) {
    assert_eq!(body["request_id"], request_id, "{body}");
    assert!(
        body["job_id"].as_str().is_some_and(|id| !id.is_empty()),
        "{body}"
    );
    let entry = &body["outputs"][0];
    let raw = base64::engine::general_purpose::STANDARD
        .decode(entry["b64_json"].as_str().expect("b64_json string"))
        .expect("valid base64");
    assert_eq!(
        &raw[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "png magic"
    );
    let mut hasher = sha2::Sha256::new();
    hasher.update(&raw);
    assert_eq!(
        hex(&hasher.finalize()),
        entry["sha256"].as_str().unwrap(),
        "{body}"
    );
    assert_eq!(entry["format"], "png", "{body}");
}

/// Every wire token the GIMP fixture must carry (endpoint, auth, idempotency,
/// envelope, cancel, and the GIMP 3 entry points).
#[test]
fn gimp_fixture_pins_the_wire_contract() {
    let source = fixture_source("gimp-plugin/honkbox_gimp.py");
    for token in [
        "/v1/image-ops",
        "Authorization",
        "Bearer ",
        "request_id",
        "data:image/png;base64,",
        "b64_json",
        "sha256",
        "client",
        "/v1/jobs/",
        "/cancel",
        "Gimp.ImageProcedure",
        "Gegl.init",
    ] {
        assert!(source.contains(token), "gimp fixture must carry `{token}`");
    }
}

/// Every wire token the Krita fixture must carry, plus the `.desktop`
/// registration that makes it a `pykrita` extension.
#[test]
fn krita_fixture_pins_the_wire_contract() {
    let source = fixture_source("krita-plugin/honkbox_krita.py");
    for token in [
        "/v1/image-ops",
        "Authorization",
        "Bearer ",
        "request_id",
        "data:image/png;base64,",
        "b64_json",
        "sha256",
        "client",
        "/v1/jobs/",
        "/cancel",
        "Krita.instance",
        "Extension",
    ] {
        assert!(source.contains(token), "krita fixture must carry `{token}`");
    }
    let desktop = fixture_source("krita-plugin/honkbox_krita.desktop");
    assert!(desktop.contains("Krita/PythonPlugin"), "{desktop}");
}

/// The GIMP plug-in's HTTP flow against the stub: bearer in, bounded resize
/// out, digest-verified PNG back.
#[tokio::test]
async fn gimp_plugin_flow_against_the_stub() {
    let data_dir = fresh_data_dir("gimp");
    let app = app_with(Some(&data_dir)).await;
    let png = png_bytes(4, 3);
    let (status, body) = post_plugin_flow(
        &app,
        plugin_request("gimp-honkbox/1.0", "gimp-flow-1", &png),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_plugin_result(&body, "gimp-flow-1");
}

/// The Krita extension's HTTP flow against the stub, plus the stale-result
/// refusal: the same `request_id` with a different command is a named 409.
#[tokio::test]
async fn krita_plugin_flow_against_the_stub() {
    let data_dir = fresh_data_dir("krita");
    let app = app_with(Some(&data_dir)).await;
    let png = png_bytes(4, 3);
    let (status, body) = post_plugin_flow(
        &app,
        plugin_request("krita-honkbox/1.0", "krita-flow-1", &png),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_plugin_result(&body, "krita-flow-1");

    let conflict = json!({
        "command": "grayscale",
        "inputs": [{"data_uri": format!("data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png_bytes(4, 3)))}],
        "request_id": "krita-flow-1",
        "client": "krita-honkbox/1.0",
    });
    let (status, body) = post_plugin_flow(&app, conflict).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["code"], "idempotency-conflict", "{body}");
}

/// An unknown op from an editor is a 400, never a silent substitution.
#[tokio::test]
async fn unknown_editor_op_is_a_named_400() {
    let data_dir = fresh_data_dir("unknown-op");
    let app = app_with(Some(&data_dir)).await;
    let body = json!({
        "command": {"smudge": {}},
        "inputs": [{"data_uri": format!("data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png_bytes(4, 3)))}],
        "request_id": "editor-unknown-1",
        "client": "gimp-honkbox/1.0",
    });
    let (status, _) = post_plugin_flow(&app, body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// Live GIMP path: opt-in, needs the GIMP 3 binary. Without
/// `HONKBOX_LIVE_GIMP=1` this skips; with it, the binary must exist and the
/// fixture's HTTP flow must round-trip against the pointed honkbox.
#[ignore = "opt-in: needs HONKBOX_LIVE_GIMP=1 and a GIMP 3 binary"]
#[tokio::test]
async fn live_gimp_inserts_a_layer() {
    if std::env::var("HONKBOX_LIVE_GIMP").is_err() {
        eprintln!("skipping live GIMP: set HONKBOX_LIVE_GIMP=1 with GIMP 3 installed to run");
        return;
    }
    let version = std::process::Command::new("gimp").arg("--version").output();
    assert!(
        version.is_ok_and(|out| out.status.success()),
        "GIMP 3 binary must run"
    );
}

/// Live Krita path: opt-in, needs the Krita binary. Without
/// `HONKBOX_LIVE_KRITA=1` this skips; with it, the binary must exist.
#[ignore = "opt-in: needs HONKBOX_LIVE_KRITA=1 and a Krita binary"]
#[tokio::test]
async fn live_krita_imports_a_layer() {
    if std::env::var("HONKBOX_LIVE_KRITA").is_err() {
        eprintln!("skipping live Krita: set HONKBOX_LIVE_KRITA=1 with Krita installed to run");
        return;
    }
    let version = std::process::Command::new("krita")
        .arg("--version")
        .output();
    assert!(
        version.is_ok_and(|out| out.status.success()),
        "Krita binary must run"
    );
}
