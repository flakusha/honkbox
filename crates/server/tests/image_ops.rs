//! `POST /v1/image-ops` (epic-editor-integration; tickets
//! TASK-image-ops-command-dto and TASK-image-ops-job-route): the bounded
//! command DTO (closed op vocabulary, `deny_unknown_fields`,
//! reject-not-clamp bounds), the `request_id` idempotency contract (same
//! key + same command replays the first job byte-identically without
//! re-executing; same key + different command is a named 409), the
//! deterministic pixel pipeline (Lanczos3, fixed encoders), bundle writing
//! with the sidecar records, artifact round-trips, and the job lifecycle
//! on the registry + `/v1/events`.
//!
//! No `SLOT_LOCK` here: image ops take the ledger's CPU-only `rag` bucket
//! (all-zero demand, unmanaged budgets by default), so admission never
//! contends — with itself or with the GPU slot other binaries serialize.
//! `request_id`s are unique per test because the idempotency ledger is a
//! process-global shared by this binary's parallel tests.
//!
//! `OP_LOCK` IS needed: the JOB registry is process-global too, and every
//! image-op request registers a job there (`GET /v1/jobs` lists them all).
//! Two image-op tests in parallel see each other's jobs — the cancel test
//! would even cancel a FOREIGN job. One image-op request at a time keeps
//! the registry view unambiguous.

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

use std::io::Write as _;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use base64::Engine as _;
use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use reqwest::header::HeaderMap;
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use routes::{AppConfig, AuthConfig};

/// Per-test data dir (the runner pattern from `edits.rs`): unique ULID
/// suffix, deterministic teardown at the end of the test.
fn fresh_data_dir(tag: &str) -> std::path::PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-image-ops-{tag}-{}", ulid::Ulid::new()));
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

/// A real `width`×`height` opaque-white PNG via the in-tree encoder (the
/// same container the API itself emits).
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

fn png_data_uri(width: u32, height: u32) -> String {
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png_bytes(width, height))
    )
}

/// A linear 2x2 EXR with an HDR red sample (4.0), via the same `image`
/// encoder the registry probe compiles in. Scanline container, RGBA float.
fn exr_data_uri() -> String {
    let buf = image::ImageBuffer::from_pixel(2, 2, image::Rgba([4.0f32, 1.0, 0.25, 1.0]));
    let img = image::DynamicImage::ImageRgba32F(buf);
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::OpenExr)
        .expect("exr encodes");
    format!(
        "data:image/x-exr;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(out.into_inner())
    )
}

/// Serializes the image-op requests of this binary: the job registry is
/// PROCESS-GLOBAL, so two concurrent image-op requests would list each
/// other's jobs on `GET /v1/jobs` (and the cancel test would cancel a
/// foreign job). One request at a time keeps the registry unambiguous.
static OP_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Submit one image-op request; returns (status, headers, parsed JSON).
/// Takes `OP_LOCK`; a caller that already holds it uses `post_image_ops`.
async fn image_ops(server: &TestServer, body: Value) -> (StatusCode, HeaderMap, Value) {
    let _op = OP_LOCK.lock().await;
    post_image_ops(server, body).await
}

/// The raw image-op request; the caller owns `OP_LOCK`.
async fn post_image_ops(server: &TestServer, body: Value) -> (StatusCode, HeaderMap, Value) {
    post_image_ops_with_auth(server, body, None).await
}

/// Same submission with an explicit `Authorization` value. The route digests
/// this header into the dedup consumer even with bearer auth off, so a test
/// can assert consumer isolation without provisioning credentials.
async fn post_image_ops_with_auth(
    server: &TestServer,
    body: Value,
    auth: Option<&str>,
) -> (StatusCode, HeaderMap, Value) {
    let mut builder = TestServer::client()
        .post(server.url("/v1/image-ops"))
        .json(&body);
    if let Some(auth) = auth {
        builder = builder.header("authorization", auth);
    }
    let response = server.request(builder).await;
    let parsed = serde_json::from_slice(&response.body)
        .unwrap_or_else(|err| panic!("response not JSON: {err}"));
    (response.status, response.headers, parsed)
}

/// Consumer-scoped submission (takes `OP_LOCK` like `image_ops`).
async fn image_ops_with_auth(
    server: &TestServer,
    body: Value,
    auth: &str,
) -> (StatusCode, HeaderMap, Value) {
    let _op = OP_LOCK.lock().await;
    post_image_ops_with_auth(server, body, Some(auth)).await
}

fn resize_request(request_id: &str, width: u32, height: u32, inputs: &Value) -> Value {
    json!({
        "command": {"resize": {"width": width, "height": height}},
        "inputs": inputs,
        "request_id": request_id,
    })
}

fn one_input(width: u32, height: u32) -> Value {
    json!([{"data_uri": png_data_uri(width, height)}])
}

/// Decode a response `b64_json` entry and return the magic-checked PNG
/// bytes plus the IHDR (width, height).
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

/// Read and parse one JSON file from a bundle dir.
fn bundle_json(dir: &std::path::Path, name: &str) -> Value {
    serde_json::from_str(
        &std::fs::read_to_string(dir.join(name))
            .unwrap_or_else(|err| panic!("read {name} under {}: {err}", dir.display())),
    )
    .unwrap_or_else(|err| panic!("{name} not JSON: {err}"))
}

/// The single bundle dir under `<data_dir>/jobs/` (fails on 0 or 2+).
fn sole_bundle(data_dir: &std::path::Path) -> std::path::PathBuf {
    let mut entries = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    let first = entries.next().expect("exactly one bundle").unwrap();
    assert!(
        entries.next().is_none(),
        "expected exactly one bundle dir, found more"
    );
    first.path()
}

/// Happy path: resize 4x4 → 2x3, exact dimensions, deterministic digest,
/// full bundle on disk with every sidecar record the ticket names.
#[tokio::test]
async fn resize_produces_exact_dimensions_and_bundle() {
    let data_dir = fresh_data_dir("resize");
    let (status, headers, body) = image_ops(
        &app_with(Some(&data_dir)).await,
        resize_request("resize-bundle-1", 2, 3, &one_input(4, 4)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        headers
            .get("x-job-id")
            .is_some_and(|v| v.to_str().unwrap().starts_with("job_")),
        "X-Job-Id header: {headers:?}"
    );
    assert_eq!(body["request_id"], "resize-bundle-1", "{body}");
    assert_eq!(body["outputs"].as_array().unwrap().len(), 1);
    let (bytes, width, height) = decoded_png(&body["outputs"][0]);
    assert_eq!((width, height), (2, 3), "resized dimensions");
    // Response digest matches the bytes (editor-side determinism check).
    assert_eq!(
        body["outputs"][0]["sha256"],
        hex(&sha2::Sha256::digest(&bytes)),
        "{body}"
    );
    assert_eq!(body["outputs"][0]["format"], "png");

    // Bundle: layout + every sidecar record (command hash, input/output
    // hashes, seed, tool version, attempts, outcome).
    let dir = sole_bundle(&data_dir);
    assert_eq!(
        body["bundle"].as_str().unwrap(),
        dir.file_name().unwrap().to_string_lossy().as_ref()
    );
    for expected in ["command.json", "ops.json", "op_00.png", "run.log"] {
        assert!(dir.join(expected).exists(), "missing {expected}");
    }
    let command = bundle_json(&dir, "command.json");
    assert_eq!(command["op"], "resize", "{command}");
    assert_eq!(command["output_format"], "png", "{command}");
    assert_eq!(command["request_id"], "resize-bundle-1", "{command}");
    let raw_command = std::fs::read_to_string(dir.join("command.json")).unwrap();
    assert!(
        !raw_command.contains("base64"),
        "sidecar never carries payload bytes: {raw_command}"
    );
    let ops = bundle_json(&dir, "ops.json");
    assert_eq!(ops["op"], "resize", "{ops}");
    assert_eq!(
        ops["command_sha256"].as_str().unwrap().len(),
        64,
        "command hash is sha256 hex: {ops}"
    );
    assert_eq!(ops["inputs"][0]["source"], "data_uri", "{ops}");
    assert_eq!(
        ops["inputs"][0]["sha256"].as_str().unwrap().len(),
        64,
        "input digest recorded: {ops}"
    );
    assert_eq!(ops["outputs"][0]["file"], "op_00.png", "{ops}");
    assert_eq!(ops["outputs"][0]["sha256"], body["outputs"][0]["sha256"]);
    assert!(ops["seed"].is_null(), "pixel ops are seedless: {ops}");
    assert_eq!(ops["tool"]["name"], "honkbox-image-ops", "{ops}");
    assert_eq!(ops["tool"]["version"], env!("CARGO_PKG_VERSION"), "{ops}");
    assert_eq!(ops["attempts"], 1, "{ops}");
    assert_eq!(ops["outcome"], "done", "{ops}");
    std::fs::remove_dir_all(&data_dir).ok();
}

/// Determinism: identical commands under DIFFERENT request ids produce
/// byte-identical outputs (fixed resample + fixed encoders, no timestamps).
#[tokio::test]
async fn identical_commands_produce_identical_bytes() {
    let app = app_with(None).await;
    let (_, _, first) = image_ops(
        &app,
        resize_request("determinism-a", 3, 3, &one_input(4, 4)),
    )
    .await;
    let (_, _, second) = image_ops(
        &app,
        resize_request("determinism-b", 3, 3, &one_input(4, 4)),
    )
    .await;
    assert_eq!(
        first["outputs"][0]["sha256"],
        second["outputs"][0]["sha256"]
    );
    // Different request ids → different jobs (no accidental dedup).
    assert_ne!(first["job_id"], second["job_id"]);
}

/// Idempotency: the same `request_id` + same command replays the first
/// response byte-identically (same job id, same bundle, same `created`) and
/// executes exactly once — one bundle dir on disk.
#[tokio::test]
async fn idempotent_retry_replays_first_response() {
    let data_dir = fresh_data_dir("idem");
    let app = app_with(Some(&data_dir)).await;
    let request = resize_request("idem-1", 2, 2, &one_input(4, 4));
    let (status, _, first) = image_ops(&app, request.clone()).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    // `client` is a label, not part of the command: relabelling a retry
    // still replays instead of conflicting.
    let mut relabeled = request.clone();
    relabeled["client"] = json!("plugin/1.0");
    let (replay_status, _, replay) = image_ops(&app, relabeled).await;
    assert_eq!(replay_status, StatusCode::OK, "{replay}");
    assert_eq!(replay, first, "replay is byte-identical (parsed)");
    assert_eq!(replay["job_id"], first["job_id"], "same job id");
    assert_eq!(replay["bundle"], first["bundle"], "same bundle");
    assert_eq!(
        sole_bundle(&data_dir)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .as_ref(),
        first["bundle"].as_str().unwrap(),
        "exactly one bundle was written"
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

/// The `409 idempotency-conflict` shape: the envelope names the attempt and
/// the two canonical command digests travel beside it, different by definition.
fn assert_idempotency_conflict(body: &Value) {
    assert_eq!(body["error"]["code"], "idempotency-conflict", "{body}");
    assert_eq!(body["error"]["param"], "request_id", "{body}");
    let hash = |field: &str| {
        body[field]
            .as_str()
            .filter(|value| value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .unwrap_or_else(|| panic!("{field} is not a sha256 hex digest: {body}"))
    };
    assert_ne!(hash("expected_hash"), hash("got_hash"), "{body}");
}

/// Same `request_id`, different command: a named 409 conflict, and the
/// conflicting command did NOT execute (the original bundle is untouched).
#[tokio::test]
async fn request_id_reuse_with_different_command_is_409() {
    let data_dir = fresh_data_dir("conflict");
    let app = app_with(Some(&data_dir)).await;
    let (status, _, first) =
        image_ops(&app, resize_request("conflict-1", 2, 2, &one_input(4, 4))).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, _, conflict) = image_ops(
        &app,
        json!({
            "command": "grayscale",
            "inputs": one_input(4, 4),
            "request_id": "conflict-1",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
    assert_idempotency_conflict(&conflict);
    assert!(sole_bundle(&data_dir).is_dir());
    std::fs::remove_dir_all(&data_dir).ok();
}

/// The DTO is closed: unknown op tags, unknown top-level fields, and
/// unknown fields inside op params are all named 400s (a missing required
/// key like `request_id` is the same named rejection family).
#[tokio::test]
async fn unknown_fields_and_ops_are_named_400s() {
    let app = app_with(None).await;
    let cases = [
        (
            json!({
                "command": {"sharpen": {"amount": 1}},
                "inputs": one_input(4, 4),
                "request_id": "unknown-op",
            }),
            "unknown op tag",
        ),
        (
            json!({
                "command": {"resize": {"width": 2, "height": 2}},
                "inputs": one_input(4, 4),
                "request_id": "unknown-field",
                "priority": 5,
            }),
            "unknown top-level field",
        ),
        (
            json!({
                "command": {"resize": {"width": 2, "height": 2, "filter": "nearest"}},
                "inputs": one_input(4, 4),
                "request_id": "unknown-param",
            }),
            "unknown field inside params",
        ),
        (
            json!({
                "command": {"rotate": {"degrees": 90}},
                "inputs": one_input(4, 4),
            }),
            "missing request_id",
        ),
    ];
    for (body, what) in cases {
        let (status, _, parsed) = image_ops(&app, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{what}: {parsed}");
        assert_eq!(
            parsed["error"]["code"], "invalid_image_op_request",
            "{what}: {parsed}"
        );
    }
}

/// Reject-not-clamp on every numeric param: zero-size edges, edges over the
/// 8192 cap, targets over the pixel cap, non-quarter rotations, empty crop
/// rects, and bad JPEG quality values.
#[tokio::test]
async fn out_of_range_params_are_rejected_not_clamped() {
    let app = app_with(None).await;
    let cases = [
        (
            json!({
                "command": {"resize": {"width": 0, "height": 4}},
                "inputs": one_input(4, 4),
                "request_id": "range-zero",
            }),
            "zero width",
        ),
        (
            json!({
                "command": {"resize": {"width": 8193, "height": 1}},
                "inputs": one_input(4, 4),
                "request_id": "range-edge",
            }),
            "edge over 8192",
        ),
        (
            json!({
                "command": {"resize": {"width": 8192, "height": 8192}},
                "inputs": one_input(4, 4),
                "request_id": "range-pixels",
            }),
            "target over the pixel cap",
        ),
        (
            json!({
                "command": {"rotate": {"degrees": 45}},
                "inputs": one_input(4, 4),
                "request_id": "range-rotate",
            }),
            "non-quarter rotation",
        ),
        (
            json!({
                "command": {"crop": {"x": 0, "y": 0, "width": 0, "height": 2}},
                "inputs": one_input(4, 4),
                "request_id": "range-crop",
            }),
            "empty crop",
        ),
        (
            json!({
                "command": "format",
                "inputs": one_input(4, 4),
                "request_id": "range-quality",
                "output_format": "jpeg",
                "output_compression": 101,
            }),
            "jpeg quality over 100",
        ),
        (
            json!({
                "command": "format",
                "inputs": one_input(4, 4),
                "request_id": "range-quality-fraction",
                "output_format": "jpeg",
                "output_compression": 3.5,
            }),
            "fractional jpeg quality",
        ),
    ];
    for (body, what) in cases {
        let (status, _, parsed) = image_ops(&app, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{what}: {parsed}");
        let code = parsed["error"]["code"].as_str().unwrap_or_default();
        assert!(
            code == "invalid_image_op_params" || code == "invalid_output_compression",
            "{what}: {parsed}"
        );
        let message = parsed["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("rejected")
                || message.contains("not clamped")
                || message.contains("must be"),
            "{what}: named message: {parsed}"
        );
    }
}

/// Out-of-bounds crop rects are a named 400 against the REAL pixels —
/// never clamped to the image edge.
#[tokio::test]
async fn crop_out_of_bounds_is_400() {
    let app = app_with(None).await;
    let (status, _, parsed) = image_ops(
        &app,
        json!({
            "command": {"crop": {"x": 3, "y": 0, "width": 2, "height": 4}},
            "inputs": one_input(4, 4),
            "request_id": "crop-bounds",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{parsed}");
    assert_eq!(parsed["error"]["code"], "invalid_crop_rect", "{parsed}");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("4x4 input")),
        "{parsed}"
    );
}

/// The in-vocabulary ops run end-to-end with the fixed determinism
/// contract: 90° rotation swaps the IHDR dimensions, grayscale converts,
/// `format` re-encodes into the requested container (JPEG/WebP magic).
#[tokio::test]
async fn rotate_grayscale_and_format_ops_run() {
    let app = app_with(None).await;
    // Rotate 90 on a 4x2 input → 2x4 output.
    let (status, _, body) = image_ops(
        &app,
        json!({
            "command": {"rotate": {"degrees": 90}},
            "inputs": one_input(4, 2),
            "request_id": "rotate-1",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, width, height) = decoded_png(&body["outputs"][0]);
    assert_eq!((width, height), (2, 4), "90° swap");

    // Grayscale still emits a valid PNG.
    let (status, _, body) = image_ops(
        &app,
        json!({
            "command": "grayscale",
            "inputs": one_input(4, 4),
            "request_id": "gray-1",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    decoded_png(&body["outputs"][0]);

    // `format` with output_format=jpeg: JPEG magic, format field says jpeg.
    let (status, _, body) = image_ops(
        &app,
        json!({
            "command": "format",
            "inputs": one_input(4, 4),
            "request_id": "fmt-jpeg",
            "output_format": "jpeg",
            "output_compression": 85,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let jpeg = base64::engine::general_purpose::STANDARD
        .decode(body["outputs"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    assert_eq!(&jpeg[..2], &[0xFF, 0xD8], "jpeg magic");
    assert_eq!(body["outputs"][0]["format"], "jpeg");

    // …and webp.
    let (status, _, body) = image_ops(
        &app,
        json!({
            "command": "format",
            "inputs": one_input(4, 4),
            "request_id": "fmt-webp",
            "output_format": "webp",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let webp = base64::engine::general_purpose::STANDARD
        .decode(body["outputs"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    assert_eq!(&webp[..4], b"RIFF", "webp container");
    assert_eq!(&webp[8..12], b"WEBP", "webp magic");
    assert_eq!(body["outputs"][0]["format"], "webp");
}

/// Batch: one output per input, in order; 9 inputs is a named 400.
#[tokio::test]
async fn batch_one_output_per_input_and_cap_enforced() {
    let app = app_with(None).await;
    let (status, _, body) = image_ops(
        &app,
        resize_request(
            "batch-ok",
            2,
            2,
            &json!([
                {"data_uri": png_data_uri(4, 4)},
                {"data_uri": png_data_uri(6, 6)},
                {"data_uri": png_data_uri(8, 8)},
            ]),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let outputs = body["outputs"].as_array().unwrap();
    assert_eq!(outputs.len(), 3);
    for (i, expected) in [(2, 2), (2, 2), (2, 2)].iter().enumerate() {
        let (_, width, height) = decoded_png(&outputs[i]);
        assert_eq!((width, height), *expected, "output {i}");
    }

    let (status, _, body) = image_ops(
        &app,
        resize_request(
            "batch-over",
            2,
            2,
            &json!(
                (0..9)
                    .map(|_| json!({"data_uri": png_data_uri(4, 4)}))
                    .collect::<Vec<_>>()
            ),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "invalid_image_op_inputs", "{body}");
}

/// Malformed inputs are named 400s: paths, non-image MIME, missing
/// `;base64`, invalid base64 payloads, garbage bytes, path-flavored
/// variants, and the empty batch.
#[tokio::test]
async fn malformed_inputs_are_named_400s() {
    let app = app_with(None).await;
    let bad_inputs = [
        (json!([{"data_uri": "/etc/passwd"}]), "path, not a data URI"),
        (
            json!([{"data_uri": "data:image/gif;base64,R0lGOD"}]),
            "gif MIME",
        ),
        (
            json!([{"data_uri": "data:image/png,R0lGOD"}]),
            "missing ;base64",
        ),
        (
            json!([{"data_uri": "data:image/png;base64,not-base64!!"}]),
            "invalid base64",
        ),
        (
            json!([{"data_uri": "data:image/jpeg;base64,eHl6"}]),
            "declared jpeg, actual garbage",
        ),
        (json!([{"file": "/etc/passwd"}]), "file path variant"),
        (json!([]), "empty batch"),
    ];
    for (inputs, what) in bad_inputs {
        let (status, _, parsed) = image_ops(&app, resize_request("malformed", 2, 2, &inputs)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{what}: {parsed}");
        let code = parsed["error"]["code"].as_str().unwrap_or_default();
        assert!(
            code == "invalid_image_op_inputs" || code == "invalid_image_op_request",
            "{what}: {parsed}"
        );
    }
}

/// Artifact round-trip: an ops result feeds a second op by bundle+index;
/// the sidecar records the artifact provenance. Unknown bundles and
/// path-flavored ids are a named 400 (no filesystem probing).
#[tokio::test]
async fn artifact_round_trip_and_unknown_bundle() {
    let data_dir = fresh_data_dir("artifact");
    let app = app_with(Some(&data_dir)).await;
    let (status, _, first) =
        image_ops(&app, resize_request("artifact-1", 3, 3, &one_input(4, 4))).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let bundle = first["bundle"].as_str().unwrap().to_owned();

    let (status, _, second) = image_ops(
        &app,
        json!({
            "command": "grayscale",
            "inputs": [{"artifact": {"bundle": bundle, "index": 0}}],
            "request_id": "artifact-2",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{second}");
    // The second bundle's sidecar records the artifact provenance…
    let second_bundle = second["bundle"].as_str().unwrap().to_owned();
    assert_ne!(second_bundle, bundle);
    let ops = bundle_json(&data_dir.join("jobs").join(&second_bundle), "ops.json");
    assert_eq!(
        ops["inputs"][0]["source"],
        format!("artifact:{bundle}/0"),
        "{ops}"
    );

    // …and unknown bundles / bogus ids never touch the filesystem. The
    // `deny_unknown_fields` artifact shape rejects the `path` key outright.
    for bad in [
        json!([{"artifact": {"bundle": "not-a-ulid", "index": 0}}]),
        json!([{"artifact": {"bundle": "01ARZ3NDEKTSV4RRFFQ69G5FAV", "index": 0}}]),
        json!([{"artifact": {"bundle": bundle, "index": 7}}]),
        json!([{"artifact": {"bundle": bundle, "index": 0, "path": "../x"}}]),
    ] {
        let (status, _, parsed) = image_ops(
            &app,
            json!({
                "command": "grayscale",
                "inputs": bad,
                "request_id": "artifact-bad",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}: {parsed}");
    }
    std::fs::remove_dir_all(&data_dir).ok();
}

/// Lifecycle: while the batch runs the job is registry-visible (kind
/// `image_ops`, honest `interruptible`), cancel between units is honored —
/// either the 409 `job_cancelled` envelope, or — if the batch already
/// finished — the completed 200; both outcomes are contract-valid, so the
/// test never flakes. A cancelled batch writes no bundle.
#[tokio::test]
async fn cancel_between_units_is_honored() {
    // Hold `OP_LOCK` for the whole test: the registry below is
    // process-global, so only THIS test's job may be in flight — the
    // request below runs lock-free because this test owns the lock.
    let _op = OP_LOCK.lock().await;
    let data_dir = fresh_data_dir("cancel");
    let app = Arc::new(app_with(Some(&data_dir)).await);
    // 8 × 512² resizes: a real processing window, still fast in CI.
    let request = resize_request(
        "cancel-1",
        1024,
        1024,
        &json!(
            (0..8)
                .map(|_| json!({"data_uri": png_data_uri(512, 512)}))
                .collect::<Vec<_>>()
        ),
    );
    let work = {
        let server = Arc::clone(&app);
        tokio::spawn(async move { post_image_ops(&server, request).await })
    };
    // Poll the registry for the live job; the batch is either caught
    // mid-flight or already completed — both accepted. The only
    // `image_ops` job that can be live is this test's own.
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut cancelled_id: Option<String> = None;
    while Instant::now() < deadline {
        let (_, _, jobs) = send_get(&app, "/v1/jobs").await;
        for job in jobs["data"].as_array().cloned().unwrap_or_default() {
            if job["kind"] == "image_ops" {
                assert_eq!(job["interruptible"], true, "cancel contract: {job}");
                cancelled_id = Some(job["id"].as_str().unwrap().to_owned());
                break;
            }
        }
        if cancelled_id.is_some() {
            break;
        }
        // The batch may finish before any poll sees it (the job leaves the
        // registry when its guard drops). Stop then — the "already
        // completed" outcome is accepted, and this test holds `OP_LOCK`,
        // so spinning the full deadline would block every other test in
        // this binary for 10s.
        if work.is_finished() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let bundles_before = bundle_count(&data_dir);
    if let Some(id) = cancelled_id {
        let response = app
            .request(TestServer::client().post(app.url(&format!("/v1/jobs/{id}/cancel"))))
            .await;
        assert_eq!(response.status, StatusCode::OK);
        let cancel_json: Value = serde_json::from_slice(&response.body).unwrap();
        assert_eq!(cancel_json["cancelled"], true, "{cancel_json}");
    }
    let (status, _, body) = work.await.expect("op task joins");
    match status {
        StatusCode::CONFLICT => {
            assert_eq!(body["error"]["code"], "job_cancelled", "{body}");
            assert_eq!(
                bundle_count(&data_dir),
                bundles_before,
                "cancelled batch writes no bundle"
            );
        }
        StatusCode::OK => {
            assert_eq!(body["request_id"], "cancel-1", "{body}");
        }
        other => panic!("unexpected status {other}: {body}"),
    }
    std::fs::remove_dir_all(&data_dir).ok();
}

fn bundle_count(data_dir: &std::path::Path) -> usize {
    std::fs::read_dir(data_dir.join("jobs")).map_or(0, std::iter::Iterator::count)
}

/// GET helper (used for `/v1/jobs` polling and `/v1/capabilities`).
async fn send_get(server: &TestServer, uri: &str) -> (StatusCode, HeaderMap, Value) {
    let response = server.get(uri).await;
    let parsed = serde_json::from_slice(&response.body)
        .unwrap_or_else(|err| panic!("response not JSON: {err}"));
    (response.status, response.headers, parsed)
}

/// Parse one complete SSE frame text into (event name, parsed JSON data);
/// `None` for comment/keep-alive frames without data (same shape as
/// `jobs.rs`).
fn parse_frame(frame: &str) -> Option<(String, Value)> {
    let event = frame
        .lines()
        .filter_map(|line| line.strip_prefix("event: "))
        .next_back()
        .map(str::to_owned);
    let data = frame
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .next_back()?;
    let parsed: Value = serde_json::from_str(data)
        .unwrap_or_else(|err| panic!("frame data not JSON: {err}: {data}"));
    Some((event.unwrap_or_default(), parsed))
}

/// One streaming SSE subscription, owned and closed by this test.
struct SseStream {
    response: reqwest::Response,
    buffer: String,
}

impl SseStream {
    async fn open(server: &TestServer) -> Self {
        let response = TestServer::client()
            .get(server.url("/v1/events"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        Self {
            response,
            buffer: String::new(),
        }
    }

    async fn next(&mut self) -> String {
        loop {
            let chunk = tokio::time::timeout(Duration::from_secs(5), self.response.chunk())
                .await
                .expect("sse frame within 5s")
                .expect("stream alive")
                .expect("frame bytes");
            self.buffer
                .push_str(std::str::from_utf8(&chunk).expect("utf8"));
            while let Some(pos) = self.buffer.find("\n\n") {
                let frame: String = self.buffer.drain(..pos + 2).collect();
                if !frame.trim().is_empty() {
                    return frame;
                }
            }
        }
    }
}

/// The next complete SSE frame (through its blank line).
async fn next_frame(stream: &mut SseStream) -> (String, Value) {
    loop {
        let frame = stream.next().await;
        if let Some(parsed) = parse_frame(&frame) {
            return parsed;
        }
    }
}

/// Read frames until one matches (event name + job id).
async fn frame_for(stream: &mut SseStream, event: &str, id: &str) -> Value {
    loop {
        let (name, data) = next_frame(stream).await;
        if name == event && data["id"].as_str() == Some(id) {
            return data;
        }
    }
}

/// `GET /v1/events` carries the image-ops lifecycle: `job_registered` and
/// `job_finished` frames with `kind: "image_ops"` for the op job.
#[tokio::test]
async fn events_stream_carries_image_ops_lifecycle() {
    let app = app_with(None).await;
    let mut stream = SseStream::open(&app).await;

    let (status, headers, body) =
        image_ops(&app, resize_request("events-1", 2, 2, &one_input(4, 4))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let job_id = headers
        .get("x-job-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();

    let registered = frame_for(&mut stream, "job_registered", &job_id).await;
    assert_eq!(registered["kind"], "image_ops", "{registered}");
    let finished = frame_for(&mut stream, "job_finished", &job_id).await;
    assert_eq!(finished["kind"], "image_ops", "{finished}");
}

/// EXR ingest: magic sniff admits it, decode compresses HDR floats into LDR
/// pixels, and the job emits both the original `map` and its tonemapped
/// `preview` as content-addressed artifacts.
#[tokio::test]
async fn exr_input_is_tonemapped_and_emits_map_and_preview() {
    let dir = fresh_data_dir("exr");
    let app = app_with(Some(&dir)).await;
    let mut stream = SseStream::open(&app).await;

    let (status, headers, body) = image_ops(
        &app,
        json!({
            "command": "format",
            "inputs": [{"data_uri": exr_data_uri()}],
            "request_id": "exr-ingest-1",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let job_id = headers
        .get("x-job-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();

    let png = base64::engine::general_purpose::STANDARD
        .decode(body["outputs"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "output is an LDR PNG");
    let decoded = image::load_from_memory(&png).expect("output decodes");
    assert_eq!((decoded.width(), decoded.height()), (2, 2));
    let red = decoded.to_rgba8().get_pixel(0, 0).0[0];
    assert!(
        (200..250).contains(&red),
        "HDR 4.0 compressed, not clipped: {red}"
    );

    let mut kinds = Vec::new();
    while kinds.len() < 2 {
        let (name, frame) = next_frame(&mut stream).await;
        if name == "job_result" && frame["id"].as_str() == Some(job_id.as_str()) {
            assert!(frame["artifact_id"].as_str().is_some(), "{frame}");
            kinds.push(frame["artifact_kind"].as_str().unwrap().to_owned());
        }
    }
    kinds.sort_unstable();
    assert_eq!(kinds, ["map", "preview"]);

    std::fs::remove_dir_all(&dir).expect("cleanup");
}

/// The capabilities advertisement lists the closed op vocabulary (the
/// editor discovers what it can call — no probing).
#[tokio::test]
async fn capabilities_list_supported_ops() {
    let (_, _, doc) = send_get(&app_with(None).await, "/v1/capabilities").await;
    assert_eq!(
        doc["image_ops"]["ops"],
        json!(["resize", "crop", "rotate", "grayscale", "format", "matting"]),
        "{doc}"
    );
}

/// An SVG source and its data URI (the container the registry sniffs).
fn svg_data_uri(source: &str) -> String {
    format!(
        "data:image/svg+xml;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(source.as_bytes())
    )
}

/// A valid ORA archive: the two ORA conventions, a `stack.xml` and one
/// layer PNG.
fn ora_bytes(canvas: (u32, u32), layer: (u32, u32)) -> Vec<u8> {
    let png = honkbox_sd_core::encode_image(
        honkbox_sd_core::GeneratedImage {
            width: layer.0,
            height: layer.1,
            rgba: vec![255; (layer.0 * layer.1 * 4) as usize],
        },
        honkbox_sd_core::OutputFormat::Png,
    )
    .expect("the layer png encodes");
    let stack = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<image version=\"0.0.3\" x=\"0\" y=\"0\" width=\"{}\" height=\"{}\">\n<stack>\n<layer name=\"Layer 1\" src=\"data/layer1.png\" x=\"0\" y=\"0\" opacity=\"1.0\"/>\n</stack>\n</image>\n",
        canvas.0, canvas.1
    );
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    writer
        .start_file("mimetype", stored)
        .expect("the mimetype entry is accepted");
    writer
        .write_all(b"image/openraster")
        .expect("the mimetype entry is written");
    let deflated = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    writer
        .start_file("stack.xml", deflated)
        .expect("the stack entry is accepted");
    writer
        .write_all(stack.as_bytes())
        .expect("the stack entry is written");
    writer
        .start_file("data/layer1.png", deflated)
        .expect("the layer entry is accepted");
    writer.write_all(&png).expect("the layer entry is written");
    writer
        .finish()
        .expect("the archive is finished")
        .into_inner()
}

/// An ORA archive and its data URI.
fn ora_data_uri(bytes: &[u8]) -> String {
    format!(
        "data:image/openraster;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

/// An SVG input is rasterized and the output is deterministic (the same
/// bytes always produce the same pixels).
#[tokio::test]
async fn svg_input_is_rasterized_deterministically() {
    let source = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"3\"><rect width=\"4\" height=\"3\" fill=\"#ff0000\"/></svg>";
    let inputs = json!([{ "data_uri": svg_data_uri(source) }]);
    let app = app_with(None).await;
    let (status, _, first) = image_ops(&app, resize_request("svg-ops-a", 8, 8, &inputs)).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (_, width, height) = decoded_png(&first["outputs"][0]);
    assert_eq!(
        (width, height),
        (8, 8),
        "the SVG is rasterized, then resized"
    );

    let (_, _, second) = image_ops(&app, resize_request("svg-ops-b", 8, 8, &inputs)).await;
    assert_eq!(
        first["outputs"][0]["sha256"], second["outputs"][0]["sha256"],
        "the same SVG always produces the same bytes"
    );
}

/// An ORA input is flattened onto its canvas and the output is
/// deterministic.
#[tokio::test]
async fn ora_input_is_flattened_deterministically() {
    let inputs = json!([{ "data_uri": ora_data_uri(&ora_bytes((4, 3), (4, 3))) }]);
    let app = app_with(None).await;
    let (status, _, first) = image_ops(&app, resize_request("ora-ops-a", 8, 8, &inputs)).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (_, width, height) = decoded_png(&first["outputs"][0]);
    assert_eq!(
        (width, height),
        (8, 8),
        "the ORA is flattened, then resized"
    );

    let (_, _, second) = image_ops(&app, resize_request("ora-ops-b", 8, 8, &inputs)).await;
    assert_eq!(
        first["outputs"][0]["sha256"], second["outputs"][0]["sha256"],
        "the same ORA always produces the same bytes"
    );
}

/// A malicious SVG is rejected BEFORE any job is admitted: the request
/// fails with a named 400 and no job is registered.
#[tokio::test]
async fn malicious_svg_is_rejected_before_a_job_is_admitted() {
    let source = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"4\" height=\"3\"><script>alert(1)</script></svg>";
    let inputs = json!([{ "data_uri": svg_data_uri(source) }]);
    let data_dir = fresh_data_dir("svg-bad");
    let (status, headers, body) = image_ops(
        &app_with(Some(&data_dir)).await,
        resize_request("svg-bad-1", 8, 8, &inputs),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "invalid_image_op_inputs", "{body}");
    assert!(
        headers.get("x-job-id").is_none(),
        "no job is registered for a rejected input: {headers:?}"
    );
    assert!(
        !data_dir.join("jobs").exists(),
        "no bundle is written for a rejected input"
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

/// A malicious ORA (a layer that escapes the archive root) is rejected
/// BEFORE any job is admitted.
#[tokio::test]
async fn malicious_ora_is_rejected_before_a_job_is_admitted() {
    // The same archive as the valid one, but the stack points at a file
    // OUTSIDE the archive root.
    let stack = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<image version=\"0.0.3\" x=\"0\" y=\"0\" width=\"4\" height=\"3\">\n<stack>\n<layer name=\"Layer 1\" src=\"../evil.png\" x=\"0\" y=\"0\" opacity=\"1.0\"/>\n</stack>\n</image>\n";
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    writer.start_file("mimetype", stored).expect("mimetype");
    writer.write_all(b"image/openraster").expect("mimetype");
    let deflated = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    writer.start_file("stack.xml", deflated).expect("stack");
    writer.write_all(stack.as_bytes()).expect("stack");
    let bytes = writer.finish().expect("finished").into_inner();

    let inputs = json!([{ "data_uri": ora_data_uri(&bytes) }]);
    let data_dir = fresh_data_dir("ora-bad");
    let (status, headers, body) = image_ops(
        &app_with(Some(&data_dir)).await,
        resize_request("ora-bad-1", 8, 8, &inputs),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "invalid_image_op_inputs", "{body}");
    assert!(
        headers.get("x-job-id").is_none(),
        "no job is registered for a rejected input: {headers:?}"
    );
    assert!(
        !data_dir.join("jobs").exists(),
        "no bundle is written for a rejected input"
    );
    std::fs::remove_dir_all(&data_dir).ok();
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

/// A real `width`×`height` opaque-white JPEG via the in-tree encoder (the
/// non-PNG admitted input the matting gate rejects).
fn jpeg_data_uri(width: u32, height: u32) -> String {
    let bytes = honkbox_sd_core::encode_image(
        honkbox_sd_core::GeneratedImage {
            width,
            height,
            rgba: vec![255; (width * height * 4) as usize],
        },
        honkbox_sd_core::OutputFormat::Jpeg,
    )
    .expect("jpeg encodes");
    format!(
        "data:image/jpeg;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

/// Matting is PNG-in: a JPEG input is a named 400
/// (`invalid_image_op_matting_input`), never a silent coercion — and no job
/// is admitted (pre-admission rejection, like the other input gates).
#[tokio::test]
async fn matting_with_non_png_input_is_named_400() {
    let app = app_with(None).await;
    let (status, _, body) = image_ops(
        &app,
        json!({
            "command": "matting",
            "inputs": [{"data_uri": jpeg_data_uri(4, 4)}],
            "request_id": "matting-non-png-input",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "invalid_image_op_matting_input");
}

/// Matting is PNG-out: any other output container is a named 400
/// (`invalid_image_op_matting_output`), never a silent re-encode of the
/// cutout. Fires in request validation — no sidecar is contacted.
#[tokio::test]
async fn matting_with_non_png_output_is_named_400() {
    let app = app_with(None).await;
    let (status, _, body) = image_ops(
        &app,
        json!({
            "command": "matting",
            "inputs": one_input(4, 4),
            "request_id": "matting-non-png-output",
            "output_format": "jpeg",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "invalid_image_op_matting_output");
}

/// Sidecar unconfigured: PNG-in matting is an honest 501
/// (`matting_unavailable`), and the capabilities flag agrees
/// (`image_ops.matting_available == false`). `HONKBOX_MATTING_URL` is unset
/// in test environments and is never set here — no network.
#[tokio::test]
async fn matting_without_sidecar_is_501_matching_capabilities() {
    let app = app_with(None).await;
    let (status, _, body) = image_ops(
        &app,
        json!({
            "command": "matting",
            "inputs": one_input(4, 4),
            "request_id": "matting-no-sidecar",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert_eq!(body["error"]["code"], "matting_unavailable");
    let (_, _, doc) = send_get(&app, "/v1/capabilities").await;
    assert_eq!(doc["image_ops"]["matting_available"], false, "{doc}");
}

/// Idempotency is scoped to the authenticated consumer: a replay and a
/// conflicting command are judged within one bearer identity, and an
/// identical request under a second identity executes as fresh work.
#[tokio::test]
async fn dedup_is_scoped_by_authenticated_consumer() {
    let data_dir = fresh_data_dir("consumer-scope");
    let app = app_with(Some(&data_dir)).await;
    let request = resize_request("consumer-scope-1", 2, 2, &one_input(4, 4));
    let (status, _, first) = image_ops_with_auth(&app, request.clone(), "Bearer alpha-key").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, _, replay) = image_ops_with_auth(&app, request.clone(), "Bearer alpha-key").await;
    assert_eq!(status, StatusCode::OK, "{replay}");
    assert_eq!(replay, first, "same consumer replays byte-identically");

    let (status, _, conflict) = image_ops_with_auth(
        &app,
        json!({
            "command": "grayscale",
            "inputs": one_input(4, 4),
            "request_id": "consumer-scope-1",
        }),
        "Bearer alpha-key",
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
    assert_idempotency_conflict(&conflict);

    let (status, _, other) = image_ops_with_auth(&app, request, "Bearer beta-key").await;
    assert_eq!(status, StatusCode::OK, "{other}");
    assert_ne!(
        other["job_id"].as_str().unwrap(),
        first["job_id"].as_str().unwrap(),
        "another consumer never replays this one's job"
    );
    assert_ne!(
        other["bundle"].as_str().unwrap(),
        first["bundle"].as_str().unwrap()
    );
    assert_eq!(
        bundle_count(&data_dir),
        2,
        "neither replay nor conflict ran"
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

/// Bundle inputs/outputs are addressable after a process restart: the
/// response's artifact handle feeds the next op, and both bundles' sidecars
/// record the resolved ids and digests.
#[tokio::test]
async fn bundle_artifacts_resolve_after_restart() {
    let data_dir = fresh_data_dir("artifact-restart");
    let app = app_with(Some(&data_dir)).await;
    let (status, _, first) = image_ops(
        &app,
        resize_request("artifact-restart-1", 3, 3, &one_input(4, 4)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let bundle = first["bundle"].as_str().unwrap().to_owned();
    let first_hash = first["outputs"][0]["sha256"].as_str().unwrap().to_owned();
    assert_eq!(
        first["outputs"][0]["artifact_id"].as_str().unwrap(),
        first_hash,
        "{first}"
    );
    let first_dir = data_dir.join("jobs").join(&bundle);
    let first_refs = bundle_json(&first_dir, "artifacts.json");
    assert_eq!(
        first_refs["outputs"][0]["artifact_id"], first_hash,
        "{first_refs}"
    );

    // Rebuild the router over the same data dir: no in-memory reference to
    // the first execution survives.
    drop(app);
    let app = app_with(Some(&data_dir)).await;
    let (status, _, second) = image_ops(
        &app,
        json!({
            "command": "grayscale",
            "inputs": [{"artifact_id": {"artifact_id": &first_hash}}],
            "request_id": "artifact-restart-2",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{second}");
    let second_bundle = second["bundle"].as_str().unwrap().to_owned();
    let second_dir = data_dir.join("jobs").join(&second_bundle);
    let ops = bundle_json(&second_dir, "ops.json");
    assert_eq!(
        ops["inputs"][0]["source"],
        format!("artifact_id:{first_hash}"),
        "{ops}"
    );
    assert_eq!(ops["inputs"][0]["sha256"], first_hash, "{ops}");
    let refs = bundle_json(&second_dir, "artifacts.json");
    assert_eq!(refs["bundle"].as_str().unwrap(), second_bundle, "{refs}");
    assert_eq!(
        refs["inputs"][0]["artifact_id"].as_str().unwrap(),
        first_hash,
        "{refs}"
    );
    assert_eq!(refs["inputs"][0]["sha256"], first_hash, "{refs}");
    assert_eq!(refs["outputs"][0]["index"], 0, "{refs}");
    assert_eq!(
        refs["outputs"][0]["artifact_id"], second["outputs"][0]["sha256"],
        "the promoted blob id is the output digest: {refs}"
    );
    assert_eq!(
        refs["outputs"][0]["sha256"], second["outputs"][0]["sha256"],
        "{refs}"
    );
    assert_eq!(
        second["outputs"][0]["artifact_id"], second["outputs"][0]["sha256"],
        "{second}"
    );
    let (bytes, width, height) = decoded_png(&second["outputs"][0]);
    assert_eq!((width, height), (3, 3), "the referenced pixels were reused");
    assert_eq!(
        hex(&sha2::Sha256::digest(&bytes)),
        second["outputs"][0]["sha256"].as_str().unwrap(),
        "decoded artifact bytes match this response's digest"
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

/// One explicit contract for bundle-write failure: ADVISORY. Pixels stay
/// complete, the single documented warning explains missing handles, and no
/// bundle is advertised. A data dir that is a regular file forces the write
/// to fail deterministically.
#[tokio::test]
async fn bundle_write_failure_is_advisory_with_one_named_warning() {
    let path = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-ops-no-dir-{}", ulid::Ulid::new()));
    std::fs::write(&path, b"a file, not a directory").expect("blocking file");
    let (status, _, body) = image_ops(
        &app_with(Some(&path)).await,
        resize_request("bundle-write-failure-1", 2, 2, &one_input(4, 4)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, width, height) = decoded_png(&body["outputs"][0]);
    assert_eq!((width, height), (2, 2), "completed pixels survive");
    assert!(body["bundle"].is_null(), "{body}");
    assert!(body["outputs"][0]["artifact_id"].is_null(), "{body}");
    assert_eq!(
        body["warnings"].as_array().unwrap().len(),
        1,
        "one explicit warning: {body}"
    );
    assert_eq!(
        body["warnings"][0].as_str().unwrap(),
        "job bundle could not be written; artifact inputs will not resolve",
        "{body}"
    );
    assert!(!path.join("jobs").exists());
    std::fs::remove_file(&path).ok();
}

/// Public Blender stages are tagged records only; an unknown `op` is a
/// named 400 at the route before any job is admitted.
#[tokio::test]
async fn unknown_blender_stage_op_is_a_named_400() {
    let data_dir = fresh_data_dir("blender-unknown-op");
    let server = app_with(Some(&data_dir)).await;
    let response = server
        .post_json(
            "/v1/jobs/blender",
            &json!({
                "stages": [{"op": "not_a_public_op"}],
                "input": {"asset_id": "a".repeat(64), "format": "glb", "sha256": "a".repeat(64)},
                "engine": {"blender_version": "4.5.15", "script_version": "a".repeat(64)},
                "output": {"format": "glb", "max_bytes": 1_048_576},
                "params": {"seed": 7},
                "manifest": 1,
            }),
        )
        .await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert!(
        response.headers.get("x-job-id").is_none(),
        "no job is registered before the op vocabulary check"
    );
    let body: Value = serde_json::from_slice(&response.body).unwrap();
    assert_eq!(body["error"]["code"], "blender_request_invalid", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown variant"),
        "{body}"
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

// ---- Source metadata policy (TASK-img-meta-preserve-forward) --------------

/// The GPS latitude sample `1234/100` of [`exif_with_gps`] as the decoder
/// stores it (a little-endian RATIONAL); no output may contain these bytes.
const GPS_MARK: [u8; 8] = [0xD2, 0x04, 0x00, 0x00, 0x64, 0x00, 0x00, 0x00];
/// The payload of every [`icc_profile`] fixture.
const PROFILE_MARK: &[u8] = b"honkbox-fixture-profile";
/// An XMP packet naming the same location as [`exif_with_gps`].
const XMP_PACKET: &[u8] = b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF><rdf:Description rdf:about=\"\" xmlns:exif=\"http://ns.adobe.com/exif/1.0/\" exif:GPSLatitude=\"48,51.1234N\"/></rdf:RDF></x:xmpmeta>";

/// `(icc, exif, xmp, iptc)` a container declares, read through the same
/// decoder the pipeline uses.
fn embedded_metadata(bytes: &[u8]) -> [Option<Vec<u8>>; 4] {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .expect("container is recognizable");
    let mut decoder = reader.into_decoder().expect("decoder");
    [
        image::ImageDecoder::icc_profile(&mut decoder).expect("icc read"),
        image::ImageDecoder::exif_metadata(&mut decoder).expect("exif read"),
        image::ImageDecoder::xmp_metadata(&mut decoder).expect("xmp read"),
        image::ImageDecoder::iptc_metadata(&mut decoder).expect("iptc read"),
    ]
}

fn output_bytes(entry: &Value) -> Vec<u8> {
    base64::engine::general_purpose::STANDARD
        .decode(entry["b64_json"].as_str().expect("b64_json string"))
        .expect("valid base64")
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.len() >= needle.len()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

fn data_uri(mime: &str, bytes: &[u8]) -> String {
    format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn manifest_json(bundle: &std::path::Path) -> Value {
    let bytes = std::fs::read(bundle.join("manifest.json")).expect("manifest.json");
    serde_json::from_slice(&bytes).expect("manifest json")
}

/// An output that honours the policy: no metadata block of any kind, and
/// none of the fixture markers anywhere in the bytes.
fn assert_carries_nothing(bytes: &[u8], context: &str) {
    let [icc, exif, xmp, iptc] = embedded_metadata(bytes);
    assert!(
        icc.is_none() && exif.is_none() && xmp.is_none() && iptc.is_none(),
        "{context}: an output carries source metadata"
    );
    assert!(
        !contains(bytes, &GPS_MARK),
        "{context}: GPS bytes travelled"
    );
    assert!(
        !contains(bytes, XMP_PACKET) && !contains(bytes, PROFILE_MARK),
        "{context}: XMP or profile bytes travelled"
    );
}

/// A minimal little-endian EXIF block whose IFD0 points at a GPS IFD: the
/// location-bearing shape the policy must never forward.
fn exif_with_gps() -> Vec<u8> {
    fn entry(out: &mut Vec<u8>, tag: u16, kind: u16, count: u32, value: [u8; 4]) {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&value);
    }
    let mut tiff = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
    tiff.extend_from_slice(&2u16.to_le_bytes());
    entry(&mut tiff, 0x0112, 3, 1, [1, 0, 0, 0]); // Orientation = 1
    entry(&mut tiff, 0x8825, 4, 1, [38, 0, 0, 0]); // GPS IFD at offset 38
    tiff.extend_from_slice(&0u32.to_le_bytes()); // no next IFD: no thumbnail
    tiff.extend_from_slice(&2u16.to_le_bytes());
    entry(&mut tiff, 0x0001, 2, 2, *b"N\x00\x00\x00"); // GPSLatitudeRef = "N"
    entry(&mut tiff, 0x0002, 5, 3, [68, 0, 0, 0]); // GPSLatitude at offset 68
    tiff.extend_from_slice(&0u32.to_le_bytes());
    for (numerator, denominator) in [(48u32, 1u32), (51, 1), (1234, 100)] {
        tiff.extend_from_slice(&numerator.to_le_bytes());
        tiff.extend_from_slice(&denominator.to_le_bytes());
    }
    tiff
}

/// An ICC-shaped profile: the 128-byte header over a marker payload; the
/// data colour space (offset 16) is `space`.
fn icc_profile(space: [u8; 4], marker: &[u8]) -> Vec<u8> {
    let mut profile = vec![0u8; 256];
    profile[..4].copy_from_slice(&256u32.to_be_bytes());
    profile[16..20].copy_from_slice(&space);
    profile[20..24].copy_from_slice(b"XYZ ");
    profile[128..128 + marker.len()].copy_from_slice(marker);
    profile
}

/// A PNG carrying `exif` (`eXIf`) and `profile` (`iCCP`).
fn png_with_metadata(exif: &[u8], profile: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = image::codecs::png::PngEncoder::new(&mut out);
    image::ImageEncoder::set_exif_metadata(&mut encoder, exif.to_vec()).expect("exif");
    image::ImageEncoder::set_icc_profile(&mut encoder, profile.to_vec()).expect("icc");
    image::ImageEncoder::write_image(
        encoder,
        &[255; 4 * 4 * 4],
        4,
        4,
        image::ExtendedColorType::Rgba8,
    )
    .expect("png");
    out
}

fn jpeg_bytes() -> Vec<u8> {
    honkbox_sd_core::encode_image(
        honkbox_sd_core::GeneratedImage {
            width: 4,
            height: 4,
            rgba: vec![255; 4 * 4 * 4],
        },
        honkbox_sd_core::OutputFormat::Jpeg,
    )
    .expect("jpeg encodes")
}

/// One JPEG application segment: `FF <marker>`, big-endian length over the
/// payload plus the two length bytes, then the payload.
fn app_segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let mut segment = vec![0xFF, marker];
    segment.extend_from_slice(
        &u16::try_from(payload.len() + 2)
            .expect("segment length fits")
            .to_be_bytes(),
    );
    segment.extend_from_slice(payload);
    segment
}

/// `jpeg` with `segments` inserted right after SOI: the only way to get an
/// XMP packet in, since no `image` API writes one.
fn jpeg_with_segments(jpeg: &[u8], segments: &[Vec<u8>]) -> Vec<u8> {
    let mut out = jpeg[..2].to_vec();
    for segment in segments {
        out.extend_from_slice(segment);
    }
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// A JPEG carrying location-bearing EXIF, an XMP packet naming the same
/// location, and `profile`.
fn jpeg_with_everything(exif: &[u8], profile: &[u8]) -> Vec<u8> {
    jpeg_with_segments(
        &jpeg_bytes(),
        &[
            app_segment(0xE1, &[b"Exif\0\0".as_slice(), exif].concat()),
            app_segment(
                0xE1,
                &[b"http://ns.adobe.com/xap/1.0/\0".as_slice(), XMP_PACKET].concat(),
            ),
            app_segment(
                0xE2,
                &[b"ICC_PROFILE\0\x01\x01".as_slice(), profile].concat(),
            ),
        ],
    )
}

/// Every input container that can carry location-bearing EXIF, XMP and an
/// ICC profile, through every in-process op and every output container:
/// nothing but pixels comes out, and the sidecar and the manifest say so.
#[tokio::test]
async fn exif_xmp_and_profiles_stay_behind_by_default() {
    let _op = OP_LOCK.lock().await;
    let data_dir = fresh_data_dir("metadata-strip");
    let app = app_with(Some(&data_dir)).await;
    let exif = exif_with_gps();
    let profile = icc_profile(*b"RGB ", b"honkbox-fixture-profile-rgb");
    let fixtures = [
        ("jpeg", "image/jpeg", jpeg_with_everything(&exif, &profile)),
        ("png", "image/png", png_with_metadata(&exif, &profile)),
    ];
    // The fixtures carry everything the policy must drop: no vacuous pass.
    for (name, _, bytes) in &fixtures {
        let [icc, exif, xmp, _] = embedded_metadata(bytes);
        assert!(
            icc.as_deref() == Some(profile.as_slice()) && exif.is_some(),
            "{name} fixture must carry a profile and EXIF"
        );
        if *name == "jpeg" {
            assert!(xmp.is_some(), "the jpeg fixture must carry XMP");
        }
    }
    let commands = [
        json!({"resize": {"width": 2, "height": 2}}),
        json!({"crop": {"x": 0, "y": 0, "width": 2, "height": 2}}),
        json!({"rotate": {"degrees": 90}}),
        json!("grayscale"),
        json!("format"),
    ];
    let mut serial = 0usize;
    for (name, mime, bytes) in &fixtures {
        for command in &commands {
            for output_format in [None, Some("png"), Some("jpeg"), Some("webp")] {
                serial += 1;
                let mut request = json!({
                    "command": command,
                    "inputs": [{"data_uri": data_uri(mime, bytes)}],
                    "request_id": format!("strip-{serial}"),
                });
                if let Some(output_format) = output_format {
                    request["output_format"] = json!(output_format);
                }
                let context = format!("{name} {command} {output_format:?}");
                let (status, _, body) = post_image_ops(&app, request).await;
                assert_eq!(status, StatusCode::OK, "{context}: {body}");
                for output in body["outputs"].as_array().expect("outputs") {
                    assert_carries_nothing(&output_bytes(output), &context);
                }
                let bundle = data_dir
                    .join("jobs")
                    .join(body["bundle"].as_str().expect("bundle"));
                let ops = sidecar_ops(&bundle, &context);
                assert_eq!(ops["metadata_policy"], "strip", "{context}: {ops}");
                assert_eq!(
                    ops["inputs"][0]["color_profile"], "stripped",
                    "{context}: {ops}"
                );
                assert!(
                    manifest_json(&bundle)["color"]["icc_sha256"].is_null(),
                    "{context}: the manifest names a profile"
                );
            }
        }
    }
    std::fs::remove_dir_all(&data_dir).ok();
}

/// The `ops.json` of `bundle`, under the test's `context` label.
fn sidecar_ops(bundle: &std::path::Path, context: &str) -> Value {
    let bytes = std::fs::read(bundle.join("ops.json"))
        .unwrap_or_else(|err| panic!("{context}: cannot read ops.json: {err}"));
    serde_json::from_slice(&bytes).unwrap_or_else(|err| panic!("{context}: ops.json: {err}"))
}

/// The opt-in carries exactly one thing: an RGB ICC profile, byte-identical,
/// on every output container and on the JPEG master. EXIF and XMP stay
/// behind even under the opt-in; a profile-less input stays profile-less; a
/// non-RGB profile is never carried; the sidecar and the manifest say so.
#[tokio::test]
#[allow(clippy::too_many_lines)] // one contract, checked container by container
async fn preserve_color_profile_carries_the_icc_profile_and_nothing_else() {
    let _op = OP_LOCK.lock().await;
    let data_dir = fresh_data_dir("metadata-preserve");
    let app = app_with(Some(&data_dir)).await;
    let exif = exif_with_gps();
    let profile = icc_profile(*b"RGB ", b"honkbox-fixture-profile-rgb");
    let cmyk = icc_profile(*b"CMYK", b"honkbox-fixture-profile-cmyk");
    let inputs = json!([
        {"data_uri": data_uri("image/jpeg", &jpeg_with_everything(&exif, &profile))},
        {"data_uri": data_uri("image/png", &png_bytes(4, 4))},
        {"data_uri": data_uri("image/png", &png_with_metadata(&exif, &cmyk))},
    ]);
    for output_format in ["png", "jpeg", "webp"] {
        let request = json!({
            "command": "format",
            "inputs": inputs,
            "request_id": format!("preserve-{output_format}"),
            "output_format": output_format,
            "preserve_color_profile": true,
        });
        let (status, _, body) = post_image_ops(&app, request).await;
        assert_eq!(status, StatusCode::OK, "{output_format}: {body}");
        let outputs = body["outputs"].as_array().expect("outputs");
        let bundle = data_dir
            .join("jobs")
            .join(body["bundle"].as_str().expect("bundle"));
        // The RGB profile rides along byte-identically ...
        let first = output_bytes(&outputs[0]);
        assert_eq!(
            embedded_metadata(&first)[0].as_deref(),
            Some(profile.as_slice()),
            "{output_format}: the output lost the profile"
        );
        // ... and it is the ONLY thing that does.
        assert!(
            !contains(&first, &GPS_MARK),
            "{output_format}: GPS bytes travelled under the opt-in"
        );
        assert!(
            !contains(&first, XMP_PACKET) && !contains(&first, b"Exif\x00\x00"),
            "{output_format}: EXIF or XMP travelled under the opt-in"
        );
        assert!(
            embedded_metadata(&first)[1..3].iter().all(Option::is_none),
            "{output_format}: EXIF or XMP metadata travelled under the opt-in"
        );
        // A profile-less input stays profile-less; a non-RGB profile never travels.
        assert!(embedded_metadata(&output_bytes(&outputs[1]))[0].is_none());
        let third = output_bytes(&outputs[2]);
        assert!(embedded_metadata(&third)[0].is_none());
        assert!(!contains(&third, b"honkbox-fixture-profile-cmyk"));

        let ops = sidecar_ops(&bundle, output_format);
        let labels: Vec<&str> = ops["inputs"]
            .as_array()
            .expect("input records")
            .iter()
            .map(|input| input["color_profile"].as_str().expect("color_profile"))
            .collect();
        assert_eq!(
            labels,
            ["preserved", "none", "stripped"],
            "{output_format}: {ops}"
        );
        assert_eq!(ops["metadata_policy"], "strip", "{ops}");
        // A mixed batch names no single profile in the manifest ...
        assert!(manifest_json(&bundle)["color"]["icc_sha256"].is_null());
        if output_format == "jpeg" {
            // ... and the lossless master carries what its final carries.
            let master = std::fs::read(bundle.join("master_00.png")).expect("master png");
            assert_eq!(
                embedded_metadata(&master)[0].as_deref(),
                Some(profile.as_slice())
            );
        }
    }

    // A uniform batch names its profile in the manifest's colour record.
    let request = json!({
        "command": "grayscale",
        "inputs": [{"data_uri": data_uri("image/jpeg", &jpeg_with_everything(&exif, &profile))}],
        "request_id": "preserve-manifest",
        "preserve_color_profile": true,
    });
    let (status, _, body) = post_image_ops(&app, request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let bundle = data_dir
        .join("jobs")
        .join(body["bundle"].as_str().expect("bundle"));
    assert_eq!(manifest_json(&bundle)["color"]["icc_sha256"], {
        use std::fmt::Write as _;
        Sha256::digest(&profile)
            .iter()
            .fold(String::new(), |mut hex, byte| {
                write!(hex, "{byte:02x}").expect("hex");
                hex
            })
    });
    std::fs::remove_dir_all(&data_dir).ok();
}

/// `preserve_color_profile` is refused for matting (the cutout is the
/// sidecar's own PNG) and belongs to the canonical command: flipping it
/// under a used attempt id is a conflict, not a replay.
#[tokio::test]
async fn preserve_color_profile_is_refused_for_matting_and_joins_the_command_hash() {
    let _op = OP_LOCK.lock().await;
    let data_dir = fresh_data_dir("metadata-contract");
    let app = app_with(Some(&data_dir)).await;
    let inputs = one_input(4, 4);
    let request = json!({
        "command": "matting",
        "inputs": inputs,
        "request_id": "preserve-matting",
        "preserve_color_profile": true,
    });
    let (status, _, body) = post_image_ops(&app, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["code"], "invalid_image_op_matting_profile",
        "{body}"
    );

    let plain = resize_request("preserve-hash", 2, 2, &inputs);
    let (status, _, first) = post_image_ops(&app, plain.clone()).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, _, replay) = post_image_ops(&app, plain).await;
    assert_eq!(status, StatusCode::OK, "{replay}");
    assert_eq!(replay, first, "the default flag replays");
    let mut opted = resize_request("preserve-hash", 2, 2, &inputs);
    opted["preserve_color_profile"] = json!(true);
    let (status, _, conflict) = post_image_ops(&app, opted).await;
    assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
    assert_idempotency_conflict(&conflict);
    std::fs::remove_dir_all(&data_dir).ok();
}
