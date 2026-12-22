//! `POST /v1/images/generations` (REQ-10): `OpenAI` image shape over the
//! startup-configured SD pipeline (stub in tests). Covers the binding
//! checklist: base64 decodes to a PNG whose dimensions match `size`, `n`
//! defaults to 1 / honors 2 / clamps above 4, 400 bad `size` and
//! `response_format`, 404 unknown-model envelope, the per-generation
//! job bundle landing under `<data_dir>/jobs/`, and the named-recipe /
//! steps / hires-fix validation and bundle recording.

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
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use base64::Engine as _;
use honkbox_api_types::{ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use image::GenericImageView;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// Serializes the process-global GPU slot across this binary's tests.
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// One SD catalog entry (registry-scan shape: id == slug here).
fn sd_entry(id: &str) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        id: id.to_owned(),
        slug: id.to_owned(),
        kind: ModelKind::Sd,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["image".to_owned()],
        capabilities: ModelCapabilities::for_kind(ModelKind::Sd),
        category: "root".to_owned(),
        path: format!("/models/{id}"),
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

/// `ash-sd`-tagged double: deterministic stub pixels, but reports the backend
/// ID whose unsupported conditioning is expected to be refused.
struct AshLikeSd;

impl honkbox_sd_core::SdPipeline for AshLikeSd {
    fn generate(
        &self,
        req: &honkbox_sd_core::Txt2ImgRequest,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<honkbox_sd_core::GeneratedImage, honkbox_sd_core::SdError> {
        honkbox_sd_core::SdPipeline::generate(&honkbox_sd_core::StubPipeline, req, cancel)
    }

    fn backend_id(&self) -> &'static str {
        "ash-sd"
    }
}

/// Stub variant that fails at one seed, to exercise partial batch failure.
struct FailingSeedSd(u64);

impl honkbox_sd_core::SdPipeline for FailingSeedSd {
    fn generate(
        &self,
        req: &honkbox_sd_core::Txt2ImgRequest,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<honkbox_sd_core::GeneratedImage, honkbox_sd_core::SdError> {
        if req.seed == self.0 {
            return Err(honkbox_sd_core::SdError::Backend(format!(
                "variant seed {} failed",
                req.seed
            )));
        }
        honkbox_sd_core::SdPipeline::generate(&honkbox_sd_core::StubPipeline, req, cancel)
    }

    fn backend_id(&self) -> &'static str {
        "stub"
    }
}

/// Backend double modeling a real engine that applies conditioning: the
/// route has already validated and recorded the request, so the double
/// strips the fields the stub cannot apply and renders its deterministic
/// pixels.
struct ConditioningTolerantSd;

impl honkbox_sd_core::SdPipeline for ConditioningTolerantSd {
    fn generate(
        &self,
        req: &honkbox_sd_core::Txt2ImgRequest,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<honkbox_sd_core::GeneratedImage, honkbox_sd_core::SdError> {
        let mut owned = req.clone();
        owned.vae = None;
        owned.clip = None;
        owned.loras = None;
        owned.init_image = None;
        owned.mask_image = None;
        owned.hires = None;
        owned.control_net = None;
        owned.control_image = None;
        honkbox_sd_core::SdPipeline::generate(&honkbox_sd_core::StubPipeline, &owned, cancel)
    }

    fn backend_id(&self) -> &'static str {
        "stub"
    }
}

#[allow(clippy::needless_pass_by_value)] // mirrors the other test helpers' owned-argument style
async fn app_with_sd(
    catalog: ModelCatalog,
    data_dir: Option<std::path::PathBuf>,
    sd: Arc<dyn honkbox_sd_core::SdPipeline>,
) -> TestServer {
    let config = Arc::new(AppConfig {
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
        sd_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: data_dir.clone(),
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            data_dir.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    });
    TestServer::start(salvo_app::router(&config)).await
}

async fn app_with(catalog: ModelCatalog, data_dir: Option<std::path::PathBuf>) -> TestServer {
    app_with_sd(catalog, data_dir, Arc::new(honkbox_sd_core::StubPipeline)).await
}

/// `POST /v1/images/generations`; returns (status, parsed JSON body).
async fn images(server: &TestServer, body: Value) -> (StatusCode, Value) {
    let response = server.post_json("/v1/images/generations", &body).await;
    let status = response.status;
    let text = response.text();
    let parsed = serde_json::from_str(&text)
        .unwrap_or_else(|err| panic!("response not JSON: {err}: {text}"));
    (status, parsed)
}

/// Same JSON post with an explicit delivery header (batch needs the bundle).
async fn images_with_delivery(
    server: &TestServer,
    body: &Value,
    delivery: &str,
) -> (StatusCode, Value) {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/images/generations"))
                .header("X-Honkbox-Delivery", delivery)
                .json(body),
        )
        .await;
    let status = response.status;
    let parsed = serde_json::from_slice(&response.body)
        .unwrap_or_else(|err| panic!("response not JSON: {err}"));
    (status, parsed)
}

/// Decode one `b64_json` entry and assert the PNG magic + IHDR dimensions.
fn assert_png(entry: &Value, width: u32, height: u32) {
    let b64 = entry["b64_json"].as_str().expect("b64_json string");
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("valid base64");
    assert_eq!(
        &bytes[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );
    // IHDR: length(4) + "IHDR" + big-endian width + big-endian height.
    assert_eq!(&bytes[12..16], b"IHDR");
    assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), width);
    assert_eq!(
        u32::from_be_bytes(bytes[20..24].try_into().unwrap()),
        height
    );
}

struct ScratchDir(std::path::PathBuf);

impl Drop for ScratchDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn png_itxt(bytes: &[u8], keyword: &str) -> Option<Value> {
    let mut at = 8;
    while at + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().ok()?) as usize;
        let kind = &bytes[at + 4..at + 8];
        let data = bytes.get(at + 8..at + 8 + len)?;
        if kind == b"iTXt" {
            let mut fields = data.splitn(5, |byte| *byte == 0);
            if fields.next() == Some(keyword.as_bytes()) {
                fields.next()?;
                fields.next()?;
                fields.next()?;
                let rest = fields.next()?;
                let text = rest
                    .iter()
                    .position(|byte| *byte == 0)
                    .map_or(rest, |at| &rest[at + 1..]);
                return serde_json::from_slice(text).ok();
            }
        }
        at += 12 + len;
    }
    None
}

fn embedded_record(bytes: &[u8], format: &str) -> Value {
    if format == "png" {
        return png_itxt(bytes, "honkbox_generation_record").expect("PNG generation record");
    }
    let exif = if format == "jpeg" {
        jpeg_exif(bytes)
    } else {
        webp_exif(bytes)
    };
    let prefix = b"UNICODE\0";
    let start = exif
        .windows(prefix.len())
        .position(|window| window == prefix)
        .expect("EXIF JSON prefix")
        + prefix.len();
    let end = exif[start..]
        .iter()
        .position(|byte| *byte == 0)
        .map_or(exif.len(), |offset| start + offset);
    serde_json::from_slice(&exif[start..end]).expect("EXIF generation record")
}

fn jpeg_exif(bytes: &[u8]) -> &[u8] {
    let mut at = 2;
    while bytes.get(at) == Some(&0xff) {
        let marker = bytes[at + 1];
        if marker == 0xd9 || marker == 0xda {
            break;
        }
        let length = usize::from(u16::from_be_bytes(
            bytes[at + 2..at + 4].try_into().unwrap(),
        ));
        let payload = &bytes[at + 4..at + 2 + length];
        if marker == 0xe1
            && let Some(exif) = payload.strip_prefix(b"Exif\0\0")
        {
            return exif;
        }
        at += 2 + length;
    }
    panic!(
        "missing JPEG EXIF: prefix={:02x?}",
        &bytes[..bytes.len().min(32)]
    )
}

fn webp_exif(bytes: &[u8]) -> &[u8] {
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let kind = &bytes[at..at + 4];
        let length = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let data = &bytes[at + 8..at + 8 + length];
        if kind == b"EXIF" {
            return data;
        }
        at += 8 + length + (length & 1);
    }
    panic!("missing WebP EXIF")
}

/// Single image: base64 decodes to a PNG matching the requested size;
/// `created` is a plausible Unix timestamp.
#[tokio::test]
async fn generation_returns_png_matching_size() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(
            catalog_with(&[sd_entry("comfy:checkpoints/fake.safetensors")]),
            None,
        )
        .await,
        json!({
            "model": "comfy:checkpoints/fake.safetensors",
            "prompt": "a red panda wearing a hat",
            "size": "256x128"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"].as_array().unwrap().len(), 1);
    let created = body["created"].as_u64().expect("created");
    assert!(created > 1_500_000_000, "unix seconds, got {created}");
    assert_png(&body["data"][0], 256, 128);
}

/// `n` defaults to 1 without an explicit field.
#[tokio::test]
async fn n_defaults_to_one() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"].as_array().unwrap().len(), 1);
}

/// `n: 2` returns two images with distinct per-image seeds.
#[tokio::test]
async fn n_two_returns_two_distinct_images() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi", "n": 2, "size": "64x64"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_png(&data[0], 64, 64);
    assert_png(&data[1], 64, 64);
    assert_ne!(data[0]["b64_json"], data[1]["b64_json"], "distinct seeds");
}

/// `n` above the cap of 4 is clamped (never rejected): 99 → 4 images.
#[tokio::test]
async fn n_above_cap_clamps_to_four() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi", "n": 99, "size": "16x16"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"].as_array().unwrap().len(), 4);
}

/// Bad `size` strings are a 400 `OpenAI` envelope.
#[tokio::test]
async fn bad_size_is_400_envelope() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await;
    for size in ["abc", "0x0", "1024", "1024x0"] {
        let (status, body) = images(&app, json!({"prompt": "hi", "size": size})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "size {size}: {body}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    }
}

/// A `response_format` other than `b64_json` is an explicit 400, never a
/// silent substitution.
#[tokio::test]
async fn unsupported_response_format_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi", "response_format": "url"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["code"], "unsupported_response_format",
        "{body}"
    );
}

/// Unknown model ids — and known non-SD ids — are a 404 `OpenAI` envelope
/// (`model_not_found`), the same contract as chat completions.
#[tokio::test]
async fn unknown_model_is_404_envelope() {
    let _slot = SLOT_LOCK.lock().await;
    let mut catalog = catalog_with(&[sd_entry("comfy:f.safetensors")]);
    catalog.data.push(ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        kind: ModelKind::Llm,
        capabilities: ModelCapabilities::for_kind(ModelKind::Llm),
        modalities: vec!["text".to_owned()],
        ..sd_entry("llm:fake.gguf")
    });
    let app = app_with(catalog, None).await;
    for model in ["nope", "llm:fake.gguf"] {
        let (status, body) = images(&app, json!({"prompt": "hi", "model": model})).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "model {model}: {body}");
        assert_eq!(body["error"]["code"], "model_not_found", "{body}");
    }
}

/// Each generation lands a job bundle under `<data_dir>/jobs/` (CLI GC +
/// recordkeeping cover HTTP generations too).
#[tokio::test]
async fn job_bundle_written_per_generation() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-img-test-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let (status, body) = images(
        &app_with(
            catalog_with(&[sd_entry("comfy:f.safetensors")]),
            Some(data_dir.clone()),
        )
        .await,
        json!({"prompt": "bundle me", "size": "32x32", "n": 2}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    let dirs: Vec<_> = jobs.filter_map(Result::ok).collect();
    assert_eq!(dirs.len(), 2, "one bundle per image");
    for dir in dirs {
        let png = std::fs::read(dir.path().join("final_00.png")).expect("bundle png");
        assert_eq!(&png[..4], &[0x89, b'P', b'N', b'G']);
        let sidecar: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("final_00.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(sidecar["prompt"], "bundle me");
    }
    std::fs::remove_dir_all(&data_dir).ok();
}

/// Response bytes, bundle artifact, and unsigned manifest carry one record.
#[tokio::test]
async fn emitted_bytes_bundle_and_manifest_share_record() {
    let _slot = SLOT_LOCK.lock().await;
    let scratch_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.tmp");
    for format in ["png", "jpeg", "webp"] {
        let data_dir = scratch_root.join(format!("provenance-image-{}", ulid::Ulid::new()));
        std::fs::create_dir_all(&data_dir).unwrap();
        let _cleanup = ScratchDir(data_dir.clone());
        let (status, body) = images(
            &app_with(
                catalog_with(&[sd_entry("comfy:f.safetensors")]),
                Some(data_dir.clone()),
            )
            .await,
            json!({
                "model": "comfy:f.safetensors",
                "prompt": "provenance red panda 🦝",
                "seed": 1234,
                "size": "32x24",
                "output_format": format,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let b64 = body["data"][0]["b64_json"].as_str().expect("inline image");
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("image base64");
        assert_eq!(
            image::load_from_memory(&bytes)
                .expect("decode emitted image")
                .dimensions(),
            (32, 24)
        );
        let record = embedded_record(&bytes, format);
        assert_eq!(record["record_type"], "honkbox.generation/1");
        assert_eq!(record["prompt"], "provenance red panda 🦝");
        assert_eq!(record["seed"], 1234);
        assert_eq!(record["model"], "comfy:f.safetensors");
        assert!(record["model_sha256"].is_null());
        assert_ne!(record["honkbox_version"].as_str().unwrap(), "");
        assert_eq!(
            record["inputs_sha256"].as_str().unwrap().len(),
            64,
            "canonical input hash"
        );

        let mut jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
        let dir = jobs.next().expect("one bundle").unwrap().path();
        assert!(jobs.next().is_none(), "one image, one bundle");
        let extension = if format == "jpeg" { "jpg" } else { format };
        assert_eq!(
            std::fs::read(dir.join(format!("final_00.{extension}"))).unwrap(),
            bytes,
            "bundle artifact must be the response bytes"
        );
        let sidecar: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("final_00.json")).unwrap())
                .unwrap();
        assert_eq!(sidecar["inputs_sha256"], record["inputs_sha256"]);
        let manifest: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("c2pa_manifest.json")).unwrap())
                .unwrap();
        assert!(manifest["signature"].is_null(), "manifest is unsigned");
        let assertion = manifest["assertions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|assertion| assertion["label"] == "honkbox.generation")
            .expect("generation assertion");
        assert_eq!(assertion["data"], record);
    }
}

/// An unknown sampler name is an explicit 400 naming it (with the accepted
/// list), never a silent substitution of the default recipe.
#[tokio::test]
async fn unknown_sampler_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi", "sampler": "snooze"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "unknown_sampler", "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("snooze"), "{message}");
    assert!(message.contains("euler"), "lists accepted: {message}");
}

/// An unknown scheduler name is an explicit 400 naming it.
#[tokio::test]
async fn unknown_scheduler_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi", "scheduler": "sundial"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "unknown_scheduler", "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("sundial"), "{message}");
    assert!(message.contains("karras"), "lists accepted: {message}");
}

/// `cfg_scale` outside `[1.0, 30.0]` is rejected with a 400 (never
/// silently clamped — the opposite policy of `n`, documented on the DTO).
#[tokio::test]
async fn cfg_scale_out_of_range_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await;
    for value in [0.9, 30.5] {
        let (status, body) = images(&app, json!({"prompt": "hi", "cfg_scale": value})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "cfg {value}: {body}");
        assert_eq!(body["error"]["code"], "invalid_cfg_scale", "{body}");
    }
    // The accepted bounds themselves pass.
    for value in [1.0, 30.0] {
        let (status, _) = images(
            &app,
            json!({"prompt": "hi", "cfg_scale": value, "size": "16x16"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "cfg {value}");
    }
}

/// Omitting every recipe field is byte-identical to passing the documented
/// defaults explicitly (euler + discrete + CFG 7.0 + seed base 42).
#[tokio::test]
async fn defaults_match_explicit_recipe() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await;
    let (s1, b1) = images(&app, json!({"prompt": "hi", "size": "16x16"})).await;
    let (s2, b2) = images(
        &app,
        json!({
            "prompt": "hi",
            "size": "16x16",
            "sampler": "euler",
            "scheduler": "discrete",
            "cfg_scale": 7.0,
            "seed": 42
        }),
    )
    .await;
    assert_eq!((s1, s2), (StatusCode::OK, StatusCode::OK));
    assert_eq!(b1["data"][0]["b64_json"], b2["data"][0]["b64_json"]);
}

/// Same explicit seed = byte-identical stub output; a different seed
/// differs (seed determinism through the new passthrough field).
#[tokio::test]
async fn seed_determinism() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await;
    let (_, a) = images(&app, json!({"prompt": "hi", "size": "16x16", "seed": 7})).await;
    let (_, b) = images(&app, json!({"prompt": "hi", "size": "16x16", "seed": 7})).await;
    let (_, c) = images(&app, json!({"prompt": "hi", "size": "16x16", "seed": 8})).await;
    assert_eq!(a["data"][0]["b64_json"], b["data"][0]["b64_json"]);
    assert_ne!(a["data"][0]["b64_json"], c["data"][0]["b64_json"]);
}

/// Recipe overrides land in the job bundle sidecar: the actual recipe used
/// is recorded (sampler, scheduler, CFG, negative prompt, explicit seed).
#[tokio::test]
async fn bundle_records_requested_recipe() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-img-recipe-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let (status, _) = images(
        &app_with(
            catalog_with(&[sd_entry("comfy:f.safetensors")]),
            Some(data_dir.clone()),
        )
        .await,
        json!({
            "prompt": "recipe me",
            "size": "16x16",
            "sampler": "dpm++2m",
            "scheduler": "karras",
            "cfg_scale": 12.0,
            "negative_prompt": "blurry",
            "seed": 9
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let mut jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    let dir = jobs.find_map(Result::ok).expect("one bundle").path();
    let side: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("final_00.json")).unwrap()).unwrap();
    assert_eq!(side["sampler"], "dpm++2m");
    assert_eq!(side["scheduler"], "karras");
    assert_eq!(side["cfg_scale"], 12.0);
    assert_eq!(side["negative_prompt"], "blurry");
    assert_eq!(side["seed"], 9);
    std::fs::remove_dir_all(&data_dir).ok();
}

/// The VAE tiling policy is validated with one named 400 (never a clamp) and
/// the EFFECTIVE policy is recorded as a bundle sidecar annotation.
#[tokio::test]
async fn vae_tiling_is_validated_and_recorded() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-img-tiling-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let app = app_with(
        catalog_with(&[sd_entry("comfy:f.safetensors")]),
        Some(data_dir.clone()),
    )
    .await;
    for (vae_tiling, needle) in [
        (json!({"tile": "bogus"}), "vae_tiling.tile"),
        (json!({"tile": "24x32"}), "tile width 24"),
        (json!({"tile": "32x32", "overlap": 0.75}), "overlap 0.75"),
    ] {
        let (status, body) = images(
            &app,
            json!({"prompt": "hi", "size": "16x16", "vae_tiling": vae_tiling}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "invalid_vae_tiling", "{body}");
        assert!(
            body["error"]["message"].as_str().unwrap().contains(needle),
            "{body}"
        );
    }
    // A valid non-default policy is refused by the stub (it cannot tile),
    // never silently rendered untiled.
    let (status, body) = images(
        &app,
        json!({
            "prompt": "hi",
            "size": "16x16",
            "vae_tiling": {"tile": "64x128", "overlap": 0.25}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert_eq!(body["error"]["code"], "conditioning_unsupported", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("vae_tiling"),
        "{body}"
    );
    // Omitting the policy renders and records the effective (vendor default)
    // policy, so the bundle is reproducible from its inputs.
    let (status, body) = images(&app, json!({"prompt": "hi", "size": "16x16"})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let mut jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    let dir = jobs.find_map(Result::ok).expect("one bundle").path();
    let side: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("final_00.json")).unwrap()).unwrap();
    let recorded = side["annotations"]
        .as_array()
        .expect("annotations array")
        .iter()
        .find(|a| a["name"] == "vae_tiling")
        .expect("vae_tiling annotation");
    assert_eq!(
        recorded["value"],
        json!({"enabled": true, "tile": "32x32", "overlap": 0.5})
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

/// One `LoRA` catalog entry (registry-scan shape; `path` mirrors the
/// absolute weight-file path a real scan produces).
fn lora_entry(id: &str, path: &str) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        kind: ModelKind::Lora,
        capabilities: ModelCapabilities::for_kind(ModelKind::Lora),
        modalities: vec!["image".to_owned()],
        category: "loras".to_owned(),
        path: path.to_owned(),
        ..sd_entry(id)
    }
}

/// An unknown `LoRA` slug — or a known non-`LoRA` slug — is a 400 naming the
/// offender (resolution is alias-or-slug over `ModelKind::Lora` only).
#[tokio::test]
async fn unknown_lora_slug_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let mut catalog = catalog_with(&[sd_entry("comfy:f.safetensors")]);
    catalog.data.push(lora_entry(
        "comfy:loras/detail.safetensors",
        "/models/loras/detail.safetensors",
    ));
    let app = app_with(catalog, None).await;
    for slug in ["comfy:loras/missing.safetensors", "comfy:f.safetensors"] {
        let (status, body) = images(&app, json!({"prompt": "hi", "loras": [{"slug": slug}]})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "slug {slug}: {body}");
        assert_eq!(body["error"]["code"], "unknown_lora", "slug {slug}: {body}");
    }
}

/// A mismatch-marked `LoRA` sidecar refuses with named 409 `checksum_mismatch`;
/// an unknown-identity verdict keeps the declared 412.
#[tokio::test]
async fn lora_checksum_mismatch_is_409_and_unknown_provenance_is_412() {
    let _slot = SLOT_LOCK.lock().await;
    let path = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-lora-mismatch-{}.safetensors",
            ulid::Ulid::new()
        ));
    std::fs::write(&path, b"weights").expect("write lora weights");
    let sidecar = format!("{}.sha256.json", path.display());
    std::fs::write(
        &sidecar,
        serde_json::json!({
            "sha256": "0".repeat(64),
            "origin": "source",
            "checksum_state": "mismatch",
        })
        .to_string(),
    )
    .expect("write mismatch sidecar");

    let mismatch_slug = "comfy:loras/mismatch.safetensors";
    let unknown_slug = "comfy:loras/unknown.safetensors";
    let mut unknown = lora_entry(unknown_slug, "/models/loras/unknown.safetensors");
    let registry_entry = honkbox_registry::CatalogEntry {
        slug: unknown_slug.to_owned(),
        kind: honkbox_registry::ModelKind::Lora,
        category: "loras".to_owned(),
        path: std::path::PathBuf::from("/models/loras/unknown.safetensors"),
        bytes: 1,
        metadata: None,
        detection: None,
        components: Vec::new(),
    };
    let record = routes::provenance::record_for(&registry_entry);
    unknown.provenance = Some(routes::provenance::build_provenance(
        &registry_entry,
        &record,
        false,
        None,
    ));

    let path_text = path.to_string_lossy().into_owned();
    let catalog = catalog_with(&[
        sd_entry("comfy:f.safetensors"),
        lora_entry(mismatch_slug, &path_text),
        unknown,
    ]);
    let app = app_with(catalog, None).await;

    let (status, body) = images(
        &app,
        json!({"prompt": "hi", "loras": [{"slug": mismatch_slug}]}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["code"], "checksum_mismatch", "{body}");

    let (status, body) = images(
        &app,
        json!({"prompt": "hi", "loras": [{"slug": unknown_slug}]}),
    )
    .await;
    assert_eq!(status, StatusCode::PRECONDITION_FAILED, "{body}");
    assert_eq!(body["error"]["code"], "model_provenance_unknown", "{body}");

    std::fs::remove_file(&path).ok();
    std::fs::remove_file(&sidecar).ok();
}

/// One standalone-VAE catalog entry (registry-scan shape).
fn vae_entry(id: &str) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        kind: ModelKind::Vae,
        capabilities: ModelCapabilities::for_kind(ModelKind::Vae),
        category: "vae".to_owned(),
        ..sd_entry(id)
    }
}

/// sd-cpp-tagged double: records the split-component paths the real engine
/// would consume, strips them, then renders stub pixels (the double proves
/// HTTP plumbing, not vendor sampling).
struct FakeSdCpp {
    #[allow(clippy::type_complexity)]
    seen: Arc<Mutex<Vec<(Option<PathBuf>, Option<PathBuf>)>>>,
}

impl honkbox_sd_core::SdPipeline for FakeSdCpp {
    fn generate(
        &self,
        req: &honkbox_sd_core::Txt2ImgRequest,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<honkbox_sd_core::GeneratedImage, honkbox_sd_core::SdError> {
        self.seen
            .lock()
            .expect("seen")
            .push((req.vae.clone(), req.clip.clone()));
        let mut stripped = req.clone();
        stripped.vae = None;
        stripped.clip = None;
        honkbox_sd_core::SdPipeline::generate(&honkbox_sd_core::StubPipeline, &stripped, cancel)
    }

    fn backend_id(&self) -> &'static str {
        honkbox_sd_core::SD_CPP_BACKEND_ID
    }
}

/// Unknown `vae`/`clip` slugs are a 404 naming the slug — before any engine
/// admission. Resolution is kind-agnostic (the CLI rule): a known SD slug
/// resolves as a `clip` file.
#[tokio::test]
async fn unknown_vae_or_clip_slug_is_404() {
    let _slot = SLOT_LOCK.lock().await;
    let catalog = catalog_with(&[
        sd_entry("comfy:f.safetensors"),
        vae_entry("comfy:vae/vae.safetensors"),
    ]);
    let app = app_with(catalog, None).await;
    for (field, slug, code) in [
        ("vae", "comfy:vae/missing.safetensors", "unknown_vae"),
        ("clip", "comfy:clip/missing.safetensors", "unknown_clip"),
    ] {
        let mut request = json!({"prompt": "hi"});
        request[field] = json!(slug);
        let (status, body) = images(&app, request).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{field} {slug}: {body}");
        assert_eq!(body["error"]["code"], code, "{field} {slug}: {body}");
    }
    // Whitespace-only is omitted: renders like today on the stub backend.
    let (status, _) = images(&app, json!({"prompt": "hi", "vae": "  "})).await;
    assert_eq!(status, StatusCode::OK);
}

/// Valid `vae`/`clip` slugs on the stub backend are a 501 naming the
/// feature — the stub has no split-component branch, so the request is
/// refused rather than rendered without its files.
#[tokio::test]
async fn vae_clip_on_stub_is_501() {
    let _slot = SLOT_LOCK.lock().await;
    let catalog = catalog_with(&[
        sd_entry("comfy:f.safetensors"),
        vae_entry("comfy:vae/vae.safetensors"),
    ]);
    let (status, body) = images(
        &app_with(catalog, None).await,
        json!({
            "prompt": "hi",
            "vae": "comfy:vae/vae.safetensors",
            "clip": "comfy:f.safetensors",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert_eq!(body["error"]["code"], "vae_clip_unsupported", "{body}");
}

/// The sd-cpp-tagged pipeline receives the resolved split-component paths
/// (HTTP plumbing proof); the stub-tagged one never gets that far.
#[tokio::test]
async fn vae_clip_paths_reach_sd_cpp_tagged_pipeline() {
    let _slot = SLOT_LOCK.lock().await;
    let catalog = catalog_with(&[
        sd_entry("comfy:f.safetensors"),
        vae_entry("comfy:vae/vae.safetensors"),
    ]);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let app = app_with_sd(
        catalog,
        None,
        Arc::new(FakeSdCpp {
            seen: Arc::clone(&seen),
        }),
    )
    .await;
    let (status, _) = images(
        &app,
        json!({
            "prompt": "hi",
            "vae": "comfy:vae/vae.safetensors",
            "clip": "comfy:f.safetensors",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let seen = seen.lock().expect("seen");
    assert_eq!(
        seen.as_slice(),
        [(
            Some(PathBuf::from("/models/comfy:vae/vae.safetensors")),
            Some(PathBuf::from("/models/comfy:f.safetensors")),
        )]
    );
}
/// More than two adapters per request is a documented 400 (`too_many_loras`).
#[tokio::test]
async fn too_many_loras_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let catalog = catalog_with(&[
        sd_entry("comfy:f.safetensors"),
        lora_entry("comfy:loras/a.safetensors", "/models/loras/a.safetensors"),
        lora_entry("comfy:loras/b.safetensors", "/models/loras/b.safetensors"),
    ]);
    let (status, body) = images(
        &app_with(catalog, None).await,
        json!({"prompt": "hi", "loras": [
            {"slug": "comfy:loras/a.safetensors"},
            {"slug": "comfy:loras/b.safetensors"},
            {"slug": "comfy:loras/c.safetensors"}
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "too_many_loras", "{body}");
}

/// A `LoRA` strength outside `[-2.0, 2.0]` (or non-finite) is a 400, never a
/// silent clamp — the same reject-not-clamp policy as `cfg_scale`.
#[tokio::test]
async fn lora_strength_out_of_range_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let catalog = catalog_with(&[
        sd_entry("comfy:f.safetensors"),
        lora_entry("comfy:loras/a.safetensors", "/models/loras/a.safetensors"),
    ]);
    let app = app_with(catalog, None).await;
    for strength in [5.0_f64, -3.0] {
        let (status, body) = images(
            &app,
            json!({"prompt": "hi", "loras": [
                {"slug": "comfy:loras/a.safetensors", "strength": strength}
            ]}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "strength {strength}: {body}"
        );
        assert_eq!(body["error"]["code"], "invalid_lora_strength", "{body}");
    }
}

/// Adapters spanning more than one directory are a 400: the vendor applies
/// a single `LoRA` dir per model config, so honoring both is impossible.
#[tokio::test]
async fn mixed_lora_dirs_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let catalog = catalog_with(&[
        sd_entry("comfy:f.safetensors"),
        lora_entry(
            "comfy:loras/a.safetensors",
            "/roots/one/loras/a.safetensors",
        ),
        lora_entry(
            "comfy:loras/b.safetensors",
            "/roots/two/loras/b.safetensors",
        ),
    ]);
    let (status, body) = images(
        &app_with(catalog, None).await,
        json!({"prompt": "hi", "loras": [
            {"slug": "comfy:loras/a.safetensors"},
            {"slug": "comfy:loras/b.safetensors"}
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "mixed_lora_dirs", "{body}");
}

/// A valid `LoRA` request renders (conditioning-tolerant double) with the
/// license warning recorded (no curated manifest row ⇒ all-rights-reserved
/// note), and the bundle sidecar records the resolved slug + strength.
#[tokio::test]
async fn loras_warn_and_record() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-img-lora-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let catalog = catalog_with(&[
        sd_entry("comfy:f.safetensors"),
        lora_entry(
            "comfy:loras/detail.safetensors",
            "/models/loras/detail.safetensors",
        ),
    ]);
    let (status, body) = images(
        &app_with_sd(
            catalog,
            Some(data_dir.clone()),
            Arc::new(ConditioningTolerantSd),
        )
        .await,
        json!({"prompt": "hi", "loras": [
            {"slug": "comfy:loras/detail.safetensors", "strength": 0.8}
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let warnings = body["warnings"].as_array().expect("warnings array");
    assert_eq!(warnings.len(), 1, "{body}");
    assert!(
        warnings[0]
            .as_str()
            .is_some_and(|w| w.contains("no license recorded")
                && w.contains("comfy:loras/detail.safetensors")),
        "{body}"
    );
    let jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    for dir in jobs.filter_map(Result::ok) {
        let sidecar: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("final_00.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            sidecar["loras"][0]["slug"],
            "comfy:loras/detail.safetensors"
        );
        // f32 strengths widen to f64 in the sidecar JSON: compare with a
        // tolerance, not equality.
        assert!((sidecar["loras"][0]["strength"].as_f64().unwrap() - 0.8).abs() < 1e-6);
    }
    std::fs::remove_dir_all(&data_dir).ok();
}

/// Without `loras` the `warnings` key is omitted entirely (skip-if-none),
/// keeping the response byte-compatible with pre-`LoRA` consumers.
#[tokio::test]
async fn warnings_absent_without_loras() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.get("warnings").is_none(), "{body}");
}

/// An unknown recipe name is an explicit 400 (`unknown_recipe`) naming it
/// and listing every accepted value, never a silent substitution.
#[tokio::test]
async fn unknown_recipe_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi", "recipe": "dreamweaver"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "unknown_recipe", "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("dreamweaver"), "{message}");
    assert!(message.contains("sdxl"), "lists accepted: {message}");
    assert!(
        message.contains("flux-schnell"),
        "lists accepted: {message}"
    );
}

/// A named recipe resolves to its curated bundle: the sdxl recipe renders
/// and the sidecar records the recipe name plus the exact values it
/// supplied (dpm++2m/karras, CFG 7.0, 25 steps).
#[tokio::test]
async fn recipe_resolves_and_records() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-img-recipe-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let (status, body) = images(
        &app_with(
            catalog_with(&[sd_entry("comfy:f.safetensors")]),
            Some(data_dir.clone()),
        )
        .await,
        json!({"prompt": "curated", "size": "8x8", "recipe": "sdxl"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let mut jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    let dir = jobs.next().expect("one bundle").unwrap().path();
    let side: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("final_00.json")).unwrap()).unwrap();
    assert_eq!(side["recipe"], "sdxl", "{side}");
    assert_eq!(side["sampler"], "dpm++2m", "{side}");
    assert_eq!(side["scheduler"], "karras", "{side}");
    assert_eq!(side["cfg_scale"], 7.0, "{side}");
    assert_eq!(side["steps"], 25, "{side}");
    std::fs::remove_dir_all(&data_dir).ok();
}

/// Explicit per-field overrides win over the named recipe's defaults: the
/// recipe keeps filling the untouched fields (scheduler stays karras) and
/// the sidecar records the recipe name alongside the values that ran.
#[tokio::test]
async fn recipe_fields_overridden_by_explicit_request() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-img-override-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let (status, body) = images(
        &app_with(
            catalog_with(&[sd_entry("comfy:f.safetensors")]),
            Some(data_dir.clone()),
        )
        .await,
        json!({
            "prompt": "mixed",
            "size": "8x8",
            "recipe": "sdxl",
            "sampler": "euler",
            "steps": 10,
            "cfg_scale": 30.0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let mut jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    let dir = jobs.next().expect("one bundle").unwrap().path();
    let side: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("final_00.json")).unwrap()).unwrap();
    assert_eq!(side["recipe"], "sdxl", "{side}");
    assert_eq!(side["sampler"], "euler", "{side}");
    assert_eq!(side["scheduler"], "karras", "{side}");
    assert_eq!(side["steps"], 10, "{side}");
    assert_eq!(side["cfg_scale"], 30.0, "{side}");
    std::fs::remove_dir_all(&data_dir).ok();
}

/// `steps` outside `[1, 100]` is a 400 (`invalid_steps`), never clamped —
/// the same reject-not-clamp policy as `cfg_scale`.
#[tokio::test]
async fn steps_out_of_range_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await;
    for steps in [0u32, 101] {
        let (status, body) = images(&app, json!({"prompt": "hi", "steps": steps})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "steps {steps}: {body}");
        assert_eq!(body["error"]["code"], "invalid_steps", "{body}");
    }
}

/// Hires-fix range violations are explicit 400s: scale outside `[1.0,
/// 4.0]`, denoise outside `(0, 1]`, an unparseable target, and a target
/// exceeding the shared 2048 px output cap.
#[tokio::test]
async fn hires_fix_rejections_are_400() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await;
    let cases = [
        (json!({"scale": 5.0}), "invalid_hires_scale"),
        (json!({"scale": 0.5}), "invalid_hires_scale"),
        (json!({"denoise": 1.5}), "invalid_hires_denoise"),
        (json!({"target": "bogus"}), "invalid_hires_target"),
        (json!({"target": "2049x2049"}), "invalid_hires_target"),
    ];
    for (hires_fix, code) in cases {
        let (status, body) = images(
            &app,
            json!({"prompt": "hi", "size": "1024x1024", "hires_fix": hires_fix}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{hires_fix}: {body}");
        assert_eq!(body["error"]["code"], code, "{hires_fix}: {body}");
    }
}

/// A backend that cannot apply hires/LoRA refuses them explicitly instead of
/// rendering an unconditioned image; plain requests still render.
#[tokio::test]
async fn ash_backend_refuses_unhonored_conditioning() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with_sd(
        catalog_with(&[sd_entry("comfy:f.safetensors")]),
        None,
        Arc::new(AshLikeSd),
    )
    .await;
    let cases = [
        (
            json!({"prompt": "hi", "size": "8x8", "hires_fix": {"scale": 2.0}}),
            "hires_fix",
        ),
        (
            json!({"prompt": "hi", "size": "8x8", "loras": [{"slug": "loras:x.safetensors", "strength": 0.5}]}),
            "loras",
        ),
    ];
    for (request, field) in cases {
        let (status, body) = images(&app, request.clone()).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{request}: {body}");
        assert_eq!(body["error"]["code"], "conditioning_unsupported", "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains(field)),
            "{body}"
        );
    }
    let (status, _) = images(&app, json!({"prompt": "hi", "size": "8x8"})).await;
    assert_eq!(status, StatusCode::OK);
}

/// Pipeline that refuses conditioning at its own boundary instead of at the
/// route guard; the configured backend ID is not `ash-sd`, so the route guard
/// cannot answer before this error reaches the failure conversion.
struct TypedConditioningSd(&'static str);

impl honkbox_sd_core::SdPipeline for TypedConditioningSd {
    fn generate(
        &self,
        _req: &honkbox_sd_core::Txt2ImgRequest,
        _cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<honkbox_sd_core::GeneratedImage, honkbox_sd_core::SdError> {
        Err(honkbox_sd_core::SdError::UnsupportedConditioning {
            field: self.0.to_owned(),
        })
    }

    fn backend_id(&self) -> &'static str {
        "fake-typed-conditioning"
    }
}

#[tokio::test]
async fn conditioning_unsupported_from_pipeline_maps_to_501() {
    let _slot = SLOT_LOCK.lock().await;
    for field in ["loras", "hires_fix", "init_image", "control_net"] {
        let app = app_with_sd(
            catalog_with(&[sd_entry("comfy:f.safetensors")]),
            None,
            Arc::new(TypedConditioningSd(field)),
        )
        .await;
        let request = json!({"prompt": "hi", "size": "8x8"});
        let (status, body) = images(&app, request.clone()).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{field}: {body}");
        assert_eq!(body["error"]["code"], "conditioning_unsupported", "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains(field)),
            "{body}"
        );
    }
}

/// An accepted hires-fix pass renders and lands in the bundle sidecar with
/// the target it will produce. The conditioning-tolerant double records the
/// pass while rendering stub pixels, so the returned PNG stays at the base
/// size — only the real sd-cpp backend lands at the hires target.
#[tokio::test]
async fn hires_fix_accepted_and_recorded() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-img-hires-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let app = app_with_sd(
        catalog_with(&[sd_entry("comfy:f.safetensors")]),
        Some(data_dir.clone()),
        Arc::new(ConditioningTolerantSd),
    )
    .await;
    let (status, body) = images(
        &app,
        json!({
            "prompt": "sharper",
            "size": "8x8",
            "hires_fix": {"scale": 2.0, "denoise": 0.5}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // Stub honesty: base-size output despite the recorded 2x pass.
    assert_png(&body["data"][0], 8, 8);
    let mut jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    let dir = jobs.next().expect("one bundle").unwrap().path();
    let side: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("final_00.json")).unwrap()).unwrap();
    assert_eq!(side["hires"]["upscaler"], "latent", "{side}");
    assert_eq!(side["hires"]["target"], "16x16", "{side}");
    assert!(
        (side["hires"]["scale"].as_f64().unwrap() - 2.0).abs() < 1e-6,
        "{side}"
    );
    assert!(
        (side["hires"]["denoising_strength"].as_f64().unwrap() - 0.5).abs() < 1e-6,
        "{side}"
    );

    // An explicit target wins over scale and is recorded verbatim.
    let (status, body) = images(
        &app,
        json!({
            "prompt": "sharper",
            "size": "8x8",
            "hires_fix": {"target": "16x8"}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    let mut recorded = Vec::new();
    for dir in jobs.filter_map(Result::ok) {
        let side: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("final_00.json")).unwrap(),
        )
        .unwrap();
        recorded.push(side["hires"]["target"].clone());
    }
    assert!(recorded.contains(&json!("16x8")), "{recorded:?}");
    std::fs::remove_dir_all(&data_dir).ok();
}
/// Hires upscaler slug: an unknown or wrong-kind slug is a 400
/// `unknown_upscaler`; a modeled slug on the stub backend (which cannot
/// apply it) is a 501 `upscaler_unsupported` — never a silent latent
/// render. The fake weights are an empty temp file: on the stub path the
/// file is never read.
#[tokio::test]
async fn hires_upscaler_slug_unknown_400_and_stub_501() {
    let _slot = SLOT_LOCK.lock().await;
    let weights = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-upscaler-test-{}.pth", ulid::Ulid::new()));
    std::fs::write(&weights, b"fake").unwrap();
    let mut upscaler = sd_entry("upscale:RealESRGAN_x4plus.pth");
    upscaler.kind = ModelKind::Upscaler;
    upscaler.path = weights.to_string_lossy().into_owned();
    let app = app_with(
        catalog_with(&[sd_entry("comfy:f.safetensors"), upscaler]),
        None,
    )
    .await;
    for slug in ["upscale:nope.pth", "comfy:f.safetensors"] {
        let (status, body) = images(
            &app,
            json!({"prompt": "hi", "size": "8x8", "hires_fix": {"scale": 2.0, "upscaler": slug}}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{slug}: {body}");
        assert_eq!(body["error"]["code"], "unknown_upscaler", "{body}");
    }
    let (status, body) = images(
        &app,
        json!({"prompt": "hi", "size": "8x8", "hires_fix": {"scale": 2.0, "upscaler": "upscale:RealESRGAN_x4plus.pth"}}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert_eq!(body["error"]["code"], "upscaler_unsupported", "{body}");
    std::fs::remove_file(&weights).ok();
}
/// Decode one `b64_json` entry to raw bytes (magic + length checks).
fn decode_entry(entry: &Value) -> Vec<u8> {
    let b64 = entry["b64_json"].as_str().expect("b64_json string");
    base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("valid base64")
}

/// `output_format: "jpeg"` returns bytes that decode as JPEG (magic
/// ffd8ff) instead of the PNG default.
#[tokio::test]
async fn jpeg_output_format_returns_jpeg_bytes() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi", "size": "16x16", "output_format": "jpeg"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let bytes = decode_entry(&body["data"][0]);
    assert_eq!(&bytes[..3], &[0xFF, 0xD8, 0xFF], "JPEG magic, {body}");
}

/// `output_format: "webp"` returns lossless WebP bytes
/// (`RIFF`....`WEBP`).
#[tokio::test]
async fn webp_output_format_returns_webp_bytes() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi", "size": "16x16", "output_format": "webp"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let bytes = decode_entry(&body["data"][0]);
    assert_eq!(&bytes[..4], b"RIFF", "WebP RIFF header, {body}");
    assert_eq!(&bytes[8..12], b"WEBP", "WebP format chunk, {body}");
}

/// The requested `output_format` lands in the bundle: artifact extension
/// and sidecar `format` agree with it (and the MIME mapping matches the
/// same format).
#[tokio::test]
async fn bundle_sidecar_agrees_with_output_format() {
    let _slot = SLOT_LOCK.lock().await;
    for (format, artifact, sidecar_format, mime) in [
        ("jpeg", "final_00.jpg", "jpeg", "image/jpeg"),
        ("webp", "final_00.webp", "webp", "image/webp"),
    ] {
        let data_dir = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!("honkbox-img-fmt-{}", ulid::Ulid::new()));
        std::fs::create_dir_all(&data_dir).unwrap();
        let (status, body) = images(
            &app_with(
                catalog_with(&[sd_entry("comfy:f.safetensors")]),
                Some(data_dir.clone()),
            )
            .await,
            json!({"prompt": "hi", "size": "16x16", "output_format": format}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let mut jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
        let dir = jobs.next().expect("one bundle").unwrap().path();
        assert!(jobs.next().is_none(), "single-image request: one bundle");
        let art = std::fs::read(dir.join(artifact)).expect("artifact with requested extension");
        let sidecar: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("final_00.json")).unwrap())
                .unwrap();
        assert_eq!(sidecar["format"], sidecar_format, "{sidecar}");
        assert_eq!(
            honkbox_sd_core::OutputFormat::from_name(sidecar_format)
                .unwrap()
                .mime(),
            mime
        );
        assert_eq!(art.len(), decode_entry(&body["data"][0]).len());
        let manifest: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("manifest.json")).expect("manifest.json"),
        )
        .expect("parse manifest");
        assert_eq!(manifest["schema"], "honkbox.media-manifest/1");
        let entries = manifest["artifacts"]
            .as_array()
            .expect("manifest artifacts");
        let names: Vec<&str> = entries
            .iter()
            .map(|entry| entry["name"].as_str().expect("artifact name"))
            .collect();
        if format == "jpeg" {
            assert_eq!(names, vec!["master_00.png", "final_00.jpg"], "{manifest}");
            let master = std::fs::read(dir.join("master_00.png")).expect("jpeg master png");
            assert_eq!(&master[..8], b"\x89PNG\r\n\x1a\n");
            assert_eq!(entries[0]["role"], "master");
            assert_eq!(entries[0]["lossless"], true);
            assert_eq!(entries[1]["role"], "derived_final");
            assert_eq!(entries[1]["lossless"], false);
            assert_eq!(entries[1]["derived_from"]["name"], "master_00.png");
            assert_eq!(entries[1]["derived_from"]["sha256"], entries[0]["sha256"]);
        } else {
            assert_eq!(names, vec!["final_00.webp", "final_00.webp"], "{manifest}");
            assert_eq!(entries[0]["role"], "master");
            assert_eq!(entries[0]["lossless"], true);
            assert_eq!(entries[1]["role"], "derived_final");
            assert_eq!(entries[1]["lossless"], true);
        }
        std::fs::remove_dir_all(&data_dir).ok();
    }
}

/// An unknown `output_format` is a named 400 listing the accepted values.
#[tokio::test]
async fn unknown_output_format_is_400() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await;
    for format in ["gif", "JPEG"] {
        let (status, body) = images(&app, json!({"prompt": "hi", "output_format": format})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{format:?}: {body}");
        assert_eq!(body["error"]["code"], "unsupported_output_format", "{body}");
    }
}

/// `output_compression` semantics: accepted integers in `[0, 100]` apply to
/// JPEG; non-numeric, fractional, negative, and out-of-range values are a
/// named 400 (never clamped); PNG ignores the knob.
#[tokio::test]
async fn output_compression_semantics() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await;
    // Accepted (JPEG quality endpoints + middle).
    for q in [0, 50, 100] {
        let (status, body) = images(
            &app,
            json!({"prompt": "hi", "size": "16x16", "output_format": "jpeg", "output_compression": q}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "q {q}: {body}");
        assert_eq!(&decode_entry(&body["data"][0])[..3], &[0xFF, 0xD8, 0xFF]);
    }
    // PNG (lossless) documents-and-ignores the knob.
    let (status, body) = images(
        &app,
        json!({"prompt": "hi", "size": "16x16", "output_compression": 42}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        &decode_entry(&body["data"][0])[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );
    // Rejected, never clamped.
    for bad in [
        json!("80"),      // non-numeric (string)
        json!(true),      // non-numeric (bool)
        json!(80.5),      // fractional
        json!(-1),        // negative
        json!(101),       // above the cap
        json!(1_000_000), // far above
    ] {
        let (status, body) = images(
            &app,
            json!({"prompt": "hi", "output_format": "jpeg", "output_compression": bad}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}: {body}");
        assert_eq!(
            body["error"]["code"], "invalid_output_compression",
            "{body}"
        );
    }
}

/// The default (`png`, no knob) stays byte-compatible with the pre-feature
/// behavior: PNG magic and IHDR dimensions.
#[tokio::test]
async fn default_output_format_unchanged_png() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, body) = images(
        &app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]), None).await,
        json!({"prompt": "hi", "size": "16x16"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let bytes = decode_entry(&body["data"][0]);
    assert_eq!(
        &bytes[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );
    assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), 16);
}

/// One request, N seeded variants, one bundle and one bounded contact sheet.
#[tokio::test]
async fn batch_bundle_has_every_variant_and_bounded_sheet() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-batch-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let app = app_with(
        catalog_with(&[sd_entry("comfy:f.safetensors")]),
        Some(data_dir.clone()),
    )
    .await;
    let (status, body) = images_with_delivery(
        &app,
        &json!({"prompt": "batch me", "batch": 4, "size": "32x32", "seed": 10}),
        "artifact",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["batch_failures"].is_null(), "{body}");
    let artifacts = body["artifacts"].as_array().expect("artifact descriptors");
    assert_eq!(artifacts.len(), 5, "four variants plus sheet: {body}");
    let job_id = body["job_id"].as_str().expect("one job id");
    assert!(
        artifacts
            .iter()
            .all(|artifact| artifact["job_id"] == job_id),
        "all variants share one job/lease: {body}"
    );
    let bundle = std::path::PathBuf::from(body["bundle"].as_str().expect("bundle path"));
    let mut jobs = std::fs::read_dir(data_dir.join("jobs")).expect("jobs dir");
    assert!(jobs.next().is_some(), "one bundle dir");
    assert!(jobs.next().is_none(), "one bundle for the whole batch");
    for index in 0..4 {
        let png = std::fs::read(bundle.join(format!("final_{index:02}.png"))).expect("variant png");
        assert_eq!(&png[1..4], &b"PNG"[..], "variant {index} is a PNG");
        let sidecar: Value = serde_json::from_str(
            &std::fs::read_to_string(bundle.join(format!("final_{index:02}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(sidecar["seed"], 10 + index, "variant {index} seed");
    }
    let sheet = image::load_from_memory(
        &std::fs::read(bundle.join("contact_sheet.png")).expect("sheet png"),
    )
    .expect("decode contact sheet");
    assert_eq!(
        sheet.dimensions(),
        (512, 128),
        "4 columns x 128px thumbnails"
    );
    let sheet_record: Value =
        serde_json::from_str(&std::fs::read_to_string(bundle.join("contact_sheet.json")).unwrap())
            .unwrap();
    assert_eq!(sheet_record["kind"], "contact_sheet");
    assert_eq!(sheet_record["variants"].as_array().unwrap().len(), 4);

    // PNG finals are already lossless: no duplicate master bytes are written,
    // and the manifest lists each final twice (master + derived final).
    assert!(
        !bundle.join("master_00.png").exists(),
        "PNG finals must not gain duplicate master bytes"
    );
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(bundle.join("manifest.json")).expect("manifest.json"),
    )
    .expect("parse manifest");
    assert_eq!(manifest["schema"], "honkbox.media-manifest/1");
    let entries = manifest["artifacts"]
        .as_array()
        .expect("manifest artifacts");
    let names: Vec<&str> = entries
        .iter()
        .map(|entry| entry["name"].as_str().expect("artifact name"))
        .collect();
    assert_eq!(
        names,
        vec![
            "final_00.png",
            "final_00.png",
            "final_01.png",
            "final_01.png",
            "final_02.png",
            "final_02.png",
            "final_03.png",
            "final_03.png",
            "contact_sheet.png",
        ],
        "four dual-role PNG finals plus the sheet"
    );
    assert_eq!(entries[0]["role"], "master");
    assert_eq!(entries[0]["lossless"], true);
    assert_eq!(entries[1]["role"], "derived_final");
    assert_eq!(
        entries[8]["lossless"], false,
        "a thumbnail is never lossless"
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

/// A failed variant is named and its empty sheet cell stays honest; the
/// other variants and the single bundle are unchanged.
#[tokio::test]
async fn batch_names_failed_variant_and_keeps_results() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-batch-fail-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let app = app_with_sd(
        catalog_with(&[sd_entry("comfy:f.safetensors")]),
        Some(data_dir.clone()),
        Arc::new(FailingSeedSd(43)),
    )
    .await;
    let (status, body) = images_with_delivery(
        &app,
        &json!({"prompt": "partial batch", "batch": 3, "size": "32x32", "seed": 42}),
        "artifact",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let failures = body["batch_failures"].as_array().expect("named failures");
    assert_eq!(failures.len(), 1, "{body}");
    assert_eq!(failures[0]["index"], 1);
    assert_eq!(failures[0]["seed"], 43);
    assert!(
        failures[0]["error"]
            .as_str()
            .unwrap()
            .contains("variant seed 43 failed")
    );
    assert_eq!(
        body["artifacts"].as_array().unwrap().len(),
        3,
        "two images plus sheet: {body}"
    );
    let bundle = std::path::PathBuf::from(body["bundle"].as_str().expect("bundle path"));
    assert!(bundle.join("final_00.png").exists());
    assert!(
        !bundle.join("final_01.png").exists(),
        "failed variant is not faked"
    );
    assert!(bundle.join("final_02.png").exists());
    let sheet = image::load_from_memory(
        &std::fs::read(bundle.join("contact_sheet.png")).expect("sheet png"),
    )
    .expect("decode contact sheet");
    assert_eq!(
        sheet.dimensions(),
        (384, 128),
        "3 columns x 128px thumbnails"
    );

    // JPEG slots retain masters only for successful cells; the failed slot is
    // absent from both the file set and the manifest.
    let (status, body) = images_with_delivery(
        &app,
        &json!({"prompt": "partial batch", "batch": 3, "size": "32x32", "seed": 42, "output_format": "jpeg"}),
        "artifact",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let bundle = std::path::PathBuf::from(body["bundle"].as_str().expect("jpeg bundle path"));
    assert!(bundle.join("master_00.png").exists());
    assert!(
        !bundle.join("master_01.png").exists(),
        "failed slot retains no master"
    );
    assert!(bundle.join("master_02.png").exists());
    assert!(!bundle.join("final_01.jpg").exists());
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(bundle.join("manifest.json")).expect("manifest.json"),
    )
    .expect("parse manifest");
    let names: Vec<&str> = manifest["artifacts"]
        .as_array()
        .expect("manifest artifacts")
        .iter()
        .map(|entry| entry["name"].as_str().expect("artifact name"))
        .collect();
    assert_eq!(
        names,
        vec![
            "master_00.png",
            "final_00.jpg",
            "master_02.png",
            "final_02.jpg",
            "contact_sheet.png",
        ],
        "failed slot absent from manifest: {names:?}"
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

/// The additive count is reject-not-clamp and never silently overrides `n`.
/// Rejection must also happen before any persistence: the handler validates
/// the batch, then gates the license, and only afterwards writes the job
/// bundle — so a 400 leaves neither a job record nor `<data_dir>/jobs`.
#[tokio::test]
async fn batch_count_is_bounded_and_conflicts_with_n() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-img-test-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let app = app_with(
        catalog_with(&[sd_entry("comfy:f.safetensors")]),
        Some(data_dir.clone()),
    )
    .await;
    for (request, code) in [
        (json!({"prompt": "x", "batch": 0}), "invalid_batch"),
        (json!({"prompt": "x", "batch": 17}), "invalid_batch"),
        (
            json!({"prompt": "x", "batch": 2, "n": 2}),
            "batch_conflicts_with_n",
        ),
    ] {
        let (status, body) = images(&app, request.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{request}: {body}");
        assert_eq!(body["error"]["code"], code, "{body}");
    }
    // `jobs.rs` creates `<data_dir>/jobs/{ulid}/` lazily inside the bundle
    // writer, so a reject-only session should leave no jobs directory at all.
    // An existing-but-empty dir also passes, in case a future startup path
    // pre-creates it: the invariant under pin is "no job entries on disk".
    let jobs = data_dir.join("jobs");
    if jobs.exists() {
        let entries: Vec<_> = std::fs::read_dir(&jobs)
            .expect("read jobs dir")
            .filter_map(Result::ok)
            .collect();
        assert!(
            entries.is_empty(),
            "rejected batches must not leave job records: {entries:?}"
        );
    }
    std::fs::remove_dir_all(&data_dir).ok();
}
