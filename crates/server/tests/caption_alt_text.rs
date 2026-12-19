//! Contract tests for caption/alt-text sidecar output (`TASK-caption-alt-text-sidecar`).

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
#[allow(dead_code)]
#[path = "../src/job_journal.rs"]
mod job_journal;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[path = "support/listener.rs"]
mod listener;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[allow(dead_code)]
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

use routes::caption_sidecar;

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use caption_sidecar::{
    CAPTION_SCHEMA_VERSION, CAPTION_SIDECAR_NAME, CaptionError, CaptionFuture, CaptionRequest,
    Captioner, MAX_DESCRIPTION_CHARS, StubCaptioner, bound_description, read_caption_sidecar,
    write_caption_sidecar,
};
use honkbox_llm_worker::{ChatRequest, ChatResponse, LlmError, LlmPipeline};

const BUNDLE_ID: &str = "01ARZ3NDEKTSV4RRFFQ69G5FAV";

/// Serializes VLM caption tests that take the process-global LLM GPU lease.
static VLM_GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-caption-sidecar-{label}-{}-{nanos}",
            std::process::id()
        ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct LongCaptioner;

impl Captioner for LongCaptioner {
    fn backend_id(&self) -> &'static str {
        "long-stub"
    }

    fn describe<'a>(&'a self, _req: &'a CaptionRequest<'a>) -> CaptionFuture<'a> {
        Box::pin(async { Ok("a".repeat(MAX_DESCRIPTION_CHARS + 100)) })
    }
}

#[derive(Clone, Default)]
struct FakeVisionLlm {
    seen: Arc<Mutex<Option<ChatRequest>>>,
}

impl LlmPipeline for FakeVisionLlm {
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, LlmError> {
        *self
            .seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(req.clone());
        Ok(ChatResponse {
            backend_id: "fake-vision".to_owned(),
            text: "  A red barn at sunrise.  ".to_owned(),
            millis: 4,
            ..ChatResponse::default()
        })
    }

    fn complete_stream(
        &self,
        req: &ChatRequest,
        sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        let reply = self.complete(req)?;
        sink(&reply.text);
        Ok(reply)
    }

    fn backend_id(&self) -> &'static str {
        "fake-vision"
    }
}

fn tiny_png() -> Vec<u8> {
    let image = image::DynamicImage::ImageRgba8(image::ImageBuffer::from_pixel(
        1,
        1,
        image::Rgba([255_u8, 0, 0, 255]),
    ));
    let mut cursor = std::io::Cursor::new(Vec::new());
    image
        .write_to(&mut cursor, image::ImageFormat::Png)
        .expect("encode png");
    cursor.into_inner()
}

fn empty_catalog() -> honkbox_api_types::ModelCatalog {
    honkbox_api_types::ModelCatalog {
        object: "list".to_owned(),
        data: Vec::new(),
    }
}

fn vision_catalog() -> honkbox_api_types::ModelCatalog {
    use honkbox_api_types::{
        ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind, ModelModalities,
    };

    ModelCatalog {
        object: "list".to_owned(),
        data: vec![ModelCatalogEntry {
            provenance: None,
            aliases: Vec::new(),
            modality: ModelModalities::empty(),
            id: "vision:test".to_owned(),
            slug: "vision:test".to_owned(),
            kind: ModelKind::Llm,
            owned_by: "local".to_owned(),
            context_length: None,
            max_output: None,
            thinking: false,
            tool_calling: false,
            modalities: vec!["text".to_owned(), "vision".to_owned()],
            capabilities: ModelCapabilities {
                vision: true,
                ..ModelCapabilities::for_kind(ModelKind::Llm)
            },
            category: "root".to_owned(),
            path: "/models/vision.gguf".to_owned(),
            bytes: 1,
            metadata: None,
            components: Vec::new(),
        }],
    }
}

fn test_app_with(
    data_dir: PathBuf,
    catalog: honkbox_api_types::ModelCatalog,
    llm: Arc<dyn LlmPipeline>,
    llm_model: Option<String>,
) -> routes::AppConfig {
    use honkbox_audio_worker::{StubStt, StubTts};
    use routes::{AppConfig, AuthConfig};

    AppConfig {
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
        llm,
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: Some(data_dir),
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    }
}

fn test_app(data_dir: PathBuf) -> routes::AppConfig {
    test_app_with(
        data_dir,
        empty_catalog(),
        Arc::new(honkbox_llm_worker::StubLlm::default()),
        None,
    )
}

fn write_bundle_fixture(data_dir: &std::path::Path, id: &str) {
    let dir = data_dir.join("jobs").join(id);
    fs::create_dir_all(&dir).expect("bundle dir");
    fs::write(
        dir.join("final_00.json"),
        serde_json::json!({
            "prompt": "a red barn",
            "seed": 7_u64,
            "model_slug": "comfy:checkpoints/test.safetensors",
            "inputs_sha256": "inputs-7",
        })
        .to_string(),
    )
    .expect("write bundle sidecar");
}

#[tokio::test]
async fn stub_captioner_writes_and_reads_additive_sidecar_atomically() {
    let bundle = unique_temp_dir("stub");
    let req = CaptionRequest {
        image_bytes: b"fake-png-bytes",
        prompt_hint: Some("red barn at sunrise"),
    };
    let stub = StubCaptioner;
    let (path, written) = write_caption_sidecar(&bundle, &stub, &req)
        .await
        .expect("write");
    assert_eq!(path, bundle.join(CAPTION_SIDECAR_NAME));
    assert!(!bundle.join(format!("{CAPTION_SIDECAR_NAME}.part")).exists());
    assert_eq!(written.schema_version, CAPTION_SCHEMA_VERSION);
    assert_eq!(written.backend_id, "stub-captioner");
    assert!(!written.truncated);
    assert!(written.description.contains("red barn at sunrise"));

    let loaded = read_caption_sidecar(&bundle).expect("read sidecar");
    assert_eq!(loaded, written);

    let _ = fs::remove_dir_all(&bundle);
}

#[tokio::test]
async fn long_description_is_bounded_and_marked_truncated() {
    let bundle = unique_temp_dir("long");
    let req = CaptionRequest {
        image_bytes: b"img",
        prompt_hint: None,
    };
    let (_path, written) = write_caption_sidecar(&bundle, &LongCaptioner, &req)
        .await
        .expect("write");
    assert!(written.truncated);
    assert_eq!(written.description.chars().count(), MAX_DESCRIPTION_CHARS);

    let _ = fs::remove_dir_all(&bundle);
}

#[tokio::test]
async fn empty_image_and_empty_description_are_rejected() {
    let bundle = unique_temp_dir("empty");
    let err = write_caption_sidecar(
        &bundle,
        &StubCaptioner,
        &CaptionRequest {
            image_bytes: &[],
            prompt_hint: None,
        },
    )
    .await
    .expect_err("empty image must fail");
    assert_eq!(err, CaptionError::EmptyImage);
    assert!(read_caption_sidecar(&bundle).is_none());
    assert_eq!(
        bound_description("   \n\t  "),
        Err(CaptionError::EmptyDescription)
    );

    let _ = fs::remove_dir_all(&bundle);
}

#[tokio::test]
async fn vlm_captioner_uses_vision_chat_seam_and_writes_sidecar() {
    use base64::Engine as _;
    use honkbox_api_types::ImageCaptionResponse;
    use listener::TestServer;
    use reqwest::StatusCode;

    let _guard = VLM_GATE.lock().await;
    let data_dir = unique_temp_dir("vlm");
    let llm = FakeVisionLlm::default();
    let seen = llm.seen.clone();
    let app = test_app_with(
        data_dir.clone(),
        vision_catalog(),
        Arc::new(llm),
        Some("vision:test".to_owned()),
    );
    let server = TestServer::start(salvo_app::router(&Arc::new(app))).await;

    let image = tiny_png();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&image);
    let ok = server
        .post_json(
            "/v1/images/caption",
            &serde_json::json!({
                "image_b64": b64,
                "prompt_hint": "red barn",
                "job_id": "job-caption-vlm",
            }),
        )
        .await;
    assert_eq!(ok.status, StatusCode::OK, "{}", ok.text());
    let parsed: ImageCaptionResponse = ok.json().expect("parse ImageCaptionResponse");
    assert_eq!(parsed.backend_id, "vlm-mtmd-captioner");
    assert_eq!(parsed.description, "A red barn at sunrise.");
    assert!(parsed.sidecar_written);
    assert!(!parsed.truncated);

    let sidecar = read_caption_sidecar(&data_dir.join("jobs").join("job-caption-vlm"))
        .expect("caption.json persisted");
    assert_eq!(sidecar.description, parsed.description);
    assert_eq!(sidecar.backend_id, "vlm-mtmd-captioner");

    let captured = seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
        .expect("vision chat pipeline called");
    assert_eq!(captured.model, "vision:test");
    assert_eq!(captured.messages.len(), 1);
    assert!(
        captured.messages[0]
            .content
            .contains("Context hint: red barn")
    );
    assert!(captured.messages[0].content.ends_with("<__media__>"));
    assert_eq!(captured.messages[0].images.len(), 1);
    assert_eq!(captured.messages[0].images[0].bytes, image);

    let bad = server
        .post_json(
            "/v1/images/caption",
            &serde_json::json!({
                "image_b64": base64::engine::general_purpose::STANDARD.encode(b"not-an-image"),
            }),
        )
        .await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    assert!(bad.text().contains("invalid_caption_request"));

    let _ = fs::remove_dir_all(&data_dir);
}

#[tokio::test]
async fn caption_description_is_projected_into_job_records() {
    use base64::Engine as _;
    use listener::TestServer;
    use reqwest::StatusCode;
    use serde_json::Value;

    let _guard = VLM_GATE.lock().await;
    let data_dir = unique_temp_dir("records");
    write_bundle_fixture(&data_dir, BUNDLE_ID);
    let app = test_app_with(
        data_dir.clone(),
        vision_catalog(),
        Arc::new(FakeVisionLlm::default()),
        Some("vision:test".to_owned()),
    );
    let server = TestServer::start(salvo_app::router(&Arc::new(app))).await;

    let b64 = base64::engine::general_purpose::STANDARD.encode(tiny_png());
    let ok = server
        .post_json(
            "/v1/images/caption",
            &serde_json::json!({ "image_b64": b64, "job_id": BUNDLE_ID }),
        )
        .await;
    assert_eq!(ok.status, StatusCode::OK, "{}", ok.text());

    let single = server.get(&format!("/v1/jobs/records/{BUNDLE_ID}")).await;
    assert_eq!(single.status, StatusCode::OK);
    let record: Value = single.json().expect("record json");
    assert_eq!(record["description"], "A red barn at sunrise.");

    let list = server.get("/v1/jobs/records").await;
    assert_eq!(list.status, StatusCode::OK);
    let page: Value = list.json().expect("list json");
    assert_eq!(page["data"][0]["description"], "A red barn at sunrise.");

    let _ = fs::remove_dir_all(&data_dir);
}

#[tokio::test]
async fn legacy_record_without_caption_deserializes_and_serializes_unchanged() {
    use honkbox_api_types::GenerationRecord;
    use listener::TestServer;
    use reqwest::StatusCode;
    use serde_json::Value;

    let legacy = serde_json::json!({
        "id": BUNDLE_ID,
        "prompt": "a red barn",
        "seed": 7_u64,
        "model_slug": "comfy:checkpoints/test.safetensors",
        "inputs_sha256": "inputs-7",
    });
    let record: GenerationRecord =
        serde_json::from_value(legacy.clone()).expect("legacy deserialize");
    assert_eq!(record.description, None);
    let reserialized = serde_json::to_value(&record).expect("serialize record");
    assert_eq!(reserialized, legacy);

    let data_dir = unique_temp_dir("legacy");
    write_bundle_fixture(&data_dir, BUNDLE_ID);
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app(data_dir.clone())))).await;
    let response = server.get(&format!("/v1/jobs/records/{BUNDLE_ID}")).await;
    assert_eq!(response.status, StatusCode::OK);
    let body: Value = response.json().expect("record json");
    assert!(body.get("description").is_none());

    let _ = fs::remove_dir_all(&data_dir);
}

#[tokio::test]
async fn post_images_caption_http_writes_sidecar_and_rejects_bad_input() {
    use base64::Engine as _;
    use honkbox_api_types::ImageCaptionResponse;
    use listener::TestServer;
    use reqwest::StatusCode;

    let data_dir = unique_temp_dir("http");
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app(data_dir.clone())))).await;

    let b64 = base64::engine::general_purpose::STANDARD.encode(b"fake-png-bytes");
    let ok = server
        .post_json(
            "/v1/images/caption",
            &serde_json::json!({
                "image_b64": b64,
                "prompt_hint": "lighthouse at dusk",
                "job_id": "job-caption-1",
            }),
        )
        .await;
    assert_eq!(ok.status, StatusCode::OK);
    let parsed: ImageCaptionResponse = ok.json().expect("parse ImageCaptionResponse");
    assert_eq!(parsed.job_id, "job-caption-1");
    assert_eq!(parsed.backend_id, "stub-captioner");
    assert!(parsed.sidecar_written);
    assert!(parsed.description.contains("lighthouse at dusk"));

    let sidecar = read_caption_sidecar(&data_dir.join("jobs").join("job-caption-1"))
        .expect("caption.json persisted");
    assert_eq!(sidecar.description, parsed.description);

    let bad = server
        .post_json(
            "/v1/images/caption",
            &serde_json::json!({ "image_b64": "!!!not-base64!!!" }),
        )
        .await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    assert!(bad.text().contains("invalid_caption_request"));

    let bad_id = server
        .post_json(
            "/v1/images/caption",
            &serde_json::json!({ "image_b64": b64, "job_id": "../escape" }),
        )
        .await;
    assert_eq!(bad_id.status, StatusCode::BAD_REQUEST);
    assert!(bad_id.text().contains("invalid_job_id"));

    let _ = fs::remove_dir_all(&data_dir);
}
