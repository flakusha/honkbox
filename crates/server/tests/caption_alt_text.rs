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
use std::time::{SystemTime, UNIX_EPOCH};

use caption_sidecar::{
    CAPTION_SCHEMA_VERSION, CAPTION_SIDECAR_NAME, CaptionError, CaptionRequest, Captioner,
    MAX_DESCRIPTION_CHARS, StubCaptioner, bound_description, read_caption_sidecar,
    write_caption_sidecar,
};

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

    fn describe(&self, _req: &CaptionRequest<'_>) -> Result<String, CaptionError> {
        Ok("a".repeat(MAX_DESCRIPTION_CHARS + 100))
    }
}

#[test]
fn stub_captioner_writes_and_reads_additive_sidecar_atomically() {
    let bundle = unique_temp_dir("stub");
    let req = CaptionRequest {
        image_bytes: b"fake-png-bytes",
        prompt_hint: Some("red barn at sunrise"),
    };
    let (path, written) = write_caption_sidecar(&bundle, &StubCaptioner, &req).expect("write");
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

#[test]
fn long_description_is_bounded_and_marked_truncated() {
    let bundle = unique_temp_dir("long");
    let req = CaptionRequest {
        image_bytes: b"img",
        prompt_hint: None,
    };
    let (_path, written) = write_caption_sidecar(&bundle, &LongCaptioner, &req).expect("write");
    assert!(written.truncated);
    assert_eq!(written.description.chars().count(), MAX_DESCRIPTION_CHARS);

    let _ = fs::remove_dir_all(&bundle);
}

#[test]
fn empty_image_and_empty_description_are_rejected() {
    let bundle = unique_temp_dir("empty");
    let err = write_caption_sidecar(
        &bundle,
        &StubCaptioner,
        &CaptionRequest {
            image_bytes: &[],
            prompt_hint: None,
        },
    )
    .expect_err("empty image must fail");
    assert_eq!(err, CaptionError::EmptyImage);
    assert!(read_caption_sidecar(&bundle).is_none());
    assert_eq!(
        bound_description("   \n\t  "),
        Err(CaptionError::EmptyDescription)
    );

    let _ = fs::remove_dir_all(&bundle);
}

fn test_app(data_dir: PathBuf) -> routes::AppConfig {
    use honkbox_api_types::ModelCatalog;
    use honkbox_audio_worker::{StubStt, StubTts};
    use honkbox_llm_worker::StubLlm;
    use routes::{AppConfig, AuthConfig};
    use std::sync::{Arc, RwLock};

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

#[tokio::test]
async fn post_images_caption_http_writes_sidecar_and_rejects_bad_input() {
    use base64::Engine as _;
    use honkbox_api_types::ImageCaptionResponse;
    use listener::TestServer;
    use reqwest::StatusCode;
    use std::sync::Arc;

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
