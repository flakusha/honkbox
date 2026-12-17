//! `POST /v1/jobs/location-panorama` contract tests: a prompt produces a
//! 2:1 equirect bundle (equirect + preview + manifest with a sha chain), the
//! named 400 validation gates, and the 503 without a data dir. Runs against
//! the deterministic stub SD pipeline — no model, GPU, or fixed port.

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

use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::{Duration, Instant};

use honkbox_api_types::{
    LocationPanoramaAccepted, LocationPanoramaManifest, ModelCatalog, ModelCatalogEntry,
};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use routes::{AppConfig, AuthConfig};

/// The admission ledger is process-global with one SD slot; serialize the
/// accepted-job tests so a sibling job cannot turn a 202 into a 429.
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

fn temp_data_dir(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-location-panorama-{tag}-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp data dir");
    dir
}

fn base_config(data_dir: Option<PathBuf>) -> AppConfig {
    AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: Vec::<ModelCatalogEntry>::new(),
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
        data_dir,
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    }
}

async fn post(app: &Arc<AppConfig>, body: Value) -> (StatusCode, Option<String>, Value) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.post_json("/v1/jobs/location-panorama", &body).await;
    server.shutdown().await;
    let job_id = response
        .headers
        .get("x-job-id")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    (
        response.status,
        job_id,
        response.json().unwrap_or(Value::Null),
    )
}

fn error_code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or_default()
}

/// Wait for the job bundle's manifest (written last) and return its directory.
fn wait_for_manifest(data_dir: &Path) -> PathBuf {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let mut found = None;
        if let Ok(entries) = std::fs::read_dir(data_dir.join("jobs")) {
            for entry in entries.flatten() {
                if entry.path().join("panorama.json").is_file() {
                    found = Some(entry.path());
                }
            }
        }
        if let Some(dir) = found {
            return dir;
        }
        assert!(Instant::now() < deadline, "panorama manifest never landed");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

#[tokio::test]
async fn prompt_produces_an_equirect_bundle_with_a_sha_chain() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("bundle");
    let app = Arc::new(base_config(Some(data_dir.clone())));
    let (status, job_id, body) = post(
        &app,
        json!({"prompt": "dusk alpine valley, soft cloud sky", "seed": 7, "seam_blend_px": 64}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    let accepted: LocationPanoramaAccepted = serde_json::from_value(body).expect("accepted body");
    assert_eq!(accepted.status, "queued");
    assert_eq!((accepted.width, accepted.height), (1024, 512));
    assert_eq!(accepted.projection, "equirect_seam_blend_v1");
    assert_eq!(job_id.as_deref(), Some(accepted.job_id.as_str()));

    let dir = wait_for_manifest(&data_dir);
    let manifest: LocationPanoramaManifest =
        serde_json::from_slice(&std::fs::read(dir.join("panorama.json")).expect("manifest"))
            .expect("manifest json");
    assert_eq!(manifest.method, "sd_wrap_blend");
    assert_eq!(manifest.panorama_model, "none");
    assert_eq!(manifest.projection, "equirect_seam_blend_v1");
    assert_eq!((manifest.width, manifest.height), (1024, 512));
    assert_eq!((manifest.seed, manifest.seam_blend_px), (7, 64));
    assert_eq!(manifest.backend_id, "stub");
    assert_eq!(manifest.engine_version, None);
    assert_eq!(manifest.pole_treatment, "none");

    let equirect = std::fs::read(dir.join("final_00.png")).expect("equirect png");
    let preview = std::fs::read(dir.join("panorama_preview.png")).expect("preview png");
    let equirect_image = image::load_from_memory(&equirect).expect("decode equirect");
    let preview_image = image::load_from_memory(&preview).expect("decode preview");
    assert_eq!(
        (equirect_image.width(), equirect_image.height()),
        (1024, 512)
    );
    assert_eq!((preview_image.width(), preview_image.height()), (256, 128));
    assert_eq!(manifest.equirect_sha256, sha256_hex(&equirect));
    assert_eq!(manifest.preview_sha256, sha256_hex(&preview));
    assert_eq!(
        manifest.sha_chain,
        format!(
            "sha256:{} -> sha256:{} -> sha256:{}",
            manifest.source_sha256, manifest.equirect_sha256, manifest.preview_sha256
        )
    );
    assert_eq!(manifest.source_sha256.len(), 64);
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn same_prompt_and_seed_replays_byte_identically() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("replay");
    let app = Arc::new(base_config(Some(data_dir.clone())));
    let body = json!({"prompt": "night desert under a star field"});
    let (first_status, _, first) = post(&app, body.clone()).await;
    assert_eq!(first_status, StatusCode::ACCEPTED, "{first}");
    let first_dir = wait_for_manifest(&data_dir);
    let (second_status, _, second) = post(&app, body).await;
    assert_eq!(second_status, StatusCode::ACCEPTED, "{second}");
    let deadline = Instant::now() + Duration::from_secs(5);
    let second_dir = loop {
        let dirs: Vec<PathBuf> = std::fs::read_dir(data_dir.join("jobs"))
            .expect("jobs dir")
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.join("panorama.json").is_file())
            .collect();
        if dirs.len() >= 2 {
            break dirs
                .into_iter()
                .find(|path| path != &first_dir)
                .expect("second bundle");
        }
        assert!(
            Instant::now() < deadline,
            "second panorama manifest never landed"
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    for name in ["final_00.png", "panorama_preview.png"] {
        assert_eq!(
            std::fs::read(first_dir.join(name)).expect("first artifact"),
            std::fs::read(second_dir.join(name)).expect("second artifact"),
            "{name} must be byte-identical for the same seed"
        );
    }
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn invalid_requests_are_named_400s() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("invalid");
    let app = Arc::new(base_config(Some(data_dir.clone())));
    for (body, fragment) in [
        (json!({"prompt": "   "}), "empty"),
        (json!({"prompt": "x", "steps": 0}), "steps"),
        (json!({"prompt": "x", "steps": 51}), "steps"),
        (
            json!({"prompt": "x", "seam_blend_px": 257}),
            "seam_blend_px",
        ),
        (
            json!({"prompt": "x", "model": "comfy:checkpoints/a.safetensors"}),
            "invalid location-panorama request",
        ),
    ] {
        let (status, job_id, response) = post(&app, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {response}");
        assert_eq!(error_code(&response), "invalid_panorama_request", "{body}");
        assert!(job_id.is_none(), "a rejected request registers no job");
        assert!(
            !response.to_string().contains("x-job-id"),
            "validation never touches the slot ledger"
        );
        let message = response["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains(fragment), "{body}: {message}");
    }
    // `steps: 50` and `seam_blend_px: 256` are the inclusive bounds.
    let (status, _, response) = post(
        &app,
        json!({"prompt": "harbor at dawn", "steps": 50, "seam_blend_px": 256}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{response}");
    let _ = wait_for_manifest(&data_dir);
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn no_data_dir_is_a_named_503() {
    let app = Arc::new(base_config(None));
    let (status, job_id, response) = post(&app, json!({"prompt": "misty pine ridge"})).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{response}");
    assert_eq!(error_code(&response), "panorama_storage_unavailable");
    assert!(job_id.is_none());
    assert!(
        !response.to_string().contains("x-job-id"),
        "storage refusal never touches the slot ledger"
    );
}
