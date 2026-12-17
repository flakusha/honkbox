//! Inline image cache identity (TASK-image-response-cache-identity): a
//! cached inline response replays only while the startup checkpoint's
//! verified bytes match the identity the entry was rendered under; a
//! same-path replacement misses; an unverifiable checkpoint bypasses the
//! cache with nothing inserted; the stub backend replays under the `stub`
//! identity. Salvo in-process harness (`salvo_app::router` + `TestServer`).

// `#[path]` includes pull in whole source modules; untested items and
// salvo's generated `#[handler]` futures are dead/async-free in this binary.
#![allow(
    dead_code,
    clippy::unused_async_trait_impl,
    clippy::redundant_closure_for_method_calls
)]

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

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::{Duration, SystemTime};

use honkbox_api_types::{ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use salvo::http::StatusCode;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// Serializes the process-global GPU slot across this binary's tests.
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// One SD catalog entry whose `path` is a real temp checkpoint file.
fn sd_entry(id: &str, path: &std::path::Path) -> ModelCatalogEntry {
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
        path: path.display().to_string(),
        bytes: path.metadata().map_or(1, |m| m.len()),
        metadata: None,
        components: Vec::new(),
    }
}

/// Test-local counting pipeline: counts `generate` calls through a shared
/// counter and reports a non-stub, non-`ash-sd` backend id so the verified
/// identity path is exercised (never the `"stub"` shortcut).
struct CountingSd {
    renders: Arc<AtomicUsize>,
}

impl honkbox_sd_core::SdPipeline for CountingSd {
    fn generate(
        &self,
        req: &honkbox_sd_core::Txt2ImgRequest,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<honkbox_sd_core::GeneratedImage, honkbox_sd_core::SdError> {
        self.renders.fetch_add(1, Ordering::SeqCst);
        honkbox_sd_core::SdPipeline::generate(&honkbox_sd_core::StubPipeline, req, cancel)
    }

    fn backend_id(&self) -> &'static str {
        "count-sd"
    }
}

fn unique_dir(tag: &str) -> std::path::PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-img-cache-id-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn app_config(
    catalog: ModelCatalog,
    data_dir: &std::path::Path,
    sd: Arc<dyn honkbox_sd_core::SdPipeline>,
    sd_model: Option<String>,
) -> Arc<AppConfig> {
    Arc::new(AppConfig {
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
        sd_model,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: Some(data_dir.to_path_buf()),
        artifacts: Arc::new(artifacts::Registry::new(
            Some(data_dir.to_path_buf()),
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

/// Start the production router with one catalog entry (`ckpt`) pointing at
/// `checkpoint`, a counting pipeline, and a fresh temp data dir.
async fn counting_server(
    tag: &str,
    checkpoint: &std::path::Path,
) -> (TestServer, Arc<AtomicUsize>, std::path::PathBuf) {
    let dir = unique_dir(tag);
    let renders = Arc::new(AtomicUsize::new(0));
    let cfg = app_config(
        ModelCatalog {
            object: "list".to_owned(),
            data: vec![sd_entry("ckpt", checkpoint)],
        },
        &dir,
        Arc::new(CountingSd {
            renders: Arc::clone(&renders),
        }),
        Some("ckpt".to_owned()),
    );
    let router = salvo::Router::new()
        .hoop(salvo::affix_state::inject((*cfg).clone()))
        .push(salvo_app::router(&cfg));
    let server = TestServer::start(router).await;
    (server, renders, dir)
}

async fn generate(server: &TestServer, prompt: &str) -> (StatusCode, Value) {
    let response = server
        .post_json(
            "/v1/images/generations",
            &json!({"prompt": prompt, "size": "64x64", "n": 1}),
        )
        .await;
    let status = response.status;
    let body: Value = response.json().expect("json body");
    (status, body)
}

fn write_checkpoint(path: &std::path::Path, byte: u8, mtime: SystemTime) {
    std::fs::write(path, vec![byte; 64]).expect("write checkpoint");
    std::fs::File::open(path)
        .expect("open checkpoint")
        .set_modified(mtime)
        .expect("set mtime");
}

/// Acceptance 1: the same inline request twice replays the first response.
#[tokio::test]
async fn same_inline_request_replays_without_rerendering() {
    let _slot = SLOT_LOCK.lock().await;
    let dir = unique_dir("replay");
    let ckpt = dir.join("ckpt.safetensors");
    write_checkpoint(
        &ckpt,
        1,
        SystemTime::UNIX_EPOCH + Duration::from_secs(1_000),
    );
    let (server, renders, scratch) = counting_server("replay", &ckpt).await;
    let (status, first) = generate(&server, "sunset").await;
    assert_eq!(status, StatusCode::OK);
    let (status, second) = generate(&server, "sunset").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(first, second, "cache hit replays the first response");
    assert_eq!(renders.load(Ordering::SeqCst), 1, "no second render");
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(scratch);
    let _ = std::fs::remove_dir_all(dir);
}

/// Acceptance 2: a same-length replacement at one path misses, renders
/// fresh, and the new entry replays under the new identity.
#[tokio::test]
async fn same_length_replacement_misses_and_reinserts() {
    let _slot = SLOT_LOCK.lock().await;
    let dir = unique_dir("replace");
    let ckpt = dir.join("ckpt.safetensors");
    let base = SystemTime::UNIX_EPOCH + Duration::from_secs(2_000);
    write_checkpoint(&ckpt, 1, base);
    let (server, renders, scratch) = counting_server("replace", &ckpt).await;
    let (_, _) = generate(&server, "forest").await;
    assert_eq!(renders.load(Ordering::SeqCst), 1);
    // Same length (64 bytes), different bytes, a clearly later mtime: the
    // stamp changes, the verified digest changes, the identity key changes.
    write_checkpoint(&ckpt, 2, base + Duration::from_secs(60));
    let (_, replaced) = generate(&server, "forest").await;
    assert_eq!(renders.load(Ordering::SeqCst), 2, "replacement must miss");
    let (_, replay) = generate(&server, "forest").await;
    assert_eq!(
        replay, replaced,
        "the new entry replays under the new identity"
    );
    assert_eq!(renders.load(Ordering::SeqCst), 2);
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(scratch);
    let _ = std::fs::remove_dir_all(dir);
}

/// Acceptance 2, the hard case: a same-path replacement that keeps length
/// and mtime (a `cp -p`/`rsync -a` copy renamed over the checkpoint) still
/// misses — the memo keys on inode and ctime, not on the stamp alone.
#[cfg(unix)]
#[tokio::test]
async fn same_stamp_replacement_misses() {
    let _slot = SLOT_LOCK.lock().await;
    let dir = unique_dir("same-stamp");
    let ckpt = dir.join("ckpt.safetensors");
    let mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(4_000);
    write_checkpoint(&ckpt, 1, mtime);
    let (server, renders, scratch) = counting_server("same-stamp", &ckpt).await;
    let (_, _) = generate(&server, "harbor").await;
    assert_eq!(renders.load(Ordering::SeqCst), 1);
    // Different bytes, same length, the very same mtime, landing on a
    // fresh inode the way a preserving copy does.
    let staged = dir.join("staged.safetensors");
    write_checkpoint(&staged, 2, mtime);
    std::fs::rename(&staged, &ckpt).expect("rename replacement over the checkpoint");
    let (status, second) = generate(&server, "harbor").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        renders.load(Ordering::SeqCst),
        2,
        "a same-stamp replacement must miss"
    );
    let (_, replay) = generate(&server, "harbor").await;
    assert_eq!(
        replay, second,
        "the new entry replays under the new identity"
    );
    assert_eq!(renders.load(Ordering::SeqCst), 2);
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(scratch);
    let _ = std::fs::remove_dir_all(dir);
}

/// Acceptance 3: an unverifiable checkpoint (no file behind the entry)
/// renders fresh every time and inserts nothing.
#[tokio::test]
async fn unverifiable_checkpoint_renders_fresh_and_inserts_nothing() {
    let _slot = SLOT_LOCK.lock().await;
    let dir = unique_dir("unverif");
    let ckpt = dir.join("missing.safetensors");
    let (server, renders, scratch) = counting_server("unverif", &ckpt).await;
    for expected in 1..=3 {
        let (status, _) = generate(&server, "void").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            renders.load(Ordering::SeqCst),
            expected,
            "every request renders fresh"
        );
    }
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(scratch);
    let _ = std::fs::remove_dir_all(dir);
}

/// Acceptance 4: the stub backend replays under the `stub` identity (no
/// file read even though the entry path resolves).
#[tokio::test]
async fn stub_backend_replays_under_the_stub_identity() {
    let _slot = SLOT_LOCK.lock().await;
    let dir = unique_dir("stub");
    let ckpt = dir.join("stub-ckpt.bin");
    write_checkpoint(&ckpt, 3, SystemTime::UNIX_EPOCH + Duration::from_mins(50));
    let dir2 = unique_dir("stub-data");
    let cfg = app_config(
        ModelCatalog {
            object: "list".to_owned(),
            data: vec![sd_entry("ckpt", &ckpt)],
        },
        &dir2,
        Arc::new(honkbox_sd_core::StubPipeline),
        Some("ckpt".to_owned()),
    );
    let router = salvo::Router::new()
        .hoop(salvo::affix_state::inject((*cfg).clone()))
        .push(salvo_app::router(&cfg));
    let server = TestServer::start(router).await;
    let (status, first) = generate(&server, "stubbed").await;
    assert_eq!(status, StatusCode::OK);
    let (status, second) = generate(&server, "stubbed").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(first, second, "stub identity replays without a file read");
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(dir);
    let _ = std::fs::remove_dir_all(dir2);
}
