//! Unknown required identity must miss the inline image cache (D3): a missing
//! model/tokenizer/LoRA digest bypasses lookup AND insert; fully identified
//! requests still replay. Salvo in-process harness (`salvo_app::router` +
//! `TestServer`), counting pipeline, temp files only — no GPU or downloads.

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

/// Serializes the process-global GPU slot and tokenizer env override.
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

fn unique_dir(tag: &str) -> std::path::PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-unknown-id-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn entry(id: &str, kind: ModelKind, path: &std::path::Path) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        id: id.to_owned(),
        slug: id.to_owned(),
        kind,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["image".to_owned()],
        capabilities: ModelCapabilities::for_kind(kind),
        category: "root".to_owned(),
        path: path.display().to_string(),
        bytes: path.metadata().map_or(1, |m| m.len()),
        metadata: None,
        components: Vec::new(),
    }
}

/// Counting pipeline with a non-stub backend id: the verified checkpoint path
/// is exercised without a real SD engine.
struct CountingSd {
    renders: Arc<AtomicUsize>,
    backend_id: &'static str,
}

impl honkbox_sd_core::SdPipeline for CountingSd {
    fn generate(
        &self,
        req: &honkbox_sd_core::Txt2ImgRequest,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<honkbox_sd_core::GeneratedImage, honkbox_sd_core::SdError> {
        self.renders.fetch_add(1, Ordering::SeqCst);
        // Render through StubPipeline for deterministic pixels, but strip LoRA
        // refs: StubPipeline (correctly) refuses unsupported conditioning, while
        // this test double models a non-stub backend that applies LoRAs. The route
        // has already resolved/digested LoRAs for cache identity before this call.
        let mut owned = req.clone();
        owned.loras = None;
        honkbox_sd_core::SdPipeline::generate(&honkbox_sd_core::StubPipeline, &owned, cancel)
    }

    fn backend_id(&self) -> &'static str {
        self.backend_id
    }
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

async fn server(
    tag: &str,
    catalog: ModelCatalog,
    backend_id: &'static str,
) -> (TestServer, Arc<AtomicUsize>, std::path::PathBuf) {
    let dir = unique_dir(tag);
    let renders = Arc::new(AtomicUsize::new(0));
    let cfg = app_config(
        catalog,
        &dir,
        Arc::new(CountingSd {
            renders: Arc::clone(&renders),
            backend_id,
        }),
        Some("ckpt".to_owned()),
    );
    let router = salvo::Router::new()
        .hoop(salvo::affix_state::inject((*cfg).clone()))
        .push(salvo_app::router(&cfg));
    (TestServer::start(router).await, renders, dir)
}

async fn generate(server: &TestServer, prompt: &str, loras: Option<Value>) -> (StatusCode, Value) {
    let mut body = json!({"prompt": prompt, "size": "64x64", "n": 1});
    if let Some(loras) = loras {
        body["loras"] = loras;
    }
    let response = server.post_json("/v1/images/generations", &body).await;
    let status = response.status;
    let body: Value = response.json().expect("json body");
    (status, body)
}

fn write_asset(path: &std::path::Path, byte: u8, mtime: SystemTime) {
    std::fs::write(path, vec![byte; 64]).expect("write asset");
    std::fs::File::open(path)
        .expect("open asset")
        .set_modified(mtime)
        .expect("set mtime");
}

/// Missing checkpoint digest: every request renders fresh, nothing inserted.
#[tokio::test]
async fn missing_model_digest_bypasses_lookup_and_insert() {
    let _slot = SLOT_LOCK.lock().await;
    let dir = unique_dir("no-model");
    let ckpt = dir.join("missing.safetensors");
    let (server, renders, scratch) = server(
        "no-model",
        ModelCatalog {
            object: "list".to_owned(),
            data: vec![entry("ckpt", ModelKind::Sd, &ckpt)],
        },
        "count-sd",
    )
    .await;
    for expected in 1..=3 {
        let (status, _) = generate(&server, "void", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(renders.load(Ordering::SeqCst), expected);
    }
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(scratch);
    let _ = std::fs::remove_dir_all(dir);
}

/// ash tokenizer assets absent → miss; present → normal replay.
#[tokio::test]
async fn missing_tokenizer_digest_bypasses_then_identified_replays() {
    // The route reads HONKBOX_ASH_CLIP_VOCAB_DIR from the process environment;
    // edition-2024 set_var is unsafe, so re-exec this test in a child that
    // receives the variable instead of mutating the parent process.
    const DIR_ENV: &str = "HONKBOX_CACHE_TEST_TOKENIZER_DIR";
    let dir = if let Some(dir) = std::env::var_os(DIR_ENV) {
        std::path::PathBuf::from(dir)
    } else {
        let dir = unique_dir("tokenizer");
        let status = std::process::Command::new(std::env::current_exe().expect("test exe"))
            .arg("--exact")
            .arg("missing_tokenizer_digest_bypasses_then_identified_replays")
            .env(DIR_ENV, &dir)
            .env("HONKBOX_ASH_CLIP_VOCAB_DIR", dir.join("vocab"))
            .status()
            .expect("spawn tokenizer child");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(status.success(), "tokenizer child test failed");
        return;
    };
    let _slot = SLOT_LOCK.lock().await;
    let ckpt = dir.join("ckpt.safetensors");
    write_asset(
        &ckpt,
        1,
        SystemTime::UNIX_EPOCH + Duration::from_secs(1_000),
    );
    let vocab_dir = dir.join("vocab");
    std::fs::create_dir_all(&vocab_dir).expect("create vocab dir");
    // The vocab dir comes from the child-process environment set by the parent.
    let (server, renders, scratch) = server(
        "tokenizer",
        ModelCatalog {
            object: "list".to_owned(),
            data: vec![entry("ckpt", ModelKind::Sd, &ckpt)],
        },
        "ash-sd",
    )
    .await;
    // No vocab.json/merges.txt: three distinct renders, no cached entry.
    for expected in 1..=3 {
        let (status, _) = generate(&server, "shore", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            renders.load(Ordering::SeqCst),
            expected,
            "missing tokenizer digest must miss"
        );
    }
    // Supply real tokenizer content: the first request renders, the second
    // replays byte-for-byte under the now-complete identity.
    std::fs::write(vocab_dir.join("vocab.json"), b"vocab").expect("write vocab");
    std::fs::write(vocab_dir.join("merges.txt"), b"merges").expect("write merges");
    let (_, first) = generate(&server, "shore", None).await;
    assert_eq!(renders.load(Ordering::SeqCst), 4);
    let (_, replay) = generate(&server, "shore", None).await;
    assert_eq!(replay, first, "identified request replays unchanged");
    assert_eq!(renders.load(Ordering::SeqCst), 4, "no second render");
    server.shutdown().await;
    // No process-wide env mutation to restore: the child owns its environment.
    let _ = std::fs::remove_dir_all(scratch);
    let _ = std::fs::remove_dir_all(dir);
}

/// `LoRA` adapter bytes are part of identity: same request reuses, a same-size
/// replacement misses, and a missing adapter never inserts.
#[tokio::test]
async fn lora_digest_changes_and_missing_adapter_bypass() {
    let _slot = SLOT_LOCK.lock().await;
    let dir = unique_dir("lora");
    let ckpt = dir.join("ckpt.safetensors");
    let adapter = dir.join("adapter.safetensors");
    let base = SystemTime::UNIX_EPOCH + Duration::from_secs(2_000);
    write_asset(&ckpt, 1, base);
    write_asset(&adapter, 1, base);
    let loras = Some(json!([{"slug": "adapter", "strength": 0.5}]));
    let (lora_server, renders, scratch) = server(
        "lora",
        ModelCatalog {
            object: "list".to_owned(),
            data: vec![
                entry("ckpt", ModelKind::Sd, &ckpt),
                entry("adapter", ModelKind::Lora, &adapter),
            ],
        },
        "count-sd",
    )
    .await;
    let (status, first) = generate(&lora_server, "ridge", loras.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(renders.load(Ordering::SeqCst), 1);
    let (status, replay) = generate(&lora_server, "ridge", loras.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(replay, first, "identical identified request replays");
    assert_eq!(renders.load(Ordering::SeqCst), 1);

    // Same size, different bytes and a later mtime: the adapter digest moves.
    write_asset(&adapter, 2, base + Duration::from_secs(60));
    let (status, replaced) = generate(&lora_server, "ridge", loras.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(renders.load(Ordering::SeqCst), 2, "changed LoRA must miss");
    let (_, replay2) = generate(&lora_server, "ridge", loras).await;
    assert_eq!(replay2, replaced, "new LoRA identity replays unchanged");
    assert_eq!(renders.load(Ordering::SeqCst), 2);
    lora_server.shutdown().await;
    let _ = std::fs::remove_dir_all(scratch);

    // A catalog LoRA with no file behind it renders fresh every time.
    let missing = unique_dir("no-lora");
    let absent = missing.join("absent.safetensors");
    let (server2, renders2, scratch2) = server(
        "no-lora",
        ModelCatalog {
            object: "list".to_owned(),
            data: vec![
                entry("ckpt", ModelKind::Sd, &ckpt),
                entry("adapter", ModelKind::Lora, &absent),
            ],
        },
        "count-sd",
    )
    .await;
    for expected in 1..=3 {
        let (status, _) = generate(
            &server2,
            "ridge",
            Some(json!([{"slug": "adapter", "strength": 0.5}])),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            renders2.load(Ordering::SeqCst),
            expected,
            "missing adapter digest must miss"
        );
    }
    server2.shutdown().await;
    let _ = std::fs::remove_dir_all(scratch2);
    let _ = std::fs::remove_dir_all(missing);
    let _ = std::fs::remove_dir_all(dir);
}
