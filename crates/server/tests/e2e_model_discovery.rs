//! Auto-discovery e2e coverage: scan the operator's real model roots
//! through the production registry (`honkbox_registry::scan_roots` +
//! `routes::refresh_catalog`) and exercise each discovered kind once
//! through the stub backends.
//!
//! Root selection, in order:
//! 1. `HONKBOX_E2E_MODEL_ROOTS` (OS path-list separated, e.g. `:` on
//!    Unix): each entry is a models *base* dir. Per base, the managed
//!    subdirs production uses (`append_managed_roots` mapping:
//!    `models/llm/`, `models/sd/` as `ComfyUI` base, `models/stt/`,
//!    `models/tts/`, `models/ocr/`) are
//!    scanned under their kinds, and the base itself is also scanned
//!    as an LLM root and a `ComfyUI` root so flat layouts (e.g. an HF
//!    cache dir passed directly) work.
//! 2. Otherwise the production-located data dir
//!    (`config::located_data_dir`: `--data-dir` > `HONKBOX_DATA_DIR` >
//!    `$XDG_STATE_HOME/honkbox` > `~/.local/state/honkbox`) with the
//!    same managed-subdir mapping.
//!
//! No models discoverable => the discovery test SKIPS WITH WARNING
//! (prints and passes). It never fails on an empty machine and is
//! never `#[ignore]`-only, so `bun run test:server` exercises the
//! skip path deterministically. The empty-roots test pins that path
//! with an explicit empty temp dir.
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

use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, RwLock};

/// Serializes GPU-slot-reserving tests within this binary (see `chat`).
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

use routes::{AppConfig, AuthConfig};

/// Env override naming the models base dirs to scan (path-list separated).
const E2E_ROOTS_ENV: &str = "HONKBOX_E2E_MODEL_ROOTS";

/// Managed-subdir mapping per base dir (mirrors production
/// `config::append_managed_roots`: `models/llm`, `models/sd` as `ComfyUI` base,
/// `models/stt`, `models/tts`, `models/ocr`), plus the base itself as an LLM
/// and `ComfyUI` root for flat layouts. The registry scan dedupes canonical
/// paths and gates by extension per root kind, so overlap is harmless.
fn roots_for_bases(bases: &[PathBuf]) -> honkbox_registry::ModelRoots {
    let mut roots = honkbox_registry::ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    for base in bases {
        roots.llm_dirs.push(base.clone());
        roots.llm_dirs.push(base.join("models/llm"));
        roots.comfyui_dirs.push(base.clone());
        roots.comfyui_dirs.push(base.join("models/sd"));
        roots.stt_dirs.push(base.join("models/stt"));
        roots.tts_dirs.push(base.join("models/tts"));
        roots.ocr_dirs.push(base.join("models/ocr"));
    }
    roots
}

/// Roots for this run: `HONKBOX_E2E_MODEL_ROOTS` bases, else the
/// production-located data dir as the single base, else empty roots.
fn e2e_roots() -> honkbox_registry::ModelRoots {
    if let Ok(raw) = std::env::var(E2E_ROOTS_ENV) {
        let bases: Vec<PathBuf> = std::env::split_paths(&raw).collect();
        if !bases.is_empty() {
            return roots_for_bases(&bases);
        }
    }
    match config::located_data_dir(None) {
        Some(base) => roots_for_bases(std::slice::from_ref(&base)),
        None => honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
    }
}

fn test_app(
    catalog: honkbox_api_types::ModelCatalog,
    roots: honkbox_registry::ModelRoots,
) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(catalog))),
        roots,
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
        data_dir: None,
        artifacts: Arc::new(crate::artifacts::Registry::new(
            None,
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

/// First catalog row per `kind` value.
fn first_per_kind(data: &[serde_json::Value]) -> BTreeMap<String, serde_json::Value> {
    let mut out: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for row in data {
        if let Some(kind) = row["kind"].as_str() {
            out.entry(kind.to_owned()).or_insert_with(|| row.clone());
        }
    }
    out
}

/// Discover real models via the production scan and exercise each kind
/// once against stub backends. Empty discovery skips with warning.
#[tokio::test]
async fn e2e_auto_discovery_catalog_and_stub_exercise() {
    let roots = e2e_roots();
    let found = honkbox_registry::scan_roots(&roots);
    if found.is_empty() {
        eprintln!(
            "honkbox-e2e-discovery: no models discovered (llm_dirs={:?} \
             comfyui_dirs={:?} stt_dirs={:?} tts_dirs={:?} ocr_dirs={:?}) — skipping",
            roots.llm_dirs, roots.comfyui_dirs, roots.stt_dirs, roots.tts_dirs, roots.ocr_dirs,
        );
        return;
    }
    let catalog = routes::refresh_catalog(&found, None, &[]).expect("refresh_catalog");
    let app = test_app(catalog, roots);
    let server = TestServer::start(salvo_app::router(&app)).await;
    // Serialize every GPU-contending request below; the empty-discovery skip
    // path returns above, so a skip never holds the slot.
    let _slot = SLOT_LOCK.lock().await;

    let res = server.get("/v1/models").await;
    assert_eq!(res.status, StatusCode::OK, "GET /v1/models");
    let body: serde_json::Value = res.json().expect("json");
    let data = body["data"].as_array().expect("data array");
    assert!(
        !data.is_empty(),
        "discovery found models but catalog is empty"
    );
    for row in data {
        let slug = row["slug"].as_str().expect("row slug");
        assert!(
            slug.contains(':'),
            "catalog slug must be kind-prefixed: {slug}"
        );
        let kind = row["kind"].as_str().expect("row kind");
        assert!(!kind.is_empty(), "catalog kind must be non-empty: {row}");
    }

    for (kind, row) in first_per_kind(data) {
        let slug = row["slug"].as_str().expect("slug").to_owned();
        match kind.as_str() {
            "llm" | "embedding" => {
                let res = server
                    .post_json(
                        "/v1/chat/completions",
                        &json!({
                            "model": slug,
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 1,
                        }),
                    )
                    .await;
                assert_eq!(res.status, StatusCode::OK, "llm exercise {slug}");
                eprintln!("honkbox-e2e-discovery: llm {slug} exercised (stub)");
            }
            "sd" => {
                let res = server
                    .post_json(
                        "/v1/images/generations",
                        &json!({"model": slug, "prompt": "hi", "size": "8x8"}),
                    )
                    .await;
                assert_eq!(res.status, StatusCode::OK, "sd exercise {slug}");
                eprintln!("honkbox-e2e-discovery: sd {slug} exercised (stub)");
            }
            "tts" => {
                let res = server
                    .post_json("/v1/audio/speech", &json!({"model": slug, "input": "hi"}))
                    .await;
                assert_eq!(res.status, StatusCode::OK, "tts exercise {slug}");
                eprintln!("honkbox-e2e-discovery: tts {slug} exercised (stub)");
            }
            other => {
                eprintln!(
                    "honkbox-e2e-discovery: {other} {slug} catalog-only \
                     (no cheap stub exercise in this harness)"
                );
            }
        }
    }
}

/// Explicit empty roots: the skip-with-warning path, deterministically.
#[test]
fn e2e_empty_roots_skip_with_warning() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-e2e-empty-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("empty roots dir");
    let roots = roots_for_bases(std::slice::from_ref(&base));
    let found = honkbox_registry::scan_roots(&roots);
    assert!(
        found.is_empty(),
        "empty roots must discover nothing, got {}",
        found.len()
    );
    eprintln!(
        "honkbox-e2e-discovery: no models discovered under empty roots {} — skipping",
        base.display()
    );
    let _ = std::fs::remove_dir_all(&base);
}
