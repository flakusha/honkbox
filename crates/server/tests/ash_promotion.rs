//! Ash promotion contract: CLI and HTTP selection share the one compile-
//! reachable `backends::make_sd` constructor, and the capability flag derives
//! from it. Run once with default features and once with `--features ash-sd`;
//! no test needs a GPU or a checkpoint.

#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/artifacts.rs"]
mod artifacts;
#[allow(dead_code)]
#[path = "../src/backends.rs"]
mod backends;
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code, unused_imports)] // harness uses errln via backends; outln re-export unused here
#[path = "../src/cli_out.rs"]
mod cli_out;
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
#[path = "../src/llm_attached.rs"]
mod llm_attached;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[allow(dead_code)] // this harness exercises a promotion path, not the router tree
#[path = "../src/routes.rs"]
mod routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/sd_routing.rs"]
mod sd_routing;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::RwLock;
use std::time::Duration;

use clap::Parser;
use honkbox_api_types::ModelCatalog;
use routes::AppConfig;

/// Same loud-exit seam `backends` sees in the binary; these tests never reach
/// it (stub/sd-cpp construct without loading, Ash selection is parse-only).
fn or_exit<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    result.unwrap_or_else(|e| panic!("or_exit: {e}"))
}

/// CLI and HTTP flags both use `SdBackend` as their clap value source.
#[derive(Debug, Parser)]
struct SdSelection {
    #[arg(long, value_enum)]
    backend: backends::SdBackend,
}

fn select(value: &str) -> Result<backends::SdBackend, clap::Error> {
    Ok(SdSelection::try_parse_from(["honkbox", "--backend", value])?.backend)
}

fn config() -> AppConfig {
    let catalog = ModelCatalog {
        object: "list".to_owned(),
        data: Vec::new(),
    };
    AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: routes::AuthConfig::default(),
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
        llm: Arc::new(honkbox_llm_worker::StubLlm::default()),
        stt: Arc::new(honkbox_audio_worker::StubStt),
        tts: Arc::new(honkbox_audio_worker::StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: None,
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    }
}

fn advertised_ash() -> bool {
    routes::capabilities::capabilities_document(&config())
        .features
        .experimental_ash_sd
}

#[test]
fn stub_and_sd_cpp_selection_stay_unchanged() {
    let resolve = |slug: &str| PathBuf::from("/models").join(slug);
    assert!(matches!(select("stub"), Ok(backends::SdBackend::Stub)));
    assert!(matches!(select("sd-cpp"), Ok(backends::SdBackend::SdCpp)));
    assert_eq!(
        backends::make_sd(
            backends::SdBackend::Stub,
            sd_routing::ImageFamily::Other,
            None,
            &resolve,
            None
        )
        .backend_id(),
        "stub"
    );
    assert_eq!(
        backends::make_sd(
            backends::SdBackend::SdCpp,
            sd_routing::ImageFamily::Other,
            Some("sd"),
            &resolve,
            None
        )
        .backend_id(),
        honkbox_sd_core::SD_CPP_BACKEND_ID
    );
}

/// Automatic modes resolve to sd.cpp for a non-priority family even when the
/// native backend is compiled: Ash is never constructed implicitly for it.
#[test]
fn automatic_non_priority_routes_to_sd_cpp() {
    let resolve = |slug: &str| PathBuf::from("/models").join(slug);
    assert!(matches!(
        select("automatic-non-priority"),
        Ok(backends::SdBackend::AutomaticNonPriority)
    ));
    assert!(matches!(
        select("automatic-priority"),
        Ok(backends::SdBackend::AutomaticPriority)
    ));
    for backend in [
        backends::SdBackend::AutomaticNonPriority,
        backends::SdBackend::AutomaticPriority,
    ] {
        assert_eq!(
            backends::make_sd(
                backend,
                sd_routing::ImageFamily::Other,
                Some("sd"),
                &resolve,
                None
            )
            .backend_id(),
            honkbox_sd_core::SD_CPP_BACKEND_ID
        );
    }
}

#[cfg(feature = "ash-sd")]
#[test]
fn feature_on_selects_ash_and_advertises_it() {
    const { assert!(backends::ASH_SD_COMPILED) };
    assert!(matches!(select("ash-sd"), Ok(backends::SdBackend::AshSd)));
    assert!(advertised_ash());
}

#[cfg(not(feature = "ash-sd"))]
#[test]
fn feature_off_rejects_ash_and_hides_it() {
    const { assert!(!backends::ASH_SD_COMPILED) };
    let err = select("ash-sd").expect_err("feature-off build must reject ash-sd");
    let message = err.to_string();
    assert!(message.contains("ash-sd"), "{message}");
    assert!(message.contains("invalid value"), "{message}");
    assert!(!advertised_ash());
}

#[derive(Debug, Parser)]
struct LlmSelection {
    #[arg(long, value_enum)]
    llm_backend: backends::LlmBackend,
}

#[test]
fn llm_ash_backend_parses_and_tracks_compile_feature() {
    let parsed = LlmSelection::try_parse_from(["honkbox", "--llm-backend", "ash"])
        .expect("ash must parse in both feature-on and feature-off builds");
    assert!(matches!(parsed.llm_backend, backends::LlmBackend::Ash));
    assert_eq!(backends::ASH_LLM_COMPILED, cfg!(feature = "ash-llm"));
}

#[cfg(feature = "ash-llm")]
#[test]
fn llm_ash_feature_on_constructs_pipeline_when_vulkan_present() {
    if honkbox_ash_backend::device::VulkanDevice::headless().is_err() {
        return;
    }
    let resolve = |slug: &str| PathBuf::from("/models").join(slug);
    let pipe = backends::make_llm(
        backends::LlmBackend::Ash,
        Some("llm:qwen35"),
        None,
        &resolve,
        config::CacheConfig::default(),
        None,
        honkbox_llm_worker::MoeCacheSettings::default(),
        None,
        None,
        false,
    );
    assert_eq!(pipe.backend_id(), "ash-llm");
    let err = pipe
        .logits_topk("hello", 8, 1)
        .expect_err("placeholder AshLlmPipeline must return Unsupported for logits_topk");
    assert!(
        matches!(err, honkbox_llm_worker::LlmError::Unsupported(_)),
        "expected LlmError::Unsupported, got {err:?}"
    );
}
