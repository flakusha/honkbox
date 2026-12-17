//! `TASK-determinism-profile-surface`: additive determinism profile on
//! `GET /v1/capabilities` and job/bundle records, stub vs GPU entries
//! differ, stub records `seeded`, seedless ops bundles record `contract`
//! with `seed: null`, and `bitexact` is unreachable without pinned
//! engine + driver versions.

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

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Duration;

use honkbox_api_types::{BitExactVersionPin, DeterminismProfile, ModelCatalog, ModelCatalogEntry};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use honkbox_sd_core::{
    GeneratedImage, OutputFormat, SD_CPP_BACKEND_ID, SdError, SdPipeline, Txt2ImgRequest,
};
use jobs::{BundleInputs, OpsBundleInputs, OpsInputRecord, OpsOutputRecord, determinism};
use listener::TestServer;
use routes::{AppConfig, AuthConfig};
use serde_json::Value;

#[path = "support/listener.rs"]
mod listener;

static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// Minimal fake GPU SD pipeline: reports `sd-cpp` as its backend id without
/// loading model weights, so we can compare stub vs GPU capability entries.
struct FakeGpuSd;

impl SdPipeline for FakeGpuSd {
    fn backend_id(&self) -> &'static str {
        SD_CPP_BACKEND_ID
    }

    fn generate(
        &self,
        _req: &Txt2ImgRequest,
        _cancel: &AtomicBool,
    ) -> Result<GeneratedImage, SdError> {
        Err(SdError::Backend("fake gpu backend does not execute".into()))
    }
}

fn app_with_sd(sd: Arc<dyn SdPipeline>, data_dir: Option<PathBuf>) -> Arc<AppConfig> {
    Arc::new(AppConfig {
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
        sd,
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
    })
}

async fn capabilities_for(sd: Arc<dyn SdPipeline>) -> Value {
    let _guard = SLOT_LOCK.lock().await;
    let server = TestServer::start(salvo_app::router(&app_with_sd(sd, None))).await;
    let response = server.get("/v1/capabilities").await;
    server.shutdown().await;
    assert_eq!(response.status, reqwest::StatusCode::OK);
    response.json().expect("capabilities body")
}

fn sd_entry(doc: &Value) -> &Value {
    doc["determinism"]["backends"]
        .as_array()
        .expect("backends")
        .iter()
        .find(|row| row["subsystem"].as_str() == Some("sd"))
        .expect("sd determinism entry")
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-det-profile-{tag}-{}-{}",
            std::process::id(),
            ulid::Ulid::new()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("tmp dir");
    dir
}

#[tokio::test]
async fn stub_and_gpu_capabilities_publish_differing_determinism_entries() {
    let stub_doc = capabilities_for(Arc::new(honkbox_sd_core::StubPipeline)).await;
    let gpu_doc = capabilities_for(Arc::new(FakeGpuSd)).await;

    let stub = sd_entry(&stub_doc);
    let gpu = sd_entry(&gpu_doc);

    assert_eq!(stub["backend_id"], "stub");
    assert_eq!(stub["determinism_profile"], "seeded");
    assert_eq!(stub["certified"], true);
    assert_eq!(stub["deterministic_kernels_available"], true);
    assert_eq!(stub["deterministic_kernels_slower"], false);
    assert_eq!(stub["bitexact_reachable"], false);

    assert_eq!(gpu["backend_id"], SD_CPP_BACKEND_ID);
    assert_eq!(gpu["determinism_profile"], "seeded");
    assert_eq!(gpu["certified"], false);
    assert_eq!(gpu["deterministic_kernels_available"], false);
    assert_eq!(gpu["deterministic_kernels_slower"], true);
    assert_eq!(gpu["bitexact_reachable"], false);
    assert!(gpu["pinned_versions_required_for_bitexact"]["engine_version"].is_string());
    assert!(gpu["pinned_versions_required_for_bitexact"]["driver"].is_null());

    // Stub vs GPU entries differ on certification, kernel availability, and slowdown.
    assert_ne!(stub, gpu);
    // BitExact is never default on any backend.
    for doc in [&stub_doc, &gpu_doc] {
        for entry in doc["determinism"]["backends"].as_array().expect("backends") {
            assert_ne!(entry["determinism_profile"], "bitexact");
            assert_eq!(entry["bitexact_reachable"], false);
        }
    }
}

#[tokio::test]
async fn stub_job_bundle_records_seeded_and_ops_bundle_records_contract_with_null_seed() {
    let dir = tmp_dir("bundles");
    let stub_id = ulid::Ulid::new().to_string();
    let stub_dir = dir.join("jobs").join(&stub_id);
    std::fs::create_dir_all(&stub_dir).expect("stub dir");
    let inputs = BundleInputs {
        model_slug: "comfy:checkpoints/x.safetensors".to_owned(),
        prompt: "a stone bridge".to_owned(),
        seed: 77,
        steps: 10,
        width: 16,
        height: 16,
        format: OutputFormat::Png,
        backend_id: "stub",
        model_sha256: None,
        engine_version: None,
        sampler: "euler".to_owned(),
        executed_kernel: None,
        scheduler: "normal".to_owned(),
        cfg_scale: 7.0,
        negative_prompt: None,
        loras: Vec::new(),
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: None,
        recipe: None,
        hires: None,
        annotations: Vec::new(),
        provenance: None,
    };
    jobs::write_bundle_into(&stub_dir, &inputs, &[0u8; 8], 5).expect("stub bundle");
    let stub_sidecar: Value = serde_json::from_slice(
        &std::fs::read(stub_dir.join("final_00.json")).expect("read sidecar"),
    )
    .expect("json");
    assert_eq!(stub_sidecar["determinism_profile"], "seeded");
    assert_eq!(stub_sidecar["seed"], 77);
    assert!(stub_sidecar["inputs_sha256"].is_string());

    // `GET /v1/jobs/records/{id}` surfaces the recorded profile.
    {
        let _guard = SLOT_LOCK.lock().await;
        let server = TestServer::start(salvo_app::router(&app_with_sd(
            Arc::new(honkbox_sd_core::StubPipeline),
            Some(dir.clone()),
        )))
        .await;
        let resp = server.get(&format!("/v1/jobs/records/{stub_id}")).await;
        server.shutdown().await;
        assert_eq!(resp.status, reqwest::StatusCode::OK);
        let record: Value = resp.json().expect("record");
        assert_eq!(record["determinism_profile"], "seeded");
        assert_eq!(record["seed"], 77);
    }

    // Seedless ops bundle: `determinism_profile == "contract"` and `seed: null`.
    let mut png = Vec::new();
    let img = image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 0, 0, 255]));
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("encode png");
    let ops_inputs = OpsBundleInputs {
        job_id: "job_test".to_owned(),
        request_id: "req_test".to_owned(),
        command_sha256: determinism::sha256_hex(b"resize"),
        op: "resize".to_owned(),
        format: OutputFormat::Png,
        client: None,
        inputs: vec![OpsInputRecord {
            source: "data_uri".to_owned(),
            artifact_id: None,
            sha256: determinism::sha256_hex(&png),
            color_profile: "none",
        }],
        annotations: Vec::new(),
        metadata_policy: "strip",
        icc_sha256: None,
    };
    let ops_outputs = vec![OpsOutputRecord {
        file: "op_00.png".to_owned(),
        artifact_id: determinism::sha256_hex(&png),
        sha256: determinism::sha256_hex(&png),
        bytes: u64::try_from(png.len()).unwrap_or(0),
    }];
    let ops_dir = jobs::write_ops_bundle(&dir, &ops_inputs, &ops_outputs, &[png.as_slice()], 2)
        .expect("ops bundle");
    let ops_sidecar: Value =
        serde_json::from_slice(&std::fs::read(ops_dir.join("ops.json")).expect("ops.json"))
            .expect("ops json");
    assert_eq!(ops_sidecar["determinism_profile"], "contract");
    assert!(ops_sidecar["seed"].is_null());

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn bitexact_is_unreachable_without_pinned_engine_and_driver_versions() {
    let neither = BitExactVersionPin {
        engine_version: None,
        driver: None,
    };
    let engine_only = BitExactVersionPin {
        engine_version: Some("sd-cpp-5dcfa798".to_owned()),
        driver: None,
    };
    let driver_only = BitExactVersionPin {
        engine_version: None,
        driver: Some("mesa-24.2".to_owned()),
    };
    let both = BitExactVersionPin {
        engine_version: Some("sd-cpp-5dcfa798".to_owned()),
        driver: Some("mesa-24.2".to_owned()),
    };

    assert!(!determinism::bitexact_reachable(&neither, true));
    assert!(!determinism::bitexact_reachable(&engine_only, true));
    assert!(!determinism::bitexact_reachable(&driver_only, true));
    assert!(!determinism::bitexact_reachable(&both, false));
    assert!(determinism::bitexact_reachable(&both, true));

    // Closed four-value vocabulary check.
    for (variant, wire) in [
        (DeterminismProfile::Contract, "contract"),
        (DeterminismProfile::Seeded, "seeded"),
        (DeterminismProfile::BitExact, "bitexact"),
        (DeterminismProfile::NonDeterministic, "nondeterministic"),
    ] {
        assert_eq!(variant.label(), wire);
        assert_eq!(serde_json::to_value(variant).expect("wire"), wire);
    }
}
