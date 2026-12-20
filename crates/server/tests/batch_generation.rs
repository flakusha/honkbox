//! TASK-grid-sweep-axes integration tests (`--test batch_generation`).
//!
//! Each test owns unique temp data/job roots, a local catalog, and a stub
//! `SdPipeline`. No fixed ports, real models, GPU leases, or global preset
//! caches; temp roots are removed on teardown.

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

#[path = "support/listener.rs"]
mod listener;

use std::path::PathBuf;
use std::sync::{Arc, LazyLock, RwLock};

use honkbox_api_types::{ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use image::GenericImageView;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// Serializes the process-global GPU slot across this test binary.
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let dir = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!("{prefix}-{}", ulid::Ulid::new()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn sd_entry_with_path(id: &str, path: &str) -> ModelCatalogEntry {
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
        path: path.to_owned(),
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

/// Stub pipeline failing a single seed so partial grid failure is exercised.
struct FailingSeedSd(u64);

impl honkbox_sd_core::SdPipeline for FailingSeedSd {
    fn generate(
        &self,
        req: &honkbox_sd_core::Txt2ImgRequest,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<honkbox_sd_core::GeneratedImage, honkbox_sd_core::SdError> {
        if req.seed == self.0 {
            return Err(honkbox_sd_core::SdError::Backend(format!(
                "grid cell seed {} failed",
                req.seed
            )));
        }
        honkbox_sd_core::SdPipeline::generate(&honkbox_sd_core::StubPipeline, req, cancel)
    }

    fn backend_id(&self) -> &'static str {
        "stub"
    }
}

async fn app_with_sd(
    catalog: ModelCatalog,
    data_dir: Option<PathBuf>,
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
        artifacts: Arc::new(artifacts::Registry::new(
            data_dir.clone(),
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    });
    TestServer::start(salvo_app::router(&config)).await
}

async fn post_images(server: &TestServer, body: &Value, delivery: &str) -> (StatusCode, Value) {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/images/generations"))
                .header("X-Honkbox-Delivery", delivery)
                .json(body),
        )
        .await;
    let status = response.status;
    // Framework-level DTO rejections may be plain text; keep the raw body so
    // status assertions stay useful without assuming an error envelope.
    let parsed = serde_json::from_slice(&response.body)
        .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&response.body) }));
    (status, parsed)
}

/// Extract the embedded `honkbox_generation_record` PNG text chunk JSON.
fn read_png_generation_record(png: &[u8]) -> Option<Value> {
    if png.len() < 8 || &png[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut cursor = 8usize;
    while cursor + 12 <= png.len() {
        let len = u32::from_be_bytes(png[cursor..cursor + 4].try_into().ok()?) as usize;
        let kind = &png[cursor + 4..cursor + 8];
        let data_start = cursor + 8;
        let data_end = data_start.checked_add(len)?;
        let next = data_end.checked_add(4)?;
        if next > png.len() {
            return None;
        }
        if kind == b"tEXt" || kind == b"iTXt" {
            let payload = &png[data_start..data_end];
            if let Some(rest) = payload.strip_prefix(b"honkbox_generation_record\0") {
                let json = rest.strip_prefix(b"\0\0\0\0").unwrap_or(rest);
                return serde_json::from_slice(json).ok();
            }
        }
        cursor = next;
    }
    None
}

fn write_preset_manifest(data_dir: &std::path::Path) {
    let preset_dir = data_dir.join("models/presets");
    std::fs::create_dir_all(&preset_dir).expect("create preset dir");
    let manifest = json!({
        "schema_version": 1,
        "presets": [
            {
                "id": "cinematic",
                "version": 2,
                "style_prompt": "anamorphic lighting",
                "negative_prompt": "flat"
            },
            {
                "id": "sketch",
                "version": 1,
                "style_prompt": "ink lineart",
                "negative_prompt": "photorealistic"
            }
        ]
    });
    std::fs::write(
        preset_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).expect("encode presets"),
    )
    .expect("write preset manifest");
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn grid_sweep_renders_labeled_sheet_with_canonical_cell_hashes_and_presets() {
    let _slot = SLOT_LOCK.lock().await;
    let data = TempDirGuard::new("honkbox-grid-sweep");
    write_preset_manifest(data.path());

    // Write a model file with a verified digest sidecar so model_sha256 is pinned.
    let model_path = data.path().join("model_a.safetensors");
    std::fs::write(&model_path, b"stub-model").expect("write model");
    let model_sha = "a".repeat(64);
    std::fs::write(
        format!("{}.sha256.json", model_path.display()),
        format!(r#"{{"sha256":"{model_sha}"}}"#),
    )
    .expect("write digest sidecar");

    let app = app_with_sd(
        catalog_with(&[sd_entry_with_path(
            "comfy:model_a.safetensors",
            model_path.to_str().expect("utf8 path"),
        )]),
        Some(data.path().to_path_buf()),
        Arc::new(honkbox_sd_core::StubPipeline),
    )
    .await;

    let req = json!({
        "prompt": "a red fox",
        "model": "comfy:model_a.safetensors",
        "size": "32x32",
        "seed": 100,
        "grid_axes": [
            { "axis": "steps", "values": [10, 20] },
            { "axis": "preset", "values": ["cinematic", "sketch"] }
        ]
    });

    let (status, body) = post_images(&app, &req, "artifact").await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let artifacts = body["artifacts"].as_array().expect("artifacts");
    assert_eq!(artifacts.len(), 5, "4 cells + 1 contact sheet: {body}");
    let job_id = body["job_id"].as_str().expect("job_id");
    assert!(
        artifacts.iter().all(|art| art["job_id"] == job_id),
        "all cells and sheet share one job/lease"
    );

    let bundle = PathBuf::from(body["bundle"].as_str().expect("bundle path"));
    let mut cell_hashes = Vec::new();
    for idx in 0..4usize {
        let png = std::fs::read(bundle.join(format!("final_{idx:02}.png"))).expect("cell png");
        let embedded = read_png_generation_record(&png).expect("embedded png generation record");
        let sidecar: Value = serde_json::from_str(
            &std::fs::read_to_string(bundle.join(format!("final_{idx:02}.json"))).unwrap(),
        )
        .expect("cell sidecar");
        let grid_cell = &sidecar["grid_cell"];
        assert_eq!(grid_cell["model_sha256"], model_sha);
        assert_eq!(
            embedded["grid_cell"]["cell_hash"], grid_cell["cell_hash"],
            "embedded PNG record and sidecar carry the same cell_hash"
        );
        let hash = grid_cell["cell_hash"]
            .as_str()
            .expect("cell_hash")
            .to_owned();
        assert_eq!(hash.len(), 64, "sha256 hex cell_hash");
        assert!(
            grid_cell["preset"]["sha256"]
                .as_str()
                .is_some_and(|s| s.len() == 64),
            "preset digest pinned on cell {idx}"
        );
        cell_hashes.push(hash);
    }

    // Re-running the same grid produces identical canonical cell_hashes (L0).
    let (status2, body2) = post_images(&app, &req, "artifact").await;
    assert_eq!(status2, StatusCode::OK, "{body2}");
    let bundle2 = PathBuf::from(body2["bundle"].as_str().expect("bundle2 path"));
    let sheet_sidecar2: Value =
        serde_json::from_str(&std::fs::read_to_string(bundle2.join("contact_sheet.json")).unwrap())
            .expect("sheet sidecar 2");
    let hashes2: Vec<String> = sheet_sidecar2["grid_sweep"]["cells"]
        .as_array()
        .expect("sheet cells")
        .iter()
        .map(|cell| cell["cell_hash"].as_str().expect("hash").to_owned())
        .collect();
    assert_eq!(cell_hashes, hashes2, "canonical cell hashes are idempotent");

    // Verify contact_sheet.png carries the PNG text chunk with labels and cells,
    // matching contact_sheet.json sidecar.
    let sheet_png = std::fs::read(bundle.join("contact_sheet.png")).expect("sheet png");
    let decoded = image::load_from_memory(&sheet_png).expect("decode sheet");
    assert_eq!(decoded.dimensions(), (512, 128));
    let sheet_chunk =
        read_png_generation_record(&sheet_png).expect("contact_sheet.png tEXt record");
    let sheet_sidecar: Value =
        serde_json::from_str(&std::fs::read_to_string(bundle.join("contact_sheet.json")).unwrap())
            .expect("contact_sheet.json");
    assert_eq!(sheet_chunk["grid_sweep"], sheet_sidecar["grid_sweep"]);
    assert_eq!(
        sheet_chunk["grid_sweep"]["cells"][0]["label"],
        "steps=10,preset=cinematic"
    );
    assert_eq!(
        sheet_chunk["grid_sweep"]["cells"][3]["label"],
        "steps=20,preset=sketch"
    );

    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(bundle.join("manifest.json")).expect("grid manifest"),
    )
    .expect("parse manifest");
    let artifact_names: Vec<&str> = manifest["artifacts"]
        .as_array()
        .expect("manifest artifacts")
        .iter()
        .map(|entry| entry["name"].as_str().expect("artifact name"))
        .collect();
    assert_eq!(
        artifact_names,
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
        "grid manifest names every final plus the sheet"
    );
}

#[tokio::test]
async fn grid_sweep_partial_failure_names_failed_cell_and_marks_sheet_empty() {
    let _slot = SLOT_LOCK.lock().await;
    let data = TempDirGuard::new("honkbox-grid-fail");
    let app = app_with_sd(
        catalog_with(&[sd_entry_with_path(
            "comfy:f.safetensors",
            "/models/f.safetensors",
        )]),
        Some(data.path().to_path_buf()),
        Arc::new(FailingSeedSd(202)),
    )
    .await;

    let (status, body) = post_images(
        &app,
        &json!({
            "prompt": "partial grid",
            "size": "32x32",
            "grid_axes": [
                { "axis": "seed", "values": [201, 202, 203] }
            ]
        }),
        "artifact",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let failures = body["batch_failures"].as_array().expect("batch_failures");
    assert_eq!(failures.len(), 1, "{body}");
    assert_eq!(failures[0]["index"], 1);
    assert_eq!(failures[0]["seed"], 202);
    assert_eq!(failures[0]["cell_name"], "seed=202");

    let bundle = PathBuf::from(body["bundle"].as_str().expect("bundle path"));
    assert!(bundle.join("final_00.png").exists());
    assert!(
        !bundle.join("final_01.png").exists(),
        "failed cell must not fabricate an output file"
    );
    assert!(bundle.join("final_02.png").exists());

    let sheet_sidecar: Value =
        serde_json::from_str(&std::fs::read_to_string(bundle.join("contact_sheet.json")).unwrap())
            .expect("sheet sidecar");
    let cells = sheet_sidecar["grid_sweep"]["cells"]
        .as_array()
        .expect("cells");
    assert_eq!(cells.len(), 3);
    assert_eq!(cells[0]["status"], "ok");
    assert_eq!(cells[1]["status"], "failed");
    assert_eq!(cells[1]["label"], "seed=202");
    assert!(cells[1]["artifact"].is_null());
    assert!(
        cells[1]["error"]
            .as_str()
            .unwrap()
            .contains("grid cell seed 202 failed")
    );
    assert_eq!(cells[2]["status"], "ok");

    let sheet_png = std::fs::read(bundle.join("contact_sheet.png")).expect("sheet png");
    let sheet_chunk = read_png_generation_record(&sheet_png).expect("sheet png text chunk");
    assert_eq!(sheet_chunk["grid_sweep"]["cells"][1]["status"], "failed");

    // The failed cell is absent from the batch manifest as well.
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(bundle.join("manifest.json")).expect("grid manifest"),
    )
    .expect("parse manifest");
    let artifact_names: Vec<&str> = manifest["artifacts"]
        .as_array()
        .expect("manifest artifacts")
        .iter()
        .map(|entry| entry["name"].as_str().expect("artifact name"))
        .collect();
    assert_eq!(
        artifact_names,
        vec![
            "final_00.png",
            "final_00.png",
            "final_02.png",
            "final_02.png",
            "contact_sheet.png",
        ],
        "failed cell absent from the manifest"
    );
}

#[tokio::test]
async fn grid_sweep_rejects_invalid_axes_oversized_sweeps_and_unknown_presets_before_admission() {
    let _slot = SLOT_LOCK.lock().await;
    let data = TempDirGuard::new("honkbox-grid-reject");
    let app = app_with_sd(
        catalog_with(&[sd_entry_with_path(
            "comfy:f.safetensors",
            "/models/f.safetensors",
        )]),
        Some(data.path().to_path_buf()),
        Arc::new(honkbox_sd_core::StubPipeline),
    )
    .await;

    // Raw/unsafe axis name rejected at DTO deserialization (400).
    let (status_unknown_axis, _) = post_images(
        &app,
        &json!({
            "prompt": "x",
            "grid_axes": [{ "axis": "path", "values": ["/etc/passwd"] }]
        }),
        "inline",
    )
    .await;
    assert_eq!(status_unknown_axis, StatusCode::BAD_REQUEST);

    // Oversized Cartesian product (>16 cells), conflicts, duplicate axis,
    // out-of-range cfg/steps, empty values, and unknown preset all fail with 400.
    for (req, expected_code) in [
        (
            json!({
                "prompt": "x",
                "grid_axes": [
                    { "axis": "steps", "values": [5, 10, 15, 20, 25] },
                    { "axis": "cfg", "values": [3.0, 5.0, 7.0, 9.0] }
                ]
            }),
            "grid_sweep_too_large",
        ),
        (
            json!({
                "prompt": "x",
                "batch": 2,
                "grid_axes": [{ "axis": "seed", "values": [1, 2] }]
            }),
            "grid_conflicts_with_batch",
        ),
        (
            json!({
                "prompt": "x",
                "n": 2,
                "grid_axes": [{ "axis": "seed", "values": [1, 2] }]
            }),
            "grid_conflicts_with_n",
        ),
        (
            json!({
                "prompt": "x",
                "grid_axes": [
                    { "axis": "seed", "values": [1] },
                    { "axis": "seed", "values": [2] }
                ]
            }),
            "duplicate_grid_axis",
        ),
        (
            json!({
                "prompt": "x",
                "grid_axes": [{ "axis": "seed", "values": [] }]
            }),
            "empty_grid_axis",
        ),
        (
            json!({
                "prompt": "x",
                "grid_axes": [{ "axis": "cfg", "values": [99.0] }]
            }),
            "invalid_cfg_scale",
        ),
        (
            json!({
                "prompt": "x",
                "grid_axes": [{ "axis": "preset", "values": ["does-not-exist"] }]
            }),
            "unknown_preset",
        ),
    ] {
        let (status, body) = post_images(&app, &req, "inline").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{req}: {body}");
        assert_eq!(body["error"]["code"], expected_code, "{req}: {body}");
    }
    assert!(
        !data.path().join("jobs").exists(),
        "no job bundle created for rejected sweeps"
    );
}

/// JPEG batches retain the exact lossless PNG master for every variant, link
/// each derived final to that master in a deterministic manifest, and publish
/// every manifest artifact id as the same content-addressed bytes.
#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn jpeg_batch_bundle_writes_masters_manifest_links_and_resolvable_artifacts() {
    let _slot = SLOT_LOCK.lock().await;
    let data = TempDirGuard::new("honkbox-batch-jpeg-manifest");
    let app = app_with_sd(
        catalog_with(&[sd_entry_with_path(
            "comfy:f.safetensors",
            "/models/f.safetensors",
        )]),
        Some(data.path().to_path_buf()),
        Arc::new(honkbox_sd_core::StubPipeline),
    )
    .await;
    let req = json!({
        "prompt": "manifest me",
        "model": "comfy:f.safetensors",
        "batch": 2,
        "size": "32x32",
        "seed": 7,
        "output_format": "jpeg",
        "output_compression": 81
    });
    let (status, body) = post_images(&app, &req, "artifact").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let bundle = PathBuf::from(body["bundle"].as_str().expect("bundle path"));
    let manifest_bytes = std::fs::read(bundle.join("manifest.json")).expect("manifest.json");
    let manifest: Value = serde_json::from_slice(&manifest_bytes).expect("parse manifest");
    assert_eq!(manifest["schema"], "honkbox.media-manifest/1");
    let artifacts = manifest["artifacts"]
        .as_array()
        .expect("manifest artifacts");
    assert_eq!(artifacts.len(), 5, "2 masters + 2 finals + sheet");
    for idx in 0..2 {
        let master_name = format!("master_{idx:02}.png");
        let final_name = format!("final_{idx:02}.jpg");
        let master = std::fs::read(bundle.join(&master_name)).expect("master png");
        let final_bytes = std::fs::read(bundle.join(&final_name)).expect("final jpeg");
        assert_eq!(&master[..8], b"\x89PNG\r\n\x1a\n", "{master_name}");
        assert_eq!(&final_bytes[..3], &[0xFF, 0xD8, 0xFF], "{final_name}");
        let decoded = image::load_from_memory(&master).expect("decode master");
        assert_eq!(decoded.dimensions(), (32, 32));
        assert_eq!(
            decoded.color(),
            image::ColorType::Rgba8,
            "master stays RGBA8"
        );
        let master_entry = artifacts
            .iter()
            .find(|entry| entry["name"] == master_name.as_str())
            .expect("master manifest entry");
        assert_eq!(master_entry["role"], "master");
        assert_eq!(master_entry["format"], "png");
        assert_eq!(master_entry["lossless"], true);
        assert!(master_entry["derived_from"].is_null());
        assert_eq!(
            master_entry["bytes"].as_u64(),
            Some(u64::try_from(master.len()).unwrap())
        );
        assert_eq!(
            master_entry["sha256"],
            jobs::determinism::sha256_hex(&master)
        );
        let final_entry = artifacts
            .iter()
            .find(|entry| entry["name"] == final_name.as_str())
            .expect("final manifest entry");
        assert_eq!(final_entry["role"], "derived_final");
        assert_eq!(final_entry["format"], "jpeg");
        assert_eq!(final_entry["lossless"], false);
        assert_eq!(
            final_entry["bytes"].as_u64(),
            Some(u64::try_from(final_bytes.len()).unwrap())
        );
        assert_eq!(
            final_entry["sha256"],
            jobs::determinism::sha256_hex(&final_bytes)
        );
        assert_eq!(final_entry["derived_from"]["name"], master_name.as_str());
        assert_eq!(
            final_entry["derived_from"]["sha256"],
            master_entry["sha256"]
        );
        for (entry, expected) in [
            (master_entry, master.as_slice()),
            (final_entry, final_bytes.as_slice()),
        ] {
            let id = entry["artifact_id"]
                .as_str()
                .expect("content-addressed artifact id");
            let fetched = app.get(&format!("/v1/artifacts/{id}/bytes")).await;
            assert_eq!(fetched.status, StatusCode::OK, "artifact {id}");
            assert_eq!(
                fetched.body.as_slice(),
                expected,
                "artifact {id} resolves to manifest bytes"
            );
        }
    }
    let sheet = std::fs::read(bundle.join("contact_sheet.png")).expect("sheet png");
    let sheet_entry = artifacts
        .iter()
        .find(|entry| entry["name"] == "contact_sheet.png")
        .expect("sheet manifest entry");
    assert_eq!(
        sheet_entry["bytes"].as_u64(),
        Some(u64::try_from(sheet.len()).unwrap())
    );
    assert_eq!(sheet_entry["sha256"], jobs::determinism::sha256_hex(&sheet));
    let sheet_id = sheet_entry["artifact_id"]
        .as_str()
        .expect("sheet artifact id");
    let fetched = app.get(&format!("/v1/artifacts/{sheet_id}/bytes")).await;
    assert_eq!(fetched.status, StatusCode::OK);
    assert_eq!(fetched.body, sheet);
    let encode = manifest["transforms"]
        .as_array()
        .expect("transforms")
        .iter()
        .find(|transform| transform["op"] == "encode_container")
        .expect("jpeg encode transform");
    assert_eq!(encode["params"]["format"], "jpeg");
    assert_eq!(encode["params"]["quality"], 81);
    assert_eq!(encode["params"]["lossless"], false);
    let prompt_source = manifest["sources"]
        .as_array()
        .expect("sources")
        .iter()
        .find(|source| source["kind"] == "prompt")
        .expect("prompt source");
    assert_eq!(
        prompt_source["sha256"],
        jobs::determinism::sha256_hex(b"manifest me")
    );
    let (status2, body2) = post_images(&app, &req, "artifact").await;
    assert_eq!(status2, StatusCode::OK, "{body2}");
    let bundle2 = PathBuf::from(body2["bundle"].as_str().expect("second bundle path"));
    assert_eq!(
        std::fs::read(bundle2.join("manifest.json")).expect("second manifest"),
        manifest_bytes,
        "identical batches produce byte-identical manifests"
    );
    // Ordering invariant: the policy trail is attached BEFORE the manifest's
    // atomic write, so `manifest.json` is the last file written in the bundle.
    assert!(
        bundle.join("policy-decisions.jsonl").exists(),
        "policy trail lives in the batch bundle"
    );
    assert!(bundle.join("policy-decisions.pointer.json").exists());
    let manifest_mtime = std::fs::metadata(bundle.join("manifest.json"))
        .expect("manifest metadata")
        .modified()
        .expect("manifest mtime");
    for entry in std::fs::read_dir(&bundle).expect("bundle entries") {
        let entry = entry.expect("bundle entry");
        let name = entry.file_name();
        let mtime = entry
            .metadata()
            .expect("entry metadata")
            .modified()
            .expect("entry mtime");
        assert!(
            mtime <= manifest_mtime,
            "{} was written after manifest.json",
            name.to_string_lossy()
        );
    }
}
