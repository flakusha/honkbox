//! Wire contract for the geometry screener at the blender ingest seam
//! ([FEAT-geometry-screener-metrics] route wiring): a screened mesh's
//! validation sidecar carries the `geometry_screening` section (metrics +
//! named rejection codes), and a mesh whose geometry carries rejections is
//! still ACCEPTED — screening measures, it never verdicts.
//!
//! Same `#[path]` include pattern as `blender_jobs.rs` (bin-only crate).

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
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

#[allow(dead_code)]
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;

#[path = "support/listener.rs"]
mod listener;

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use reqwest::header::HeaderMap;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// The on-disk sidecar path for a stored artifact blob.
fn sidecar_path(data_dir: &Path, sha: &str) -> PathBuf {
    let mut path = data_dir
        .join("artifacts")
        .join("blobs")
        .join(&sha[..2])
        .join(sha)
        .into_os_string();
    path.push(routes::model_formats::SIDECAR_SUFFIX);
    PathBuf::from(path)
}

/// One test-scoped data dir (unique per test name + pid; pre-cleaned).
fn tmp_dir(name: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-geometry-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test data dir");
    dir
}

/// The app under test: no GPU slot, no engine, a per-test data dir.
fn app_config(data_dir: Option<PathBuf>) -> AppConfig {
    AppConfig {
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
        sd_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: data_dir.clone(),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
        artifacts: Arc::new(artifacts::Registry::new(
            data_dir,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    }
}

async fn app_with(data_dir: Option<PathBuf>) -> TestServer {
    TestServer::start(salvo_app::router(&Arc::new(app_config(data_dir)))).await
}

/// The typed request for the mesh with the given digest.
fn job_request(sha: &str, format: &str) -> Value {
    json!({
        "input": {"asset_id": sha, "format": format, "sha256": sha},
        "stages": [{"op": "export_glb"}],
        "params": {"seed": 7},
        "engine": {
            "blender_version": "4.5.15",
            "script_version": honkbox_external_tools::recipe_sha256(),
        },
        "output": {"format": "glb", "max_bytes": 1_048_576},
        "manifest": 1,
    })
}

async fn post_job(server: &TestServer, body: Value) -> (StatusCode, Value, HeaderMap) {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/jobs/blender"))
                .header("content-type", "application/json")
                .body(serde_json::to_vec(&body).expect("json")),
        )
        .await;
    let value = serde_json::from_slice(&response.body).unwrap_or(Value::Null);
    (response.status, value, response.headers)
}

async fn upload(server: &TestServer, bytes: &[u8]) -> String {
    upload_as(server, bytes, "model/gltf-binary").await
}

/// Upload with a claimed content type (identification stays magic-first).
async fn upload_as(server: &TestServer, bytes: &[u8], ctype: &str) -> String {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/artifacts"))
                .header("content-type", "application/octet-stream")
                .header("x-artifact-content-type", ctype)
                .body(bytes.to_vec()),
        )
        .await;
    assert_eq!(response.status, StatusCode::CREATED, "artifact upload");
    let info: Value = serde_json::from_slice(&response.body).expect("artifact info");
    info["sha256"].as_str().expect("sha256").to_owned()
}
fn chunk(bytes: &[u8], kind: [u8; 4]) -> Vec<u8> {
    let mut out = u32::try_from(bytes.len())
        .expect("chunk fits")
        .to_le_bytes()
        .to_vec();
    out.extend_from_slice(&kind);
    out.extend_from_slice(bytes);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    out
}

/// A minimal GLB wrapping the given glTF document + BIN bytes.
fn glb(json: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = json.to_string().into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(0);
    }
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    // 12-byte header + JSON chunk (header + padded data) + BIN chunk.
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    out.extend_from_slice(&u32::try_from(total).expect("glb fits").to_le_bytes());
    out.extend_from_slice(&chunk(&json_bytes, *b"JSON"));
    out.extend_from_slice(&chunk(bin, *b"BIN\0"));
    out
}

/// A GLB triangle mesh: 4 vertices, 12 triangle corners from `indices`.
fn mesh_glb(indices: &[u32]) -> Vec<u8> {
    let positions: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mut bin = Vec::new();
    for point in &positions {
        for lane in point {
            bin.extend_from_slice(&lane.to_le_bytes());
        }
    }
    for index in indices {
        bin.extend_from_slice(&index.to_le_bytes());
    }
    let doc = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 96}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": indices.len(), "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    });
    glb(&doc, &bin)
}

/// A closed tetrahedron: 4 closed triangles, no degenerate corners.
fn closed_glb() -> Vec<u8> {
    mesh_glb(&[0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2])
}

/// Triangle 0 collapsed onto the edge 0-1: measured, not rejected.
fn degenerate_glb() -> Vec<u8> {
    mesh_glb(&[0, 1, 1, 0, 2, 3, 0, 3, 1, 0, 1, 3])
}

/// A screened mesh gets its `geometry_screening` section in the sidecar.
#[tokio::test]
async fn sidecar_carries_geometry_screening_for_a_screened_mesh() {
    let data = tmp_dir("screened");
    let server = app_with(Some(data.clone())).await;
    let bytes = closed_glb();
    let sha = upload(&server, &bytes).await;
    let (status, body, headers) = post_job(&server, job_request(&sha, "glb")).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "no engine: {body}");
    assert_eq!(body["error"]["code"], "blender_unavailable");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );
    let sidecar: Value =
        serde_json::from_slice(&std::fs::read(sidecar_path(&data, &sha)).expect("sidecar"))
            .expect("sidecar json");
    let screening = &sidecar["geometry_screening"];
    assert_eq!(screening["decoded"], true);
    assert_eq!(screening["vertex_count"], 4);
    assert_eq!(screening["triangle_count"], 4);
    assert_eq!(
        screening["metrics"]["bounding_box"]["max"],
        json!([1.0, 1.0, 1.0])
    );
    assert_eq!(screening["metrics"]["manifold_edge_count"], 6);
    assert!(
        screening["rejections"]
            .as_array()
            .expect("rejections")
            .is_empty(),
        "a closed mesh carries no rejections"
    );
    server.shutdown().await;
}

/// A degenerate mesh is MEASURED — its rejection codes are recorded in the
/// sidecar — and the request is still accepted up to the engine check.
#[tokio::test]
async fn degenerate_mesh_records_rejections_and_is_still_accepted() {
    let data = tmp_dir("degenerate");
    let server = app_with(Some(data.clone())).await;
    let bytes = degenerate_glb();
    let sha = upload(&server, &bytes).await;
    let (status, body, headers) = post_job(&server, job_request(&sha, "glb")).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "no engine: {body}");
    assert_eq!(body["error"]["code"], "blender_unavailable");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );
    let sidecar: Value =
        serde_json::from_slice(&std::fs::read(sidecar_path(&data, &sha)).expect("sidecar"))
            .expect("sidecar json");
    let screening = &sidecar["geometry_screening"];
    assert_eq!(screening["metrics"]["degenerate_triangle_count"], 1);
    let rejections = screening["rejections"].as_array().expect("rejections");
    assert!(
        rejections.contains(&json!("geometry_degenerate_triangle")),
        "{rejections:?}"
    );
    // The measurements stay honest: the collapsed triangle still counted.
    assert_eq!(screening["triangle_count"], 4);
    server.shutdown().await;
}

/// A PLY triangle mesh: 4 vertices, 12 triangle corners from `faces`.
fn ply_ascii(faces: &[[u8; 3]]) -> Vec<u8> {
    let mut out = format!(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\n\
property float y\nproperty float z\nelement face {}\n\
property list uchar int vertex_indices\nend_header\n",
        faces.len()
    )
    .into_bytes();
    for v in [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ] {
        let row: Vec<String> = v.iter().map(std::string::ToString::to_string).collect();
        out.extend_from_slice(row.join(" ").as_bytes());
        out.push(b'\n');
    }
    for f in faces {
        let corners: Vec<String> = f.iter().map(u8::to_string).collect();
        out.extend_from_slice(format!("3 {}\n", corners.join(" ")).as_bytes());
    }
    out
}

/// A closed tetrahedron: 4 closed triangles, no degenerate corners.
fn closed_ply() -> Vec<u8> {
    ply_ascii(&[[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
}

/// Triangle 0 collapsed onto the edge 0-1: measured, not rejected.
fn degenerate_ply() -> Vec<u8> {
    ply_ascii(&[[0, 1, 1], [0, 2, 3], [0, 3, 1], [0, 1, 3]])
}

/// A screened PLY gets its `geometry_screening` section in the sidecar.
#[tokio::test]
async fn sidecar_carries_geometry_screening_for_a_screened_ply() {
    let data = tmp_dir("screened-ply");
    let server = app_with(Some(data.clone())).await;
    let bytes = closed_ply();
    let sha = upload_as(&server, &bytes, "application/octet-stream").await;
    let (status, body, headers) = post_job(&server, job_request(&sha, "ply")).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "no engine: {body}");
    assert_eq!(body["error"]["code"], "blender_unavailable");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );
    let sidecar: Value =
        serde_json::from_slice(&std::fs::read(sidecar_path(&data, &sha)).expect("sidecar"))
            .expect("sidecar json");
    let screening = &sidecar["geometry_screening"];
    assert_eq!(screening["decoded"], true);
    assert_eq!(screening["vertex_count"], 4);
    assert_eq!(screening["triangle_count"], 4);
    assert_eq!(
        screening["metrics"]["bounding_box"]["max"],
        json!([1.0, 1.0, 1.0])
    );
    assert_eq!(screening["metrics"]["manifold_edge_count"], 6);
    assert!(
        screening["rejections"]
            .as_array()
            .expect("rejections")
            .is_empty(),
        "a closed mesh carries no rejections"
    );
    server.shutdown().await;
}

/// A degenerate PLY is MEASURED — its rejection codes are recorded in the
/// sidecar — and the request is still accepted up to the engine check.
#[tokio::test]
async fn degenerate_ply_records_rejections_and_is_still_accepted() {
    let data = tmp_dir("degenerate-ply");
    let server = app_with(Some(data.clone())).await;
    let bytes = degenerate_ply();
    let sha = upload_as(&server, &bytes, "application/octet-stream").await;
    let (status, body, headers) = post_job(&server, job_request(&sha, "ply")).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "no engine: {body}");
    assert_eq!(body["error"]["code"], "blender_unavailable");
    assert!(
        headers.get("x-job-id").is_none(),
        "refused before the job: the request never reached the slot"
    );
    let sidecar: Value =
        serde_json::from_slice(&std::fs::read(sidecar_path(&data, &sha)).expect("sidecar"))
            .expect("sidecar json");
    let screening = &sidecar["geometry_screening"];
    assert_eq!(screening["metrics"]["degenerate_triangle_count"], 1);
    let rejections = screening["rejections"].as_array().expect("rejections");
    assert!(
        rejections.contains(&json!("geometry_degenerate_triangle")),
        "{rejections:?}"
    );
    assert_eq!(screening["triangle_count"], 4);
    server.shutdown().await;
}
