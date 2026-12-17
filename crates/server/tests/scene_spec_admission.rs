//! `POST /v1/scene-specs/plan` (TASK-scene-spec-schema): the planning
//! route's contract. Validation runs BEFORE any artifact read, every
//! rejection carries its named `scene_spec_*` code, and the route NEVER
//! registers a job or takes a lease — `GET /v1/jobs` stays empty through
//! every rejection and every success. Repeated planning of the same spec is
//! byte-deterministic: same digest, same canonical artifact, same ordered
//! seeds, with zero LLM or Blender invocation.

// No lib target on this binary crate, so include the modules directly.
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

use std::path::PathBuf;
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

/// One test-scoped data dir (unique per test name + pid; pre-cleaned).
fn tmp_dir(name: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-scene-spec-{name}"));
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

/// Start the app under test on its own OS-assigned port.
async fn app_with(data_dir: Option<PathBuf>) -> TestServer {
    TestServer::start(salvo_app::router(&Arc::new(app_config(data_dir)))).await
}

/// A GLB-shaped blob: only the magic matters to the sniffer.
const GLB: &[u8] = b"glTF\x20scene-spec-cube-fixture";
/// A PNG-shaped blob: only the magic matters to the sniffer.
const PNG: &[u8] = b"\x89PNG\r\n\x1a\nscene-spec-albedo-fixture";

/// A valid `scene-spec/v1` cube scene: mesh + albedo assets, one material,
/// one camera, one light, and front/side/top views.
fn scene_spec(mesh: &str, albedo: &str) -> Value {
    json!({
        "schema_version": "scene-spec/v1",
        "seed": 42,
        "engine_target": "blender_cycles_cpu",
        "assets": [
            {"asset_id": mesh, "sha256": mesh, "role": "mesh"},
            {"asset_id": albedo, "sha256": albedo, "role": "albedo"}
        ],
        "objects": [{"id": "cube", "asset_id": mesh, "parent_id": null, "material_id": "mat",
                     "translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}],
        "materials": [{"id": "mat", "base_color": [0.8, 0.8, 0.8], "metallic": 0.0, "roughness": 0.5,
                       "texture_slots": [{"role": "albedo", "asset_id": albedo}]}],
        "cameras": [{"id": "cam", "position": [4.0, -4.0, 3.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
                     "projection": "perspective", "lens": 50.0, "clip_near": 0.1, "clip_far": 100.0}],
        "views": [
            {"id": "front", "camera_id": "cam", "targets": ["front.png"], "width": 640, "height": 480},
            {"id": "side", "camera_id": "cam", "targets": ["side.png"], "width": 640, "height": 480},
            {"id": "top", "camera_id": "cam", "targets": ["top.png"], "width": 320, "height": 320}
        ],
        "lights": [{"id": "sun", "light_type": "sun", "position": [0.0, 0.0, 10.0],
                    "direction": [0.0, 0.0, -1.0], "color": [1.0, 1.0, 1.0], "energy": 1.0, "attenuation": 0.0}]
    })
}

/// Wrap a spec in the plan envelope (the spec is cloned into the JSON
/// literal, so the by-value move is deliberate for the call sites).
#[allow(clippy::needless_pass_by_value)] // json! clones the spec value
fn plan_request(spec: Value, persist: bool) -> Value {
    json!({"scene_spec": spec, "persist": persist})
}

/// POST raw request bytes; returns the status, the decoded body, the headers.
async fn post_raw(server: &TestServer, body: Vec<u8>) -> (StatusCode, Value, HeaderMap) {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/scene-specs/plan"))
                .header("content-type", "application/json")
                .body(body),
        )
        .await;
    let value = serde_json::from_slice(&response.body).unwrap_or(Value::Null);
    (response.status, value, response.headers)
}

/// POST a JSON plan request.
async fn post_plan(server: &TestServer, body: Value) -> (StatusCode, Value, HeaderMap) {
    post_raw(server, serde_json::to_vec(&body).expect("json")).await
}

/// Upload one artifact; returns its sha256 (the artifact id).
async fn upload(server: &TestServer, bytes: &[u8]) -> String {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/artifacts"))
                .header("content-type", "application/octet-stream")
                .body(bytes.to_vec()),
        )
        .await;
    assert_eq!(response.status, StatusCode::CREATED, "artifact upload");
    let info: Value = serde_json::from_slice(&response.body).expect("artifact info");
    info["sha256"].as_str().expect("sha256").to_owned()
}

/// GET a JSON document from the app.
async fn get_json(server: &TestServer, uri: &str) -> Value {
    let response = server.get(uri).await;
    assert_eq!(response.status, StatusCode::OK, "GET {uri}");
    serde_json::from_slice(&response.body).expect("json")
}

/// The route never registers a job: the registry stays empty.
async fn assert_no_jobs(server: &TestServer) {
    let jobs = get_json(server, "/v1/jobs").await;
    assert_eq!(jobs["data"].as_array().map(Vec::len), Some(0));
}

/// The planning route is deterministic and persistable: two admissions of
/// the same spec produce the same digest, the same canonical artifact id
/// and the same ordered views/seeds; the canonical bytes carry no
/// timestamp/job id. Success registers NO job either.
#[tokio::test]
async fn repeated_planning_is_deterministic_and_persistable() {
    let server = app_with(Some(tmp_dir("deterministic"))).await;
    let mesh = upload(&server, GLB).await;
    let albedo = upload(&server, PNG).await;
    let spec = scene_spec(&mesh, &albedo);

    let (status, first, _) = post_plan(&server, plan_request(spec.clone(), true)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(first["schema_version"], "scene-spec/v1");
    assert_eq!(first["engine_target"], "blender_cycles_cpu");
    assert_eq!(first["assets"].as_array().map(Vec::len), Some(2));
    let digest = first["scene_sha256"].as_str().expect("digest").to_owned();
    let artifact_id = first["canonical_artifact_id"]
        .as_str()
        .expect("persisted")
        .to_owned();
    let views = first["views"].clone();
    let ids: Vec<&str> = views
        .as_array()
        .expect("views")
        .iter()
        .map(|view| view["view_id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids, ["front", "side", "top"], "views keep spec order");
    for view in views.as_array().expect("views") {
        assert!(
            view["setup_seed"].is_u64()
                && view["render_seed"].is_u64()
                && view["post_seed"].is_u64()
        );
    }

    let (status, second, headers) = post_plan(&server, plan_request(spec.clone(), true)).await;
    assert_eq!(status, StatusCode::OK);
    assert!(headers.get("x-job-id").is_none(), "planning admits no job");
    assert_eq!(second["scene_sha256"], digest);
    assert_eq!(second["canonical_artifact_id"], artifact_id);
    assert_eq!(second["views"], views, "ordered seeds are identical");

    // Without `persist` no canonical artifact is minted.
    let (_, unplanned, _) = post_plan(&server, plan_request(spec, false)).await;
    assert_eq!(unplanned["canonical_artifact_id"], Value::Null);

    // The stored canonical bytes are exactly the canonical JSON: no job id,
    // no timestamp, no wall-clock field anywhere.
    let bytes = server
        .get(&format!("/v1/artifacts/{artifact_id}/bytes"))
        .await;
    assert_eq!(bytes.status, StatusCode::OK);
    let canonical = String::from_utf8(bytes.body).expect("canonical utf8");
    assert!(!canonical.contains("job_id"));
    assert!(!canonical.contains("timestamp"));
    assert!(!canonical.contains("duration"));
    assert_eq!(
        canonical.len() as u64,
        first["canonical_bytes"].as_u64().expect("bytes")
    );

    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// An unsupported schema version is a named 400 before the store.
#[tokio::test]
async fn unsupported_schema_version_is_a_named_400() {
    let server = app_with(Some(tmp_dir("schema"))).await;
    let mut spec = scene_spec(&"a".repeat(64), &"b".repeat(64));
    spec["schema_version"] = json!("scene-spec/v2");
    let (status, body, headers) = post_plan(&server, plan_request(spec, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_schema_version");
    assert!(headers.get("x-job-id").is_none());
    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// An unsupported engine target is a named 400 before the store.
#[tokio::test]
async fn unsupported_engine_target_is_a_named_400() {
    let server = app_with(Some(tmp_dir("engine"))).await;
    let mut spec = scene_spec(&"a".repeat(64), &"b".repeat(64));
    spec["engine_target"] = json!("blender_eevee");
    let (status, body, headers) = post_plan(&server, plan_request(spec, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_engine_target");
    assert!(headers.get("x-job-id").is_none());
    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// Unknown fields are named at the top level and inside nested objects.
#[tokio::test]
async fn unknown_fields_are_named_at_every_level() {
    let server = app_with(Some(tmp_dir("unknown"))).await;
    let mut top = scene_spec(&"a".repeat(64), &"b".repeat(64));
    top["camera"] = json!({});
    let (status, body, _) = post_plan(&server, plan_request(top, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_unknown_field");
    assert!(
        body["error"]["message"]
            .as_str()
            .expect("msg")
            .contains("camera")
    );

    let mut nested = scene_spec(&"a".repeat(64), &"b".repeat(64));
    nested["materials"][0]["displacement"] = json!(0.5);
    let (status, body, _) = post_plan(&server, plan_request(nested, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_unknown_field");
    assert!(
        body["error"]["message"]
            .as_str()
            .expect("msg")
            .contains("displacement")
    );

    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// Duplicate ids and unknown references each carry their named 400.
#[tokio::test]
async fn duplicate_ids_and_unknown_references_are_named_400s() {
    let server = app_with(Some(tmp_dir("refs"))).await;
    let mesh = upload(&server, GLB).await;
    let albedo = upload(&server, PNG).await;

    let mut duplicate = scene_spec(&mesh, &albedo);
    duplicate["objects"][0]["id"] = json!("sun");
    let (status, body, _) = post_plan(&server, plan_request(duplicate, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_duplicate_id");

    let mut unknown_asset = scene_spec(&"a".repeat(64), &albedo);
    unknown_asset["objects"][0]["asset_id"] = json!("c".repeat(64));
    let (status, body, _) = post_plan(&server, plan_request(unknown_asset, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_unknown_asset");

    let mut unknown_material = scene_spec(&mesh, &albedo);
    unknown_material["objects"][0]["material_id"] = json!("nope");
    let (status, body, _) = post_plan(&server, plan_request(unknown_material, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_unknown_material");

    let mut unknown_camera = scene_spec(&mesh, &albedo);
    unknown_camera["views"][0]["camera_id"] = json!("nope");
    let (status, body, _) = post_plan(&server, plan_request(unknown_camera, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_unknown_camera");

    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// A declared asset that is not stored is a 404.
#[tokio::test]
async fn a_missing_artifact_is_a_404() {
    let server = app_with(Some(tmp_dir("missing"))).await;
    let spec = scene_spec(&"d".repeat(64), &"e".repeat(64));
    let (status, body, headers) = post_plan(&server, plan_request(spec, false)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["code"], "scene_spec_asset_missing");
    assert!(headers.get("x-job-id").is_none());
    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// Stored bytes that do not match the declared role are a named 400: a
/// texture cannot pose as a mesh, and a mesh cannot pose as a texture.
#[tokio::test]
async fn a_role_format_mismatch_is_a_400() {
    let server = app_with(Some(tmp_dir("role"))).await;
    let png = upload(&server, PNG).await;
    let glb = upload(&server, GLB).await;

    let mut texture_as_mesh = scene_spec(&png, &glb);
    texture_as_mesh["materials"][0]["texture_slots"][0]["asset_id"] = json!(png.clone());
    texture_as_mesh["materials"][0]["texture_slots"][0]["role"] = json!("albedo");
    // The albedo slot now points at GLB bytes; the mesh at PNG bytes.
    let (status, body, _) = post_plan(&server, plan_request(texture_as_mesh, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_asset_role_mismatch");

    // The reverse pose: the validation role check is per ASSET (declared
    // role vs stored bytes), so declare the GLB bytes under the albedo
    // role; the digest rule passes (id = digest) but the bytes are a GLB.
    let mut mesh_as_texture = scene_spec(&glb, &png);
    mesh_as_texture["assets"][0]["role"] = json!("albedo");
    let (status, body, _) = post_plan(&server, plan_request(mesh_as_texture, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_asset_role_mismatch");

    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// An asset id that is not its declared digest is a named 409: an artifact
/// id IS the content digest.
#[tokio::test]
async fn a_digest_id_mismatch_is_a_409() {
    let server = app_with(Some(tmp_dir("digest"))).await;
    let mut spec = scene_spec(&"a".repeat(64), &"b".repeat(64));
    spec["assets"][0]["sha256"] = json!("f".repeat(64));
    let (status, body, headers) = post_plan(&server, plan_request(spec, false)).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"]["code"], "scene_spec_asset_digest_mismatch");
    assert!(headers.get("x-job-id").is_none());
    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// Dimension, scale and light bounds are each named 400s.
#[tokio::test]
async fn dimension_scale_and_light_bounds_are_named_400s() {
    let server = app_with(Some(tmp_dir("bounds"))).await;
    let mesh = upload(&server, GLB).await;
    let albedo = upload(&server, PNG).await;

    let mut zero = scene_spec(&mesh, &albedo);
    zero["views"][0]["width"] = json!(0);
    let (status, body, _) = post_plan(&server, plan_request(zero, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_invalid_dimensions");

    let mut excessive = scene_spec(&mesh, &albedo);
    excessive["views"][1]["height"] = json!(8193);
    let (status, body, _) = post_plan(&server, plan_request(excessive, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_invalid_dimensions");

    let mut scale = scene_spec(&mesh, &albedo);
    scale["objects"][0]["scale"] = json!([1.0, 0.0, 1.0]);
    let (status, body, _) = post_plan(&server, plan_request(scale, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_non_positive_scale");

    let mut light = scene_spec(&mesh, &albedo);
    light["lights"][0]["energy"] = json!(-1.0);
    let (status, body, _) = post_plan(&server, plan_request(light, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_invalid_light");

    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// A parenting cycle is a named 400.
#[tokio::test]
async fn a_parenting_cycle_is_a_named_400() {
    let server = app_with(Some(tmp_dir("cycle"))).await;
    let mesh = upload(&server, GLB).await;
    let albedo = upload(&server, PNG).await;
    let mut spec = scene_spec(&mesh, &albedo);
    spec["objects"][0]["id"] = json!("parent");
    spec["objects"].as_array_mut().expect("objects array").push(
        json!({"id": "child", "asset_id": mesh, "parent_id": "parent",
            "material_id": null, "translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0]}),
    );
    spec["objects"][0]["parent_id"] = json!("child");
    let (status, body, _) = post_plan(&server, plan_request(spec, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "scene_spec_parent_cycle");
    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// Absolute paths, `..` traversal, backslashes and percent escapes in a
/// view target are all named 400s.
#[tokio::test]
async fn unsafe_view_targets_are_named_400s() {
    let server = app_with(Some(tmp_dir("paths"))).await;
    let mesh = upload(&server, GLB).await;
    let albedo = upload(&server, PNG).await;
    for target in [
        "/abs/front.png",
        "../escape.png",
        "back\\slash.png",
        "enc%20oded.png",
    ] {
        let mut spec = scene_spec(&mesh, &albedo);
        spec["views"][0]["targets"] = json!([target]);
        let (status, body, _) = post_plan(&server, plan_request(spec, false)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "target {target:?}");
        assert_eq!(
            body["error"]["code"], "scene_spec_unsafe_path",
            "target {target:?}"
        );
    }
    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// A non-finite transform never reaches admission: `serde_json` cannot
/// carry one as a finite `Value`, so the parser or the finite check
/// refuses it as a named 400 (whichever layer rejects it first).
#[tokio::test]
async fn a_non_finite_transform_is_a_named_400() {
    let server = app_with(Some(tmp_dir("nonfinite"))).await;
    let mesh = upload(&server, GLB).await;
    let albedo = upload(&server, PNG).await;
    let raw = serde_json::to_string(&plan_request(scene_spec(&mesh, &albedo), false))
        .expect("json")
        .replace(
            "\"translation\":[0.0,0.0,0.0]",
            "\"translation\":[1e999,0.0,0.0]",
        );
    let (status, body, headers) = post_raw(&server, raw.into_bytes()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let code = body["error"]["code"].as_str().expect("code");
    assert!(
        [
            "scene_spec_non_finite",
            "scene_spec_parse_error",
            "scene_spec_request_invalid"
        ]
        .contains(&code),
        "unexpected code {code}"
    );
    assert!(headers.get("x-job-id").is_none());
    assert_no_jobs(&server).await;
    server.shutdown().await;
}

/// The `OpenAPI` document serves the route.
#[tokio::test]
async fn the_openapi_document_serves_the_route() {
    let server = app_with(Some(tmp_dir("openapi"))).await;
    let doc = get_json(&server, "/v1/openapi.json").await;
    assert!(
        doc["paths"]["/v1/scene-specs/plan"].is_object(),
        "the path is served"
    );
    server.shutdown().await;
}
