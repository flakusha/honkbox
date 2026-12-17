//! `POST /v1/commands/plan`: static validation and deterministic plan
//! preview. Planning is side-effect free (no job, lease, claim, bundle, or
//! artifact is created), and every rejection carries a stable code. Each
//! test owns its data dir; no GPU, model, external process, or fixed port.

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

use std::sync::{Arc, RwLock};
use std::time::Duration;

use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use salvo::http::StatusCode;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// A well-formed but unregistered artifact id: plan requests must name it
/// and get a 404, never a malformed-id rejection.
const ARTIFACT: &str = "0000000000000000000000000000000000000000000000000000000000000000";

fn fresh_data_dir(tag: &str) -> std::path::PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-plan-{tag}-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("create data dir");
    dir
}

async fn app_with(data_dir: &std::path::Path) -> TestServer {
    let config = Arc::new(AppConfig {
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
        sd_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: Some(data_dir.to_owned()),
        artifacts: Arc::new(artifacts::Registry::new(
            Some(data_dir.to_owned()),
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    });
    TestServer::start(salvo_app::router(&config)).await
}

static PLAN_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

async fn post(server: &TestServer, body: Value) -> (StatusCode, Value) {
    let _guard = PLAN_LOCK.lock().await;
    let builder = TestServer::client()
        .post(server.url("/v1/commands/plan"))
        .json(&body);
    let response = server.request(builder).await;
    let parsed = serde_json::from_slice(&response.body)
        .unwrap_or_else(|error| panic!("response not JSON: {error}"));
    (response.status, parsed)
}

fn encode(width: u32, height: u32, format: honkbox_sd_core::OutputFormat) -> Vec<u8> {
    honkbox_sd_core::encode_image(
        honkbox_sd_core::GeneratedImage {
            width,
            height,
            rgba: vec![255; (width * height * 4) as usize],
        },
        format,
    )
    .expect("image encodes")
}

/// Upload one artifact; returns its sha256 (the artifact id).
async fn upload(server: &TestServer, content_type: &str, bytes: &[u8]) -> String {
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/artifacts"))
                .header("content-type", "application/octet-stream")
                .header("x-artifact-content-type", content_type)
                .body(bytes.to_vec()),
        )
        .await;
    assert_eq!(response.status, StatusCode::CREATED, "artifact upload");
    let info: Value = serde_json::from_slice(&response.body).expect("artifact info");
    info["sha256"].as_str().expect("sha256").to_owned()
}

fn number(value: u64) -> Value {
    json!({"kind": "value", "value": {"kind": "u64", "value": value}})
}

/// `image.generate` -> `image.resize`, authored resize-first; `image` feeds
/// the resize step (a ref to the generated artifacts by default).
#[allow(clippy::needless_pass_by_value)]
fn chain(image: Value) -> Value {
    json!({
        "schema": "honkbox.command.v1",
        "steps": [
            {
                "id": "cut",
                "block": "image.resize",
                "version": "1",
                "inputs": {"image": image, "width": number(512), "height": number(512)},
            },
            {
                "id": "gen",
                "block": "image.generate",
                "version": "1",
                "inputs": {"prompt": {"kind": "value", "value": {"kind": "text", "value": "a cube"}}},
            },
        ],
        "outputs": {
            "out": {"step": "cut", "port": "artifacts", "index": 0},
            "out_gen": {"step": "gen", "port": "artifacts", "index": 0},
        },
    })
}

#[allow(clippy::needless_pass_by_value)]
fn generate(inputs: Value) -> Value {
    json!({
        "schema": "honkbox.command.v1",
        "steps": [{"id": "g", "block": "image.generate", "version": "1", "inputs": inputs}],
        "outputs": {"out": {"step": "g", "port": "artifacts", "index": 0}},
    })
}

/// The slot-only reason embeds the live ledger busy count, which sibling
/// tests in this binary change concurrently: elide that number before
/// comparing two plans. Everything else is compared whole; `plan_hash` and
/// `command_sha256` never cover reasons.
fn stable_plan(mut plan: Value) -> Value {
    for reason in plan["reasons"].as_array_mut().expect("reasons") {
        if reason["code"] == "resource_basis_slot_only" {
            let detail = reason["detail"].as_str().expect("detail");
            let (before, rest) = detail.split_once('(').expect("slot counts");
            let after = rest.split_once(')').expect("slot counts").1;
            reason["detail"] = json!(format!("{before}(live busy count elided){after}"));
        }
    }
    plan
}

#[tokio::test]
async fn plan_is_deterministic_ordered_and_side_effect_free() {
    let data_dir = fresh_data_dir("stable");
    let server = app_with(&data_dir).await;
    let committed = honkbox_residency::global()
        .resource_snapshot()
        .committed
        .gpu_slots;
    let body = chain(json!({"kind": "ref", "step": "gen", "port": "artifacts", "index": 0}));
    let (status, first) = post(&server, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, second) = post(&server, body).await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(stable_plan(first.clone()), stable_plan(second));
    assert_eq!(first["schema_version"], 1);
    assert_eq!(first["planner_version"], "1");
    assert_eq!(first["resource_basis"], "slot_only");
    for key in ["command_sha256", "plan_hash"] {
        assert_eq!(first[key].as_str().map(str::len), Some(64), "{key}");
    }
    assert_ne!(first["command_sha256"], first["plan_hash"]);
    let stages = first["stages"].as_array().expect("stages");
    let order: Vec<&str> = stages
        .iter()
        .map(|stage| stage["step"].as_str().expect("id"))
        .collect();
    assert_eq!(order, ["gen", "cut"]);
    assert_eq!(stages[0]["backend"], "stub");
    assert_eq!(stages[0]["resource_kind"], "sd");
    assert_eq!(stages[1]["backend"], "cpu");
    assert_eq!(stages[1]["depends_on"], json!(["gen"]));
    assert_eq!(stages[1]["sha256"].as_str().map(str::len), Some(64));
    let image = stages[1]["inputs"]
        .as_array()
        .expect("inputs")
        .iter()
        .find(|input| input["port"] == "image")
        .expect("image input");
    assert_eq!(image["source"], "ref");
    assert_eq!(image["from"]["step"], "gen");
    assert_eq!(first["outputs"][0]["name"], "out");
    assert_eq!(first["outputs"][0]["slot"]["step"], "cut");
    // The prompt never echoes back: only its port and source are reported.
    assert!(!first.to_string().contains("a cube"));
    let codes: Vec<&str> = first["reasons"]
        .as_array()
        .expect("reasons")
        .iter()
        .map(|reason| reason["code"].as_str().expect("code"))
        .collect();
    for expected in [
        "topological_order",
        "defaults_materialized",
        "exact_optimization",
        "resource_basis_slot_only",
        "blocks_registered_only",
    ] {
        assert!(codes.contains(&expected), "{codes:?}");
    }
    // No job, lease, claim, or bundle: the data dir is untouched. Sibling
    // tests hold GPU leases concurrently, so wait (bounded) for the ledger to
    // settle back to its pre-plan baseline instead of sampling one instant.
    let mut settled = false;
    for _ in 0..250 {
        if honkbox_residency::global()
            .resource_snapshot()
            .committed
            .gpu_slots
            == committed
        {
            settled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        settled,
        "the ledger never returned to its pre-plan baseline"
    );
    assert!(!data_dir.join("jobs").exists());
    assert!(!data_dir.join("commands").exists());
    let jobs = server.get("/v1/jobs").await;
    assert_eq!(jobs.status, StatusCode::OK);
    let jobs: Value = serde_json::from_slice(&jobs.body).expect("job list");
    assert!(jobs["data"].as_array().is_none_or(Vec::is_empty), "{jobs}");
}

fn prompt() -> Value {
    json!({"kind": "text", "value": "a cube"})
}

#[allow(clippy::needless_pass_by_value)]
fn step_value(value: Value) -> Value {
    json!({"kind": "value", "value": value})
}

#[allow(clippy::needless_pass_by_value)]
fn generate_with(extra: Value) -> Value {
    let mut inputs = json!({});
    if let Some(extra) = extra.as_object() {
        for (key, value) in extra {
            inputs[key] = step_value(value.clone());
        }
    }
    inputs["prompt"] = step_value(prompt());
    generate(inputs)
}

async fn assert_named(server: &TestServer, body: Value, status: StatusCode, code: &str) {
    let (got_status, got) = post(server, body.clone()).await;
    assert_eq!(got_status, status, "{body}: {got}");
    assert_eq!(got["error"]["code"], code, "{body}: {got}");
    assert!(got["error"]["message"].is_string(), "{got}");
}

#[tokio::test]
async fn shape_rejections_are_named() {
    let data_dir = fresh_data_dir("shape");
    let server = app_with(&data_dir).await;
    let bad = StatusCode::BAD_REQUEST;
    let artifact = json!({"kind": "value", "value": {"kind": "artifact", "artifact_id": ARTIFACT}});
    let mut too_many = chain(artifact.clone());
    too_many["steps"] = Value::Array(
        (0..33)
            .map(|index| {
                let mut step = json!({
                    "id": format!("step-{index}"),
                    "block": "image.resize",
                    "version": "1",
                    "inputs": {"width": number(8), "height": number(8)},
                });
                step["inputs"]["image"] = if index == 0 {
                    artifact.clone()
                } else {
                    json!({"kind": "ref", "step": format!("step-{}", index - 1), "port": "artifacts", "index": 0})
                };
                step
            })
            .collect(),
    );
    let mut both = chain(artifact.clone());
    both["scenario"] = json!({"id": "image.refine", "version": "1"});
    let mut misplaced = chain(artifact.clone());
    misplaced["inputs"] = json!({"prompt": prompt()});
    let mut no_outputs = chain(artifact.clone());
    no_outputs["outputs"] = json!({});
    let mut scenario_outputs = json!({
        "schema": "honkbox.command.v1",
        "scenario": {"id": "image.refine", "version": "1"},
        "outputs": {"out": {"step": "s00", "port": "artifacts", "index": 0}},
    });
    scenario_outputs["policy"] = json!({"max_wall_secs": 0});
    let mut bad_id = chain(artifact.clone());
    bad_id["steps"][0]["id"] = json!("Not An Id");
    let mut duplicate = chain(artifact);
    duplicate["steps"][1]["id"] = json!("cut");
    let cases = vec![
        (
            json!({"schema": "honkbox.command.v1"}),
            bad,
            "invalid_command_plan",
        ),
        (
            json!({"schema": "other", "steps": []}),
            bad,
            "invalid_command_plan",
        ),
        (
            json!({"schema": "honkbox.command.v1", "extra": 1}),
            bad,
            "invalid_command_plan",
        ),
        (both, bad, "invalid_command_plan"),
        (misplaced, bad, "invalid_command_plan"),
        (no_outputs, bad, "missing_outputs"),
        (bad_id, bad, "invalid_command_plan"),
        (duplicate, bad, "invalid_command_plan"),
        (too_many, bad, "command_plan_bounds"),
    ];
    for (body, status, code) in cases {
        assert_named(&server, body, status, code).await;
    }
    // A scenario with outputs is a shape error; its zero wall-time bound is
    // reported first because bounds are checked before the shape.
    assert_named(&server, scenario_outputs, bad, "command_plan_bounds").await;
}

#[tokio::test]
async fn registry_and_semantics_rejections_are_named() {
    let data_dir = fresh_data_dir("semantics");
    let server = app_with(&data_dir).await;
    let bad = StatusCode::BAD_REQUEST;
    let stored = upload(
        &server,
        "image/png",
        &encode(8, 8, honkbox_sd_core::OutputFormat::Png),
    )
    .await;
    let artifact = json!({"kind": "value", "value": {"kind": "artifact", "artifact_id": stored}});
    let mut unknown_version = chain(artifact.clone());
    unknown_version["steps"][1]["version"] = json!("2");
    let mut bad_pin = chain(artifact.clone());
    bad_pin["steps"][1]["sha256"] = json!("0".repeat(64));
    let mut unknown_port = chain(artifact.clone());
    unknown_port["steps"][1]["inputs"]["nope"] = step_value(prompt());
    let mut wrong_type = chain(artifact.clone());
    wrong_type["steps"][1]["inputs"]["prompt"] =
        json!({"kind": "value", "value": {"kind": "u64", "value": 1}});
    let mut missing_required = chain(artifact.clone());
    missing_required["steps"][1]["inputs"] = json!({});
    let mut dangling = chain(artifact.clone());
    dangling["steps"][0]["inputs"]["image"] =
        json!({"kind": "ref", "step": "ghost", "port": "artifacts", "index": 0});
    let mut self_reference = chain(artifact.clone());
    self_reference["steps"][0]["inputs"]["image"] =
        json!({"kind": "ref", "step": "cut", "port": "artifacts", "index": 0});
    let mut no_index = chain(artifact.clone());
    no_index["outputs"]["out"] = json!({"step": "cut", "port": "artifacts"});
    let cases = vec![
        (
            unknown_version,
            StatusCode::NOT_FOUND,
            "unknown_command_block",
        ),
        (
            bad_pin,
            StatusCode::CONFLICT,
            "command_block_digest_mismatch",
        ),
        (
            json!({"schema": "honkbox.command.v1", "scenario": {"id": "image.refine", "version": "2"}}),
            StatusCode::NOT_FOUND,
            "unknown_scenario_version",
        ),
        (unknown_port, bad, "unknown_command_port"),
        (wrong_type, bad, "command_input_type_mismatch"),
        (missing_required, bad, "command_required_input_missing"),
        (dangling, bad, "command_dangling_ref"),
        (self_reference, bad, "command_cycle"),
        (no_index, bad, "command_cardinality_mismatch"),
        (
            generate_with(json!({"model": {"kind": "model", "slug": "missing-model"}})),
            StatusCode::NOT_FOUND,
            "unknown_model",
        ),
        (
            generate_with(json!({"steps": {"kind": "u64", "value": 101}})),
            bad,
            "command_limit_exceeded",
        ),
        (
            generate_with(json!({"output_format": {"kind": "enum", "value": "gif"}})),
            bad,
            "unsupported_enum_value",
        ),
        (
            generate_with(json!({"cfg_scale": {"kind": "number", "value": 99.5}})),
            bad,
            "command_limit_exceeded",
        ),
    ];
    for (body, status, code) in cases {
        assert_named(&server, body, status, code).await;
    }
    let mut external = generate_with(json!({}));
    external["policy"] = json!({"allow_external": true});
    assert_named(
        &server,
        external,
        StatusCode::NOT_IMPLEMENTED,
        "external_stages_unsupported",
    )
    .await;
    assert!(!data_dir.join("jobs").exists());
}

#[tokio::test]
async fn oversized_bodies_are_rejected_before_parsing() {
    let data_dir = fresh_data_dir("oversize");
    let server = app_with(&data_dir).await;
    let body = json!({"schema": "honkbox.command.v1", "steps": [], "pad": "x".repeat(70 * 1024)});
    let (status, got) = post(&server, body).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{got}");
    assert_eq!(got["error"]["code"], "command_plan_too_large");
}

#[tokio::test]
async fn artifact_inputs_resolve_from_the_store() {
    let data_dir = fresh_data_dir("artifacts");
    let server = app_with(&data_dir).await;
    let png = upload(
        &server,
        "image/png",
        &encode(8, 8, honkbox_sd_core::OutputFormat::Png),
    )
    .await;
    let jpeg = upload(
        &server,
        "image/jpeg",
        &encode(8, 8, honkbox_sd_core::OutputFormat::Jpeg),
    )
    .await;
    let artifact =
        |id: &str| json!({"kind": "value", "value": {"kind": "artifact", "artifact_id": id}});
    let (status, ok) = post(&server, chain(artifact(&png))).await;
    assert_eq!(status, StatusCode::OK, "{ok}");
    assert_named(
        &server,
        chain(artifact(ARTIFACT)),
        StatusCode::NOT_FOUND,
        "unknown_artifact",
    )
    .await;
    assert_named(
        &server,
        chain(artifact(&jpeg)),
        StatusCode::BAD_REQUEST,
        "command_artifact_media_mismatch",
    )
    .await;
}
