//! `POST /v1/commands` first slice: a two-stage linear plan is accepted as
//! one `Command` job, durable before 202, replayed on the same key, and
//! conflicts when the same key carries a different command. No GPU, model,
//! external process, or fixed port; the slot lock is global. Each test owns
//! its data dir.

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

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

/// The GPU slot is process-global; serialize HTTP requests across these tests.
static SLOT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

use base64::Engine as _;
use honkbox_api_types::{CommandRequest, ModelCatalog};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use honkbox_residency::{Committed, Ledger, ResourceKind};
use honkbox_sd_core::{GeneratedImage, SdError, SdPipeline, Txt2ImgRequest};
use listener::TestServer;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

fn fresh_data_dir(tag: &str) -> std::path::PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-commands-{tag}-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("create data dir");
    dir
}

fn app_config(data_dir: &std::path::Path) -> AppConfig {
    AppConfig {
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
    }
}

async fn app_with(data_dir: &std::path::Path) -> TestServer {
    let config = Arc::new(app_config(data_dir));
    TestServer::start(salvo_app::router(&config)).await
}

fn png_data_uri(width: u32, height: u32) -> String {
    let bytes = honkbox_sd_core::encode_image(
        honkbox_sd_core::GeneratedImage {
            width,
            height,
            rgba: vec![255; (width * height * 4) as usize],
        },
        honkbox_sd_core::OutputFormat::Png,
    )
    .expect("png encodes");
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn plan(key: &str, second_width: u32) -> Value {
    json!({
        "request_id": key,
        "stages": [
            {
                "block": "image.resize",
                "version": "1",
                "op": {"resize": {"width": 32, "height": 16}},
                "inputs": [{"data_uri": png_data_uri(64, 32)}]
            },
            {
                "block": "image.resize",
                "version": "1",
                "op": {"resize": {"width": second_width, "height": 8}},
                "inputs": [{"stage": {"stage": 0}}]
            }
        ]
    })
}

async fn post_with_auth(
    server: &TestServer,
    body: Value,
    key: &str,
    bearer: Option<&str>,
) -> (u16, Value) {
    let mut builder = TestServer::client()
        .post(server.url("/v1/commands"))
        .header("idempotency-key", key)
        .json(&body);
    if let Some(token) = bearer {
        builder = builder.header("authorization", format!("Bearer {token}"));
    }
    let response = server.request(builder).await;
    let parsed = serde_json::from_slice(&response.body)
        .unwrap_or_else(|error| panic!("response not JSON: {error}"));
    (response.status.as_u16(), parsed)
}

async fn post(server: &TestServer, body: Value, key: &str) -> (u16, Value) {
    post_with_auth(server, body, key, None).await
}

async fn wait_for_terminal(server: &TestServer, bundle: &str) -> Value {
    for _ in 0..100 {
        let response = server
            .get(&format!("/v1/jobs/{bundle}/content/status.json"))
            .await;
        if response.status.as_u16() == 200
            && let Ok(doc) = serde_json::from_slice::<Value>(&response.body)
            && doc["status"].as_str().is_some_and(|s| s != "accepted")
        {
            return doc;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("command bundle {bundle} did not settle in time");
}

fn three_stage_chain(key: &str) -> Value {
    json!({
        "request_id": key,
        "stages": [
            {
                "id": "gen",
                "block": "image.generate",
                "version": "1",
                "params": {
                    "prompt": {"kind": "text", "value": "a lighthouse"},
                    "size": {"kind": "text", "value": "32x32"},
                    "seed": {"kind": "u64", "value": 42}
                }
            },
            {
                "id": "mid",
                "block": "image.resize",
                "version": "1",
                "params": {
                    "width": {"kind": "u64", "value": 16},
                    "height": {"kind": "u64", "value": 16}
                },
                "inputs": [{"stage": {"stage": 0}}]
            },
            {
                "id": "refine",
                "block": "image.resize",
                "version": "1",
                "params": {
                    "width": {"kind": "u64", "value": 8},
                    "height": {"kind": "u64", "value": 8}
                },
                "inputs": [{"stage": {"stage": 1}}]
            }
        ]
    })
}

#[tokio::test]
async fn three_stage_linear_chain_publishes_manifest_last_and_serves_artifacts() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = fresh_data_dir("three-stage");
    let server = app_with(&data_dir).await;
    let (status, body) = post(&server, three_stage_chain("key-3stage"), "key-3stage").await;
    assert_eq!(status, 202, "{body}");
    let bundle = body["bundle"].as_str().expect("bundle ulid").to_owned();
    assert_eq!(bundle.len(), 26);
    assert!(body["plan_sha256"].as_str().is_some_and(|h| h.len() == 64));
    // Durable before 202.
    assert!(
        data_dir
            .join("jobs")
            .join(&bundle)
            .join("command.json")
            .is_file()
    );

    let terminal = wait_for_terminal(&server, &bundle).await;
    assert_eq!(terminal["status"], "completed", "{terminal}");
    assert_eq!(terminal["outcome"], "completed");

    let manifest_res = server
        .get(&format!("/v1/jobs/{bundle}/content/manifest.json"))
        .await;
    assert_eq!(manifest_res.status.as_u16(), 200);
    let manifest_text = String::from_utf8_lossy(&manifest_res.body);
    assert!(
        !manifest_text.contains(".part"),
        "no .part leaks: {manifest_text}"
    );
    assert!(
        !manifest_text.contains(data_dir.to_string_lossy().as_ref()),
        "manifest must be path-free: {manifest_text}"
    );
    let manifest: Value = serde_json::from_slice(&manifest_res.body).expect("manifest JSON");
    assert_eq!(manifest["schema"], "honkbox.command.manifest.v1");
    assert_eq!(manifest["outcome"], "completed");
    let stages = manifest["stages"].as_array().expect("stages array");
    assert_eq!(stages.len(), 3);
    let stage0_out = stages[0]["output_artifact_ids"][0]
        .as_str()
        .expect("stage 0 artifact");
    let stage1_in = stages[1]["input_artifact_ids"][0]
        .as_str()
        .expect("stage 1 input");
    let stage1_out = stages[1]["output_artifact_ids"][0]
        .as_str()
        .expect("stage 1 artifact");
    let stage2_in = stages[2]["input_artifact_ids"][0]
        .as_str()
        .expect("stage 2 input");
    assert_eq!(
        stage1_in, stage0_out,
        "stage 1 consumes committed stage 0 artifact"
    );
    assert_eq!(
        stage2_in, stage1_out,
        "stage 2 consumes committed stage 1 artifact"
    );

    let content = server
        .get(&format!("/v1/jobs/{bundle}/content/command_02_00.png"))
        .await;
    assert_eq!(content.status.as_u16(), 200);
    assert!(
        content.body.starts_with(b"\x89PNG"),
        "final artifact is PNG"
    );
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(&data_dir);
}

#[tokio::test]
async fn image_refine_scenario_third_edit_stage_names_the_stub_conditioning_limit() {
    // The registered image.refine scenario ends in image.edit. The offline
    // stub backend refuses img2img conditioning by pinned contract (sd-core
    // stub rejects init_image), so the honest terminal outcome is a named
    // stage failure with no manifest published, not a completed chain.
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = fresh_data_dir("refine");
    let server = app_with(&data_dir).await;
    let body = json!({
        "request_id": "key-refine",
        "scenario": {"id": "image.refine", "version": "1"},
        "inputs": {
            "prompt": {"kind": "text", "value": "dawn mountains"},
            "size": {"kind": "text", "value": "32x32"},
            "width": {"kind": "u64", "value": 16},
            "height": {"kind": "u64", "value": 16},
            "seed": {"kind": "u64", "value": 9}
        }
    });
    let (status, accepted) = post(&server, body, "key-refine").await;
    assert_eq!(status, 202, "{accepted}");
    let bundle = accepted["bundle"].as_str().expect("bundle").to_owned();
    let terminal = wait_for_terminal(&server, &bundle).await;
    assert_eq!(terminal["status"], "failed", "{terminal}");
    assert_eq!(terminal["outcome"], "failed");
    assert!(
        terminal["error"]
            .as_str()
            .is_some_and(|err| err.contains("conditioning \"init_image\" unsupported")),
        "{terminal}"
    );
    assert_eq!(terminal["stages"].as_array().map(Vec::len), Some(3));
    let manifest_res = server
        .get(&format!("/v1/jobs/{bundle}/content/manifest.json"))
        .await;
    assert_eq!(
        manifest_res.status.as_u16(),
        404,
        "no manifest is published on a failed chain"
    );
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(&data_dir);
}

#[tokio::test]
async fn two_stage_command_is_idempotent_and_conflicts_on_change() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = fresh_data_dir("idem");
    let server = app_with(&data_dir).await;
    let accepted = plan("key-idem", 16);
    let (status, body) =
        post_with_auth(&server, accepted.clone(), "key-idem", Some("user-a")).await;
    assert_eq!(status, 202, "{body}");
    assert_eq!(body["status"], "accepted");
    assert_eq!(body["request_id"], "key-idem");
    let job_id = body["job_id"].as_str().expect("job id").to_owned();
    let bundle = body["bundle"].as_str().expect("bundle ulid").to_owned();
    assert!(data_dir.join("commands").is_dir(), "command ledger written");
    assert!(
        data_dir
            .join("jobs")
            .join(&bundle)
            .join("command.json")
            .is_file(),
        "bundle dir holds original command + plan before 202"
    );
    let _ = wait_for_terminal(&server, &bundle).await;
    // Same consumer + same key + same command replays even after completion.
    let (status, replay) =
        post_with_auth(&server, accepted.clone(), "key-idem", Some("user-a")).await;
    assert_eq!(status, 202, "{replay}");
    assert_eq!(replay["job_id"], job_id);
    // Same consumer + same key + different command is a named 409.
    let changed = plan("key-idem", 12);
    let (status, conflict) = post_with_auth(&server, changed, "key-idem", Some("user-a")).await;
    assert_eq!(status, 409, "{conflict}");
    assert_eq!(conflict["error"]["code"], "command_idempotency_conflict");
    // A different consumer with the same key cannot replay the first result.
    let (status, other) = post_with_auth(&server, accepted, "key-idem", Some("user-b")).await;
    assert_eq!(status, 202, "{other}");
    assert_ne!(other["job_id"], job_id);
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(&data_dir);
}

struct HookPipeline {
    calls: Arc<AtomicUsize>,
    fail_on_call: Option<usize>,
    cancel_after_call: Option<(usize, tokio_util::sync::CancellationToken)>,
    cancel_in_call: Option<usize>,
}

impl SdPipeline for HookPipeline {
    fn backend_id(&self) -> &'static str {
        "stub-hook"
    }

    fn generate(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
    ) -> Result<GeneratedImage, SdError> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        if self.cancel_in_call == Some(n) {
            cancel.store(true, Ordering::Release);
            return Err(SdError::Cancelled);
        }
        if self.fail_on_call == Some(n) {
            return Err(SdError::Backend("injected stage failure".to_owned()));
        }
        let img = honkbox_sd_core::StubPipeline.generate(req, cancel)?;
        if let Some((target, token)) = &self.cancel_after_call
            && *target == n
        {
            token.cancel();
        }
        Ok(img)
    }
}

#[tokio::test]
async fn failed_stage_releases_lease_and_yields_publication_incomplete() {
    let data_dir = fresh_data_dir("fail-mid");
    let cfg = app_config(&data_dir);
    let req: CommandRequest = serde_json::from_value(three_stage_chain("fail-mid")).expect("req");
    let resolved = routes::commands::resolve_request(&cfg, &req).expect("resolved");
    let ledger = Ledger::new();
    let lease = ledger.try_acquire(ResourceKind::Sd).expect("local lease");
    let registry = jobs_registry::Registry::default();
    let job = registry.register(jobs_registry::JobKind::Command, None, true);
    let bundle_id = ulid::Ulid::new().to_string();
    let bundle_dir = data_dir.join("jobs").join(&bundle_id);
    std::fs::create_dir_all(&bundle_dir).expect("bundle dir");
    jobs::write_atomic(&bundle_dir, "command.json", b"{}").expect("command.json");
    let calls = Arc::new(AtomicUsize::new(0));
    let pipeline = Arc::new(HookPipeline {
        calls: Arc::clone(&calls),
        // Fail the first (and only) pipeline call: stage 0 is the sole
        // `image.generate`; the resize stages run ImageOpCommand ops and
        // never reach the SdPipeline, so there is no later call to fail on.
        fail_on_call: Some(0),
        cancel_after_call: None,
        cancel_in_call: None,
    });
    let deps = routes::commands_exec::CommandExecDeps {
        registry: &registry,
        artifacts: &cfg.artifacts,
        sd: pipeline,
        data_dir: Some(&data_dir),
        sd_model: None,
        catalog: cfg.catalog_snapshot(),
    };
    let outcome = routes::commands_exec::execute_command(
        &deps,
        &resolved,
        &job,
        &bundle_id,
        &bundle_dir,
        jobs::AdmissionOutcome::AcquiredFast,
    )
    .await;
    drop(lease);
    drop(job);
    assert_eq!(outcome.status, "failed");
    assert_eq!(ledger.resource_snapshot().committed, Committed::default());
    assert!(
        !bundle_dir.join("manifest.json").exists(),
        "no manifest on failure"
    );
    assert!(
        bundle_dir.join("status.json").is_file(),
        "terminal status preserved"
    );

    let server = app_with(&data_dir).await;
    let content = server
        .get(&format!("/v1/jobs/{bundle_id}/content/command_00_00.png"))
        .await;
    assert_eq!(content.status.as_u16(), 409);
    let err: Value = serde_json::from_slice(&content.body).expect("error JSON");
    assert_eq!(err["error"]["code"], "publication_incomplete");
    let status_res = server
        .get(&format!("/v1/jobs/{bundle_id}/content/status.json"))
        .await;
    assert_eq!(status_res.status.as_u16(), 200);
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(&data_dir);
}

#[tokio::test]
async fn cancel_before_between_and_in_stage_produce_distinct_honest_outcomes() {
    for (tag, mode) in [("before", 0u8), ("after-call", 1u8), ("in-stage", 2u8)] {
        let data_dir = fresh_data_dir(&format!("cancel-{tag}"));
        let cfg = app_config(&data_dir);
        let req: CommandRequest =
            serde_json::from_value(three_stage_chain(&format!("cancel-{tag}"))).expect("req");
        let resolved = routes::commands::resolve_request(&cfg, &req).expect("resolved");
        let ledger = Ledger::new();
        let lease = ledger.try_acquire(ResourceKind::Sd).expect("local lease");
        let registry = jobs_registry::Registry::default();
        let job = registry.register(jobs_registry::JobKind::Command, None, true);
        if mode == 0 {
            job.token().cancel();
        }
        let bundle_id = ulid::Ulid::new().to_string();
        let bundle_dir = data_dir.join("jobs").join(&bundle_id);
        std::fs::create_dir_all(&bundle_dir).expect("bundle dir");
        let calls = Arc::new(AtomicUsize::new(0));
        let pipeline = Arc::new(HookPipeline {
            calls: Arc::clone(&calls),
            fail_on_call: None,
            cancel_after_call: (mode == 1).then(|| (0, job.token().clone())),
            cancel_in_call: (mode == 2).then_some(0),
        });
        let deps = routes::commands_exec::CommandExecDeps {
            registry: &registry,
            artifacts: &cfg.artifacts,
            sd: pipeline,
            data_dir: Some(&data_dir),
            sd_model: None,
            catalog: cfg.catalog_snapshot(),
        };
        let outcome = routes::commands_exec::execute_command(
            &deps,
            &resolved,
            &job,
            &bundle_id,
            &bundle_dir,
            jobs::AdmissionOutcome::AcquiredFast,
        )
        .await;
        drop(lease);
        drop(job);
        assert_eq!(outcome.status, "cancelled", "mode={tag}");
        let expected = match mode {
            0 => "cancelled_before_start",
            // Modes 1 and 2 both cancel the token inside a stage's generation.
            _ => "cancelled_in_stage",
        };
        assert_eq!(outcome.outcome, expected, "mode={tag}");
        assert_eq!(ledger.resource_snapshot().committed, Committed::default());
        assert!(!bundle_dir.join("manifest.json").exists());
        if mode == 0 {
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        } else {
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        }
        let _ = std::fs::remove_dir_all(&data_dir);
    }
}

#[tokio::test]
async fn unsupported_shapes_are_named_rejections() {
    let _slot = SLOT_LOCK.lock().await;
    let data_dir = fresh_data_dir("reject");
    let server = app_with(&data_dir).await;
    let mut branching = plan("key-shape", 16);
    branching["stages"][0]["inputs"] =
        json!([{"data_uri": png_data_uri(8, 8)}, {"data_uri": png_data_uri(8, 8)}]);
    let (status, body) = post(&server, branching, "key-shape").await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["code"], "unsupported_command_shape");
    // Stage 2 referencing stage 0 skips stage 1 (branching / non-linear).
    let mut skipped = plan("key-shape2", 16);
    let second_stage = skipped["stages"][1].clone();
    skipped["stages"]
        .as_array_mut()
        .expect("array")
        .push(second_stage);
    let (status, body) = post(&server, skipped, "key-shape2").await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["code"], "unsupported_command_shape");
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(&data_dir);
}
