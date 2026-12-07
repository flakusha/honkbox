//! `TASK-cancel-checkpoint-taxonomy`: `/v1/capabilities` publishes one
//! checkpoint class and cancel disposition per job kind, `interruptible`
//! is pinned per kind, and cooperative-cancel semantics hold — a cancel
//! mark alone never implies an interruption.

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
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Duration;

use honkbox_api_types::{CancelCheckpointClass, ModelCatalog, ModelCatalogEntry};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use jobs_registry::{JobKind, Registry};
use listener::TestServer;
use routes::{AppConfig, AuthConfig};
use serde_json::Value;

#[path = "support/listener.rs"]
mod listener;

static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

fn app() -> Arc<AppConfig> {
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
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: Some(PathBuf::from("/nonexistent-honkbox-cancel-checkpoints")),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    })
}

async fn capabilities() -> Value {
    let _guard = SLOT_LOCK.lock().await;
    let server = TestServer::start(salvo_app::router(&app())).await;
    let response = server.get("/v1/capabilities").await;
    server.shutdown().await;
    assert_eq!(response.status, reqwest::StatusCode::OK);
    response.json().expect("capabilities body")
}

/// The pinned per-kind table: `(kind, checkpoint class, interruptible)`.
const PINNED: &[(&str, CancelCheckpointClass, bool)] = &[
    ("chat", CancelCheckpointClass::TokenPoll, true),
    ("embeddings", CancelCheckpointClass::None, false),
    ("images", CancelCheckpointClass::EngineAbort, true),
    ("transcribe", CancelCheckpointClass::None, false),
    ("synthesize", CancelCheckpointClass::None, false),
    ("translations", CancelCheckpointClass::None, false),
    ("image_ops", CancelCheckpointClass::TokenPoll, true),
    ("blender", CancelCheckpointClass::Boundary, true),
    ("openscad", CancelCheckpointClass::ProcessGroupKill, true),
    ("ocr", CancelCheckpointClass::TokenPoll, true),
    ("comfy_workflow", CancelCheckpointClass::Boundary, true),
    ("command", CancelCheckpointClass::Boundary, true),
    ("video", CancelCheckpointClass::Boundary, true),
    (
        "location_panorama",
        CancelCheckpointClass::EngineAbort,
        true,
    ),
];

fn row<'a>(rows: &'a [Value], kind: &str) -> &'a Value {
    rows.iter()
        .find(|row| row["kind"].as_str() == Some(kind))
        .unwrap_or_else(|| panic!("no cancel row for {kind}"))
}

#[tokio::test]
async fn capabilities_publish_one_checkpoint_row_per_job_kind() {
    let doc = capabilities().await;
    let table = &doc["cancel_checkpoints"];
    assert!(
        table["note"]
            .as_str()
            .unwrap_or_default()
            .contains("never implies"),
        "{table}"
    );
    let rows = table["rows"].as_array().expect("rows array");
    let published: Vec<&str> = rows
        .iter()
        .map(|row| row["kind"].as_str().expect("kind"))
        .collect();
    let declared: Vec<&str> = JobKind::ALL.iter().map(|kind| kind.label()).collect();
    assert_eq!(
        published, declared,
        "one row per job kind, no more, no less"
    );
    assert_eq!(published.len(), PINNED.len());
}

#[tokio::test]
async fn interruptible_and_checkpoint_class_are_pinned_per_kind() {
    let doc = capabilities().await;
    let rows = doc["cancel_checkpoints"]["rows"]
        .as_array()
        .expect("rows array");
    for (kind, class, interruptible) in PINNED {
        let row = row(rows, kind);
        assert_eq!(
            row["checkpoint_class"].as_str(),
            Some(class.label()),
            "{kind}"
        );
        assert_eq!(
            row["interruptible"].as_bool(),
            Some(*interruptible),
            "{kind}"
        );
        let expected_disposition = if *interruptible {
            "cancelled_early"
        } else {
            "completed_after_cancel"
        };
        assert_eq!(
            row["disposition"].as_str(),
            Some(expected_disposition),
            "{kind}"
        );
        // The published class is the registry's own answer, not a copy.
        let declared = JobKind::ALL
            .iter()
            .find(|candidate| candidate.label() == *kind)
            .expect("declared kind");
        assert_eq!(declared.checkpoint_class(), *class, "{kind}");
        assert_eq!(declared.interruptible(), *interruptible, "{kind}");
    }
}

#[tokio::test]
async fn checkpoint_vocabulary_is_the_closed_five_value_set() {
    let expected = [
        "none",
        "boundary",
        "token_poll",
        "engine_abort",
        "process_group_kill",
    ];
    let classes = [
        CancelCheckpointClass::None,
        CancelCheckpointClass::Boundary,
        CancelCheckpointClass::TokenPoll,
        CancelCheckpointClass::EngineAbort,
        CancelCheckpointClass::ProcessGroupKill,
    ];
    let labels: Vec<&str> = classes.iter().map(|class| class.label()).collect();
    assert_eq!(labels, expected);
    for class in classes {
        assert_eq!(serde_json::to_value(class).expect("wire"), class.label());
    }
    let doc = capabilities().await;
    let rows = doc["cancel_checkpoints"]["rows"]
        .as_array()
        .expect("rows array");
    assert!(
        rows.iter()
            .all(|row| expected.contains(&row["checkpoint_class"].as_str().unwrap_or_default()))
    );
}

#[test]
fn a_cancel_mark_alone_never_implies_interruption() {
    // A non-interruptible kind: the mark is reported, the job stays live
    // until its own work ends, and the two facts stay separate.
    let registry = Registry::default();
    let job = registry.register(
        JobKind::Synthesize,
        None,
        JobKind::Synthesize.interruptible(),
    );
    let id = job.id().to_owned();
    let outcome = registry.cancel(&id).expect("found");
    assert!(outcome.cancelled, "the token was marked");
    assert!(
        !outcome.interruptible,
        "and the work still cannot stop early"
    );
    let live = registry.list();
    assert_eq!(live.len(), 1, "a marked job is still a live job");
    assert_eq!(live[0].cancelled_token, Some(true));
    assert_eq!(live[0].phase.as_deref(), Some("cancel_requested"));

    // An interruptible kind: the mark is a REQUEST, not a completion —
    // the entry only leaves the registry when the route's guard drops.
    let job = registry.register(JobKind::Images, None, JobKind::Images.interruptible());
    let id = job.id().to_owned();
    let outcome = registry.cancel(&id).expect("found");
    assert!(outcome.cancelled && outcome.interruptible);
    assert_eq!(registry.list().len(), 2);
    drop(job);
    assert_eq!(
        registry.list().len(),
        1,
        "the guard drop, not the mark, finishes the job"
    );
}
