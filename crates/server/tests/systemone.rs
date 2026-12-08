//! `POST /v1/systemone` contract: stub-served typed decisions with zero
//! generated text, named 400s for malformed requests, named 501s outside
//! stub serving (image input without a projector, swap-managed servers).

// No lib target on this binary crate, so include the routes module directly.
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
#[path = "../src/svg.rs"]
mod svg;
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

// Included only so `routes.rs`'s `crate::swap` paths resolve in this test
// binary; the swap manager itself is exercised for the 501 arm below.
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;

use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::{KvQuant, LlmPipeline, StubLlm};
use listener::TestServer;
use reqwest::StatusCode;
use routes::{AppConfig, AuthConfig};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use swap::{LlmLoader, SwapManager, SwapSettings};

fn test_app_with_swap(swap: Option<Arc<SwapManager>>) -> Arc<AppConfig> {
    Arc::new(AppConfig {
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
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: std::sync::Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: None,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: std::sync::Arc::new(
            downloads::DownloadManager::new(None).expect("download manager"),
        ),
    })
}

fn stub_loader() -> LlmLoader {
    Arc::new(|_: &str, _: Option<KvQuant>| Ok(Arc::new(StubLlm::default()) as Arc<dyn LlmPipeline>))
}

fn swap_manager() -> Arc<SwapManager> {
    Arc::new(SwapManager::new(
        SwapSettings {
            llm_ttl: Duration::from_secs(3600),
            llm_max_loaded: 2,
            max_ttl: Duration::from_hours(24),
            pinned: std::collections::HashSet::new(),
            max_resident_bytes: None,
            prefix_layout_diagnostics: false,
            estimator: None,
        },
        stub_loader(),
    ))
}

fn three_questions() -> serde_json::Value {
    serde_json::json!({
        "q_choice": {"type": "choice", "instructions": "pick one",
            "criteria": {"a": "first", "b": "second"}},
        "q_score": {"type": "score", "instructions": "rate it",
            "levels": {"0": "bad", "10": "good"}},
        "q_noul": {"type": "noul", "instructions": "decline when unsure"}
    })
}

async fn post_systemone(
    app: &Arc<AppConfig>,
    body: &serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/systemone"))
                .json(body),
        )
        .await;
    let status = response.status;
    let text = response.text();
    server.shutdown().await;
    let body: serde_json::Value =
        serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text));
    (status, body)
}

/// Stub serving: all three answer types, ids echoed, zero output tokens.
#[tokio::test]
async fn stub_answers_all_types_with_zero_output_tokens() {
    let app = test_app_with_swap(None);
    let (status, body) = post_systemone(
        &app,
        &serde_json::json!({"state": "shared context", "questions": three_questions()}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["usage"]["output_tokens"], 0);
    assert_eq!(body["answers"]["q_choice"]["type"], "choice");
    assert_eq!(body["answers"]["q_choice"]["choice"], "a");
    assert_eq!(body["answers"]["q_choice"]["confidence"], 1.0);
    let probabilities = body["answers"]["q_choice"]["probabilities"]
        .as_object()
        .expect("probabilities map");
    assert_eq!(probabilities["a"], 1.0);
    assert_eq!(probabilities["b"], 0.0);
    let total: f64 = probabilities
        .values()
        .map(|v| v.as_f64().unwrap_or(-1.0))
        .sum();
    assert!((total - 1.0).abs() < f64::EPSILON, "distribution sums to 1");
    assert_eq!(body["answers"]["q_score"]["type"], "score");
    assert_eq!(body["answers"]["q_noul"]["type"], "noul");
    assert_eq!(body["answers"]["q_noul"]["abstain"], false);
}

/// Empty question maps are the named 400, never a vacuous 200.
#[tokio::test]
async fn empty_questions_are_400() {
    let app = test_app_with_swap(None);
    let (status, body) = post_systemone(
        &app,
        &serde_json::json!({"state": "shared context", "questions": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body.as_str()
            .unwrap_or("")
            .contains("systemone_invalid_request")
    );
}

/// Degenerate option maps are the named 400 (choice needs 2..=255).
#[tokio::test]
async fn single_option_choice_is_400() {
    let app = test_app_with_swap(None);
    let (status, body) = post_systemone(
        &app,
        &serde_json::json!({"state": "x", "questions": {
            "q": {"type": "choice", "instructions": "pick", "criteria": {"only": "one"}}
        }}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body.as_str()
            .unwrap_or("")
            .contains("systemone_invalid_request")
    );
}

/// Image input without a projector is the named 501 on the stub.
#[tokio::test]
async fn image_state_without_projector_is_501() {
    let app = test_app_with_swap(None);
    let (status, body) = post_systemone(
        &app,
        &serde_json::json!({"state": [
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]}
        ], "questions": three_questions()}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert!(body.as_str().unwrap_or("").contains("decision_unsupported"));
}

/// A swap-managed server never serves canned decisions: named 501.
#[tokio::test]
async fn swap_managed_server_is_501() {
    let app = test_app_with_swap(Some(swap_manager()));
    let (status, body) = post_systemone(
        &app,
        &serde_json::json!({"state": "shared context", "questions": three_questions()}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert!(body.as_str().unwrap_or("").contains("decision_unsupported"));
}

/// The `features.decisions` flag mirrors the route's serving predicate.
#[tokio::test]
async fn decisions_flag_mirrors_stub_serving() {
    for (swap, expected) in [(None, true), (Some(swap_manager()), false)] {
        let app = test_app_with_swap(swap);
        let server = TestServer::start(salvo_app::router(&app)).await;
        let response = server
            .request(TestServer::client().get(server.url("/v1/capabilities")))
            .await;
        assert_eq!(response.status, StatusCode::OK);
        let doc: serde_json::Value =
            serde_json::from_str(&response.text()).expect("capabilities JSON");
        server.shutdown().await;
        assert_eq!(doc["features"]["decisions"], expected);
    }
}
