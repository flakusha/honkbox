//! Rendered-prefix layout diagnostics (TASK-llm-prefix-layout-diagnostics):
//! opt-in capture is observational — identical prompts hash identically,
//! one changed early block cuts the LCP at the first differing block,
//! missing identity is a diagnostic miss (never a stable sentinel), the
//! response bytes are unchanged, and un-instrumented backends are
//! excluded. No prompt text or raw cache key ever reaches a record.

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
#[allow(dead_code)]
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

use std::sync::{Arc, RwLock};
use std::time::Duration;

use honkbox_api_types::{
    ChatContent, ChatMessage, ChatRole, ModelCatalog, ModelCatalogEntry, ModelKind,
};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::{
    ChatRequest as WorkerChatRequest, ChatResponse, LlmError, LlmPipeline, StubLlm,
};
use listener::TestServer;
use routes::{AppConfig, AuthConfig, prompt_layout_diag};
use salvo::http::StatusCode;
use serde_json::json;
use swap::{LlmLoader, SwapManager, SwapSettings};

/// Serializes the residency-slot tests in this binary (the global slot is
/// per process) AND the process-global diagnostics store.
static SLOT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn settings(diag: bool) -> SwapSettings {
    SwapSettings {
        llm_ttl: Duration::from_secs(3600),
        llm_max_loaded: 4,
        max_ttl: Duration::from_hours(24),
        pinned: std::collections::HashSet::new(),
        max_resident_bytes: None,
        prefix_layout_diagnostics: diag,
        estimator: None,
    }
}

fn stub_loader() -> LlmLoader {
    Arc::new(|_: &str, _: Option<honkbox_llm_worker::KvQuant>| {
        Ok(Arc::new(StubLlm::default()) as Arc<dyn LlmPipeline>)
    })
}

fn entry(id: &str, slug: &str) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        id: id.to_owned(),
        slug: slug.to_owned(),
        kind: ModelKind::Llm,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        capabilities: honkbox_api_types::ModelCapabilities::for_kind(ModelKind::Llm),
        category: "root".to_owned(),
        path: "/dev/null-fake-weights".to_owned(),
        bytes: 1024,
        metadata: None,
        components: Vec::new(),
    }
}

fn diag_app(
    catalog: ModelCatalog,
    diag: bool,
    pipe: Option<Arc<dyn LlmPipeline>>,
) -> Arc<AppConfig> {
    let loader: LlmLoader = match pipe {
        Some(pipe) => {
            Arc::new(move |_: &str, _: Option<honkbox_llm_worker::KvQuant>| Ok(Arc::clone(&pipe)))
        }
        None => stub_loader(),
    };
    Arc::new(AppConfig {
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
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: Some(Arc::new(SwapManager::new(settings(diag), loader))),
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
    })
}

/// `POST /v1/chat/completions`; returns the raw response bytes.
async fn completions(app: &Arc<AppConfig>, content: &str) -> (StatusCode, String) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let body = json!({
        "model": "alpha",
        "messages": [
            {"role": "system", "content": "stable policy header"},
            {"role": "user", "content": content}
        ]
    });
    let response = server.post_json("/v1/chat/completions", &body).await;
    let status = response.status;
    let text = response.text();
    server.shutdown().await;
    (status, text)
}

fn two_messages(user: &str) -> Vec<ChatMessage> {
    vec![
        ChatMessage {
            role: ChatRole::System,
            content: ChatContent::text("stable policy header"),
            tool_calls: None,
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::User,
            content: ChatContent::text(user),
            tool_calls: None,
            tool_call_id: None,
        },
    ]
}

/// Identical original prompts produce identical rendered hashes, and one
/// changed early token reduces the LCP from the first differing block.
#[tokio::test]
async fn identical_prompts_hash_identically_and_edits_cut_lcp() {
    let _guard = SLOT_LOCK.lock().await;
    prompt_layout_diag::global().reset();
    let app = diag_app(
        ModelCatalog {
            object: "list".to_owned(),
            data: vec![entry("alpha", "llm:fake.gguf")],
        },
        true,
        None,
    );
    let (status, body) = completions(&app, "first turn").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = completions(&app, "first turn").await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let recent = prompt_layout_diag::global().recent();
    assert_eq!(recent.len(), 2, "one observation per completion");
    assert_eq!(recent[0].rendered_hash, recent[1].rendered_hash);
    assert_eq!(recent[0].outcome.label(), "miss");
    assert_eq!(recent[1].outcome.label(), "hit");
    assert!(recent[1].lcp_tokens > 0);
    assert_eq!(
        recent[1].prefill_tokens,
        recent[1].rendered_tokens - recent[1].lcp_tokens
    );
    // One changed user turn: the stable system block still matches, the
    // LCP stops at the first differing block.
    let (status, body) = completions(&app, "second turn").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let recent = prompt_layout_diag::global().recent();
    let last = recent.last().expect("third observation");
    // The stable system block still matches, so the edit is a partial
    // prefix hit (the bounded vocabulary has no partial-miss slot).
    assert_eq!(last.outcome.label(), "hit");
    assert!(
        last.lcp_tokens < recent[1].lcp_tokens,
        "LCP cut at the changed block"
    );
    // Stable/volatile split: the leading system block is stable.
    assert_eq!(last.stable_blocks, 1);
    assert_eq!(last.volatile_blocks, 1);
}

/// Missing identity records `identity_incomplete` — a diagnostic miss,
/// never a stable sentinel — and nothing enters the fingerprint store.
#[test]
fn missing_identity_is_incomplete_not_sentinel() {
    let pipe = StubLlm::default();
    prompt_layout_diag::global().reset();
    let messages = two_messages("hi");
    let first = prompt_layout_diag::capture(&messages, None, &pipe);
    assert!(first.is_none(), "no capture pending without identity");
    let recent = prompt_layout_diag::global().recent();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0].outcome.label(), "identity_incomplete");
    assert_eq!(recent[0].lcp_tokens, 0);
    // And the next request with an identity is still a plain miss: no
    // sentinel keyed the store.
    let second = prompt_layout_diag::capture(&messages, Some("key"), &pipe);
    // Hit/miss observations record only on `finish` (dropping a capture
    // records nothing); the sealed miss must land in the ring.
    second.expect("pending capture").finish(0);
    let recent = prompt_layout_diag::global().recent();
    assert_eq!(recent.last().expect("second").outcome.label(), "miss");
}

/// A backend whose tokenizer seam does not answer is excluded
/// (`excluded_attached`), records nothing into the store, and — with the
/// diagnostics flag off or no swap manager — nothing is recorded at all.
#[tokio::test]
async fn uninstrumented_backends_are_excluded() {
    // Items hoisted above statements: the harness pipeline used below.
    struct NoTokenize;
    impl LlmPipeline for NoTokenize {
        fn complete(&self, _req: &WorkerChatRequest) -> Result<ChatResponse, LlmError> {
            Ok(ChatResponse::default())
        }
        fn complete_stream(
            &self,
            _req: &WorkerChatRequest,
            _sink: &mut dyn FnMut(&str),
        ) -> Result<ChatResponse, LlmError> {
            Ok(ChatResponse::default())
        }
        fn backend_id(&self) -> &'static str {
            "no-tokenize"
        }
    }

    let _guard = SLOT_LOCK.lock().await;
    prompt_layout_diag::global().reset();
    // The stub attached/startup pipeline has a tokenize seam; the route
    // never captures without the swap manager, so the excluded population
    // stays empty rather than fabricated.
    let app = diag_app(
        ModelCatalog {
            object: "list".to_owned(),
            data: vec![entry("alpha", "llm:fake.gguf")],
        },
        true,
        None,
    );
    // Diagnostics off: no observations even with repeated completions.
    let quiet = diag_app(
        ModelCatalog {
            object: "list".to_owned(),
            data: vec![entry("alpha", "llm:fake.gguf")],
        },
        false,
        None,
    );
    let (status, body) = completions(&quiet, "quiet").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        prompt_layout_diag::global().recent().is_empty(),
        "capture disabled records nothing"
    );
    let _ = app; // swap-enabled exclusion covered at the module level below

    let messages = two_messages("hi");
    let capture = prompt_layout_diag::capture(&messages, Some("key"), &NoTokenize);
    assert!(
        capture.is_none(),
        "un-instrumented backend records no capture"
    );
    let recent = prompt_layout_diag::global().recent();
    assert_eq!(
        recent.last().expect("excluded").outcome.label(),
        "excluded_attached"
    );
}

/// Enabling diagnostics does not alter admission, generation, response
/// bytes, or cache keys: the same request served with diagnostics on and
/// off yields identical content and neither response carries any
/// diagnostic field. Records never contain prompt text or cache keys.
#[tokio::test]
async fn diagnostics_do_not_alter_responses_and_leak_nothing() {
    let _guard = SLOT_LOCK.lock().await;
    prompt_layout_diag::global().reset();
    let catalog = || ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry("alpha", "llm:fake.gguf")],
    };
    let (status_on, body_on) =
        completions(&diag_app(catalog(), true, None), "tell me a secret").await;
    let (status_off, body_off) =
        completions(&diag_app(catalog(), false, None), "tell me a secret").await;
    assert_eq!(status_on, StatusCode::OK);
    assert_eq!(status_off, StatusCode::OK);
    // Same content both ways; no diagnostic fields ride the response.
    let on: serde_json::Value = serde_json::from_str(&body_on).expect("on");
    let off: serde_json::Value = serde_json::from_str(&body_off).expect("off");
    assert_eq!(on["choices"], off["choices"], "generation unchanged");
    assert_eq!(on["usage"], off["usage"], "usage unchanged");
    for body in [&body_on, &body_off] {
        assert!(!body.contains("rendered_hash"));
        assert!(!body.contains("lcp_tokens"));
    }
    // The stub reply legitimately echoes the user turn, so the response
    // body cannot be checked for prompt text; the readout path and the
    // recorded observations below must stay clean.
    // Records carry only counts/hashes/durations — never the prompt.
    for observation in prompt_layout_diag::global().recent() {
        let debug = format!("{observation:?}");
        assert!(!debug.contains("tell me a secret"));
        assert!(!debug.contains("stable policy header"));
        assert!(!debug.contains("llm:fake.gguf"));
    }
}
