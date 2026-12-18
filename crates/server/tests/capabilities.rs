//! `GET /v1/capabilities` contract tests (FEAT-capabilities-api +
//! TASK-capabilities-contract-test). The document must agree with what the
//! server actually does: every `true` flag is backed by a working route, a
//! `false` flag by its absence, the format list by the compiled encoders,
//! the vision flag by the named 400 guard, and the queue knobs by the live
//! ledger/admission config. Also pinned: `/api/version` stays byte-
//! compatible (the new document is purely additive), and no user data
//! (catalog slugs, filesystem paths) ever reaches the document.
//!
//! Vision has no separate "second server" fixture: the assertions read the
//! compile probe (`VISION_COMPILED`) and hold under EITHER feature set —
//! run this suite once with default features and once with
//! `--no-default-features` to cover both builds.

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

use std::sync::{Arc, LazyLock, RwLock};
use std::time::Duration;

use base64::Engine as _;
use honkbox_api_types::{
    ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind, ModelModalities,
};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_external_tools::{Config as ProbeConfig, Registry, Status, ToolId, Unavailable};
use honkbox_llm_worker::StubLlm;
use honkbox_residency::ResourceKind;
use listener::TestServer;
use routes::{AppConfig, AuthConfig, AuthMode};
use salvo::http::StatusCode;
use serde_json::{Value, json};

/// Serializes process-global state across this binary's tests: admission/
/// ledger config and the external-tools registry cache. Tests that mutate
/// them (`queue_knobs_read_live_ledger_and_admission`, the blender-flag
/// probe-registry injection) hold the lock; tests that read the same
/// state take it too, so execution order never matters.
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// One LLM catalog entry with a chosen vision flag.
fn llm_entry(id: &str, vision: bool) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        id: id.to_owned(),
        slug: id.to_owned(),
        kind: ModelKind::Llm,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: if vision {
            vec!["text".to_owned(), "image".to_owned()]
        } else {
            vec!["text".to_owned()]
        },
        modality: ModelModalities {
            input: vec!["text".to_owned()],
            output: vec!["text".to_owned()],
        },
        capabilities: ModelCapabilities {
            chat: true,
            completion: true,
            tool_calling: false,
            vision,
            embeddings: false,
        },
        category: "root".to_owned(),
        path: format!("/models/{id}"),
        bytes: 1,
        metadata: None,
        components: Vec::new(),
    }
}

/// One SD catalog entry (registry-scan shape: id == slug here).
fn sd_entry(id: &str) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        id: id.to_owned(),
        slug: id.to_owned(),
        kind: ModelKind::Sd,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["image".to_owned()],
        modality: ModelModalities {
            input: vec!["text".to_owned()],
            output: vec!["image".to_owned()],
        },
        capabilities: ModelCapabilities::for_kind(ModelKind::Sd),
        category: "root".to_owned(),
        path: format!("/models/{id}"),
        bytes: 1,
        metadata: None,
        components: Vec::new(),
    }
}

/// One `ControlNet` catalog entry (conditioning input).
fn controlnet_entry(id: &str) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        id: id.to_owned(),
        slug: id.to_owned(),
        kind: ModelKind::ControlNet,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["image".to_owned()],
        modality: ModelModalities {
            input: Vec::new(),
            output: Vec::new(),
        },
        capabilities: ModelCapabilities::for_kind(ModelKind::ControlNet),
        category: "root".to_owned(),
        path: format!("/models/{id}"),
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

fn base_config(catalog: ModelCatalog, sd: Arc<dyn honkbox_sd_core::SdPipeline>) -> AppConfig {
    AppConfig {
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
        swap_max_ttl: Duration::from_hours(24),
        data_dir: None,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    }
}

fn app_with(catalog: ModelCatalog) -> Arc<AppConfig> {
    Arc::new(base_config(
        catalog,
        Arc::new(honkbox_sd_core::StubPipeline),
    ))
}

/// `SdPipeline` double answering the real sd-cpp backend tag (whatever a
/// given feature set's `SD_CPP_BACKEND_ID` is), without any generation
/// surface — the capabilities path must never generate.
#[derive(Debug)]
struct FakeSdCpp;

impl honkbox_sd_core::SdPipeline for FakeSdCpp {
    fn backend_id(&self) -> &'static str {
        honkbox_sd_core::SD_CPP_BACKEND_ID
    }

    fn generate(
        &self,
        _req: &honkbox_sd_core::Txt2ImgRequest,
        _cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<honkbox_sd_core::GeneratedImage, honkbox_sd_core::SdError> {
        Err(honkbox_sd_core::SdError::Backend(
            "capabilities tests never generate".to_owned(),
        ))
    }
}

async fn get_json(app: &Arc<AppConfig>, uri: &str) -> (StatusCode, Value) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.get(uri).await;
    let status = response.status;
    let body = response.json().unwrap_or(Value::Null);
    server.shutdown().await;
    (status, body)
}

async fn get_capabilities(app: &Arc<AppConfig>) -> Value {
    let (status, body) = get_json(app, "/v1/capabilities").await;
    assert_eq!(status, StatusCode::OK, "capabilities status: {body}");
    body
}

/// Text bodies (named 501s) are deliberately not JSON.
async fn get_text(app: &Arc<AppConfig>, uri: &str) -> (StatusCode, String) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.get(uri).await;
    let status = response.status;
    let body = response.text();
    server.shutdown().await;
    (status, body)
}

async fn post_json(app: &Arc<AppConfig>, uri: &str, body: &Value) -> (StatusCode, Vec<u8>) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.post_json(uri, body).await;
    let status = response.status;
    let bytes = response.body;
    server.shutdown().await;
    (status, bytes)
}

async fn post_empty(app: &Arc<AppConfig>, uri: &str) -> StatusCode {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server
        .request(TestServer::client().post(server.url(uri)))
        .await;
    let status = response.status;
    server.shutdown().await;
    status
}

/// 1x1 transparent PNG (smallest valid container bytes).
const TINY_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

/// Container magic check: `true` when the decoded bytes carry that
/// format's signature.
type MagicCheck = fn(&[u8]) -> bool;

/// Wire-contract version is the stable `"v1"` and server identity mirrors
/// `GET /api/version` (crate version, NOT a hand-picked number); the legacy
/// probe keeps its exact two-key shape (byte-compat).
#[tokio::test]
async fn api_version_is_the_wire_contract() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["api_version"], "v1");
    assert_eq!(doc["server"]["name"], "honkbox");
    assert_eq!(doc["server"]["version"], env!("CARGO_PKG_VERSION"));
    let (_, version) = get_json(&app, "/api/version").await;
    let keys: Vec<&str> = version
        .as_object()
        .expect("version object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, ["name", "version"]);
    assert_eq!(version["name"], "honkbox");
    assert_eq!(version["version"], env!("CARGO_PKG_VERSION"));
}

/// The legacy probe is also the discovery entry point: RFC 8631/9727 link
/// relations point at the one canonical contract, never a second inventory.
#[tokio::test]
async fn version_advertises_canonical_contract_links() {
    let app = app_with(catalog_with(&[]));
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server.get("/api/version").await;
    assert_eq!(response.status, StatusCode::OK);
    let links = response
        .headers
        .get("link")
        .expect("discovery link header")
        .to_str()
        .expect("ascii links");
    assert!(
        links.contains("</v1/openapi.json>; rel=\"service-desc\""),
        "{links}"
    );
    assert!(
        links.contains("</v1/capabilities>; rel=\"service-meta\""),
        "{links}"
    );
    assert!(
        links.contains("</api-docs/index.html>; rel=\"help\""),
        "{links}"
    );
    server.shutdown().await;
}

/// The version policy is discoverable WITHOUT prose: the generated `OpenAPI`
/// `Capabilities` schema description carries the rule (bump on an
/// incompatible wire change, additive optional fields under the current
/// version), and `docs/README.md` mirrors it — the `include_str!` fails
/// the build outright if the policy section is deleted.
#[tokio::test]
async fn version_policy_is_discoverable_from_the_contract() {
    let app = app_with(catalog_with(&[]));
    let (_, openapi) = get_json(&app, "/v1/openapi.json").await;
    let description = openapi["components"]["schemas"]["Capabilities"]["description"]
        .as_str()
        .expect("Capabilities schema description");
    for needle in ["wire-contract version", "incompatibly", "additive"] {
        assert!(
            description.contains(needle),
            "policy marker {needle:?} missing from schema description"
        );
    }
    let readme = include_str!("../../../docs/README.md");
    for needle in [
        "## API version policy",
        "wire-contract version",
        "min_client_api_version",
    ] {
        assert!(
            readme.contains(needle),
            "docs/README.md policy missing {needle:?}"
        );
    }
}

/// The document never carries user data: with a catalog full of
/// user-visible slugs/paths, none of them (nor any filesystem path shape)
/// appears in the serialized body. Queue labels are the fixed kind
/// vocabulary only.
#[tokio::test]
async fn document_carries_no_user_data() {
    let app = app_with(catalog_with(&[
        llm_entry("llm:v.gguf", true),
        sd_entry("comfy:f.safetensors"),
        controlnet_entry("cn:my-secret-controlnet"),
    ]));
    let doc = get_capabilities(&app).await;
    let text = serde_json::to_string(&doc).unwrap();
    for needle in [
        "llm:v.gguf",
        "comfy:f.safetensors",
        "my-secret-controlnet",
        "slug",
        "/models/",
        "/home/",
        "owned_by",
    ] {
        assert!(!text.contains(needle), "document leaked {needle:?}: {text}");
    }
    assert_eq!(doc["tokenize"]["path"], "/v1/tokenize");
    assert!(doc["tokenize"]["enabled"].is_boolean());
    for row in doc["queue"]["kinds"].as_array().expect("kind rows") {
        let label = row["kind"].as_str().expect("kind label");
        assert!(
            matches!(
                label,
                "sd" | "llm"
                    | "ocr"
                    | "embed"
                    | "rag"
                    | "comfy"
                    | "blender"
                    | "3d"
                    | "training"
                    | "cpu"
            ),
            "unexpected kind label {label:?}"
        );
    }
}

/// The vision feature agrees with the compile probe AND the live catalog:
/// `built` is the same gate the chat route's named 400 uses; `models`
/// counts exactly the entries `/v1/models` advertises as vision-capable
/// (what the web UI's model picker consumes), refreshed with the catalog.
#[tokio::test]
async fn vision_feature_agrees_with_compile_and_catalog() {
    let app = app_with(catalog_with(&[llm_entry("llm:v.gguf", true)]));
    let doc = get_capabilities(&app).await;
    assert_eq!(
        doc["features"]["vision"]["built"],
        honkbox_llm_worker::VISION_COMPILED
    );
    assert_eq!(doc["features"]["vision"]["models"], 1);
    // Default-off: no test installs `[vision]`, so the flag stays `false`
    // (the global is never published in this binary).
    assert_eq!(doc["features"]["vision"]["remote_urls"], false);
    let (_, models) = get_json(&app, "/v1/models").await;
    assert_eq!(models["data"][0]["capabilities"]["vision"], true);

    let app = app_with(catalog_with(&[llm_entry("llm:text.gguf", false)]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["vision"]["models"], 0);
}

/// The vision CHAT gate agrees with the document: the gate keys on the
/// CATALOG entry's `capabilities.vision` — exactly the flag `vision.models`
/// counts — in every build. A vision-capable entry is served (the stub
/// serves in a text-only build too; a real pipeline fails loudly at model
/// load, operator overrides win); a vision-less entry answers the named
/// 400 — in a text-only build that is the shape of every scan-derived
/// entry, since derived vision collapses without the mtmd path.
#[tokio::test]
async fn vision_chat_gate_agrees_with_document() {
    // Chat POSTs contend for the process-global GPU slot with the other
    // POSTing tests in this binary; serialize under the slot lock.
    let _slot = SLOT_LOCK.lock().await;
    let request = |model: &str| {
        json!({
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{TINY_PNG_B64}")}}
                    ]
                }
            ]
        })
    };

    // Vision-capable entry: counted, accepted in either build.
    let app = app_with(catalog_with(&[llm_entry("llm:v.gguf", true)]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["vision"]["models"], 1);
    assert_eq!(
        doc["features"]["vision"]["built"],
        honkbox_llm_worker::VISION_COMPILED
    );
    assert_eq!(doc["features"]["vision"]["remote_urls"], false);
    let (status, bytes) = post_json(&app, "/v1/chat", &request("llm:v.gguf")).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "vision-flagged entry serves: {bytes:?}"
    );

    // Vision-less entry: named 400 in either build.
    let app = app_with(catalog_with(&[llm_entry("llm:t.gguf", false)]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["vision"]["models"], 0);
    let (status, bytes) = post_json(&app, "/v1/chat", &request("llm:t.gguf")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // The native route keeps its plain-text errors (only /v1/chat/completions
    // carries the JSON envelope); the message names the vision gate.
    let text = String::from_utf8(bytes.clone()).unwrap();
    assert!(
        text.contains("not vision-capable"),
        "vision 400 names the gate: {text}"
    );
}

/// `ControlNet` honesty: the flag is `true` only when the configured SD
/// pipeline applies control images (sd-cpp backend tag) AND the catalog
/// holds conditioning targets; the stub backend (which answers the named
/// 501 for valid pairs) must advertise `false` even with targets present.
#[tokio::test]
async fn controlnet_flag_agrees_with_backend_and_catalog() {
    let entries = [sd_entry("comfy:f.safetensors"), controlnet_entry("cn:xyz")];

    // Stub backend + a ControlNet entry: counted, availability false.
    let app = app_with(catalog_with(&entries));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["controlnet"]["models"], 1);
    assert_eq!(doc["features"]["controlnet"]["available"], false);

    // sd-cpp-tagged pipeline + a ControlNet entry: available.
    let router = Arc::new(base_config(catalog_with(&entries), Arc::new(FakeSdCpp)));
    let doc = get_capabilities(&router).await;
    assert_eq!(doc["features"]["controlnet"]["models"], 1);
    assert_eq!(doc["features"]["controlnet"]["available"], true);

    // No targets: false even with the sd-cpp backend.
    let router = Arc::new(base_config(
        catalog_with(&[sd_entry("comfy:f.safetensors")]),
        Arc::new(FakeSdCpp),
    ));
    let doc = get_capabilities(&router).await;
    assert_eq!(doc["features"]["controlnet"]["models"], 0);
    assert_eq!(doc["features"]["controlnet"]["available"], false);
}

/// `vae`/`clip` honesty: the flag is `true` only when the configured SD
/// pipeline applies split-component files (sd-cpp backend tag); the stub
/// backend (which answers the named 501 for valid slugs) advertises `false`.
#[tokio::test]
async fn vae_clip_flag_agrees_with_backend() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["vae_clip"], false);

    let router = Arc::new(base_config(catalog_with(&[]), Arc::new(FakeSdCpp)));
    let doc = get_capabilities(&router).await;
    assert_eq!(doc["features"]["vae_clip"], true);
}
/// Formats are derived from the compiled encoders (sd-core
/// `OutputFormat::ALL` + the JPEG-only compression knob) and the router
/// body limit; every advertised write format must round-trip through the
/// generations route with the stub pipeline and come back in that
/// container.
#[tokio::test]
async fn formats_agree_with_compiled_encoders() {
    // Generations POSTs contend for the process-global GPU slot with the
    // other POSTing tests; serialize under the slot lock.
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[sd_entry("comfy:f.safetensors")]));
    let doc = get_capabilities(&app).await;

    let write = doc["formats"]["write"].as_array().expect("write list");
    let expected: Vec<(&str, bool)> = honkbox_sd_core::OutputFormat::ALL
        .iter()
        .map(|format| (format.name(), format.compression_applies()))
        .collect();
    let actual: Vec<(&str, bool)> = write
        .iter()
        .map(|entry| {
            (
                entry["format"].as_str().expect("format name"),
                entry["compression"].as_bool().expect("compression flag"),
            )
        })
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(doc["formats"]["read"], json!(["png"]));
    assert_eq!(doc["formats"]["limits"]["output_compression"]["min"], 0);
    assert_eq!(doc["formats"]["limits"]["output_compression"]["max"], 100);
    assert_eq!(
        doc["formats"]["limits"]["output_compression"]["applies_to"],
        "jpeg"
    );
    let expected_body_bytes = u64::try_from(routes::AUDIO_BODY_LIMIT_BYTES)
        .expect("audio ceiling fits u64")
        .max(crate::config::DEFAULT_ARTIFACT_MAX_BYTES + crate::artifacts::CHUNK_MAX_BYTES);
    assert_eq!(doc["formats"]["limits"]["body_bytes"], expected_body_bytes);

    let magics: [(&str, MagicCheck); 3] = [
        ("png", |bytes| bytes.starts_with(&[0x89, b'P', b'N', b'G'])),
        ("jpeg", |bytes| bytes.starts_with(&[0xFF, 0xD8, 0xFF])),
        ("webp", |bytes| {
            bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP"
        }),
    ];
    for (format, magic) in magics {
        let request = json!({
            "model": "comfy:f.safetensors",
            "prompt": "a b c",
            "output_format": format
        });
        let (status, bytes) = post_json(&app, "/v1/images/generations", &request).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{format} round trip: {}",
            String::from_utf8_lossy(&bytes)
        );
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let b64 = body["data"][0]["b64_json"].as_str().expect("b64_json");
        let image = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("base64 image");
        assert!(magic(&image), "{format} magic mismatch");
    }
}

/// Every `true` structural flag is backed by a real route in the generated
/// `OpenAPI` document; `video` stays `false` with no video path; the
/// capabilities DTOs are registered in the schema list.
#[tokio::test]
async fn flags_cross_check_the_openapi_document() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["jobs"], true);
    assert_eq!(doc["features"]["events"], true);
    assert_eq!(doc["features"]["lora"], true);
    assert_eq!(doc["features"]["vae_clip"], false);
    assert_eq!(doc["features"]["video"], false);
    assert_eq!(doc["features"]["decisions"], true);

    let (_, openapi) = get_json(&app, "/v1/openapi.json").await;
    let paths = openapi["paths"].as_object().expect("openapi paths");
    for required in [
        "/v1/jobs",
        "/v1/events",
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/capabilities",
        "/v1/jobs/openscad",
        "/v1/systemone",
    ] {
        assert!(paths.contains_key(required), "openapi missing {required}");
    }
    assert!(
        !paths.keys().any(|path| path.starts_with("/v1/videos")),
        "video advertised without a video job class"
    );
    let schemas = openapi["components"]["schemas"]
        .as_object()
        .expect("openapi schemas");
    assert!(schemas.contains_key("Capabilities"));
    assert!(schemas.contains_key("QueueCapabilities"));
    assert!(schemas.contains_key("OutputFormatCapability"));
    assert!(schemas.contains_key("AudioCppCapabilities"));
    assert!(schemas.contains_key("ModelModalities"));
    assert!(schemas.contains_key("SystemOneResponse"));
}

/// The auth mode reflects runtime config; the key VALUE never appears.
#[tokio::test]
async fn auth_mode_reflects_config() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["auth"]["mode"], "none");

    let mut config = base_config(catalog_with(&[]), Arc::new(honkbox_sd_core::StubPipeline));
    config.auth = AuthConfig {
        mode: AuthMode::Bearer,
        api_key_env: "HONKBOX_CAPABILITIES_TEST_KEY".to_owned(),
        jwt: crate::config::JwtConfig::default(),
    };
    // Unique env var name: no other test in this binary reads it.
    routes::set_env_var("HONKBOX_CAPABILITIES_TEST_KEY", Some("caps-test-key-value"));
    let router = Arc::new(config);
    let server = TestServer::start(salvo_app::router(&router)).await;
    let response = server
        .request(
            TestServer::client()
                .get(server.url("/v1/capabilities"))
                .header("authorization", "Bearer caps-test-key-value"),
        )
        .await;
    assert_eq!(response.status, StatusCode::OK);
    let doc: Value = serde_json::from_slice(&response.body).unwrap();
    assert_eq!(doc["auth"]["mode"], "bearer");
    let text = serde_json::to_string(&doc).unwrap();
    assert!(!text.contains("caps-test-key-value"), "key value leaked");
    server.shutdown().await;
}

/// Queue knobs are read LIVE from the admission config and the resource
/// ledger: per-kind caps + TTL, the wait bound, and the `Retry-After` hint
/// all match what a 429 client actually experiences.
#[tokio::test]
async fn queue_knobs_read_live_ledger_and_admission() {
    let _slot = SLOT_LOCK.lock().await;
    admission::configure(Duration::from_secs(7));
    let sd_slot = ResourceKind::ALL
        .iter()
        .position(|kind| *kind == ResourceKind::Sd)
        .expect("sd in ALL");
    let mut ledger_config = honkbox_residency::LedgerConfig::new();
    ledger_config.capacities.gpu_slots = 2;
    ledger_config.kinds[sd_slot].queue_cap = 3;
    ledger_config.kinds[sd_slot].ttl = Duration::from_secs(7);
    honkbox_residency::global().configure(ledger_config);

    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["queue"]["gpu_slots"], 2);
    assert_eq!(doc["queue"]["queue_wait_secs"], 7);
    assert_eq!(
        doc["queue"]["retry_after_secs"],
        admission::RETRY_AFTER_HINT_SECS
    );
    let kinds = doc["queue"]["kinds"].as_array().expect("kind rows");
    let sd_row = kinds
        .iter()
        .find(|row| row["kind"] == "sd")
        .expect("sd row");
    assert_eq!(sd_row["queue_cap"], 3);
    assert_eq!(sd_row["ttl_secs"], 7);
    let labels: Vec<&str> = kinds
        .iter()
        .map(|row| row["kind"].as_str().unwrap())
        .collect();
    assert_eq!(labels.len(), honkbox_residency::ResourceKind::ALL.len());

    // Reset the process globals for any remaining tests.
    admission::configure(Duration::ZERO);
    honkbox_residency::global().configure(honkbox_residency::LedgerConfig::new());
}

/// The queue rows agree with the MOUNTED routes: a kind whose capacity a
/// route admits is advertised as callable, a kind with no admitting route
/// is a RESERVED row (capacity only — the closed job registry has no job
/// of that kind). The test fails when a reserved row is advertised as
/// callable, and when a row claims a route the generated `OpenAPI`
/// document does not serve.
#[tokio::test]
async fn reserved_rows_agree_with_the_admitting_routes() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    let (_, openapi) = get_json(&app, "/v1/openapi.json").await;
    let paths = openapi["paths"].as_object().expect("openapi paths");
    let rows = doc["queue"]["kinds"].as_array().expect("kind rows");
    assert_eq!(rows.len(), ResourceKind::ALL.len());
    for row in rows {
        let label = row["kind"].as_str().expect("kind label");
        let reserved = row["reserved"].as_bool().expect("reserved flag");
        let kind = ResourceKind::from_label(label).expect("known kind");
        match routes::admitting_route(kind) {
            Some(path) => {
                assert!(
                    !reserved,
                    "{label} has the admitting route {path} but is advertised as reserved"
                );
                assert!(
                    paths.contains_key(path),
                    "{label} claims {path}, which the openapi document does not serve"
                );
            }
            None => assert!(
                reserved,
                "{label} has no admitting route but is advertised as callable"
            ),
        }
    }
}

/// `QueueSnapshot::resources` is purely additive in the contract: the
/// pre-existing queue fields keep their schema, the snapshot schemas are
/// registered, and the capacity byte/thread fields are nullable (an
/// unmanaged ledger budget is `null`, never a zero budget).
#[tokio::test]
async fn queue_snapshot_resources_are_additive_in_openapi() {
    let app = app_with(catalog_with(&[]));
    let (status, openapi) = get_json(&app, "/v1/openapi.json").await;
    assert_eq!(status, StatusCode::OK);
    let schemas = openapi["components"]["schemas"]
        .as_object()
        .expect("schemas");
    let queue = &schemas["QueueSnapshot"]["properties"];
    for field in ["jobs", "gpu_slots", "queued", "queue_wait_secs"] {
        assert!(queue.get(field).is_some(), "QueueSnapshot lost {field}");
    }
    let resources = &queue["resources"];
    assert_eq!(
        resources["$ref"],
        "#/components/schemas/LedgerResourceSnapshot"
    );
    for name in [
        "LedgerResourceSnapshot",
        "LedgerKindResources",
        "CommittedResources",
        "ResourceAmounts",
    ] {
        assert!(schemas.contains_key(name), "missing schema {name}");
    }
    let snapshot = &schemas["LedgerResourceSnapshot"]["properties"];
    assert_eq!(snapshot["per_kind"]["type"], "array");
    assert_eq!(
        snapshot["committed"]["$ref"],
        "#/components/schemas/CommittedResources"
    );
    let capacities = &schemas["ResourceAmounts"]["properties"];
    assert!(capacities["vram_bytes"].to_string().contains("null"));
    assert!(capacities["cpu_threads"].to_string().contains("null"));
    let committed = &schemas["CommittedResources"]["properties"];
    assert!(!committed["vram_bytes"].to_string().contains("null"));
}
/// With no startup probe installed, the capability document still reports
/// every known tool — honestly marked missing — in registry order.
#[tokio::test]
async fn capabilities_report_external_tools_without_probing() {
    let _slot = SLOT_LOCK.lock().await;
    let doc = get_capabilities(&app_with(catalog_with(&[]))).await;
    let tools = doc["external_tools"]["tools"]
        .as_array()
        .expect("external tools");
    let ids: Vec<&str> = tools
        .iter()
        .map(|tool| tool["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        [
            "blender",
            "comfyui",
            "materialmaker",
            "splat_renderer",
            "shader_validator",
            "unirig",
            "openscad",
            "sbsrender",
            "llama_server",
            "tesseract",
            "ffmpeg",
            "ffprobe"
        ]
    );
    // No probed Blender → the feature flag is false (the same truth the
    // job route's named 501 enforces).
    assert_eq!(doc["features"]["blender"], false);
    assert_eq!(doc["features"]["openscad"], false);
    for tool in tools {
        assert_eq!(tool["available"], false);
        assert_eq!(tool["unavailable"], "not installed");
        assert_eq!(&tool["capabilities"], &json!([]));
    }
}

/// One probed-or-missing tool status in registry order.
fn probe_status(id: ToolId, available: bool) -> Status {
    Status {
        id,
        version: available.then(|| "4.5.15".to_owned()),
        capabilities: Vec::new(),
        devices: Vec::new(),
        unavailable: (!available).then_some(Unavailable::NotInstalled),
    }
}

/// The `blender` feature flag agrees with the probe registry on BOTH
/// branches: no startup probe (or a probe that found nothing) → `false` —
/// the same truth the job route's named 501 enforces — and a probed,
/// available engine → `true`, reported with its version. The injection
/// swaps the shared registry cache, so it holds `SLOT_LOCK` and restores
/// the unprobed state before returning.
#[tokio::test]
async fn blender_flag_agrees_with_the_probe_registry() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[]));

    // False: this binary never ran the startup probe.
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["blender"], false);

    // Still false when a registry exists but its Blender probe found
    // nothing: presence without a proven engine is not availability.
    routes::set_registry_for_tests(Some(Registry::from_statuses(
        ProbeConfig::default(),
        vec![
            probe_status(ToolId::Blender, false),
            probe_status(ToolId::ComfyUi, false),
        ],
    )))
    .await;
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["blender"], false);

    // True: a probed, available engine.
    routes::set_registry_for_tests(Some(Registry::from_statuses(
        ProbeConfig::default(),
        vec![
            probe_status(ToolId::Blender, true),
            probe_status(ToolId::ComfyUi, false),
        ],
    )))
    .await;
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["blender"], true);
    let tools = doc["external_tools"]["tools"].as_array().expect("tools");
    assert_eq!(tools[0]["available"], true);
    assert_eq!(tools[0]["version"], "4.5.15");

    // Restore the unprobed cache for the other tests in this binary.
    routes::set_registry_for_tests(None).await;
}

/// The advertised Blender bounds are the values the job route enforces.
/// A changed route constant must break this test, and nothing unenforced
/// (notably a poly-count cap) may be advertised.
#[tokio::test]
async fn blender_limits_match_enforced_route_bounds() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    let limits = doc["blender_limits"].as_object().expect("blender_limits");
    let expected = routes::blender::limits();
    assert_eq!(limits["max_input_bytes"], json!(expected.max_input_bytes));
    assert_eq!(limits["max_output_bytes"], json!(expected.max_output_bytes));
    assert_eq!(
        limits["default_timeout_secs"],
        json!(expected.default_timeout_secs)
    );
    assert_eq!(limits["max_timeout_secs"], json!(expected.max_timeout_secs));
    assert!(limits.get("poly_count").is_none());
}

/// The advertised `OpenSCAD` bounds are the values the typed route enforces.
#[tokio::test]
async fn openscad_limits_match_enforced_route_bounds() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    let limits = doc["openscad_limits"].as_object().expect("openscad_limits");
    let expected = routes::openscad::limits();
    assert_eq!(limits["max_output_bytes"], json!(expected.max_output_bytes));
    assert_eq!(
        limits["default_timeout_secs"],
        json!(expected.default_timeout_secs)
    );
    assert_eq!(limits["max_timeout_secs"], json!(expected.max_timeout_secs));
    assert_eq!(limits["min_dimension_mm"], json!(expected.min_dimension_mm));
    assert_eq!(limits["max_dimension_mm"], json!(expected.max_dimension_mm));
    assert_eq!(limits["min_segments"], json!(expected.min_segments));
    assert_eq!(limits["max_segments"], json!(expected.max_segments));
}

#[tokio::test]
async fn openscad_flag_agrees_with_the_probe_registry() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[]));
    assert_eq!(get_capabilities(&app).await["features"]["openscad"], false);

    for available in [false, true] {
        routes::set_registry_for_tests(Some(Registry::from_statuses(
            ProbeConfig::default(),
            vec![Status {
                id: ToolId::OpenScad,
                version: available.then(|| "2025.01".to_owned()),
                capabilities: if available {
                    vec![honkbox_external_tools::Capability::ParametricMesh]
                } else {
                    Vec::default()
                },
                devices: Vec::new(),
                unavailable: (!available).then_some(Unavailable::NotInstalled),
            }],
        )))
        .await;
        let doc = get_capabilities(&app).await;
        assert_eq!(doc["features"]["openscad"], available);
        let tool = doc["external_tools"]["tools"]
            .as_array()
            .expect("tools")
            .iter()
            .find(|tool| tool["id"] == "openscad")
            .expect("OpenSCAD row");
        assert_eq!(tool["available"], available);
        assert_eq!(
            tool["capabilities"],
            if available {
                json!(["parametric_mesh"])
            } else {
                json!([])
            }
        );
    }
    routes::set_registry_for_tests(None).await;
}

#[tokio::test]
async fn external_tool_routes_name_missing_tools() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[]));
    let (status, body) = get_json(&app, "/v1/external-tools").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["tools"].as_array().unwrap().len(), 12);

    let (status, body) = get_text(&app, "/v1/external-tools/blender").await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(body.contains("blender"), "{body}");
    assert!(body.contains("not installed"), "{body}");

    let (status, body) = get_text(&app, "/v1/external-tools/openscad").await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(body.contains("openscad"), "{body}");
    assert!(body.contains("not installed"), "{body}");

    let (status, body) = get_text(&app, "/v1/external-tools/sbsrender").await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(body.contains("sbsrender"), "{body}");
    assert!(body.contains("not installed"), "{body}");

    let (status, _) = get_text(&app, "/v1/external-tools/unknown").await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // No registry installed: reloading is a cheap no-op, never a probe.
    assert_eq!(
        post_empty(&app, "/v1/external-tools/reload").await,
        StatusCode::OK
    );
}

/// The opt-in external binaries are advertised as named rows even when no
/// binary is configured. The shader route follows the host probe: a named 501
/// when absent, a real verdict when a validator is installed.
#[tokio::test]
async fn opt_in_external_tools_are_named_and_unavailable() {
    let _slot = SLOT_LOCK.lock().await;
    let app = app_with(catalog_with(&[]));

    let (status, body) = get_json(&app, "/v1/external-tools").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let tools = body["tools"].as_array().expect("tools");
    for id in ["splat_renderer", "shader_validator", "unirig"] {
        let row = tools
            .iter()
            .find(|tool| tool["id"].as_str() == Some(id))
            .unwrap_or_else(|| panic!("{id} row missing"));
        assert_eq!(row["available"], false, "{id}");
        assert_eq!(row["unavailable"], "not installed", "{id}");
        assert_eq!(row["capabilities"], json!([]), "{id}");
        assert_eq!(row["version"], Value::Null, "{id}");
    }

    let (status, body) = get_text(&app, "/v1/external-tools/splat_renderer").await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(
        body.contains("splat_renderer") && body.contains("not installed"),
        "{body}"
    );

    let (status, bytes) = post_json(
        &app,
        "/v1/shader-validate",
        &json!({"shader": "shader_type spatial;"}),
    )
    .await;
    let body: Value = serde_json::from_slice(&bytes).expect("json response");
    // The route probes the real binary per request: a host with Godot
    // installed answers honestly with a verdict, not the absent-tool 501.
    let probe = honkbox_external_tools::shader_validate::status(
        &honkbox_external_tools::shader_validate::binary(),
        Duration::from_secs(2),
    );
    if probe.is_available() {
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["tool"], "shader_validator");
        assert!(body.get("valid").is_some(), "{body}");
    } else {
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert_eq!(body["error"]["code"], "shader_validator_unavailable");
        assert!(
            body["error"]["message"].as_str().is_some_and(|message| {
                message.contains("not installed") || message.contains("probe failed")
            }),
            "{body}"
        );
    }
}

/// Default (feature-off) snapshot: the stub pipeline serves canned systemone
/// decisions (so `features.decisions` is true here) but no audio.cpp
/// family this binary cannot load.
#[cfg(not(feature = "audio-cpp"))]
#[tokio::test]
async fn audio_cpp_feature_off_snapshot_is_honest() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["decisions"], true);
    // No ranker model is configured in this harness: the flag must not
    // promise a route that answers the named 501. `python_sidecar` stays
    // bound to the Python switch (also off here).
    assert_eq!(doc["features"]["rerank"], false);
    assert_eq!(doc["features"]["python_sidecar"], false);
    // No swap manager in this harness: the unload/readout routes have no
    // warm set to act on.
    assert_eq!(doc["features"]["residency_control"], false);
    assert_eq!(
        doc["features"]["audio_cpp"],
        json!({"built": false, "stt_families": [], "tts_families": [], "diarization": []})
    );
}

/// With no ranker model configured, the flag is false and the route answers
/// the same named 501 — no slot, job dir or sidecar child is touched.
#[tokio::test]
async fn unconfigured_rerank_flag_and_route_agree() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["rerank"], false);

    let (status, bytes) = post_json(
        &app,
        "/v1/rerank",
        &json!({"query": "q", "texts": ["alpha", "beta"]}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    let body = String::from_utf8_lossy(&bytes);
    assert!(
        body.contains("rerank unavailable: no ranker model configured"),
        "{body}"
    );
}

/// Feature-on assertion (run with `--features audio-cpp`): the one compiled
/// ASR family is advertised; no TTS family is invented.
#[cfg(feature = "audio-cpp")]
#[tokio::test]
async fn audio_cpp_feature_on_snapshot_is_honest() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["audio_cpp"]["built"], true);
    assert_eq!(
        doc["features"]["audio_cpp"]["stt_families"],
        json!(["qwen3_asr"])
    );
    assert_eq!(doc["features"]["audio_cpp"]["tts_families"], json!([]));
}

/// Drift guard for either feature set: the wire document reads the worker's
/// own compile tables, never a hand-written copy.
#[tokio::test]
async fn audio_cpp_families_come_from_the_worker_tables() {
    let app = app_with(catalog_with(&[]));
    let doc = get_capabilities(&app).await;
    let audio = &doc["features"]["audio_cpp"];
    assert_eq!(
        audio["built"],
        json!(honkbox_audio_worker::AUDIOCPP_COMPILED)
    );
    assert_eq!(
        audio["stt_families"],
        json!(honkbox_audio_worker::AUDIOCPP_STT_FAMILIES)
    );
    assert_eq!(
        audio["tts_families"],
        json!(honkbox_audio_worker::AUDIOCPP_TTS_FAMILIES)
    );
    // TASK-audiocpp-diarization: the diarization family list is the worker's
    // own table too, so a listed family is exactly what the route can load.
    assert_eq!(
        audio["diarization"],
        json!(honkbox_audio_worker::AUDIOCPP_DIAR_FAMILIES)
    );

    assert_eq!(
        audio["tts_families"]
            .as_array()
            .expect("tts list")
            .as_slice(),
        &[] as &[serde_json::Value]
    );
}

/// The additive modality block follows the on-disk kind and the resolved
/// capabilities; the loop-lore flat list stays untouched. Unknown kinds
/// degrade to empty lists instead of an error.
#[tokio::test]
#[allow(clippy::too_many_lines)] // one contract table, one flat-list assertion
async fn catalog_modalities_match_kinds_and_keep_the_flat_list() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-modalities-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
    for rel in [
        "llm/chat.gguf",
        "llm/vision.gguf",
        "comfy/checkpoints/sd.safetensors",
        "comfy/embeddings/embed.bin",
        "comfy/controlnet/control.safetensors",
        "comfy/vae/vae.safetensors",
        "comfy/loras/lora.safetensors",
        "stt/whisper.gguf",
        "tts/kokoro.safetensors",
    ] {
        let path = dir.join(rel);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("model dir");
        std::fs::write(path, b"x").expect("model file");
    }

    let mut app_config = base_config(
        ModelCatalog {
            object: "list".to_owned(),
            data: Vec::new(),
        },
        Arc::new(honkbox_sd_core::StubPipeline),
    );
    app_config.roots = honkbox_registry::ModelRoots {
        llm_dirs: vec![dir.join("llm")],
        comfyui_dirs: vec![dir.join("comfy")],
        stt_dirs: vec![dir.join("stt")],
        tts_dirs: vec![dir.join("tts")],
        ocr_dirs: Vec::new(),
    };
    app_config.model_entries = vec![config::ModelEntryConfig {
        advertise_as: None,
        slug: Some("llm:vision.gguf".to_owned()),
        file_match: None,
        aliases: Vec::new(),
        capabilities: config::ModelCapabilitiesOverride {
            vision: Some(true),
            ..Default::default()
        },
    }];
    let app = Arc::new(app_config);
    assert_eq!(post_empty(&app, "/v1/models/refresh").await, StatusCode::OK);
    let (status, body) = get_json(&app, "/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    let entry = |slug: &str| {
        body["data"]
            .as_array()
            .expect("catalog data")
            .iter()
            .find(|entry| entry["slug"] == slug)
            .unwrap_or_else(|| panic!("missing {slug}"))
    };
    let modality = |slug: &str| entry(slug)["modality"].clone();

    assert_eq!(
        modality("llm:chat.gguf"),
        json!({"input":["text"],"output":["text"]})
    );
    assert_eq!(entry("llm:chat.gguf")["modalities"], json!(["text"]));
    assert_eq!(
        modality("llm:vision.gguf"),
        json!({"input":["text","image"],"output":["text"]})
    );
    assert_eq!(
        entry("llm:vision.gguf")["modalities"],
        json!(["text", "vision"])
    );
    assert_eq!(
        modality("comfy:checkpoints/sd.safetensors"),
        json!({"input":["text"],"output":["image"]})
    );
    assert_eq!(
        modality("stt:whisper.gguf"),
        json!({"input":["audio"],"output":["text"]})
    );
    assert_eq!(
        modality("tts:kokoro.safetensors"),
        json!({"input":["text"],"output":["audio"]})
    );
    assert_eq!(
        modality("comfy:embeddings/embed.bin"),
        json!({"input":["text"],"output":[]})
    );
    for slug in [
        "comfy:controlnet/control.safetensors",
        "comfy:vae/vae.safetensors",
        "comfy:loras/lora.safetensors",
    ] {
        assert_eq!(modality(slug), json!({"input":[],"output":[]}), "{slug}");
    }
    std::fs::remove_dir_all(&dir).expect("cleanup");
}

/// Cross-repo key-path contract (TASK-capabilities-golden-fixture). Values
/// vary by feature set and probe state and are asserted by the dedicated
/// tests above; the path set must not drift silently between repos.
fn capability_paths(value: &Value, prefix: &str, out: &mut Vec<String>) {
    let Some(map) = value.as_object() else {
        out.push(prefix.to_owned());
        return;
    };
    for (key, child) in map {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        if child.is_object() {
            capability_paths(child, &path, out);
        } else {
            out.push(path);
        }
    }
}

#[tokio::test]
async fn capabilities_key_paths_match_golden_fixture() {
    let _guard = SLOT_LOCK.lock().await;
    let doc = get_capabilities(&app_with(catalog_with(&[]))).await;
    let mut paths = Vec::new();
    capability_paths(&doc, "", &mut paths);
    paths.sort_unstable();
    let actual = paths.join("\n");
    let expected = include_str!("fixtures/capabilities-v1.paths");
    assert_eq!(
        actual,
        expected.trim_end(),
        "\nactual contract paths:\n{actual}\n"
    );
}

/// Minimal `LlmPipeline` reporting `backend_id() == "ash-llm"` so the
/// capabilities contract test can verify Ash LLM honesty without a GPU or
/// the opt-in `ash-llm` feature.
struct FakeAshLlm;

impl honkbox_llm_worker::LlmPipeline for FakeAshLlm {
    fn complete(
        &self,
        _req: &honkbox_llm_worker::ChatRequest,
    ) -> Result<honkbox_llm_worker::ChatResponse, honkbox_llm_worker::LlmError> {
        Err(honkbox_llm_worker::LlmError::Load(
            "ash-llm placeholder".to_owned(),
        ))
    }

    fn complete_stream(
        &self,
        _req: &honkbox_llm_worker::ChatRequest,
        _sink: &mut dyn FnMut(&str),
    ) -> Result<honkbox_llm_worker::ChatResponse, honkbox_llm_worker::LlmError> {
        Err(honkbox_llm_worker::LlmError::Load(
            "ash-llm placeholder".to_owned(),
        ))
    }

    fn backend_id(&self) -> &'static str {
        "ash-llm"
    }
}

/// TASK-ash-llm-capabilities-honesty: when the Ash LLM backend serves chat,
/// llama.cpp-only knobs (`spec_decoding`, `kv_quant`, `moe_cache`) plus
/// unimplemented `vision` and `tools` surfaces report false/absent, and
/// chat requests asking for those features fail closed with 400.
#[tokio::test]
async fn ash_llm_capabilities_are_honest() {
    let _guard = SLOT_LOCK.lock().await;
    let mut cfg = base_config(
        catalog_with(&[llm_entry("llm:v.gguf", true)]),
        Arc::new(honkbox_sd_core::StubPipeline),
    );
    cfg.llm = Arc::new(FakeAshLlm);
    let app = Arc::new(cfg);

    let doc = get_capabilities(&app).await;
    assert_eq!(doc["features"]["spec_decoding"]["enabled"], false);
    assert_eq!(doc["features"]["spec_decoding"]["max_draft"], 0);
    assert_eq!(doc["features"]["spec_decoding"]["modes"], json!([]));
    assert_eq!(doc["features"]["kv_quant"], json!([]));
    assert_eq!(doc["features"]["moe_cache"], false);
    assert_eq!(doc["features"]["vision"]["built"], false);
    assert_eq!(doc["features"]["vision"]["models"], 0);
    assert!(
        doc.get("tools").is_none(),
        "Ash LLM must omit tool-calling capability until implemented: {doc}"
    );
}
// FEAT-qwen4-capabilities-advertisement: the capability surface stays
// architecture-agnostic. The same fixture module the registry/worker gates
// use is included here by path, so these assertions talk about the same
// bytes without adding a dev-dependency or a generated file.
#[path = "../../registry/src/fixtures.rs"]
mod qwen4_fixtures;

struct Qwen4Root(std::path::PathBuf);

impl Qwen4Root {
    fn new(files: &[(&str, &[u8])]) -> Self {
        let dir = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!(
                "honkbox-qwen4-caps-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .expect("clock")
                    .as_nanos()
            ));
        for (name, bytes) in files {
            let path = dir.join(name);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
            std::fs::write(&path, bytes).expect("write fixture");
        }
        Self(dir)
    }

    fn catalog(&self) -> ModelCatalog {
        let found = honkbox_registry::scan_roots(&honkbox_registry::ModelRoots {
            llm_dirs: vec![self.0.clone()],
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        });
        routes::build_catalog(&found, &routes::ModelBindings::default())
    }
}

impl Drop for Qwen4Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The published `mmproj-Qwen4-35B-A3B-Q8_0.gguf` header: `clip`/`mmproj`
/// with a `Q8_0` quant number, no weights. Only the sibling name and type
/// drive the catalog's vision flag.
fn qwen4_mmproj() -> qwen4_fixtures::GgufHeader {
    qwen4_fixtures::GgufHeader::new()
        .str("general.architecture", "clip")
        .str("general.type", "mmproj")
        .str("general.name", "Qwen4-35B-A3B")
        .u32("general.file_type", 7)
}

#[tokio::test]
async fn qwen4exp_vision_follows_the_mmproj_sibling_and_build_feature() {
    let _guard = SLOT_LOCK.lock().await;
    let main_name = "Qwen4-35B-A3B-Q4_K_M.gguf";
    let main = qwen4_fixtures::qwen4_35b_a3b().bytes();
    let projector = qwen4_mmproj().bytes();
    for with_sibling in [true, false] {
        let files: Vec<(&str, &[u8])> = if with_sibling {
            vec![
                (main_name, main.as_slice()),
                ("mmproj-Qwen4-35B-A3B-Q8_0.gguf", projector.as_slice()),
            ]
        } else {
            vec![(main_name, main.as_slice())]
        };
        let root = Qwen4Root::new(&files);
        let catalog = root.catalog();
        assert_eq!(catalog.data.len(), if with_sibling { 2 } else { 1 });
        let chat = catalog
            .data
            .iter()
            .find(|entry| entry.slug.ends_with(main_name))
            .expect("chat entry");
        assert_eq!(chat.kind, ModelKind::Llm);
        assert!(chat.capabilities.chat);
        let vision = with_sibling && honkbox_llm_worker::VISION_COMPILED;
        assert_eq!(chat.capabilities.vision, vision, "sibling={with_sibling}");
        assert_eq!(chat.modality.input.contains(&"image".to_owned()), vision);
        if with_sibling {
            let proj = catalog
                .data
                .iter()
                .find(|entry| entry.slug.contains("mmproj"))
                .expect("projector entry");
            assert_eq!(proj.kind, ModelKind::VisionProjector);
            assert!(!proj.capabilities.chat);
        }
        // `models show --json` and `GET /v1/models` print the arch verbatim.
        let json = serde_json::to_value(chat).expect("serialize catalog entry");
        assert_eq!(json["metadata"]["architecture"], "qwen4exp");
        assert_eq!(json["metadata"]["context_length"], 1_048_576u64);

        let app = Arc::new(base_config(
            catalog,
            Arc::new(honkbox_sd_core::StubPipeline),
        ));
        let doc = get_capabilities(&app).await;
        assert_eq!(
            doc["features"]["vision"]["built"],
            honkbox_llm_worker::VISION_COMPILED
        );
        assert_eq!(
            doc["features"]["vision"]["models"],
            i32::from(vision),
            "sibling={with_sibling}"
        );
    }
}

#[test]
fn qwen4_feature_flags_are_compile_truth_without_an_arch_allowlist() {
    let configured = honkbox_llm_worker::MoeCacheSettings {
        bytes: Some(64 << 20),
        cpu_share: None,
    };
    assert!(!routes::capabilities::moe_cache_feature(false, &configured));
    assert_eq!(
        routes::capabilities::moe_cache_feature(
            honkbox_llm_worker::MOE_CACHE_COMPILED,
            &configured
        ),
        honkbox_llm_worker::MOE_CACHE_COMPILED
    );
    assert!(!routes::capabilities::moe_cache_feature(
        honkbox_llm_worker::MOE_CACHE_COMPILED,
        &honkbox_llm_worker::MoeCacheSettings::default()
    ));

    let modes =
        routes::capabilities::spec_decode_modes(routes::capabilities::SPEC_DECODE_COMPILED, true);
    if routes::capabilities::SPEC_DECODE_COMPILED {
        assert!(modes.contains(&"mtp"), "Qwen4 MTP is a compiled draft mode");
        assert!(modes.contains(&"dflash"));
    } else {
        assert_eq!(modes.len(), 0);
    }
    assert!(
        routes::capabilities::spec_decode_modes(true, false).is_empty(),
        "a non-llama.cpp backend cannot wire llama.cpp draft sessions"
    );
}

// FEAT-llm-landscape-multimodal-capabilities: no per-family allowlist.
// Vision is lighted by an mmproj sibling and the compile probe only;
// audio present in a projector header is NOT advertised because no
// vendored llama.cpp path in this build has been smoked for audio input.
#[tokio::test]
async fn landscape_multimodal_capabilities_are_honest() {
    let _guard = SLOT_LOCK.lock().await;
    let cases: Vec<(&str, qwen4_fixtures::GgufHeader, &str, &str)> = vec![
        (
            "gemma-4-E2B-it-Q4_K_M.gguf",
            qwen4_fixtures::gemma4_e2b(),
            "mmproj-gemma-4-E2B-it-Q8_0.gguf",
            "gemma-4-E2B-it",
        ),
        (
            "gemma-4-E4B-it-Q4_0.gguf",
            qwen4_fixtures::gemma4_e4b(),
            "mmproj-gemma-4-E4B-it-Q8_0.gguf",
            "gemma-4-E4B-it",
        ),
        (
            "Qwen3.8-27B-Q4_K_M.gguf",
            qwen4_fixtures::qwen35_27b(),
            "mmproj-Qwen3.8-27B-Q8_0.gguf",
            "Qwen3.8-27B",
        ),
        (
            "LFM3-Omni-2B-Q4_K_M.gguf",
            qwen4_fixtures::lfm3_omni_2b(),
            "mmproj-LFM3-Omni-2B-Q8_0.gguf",
            "LFM3 Omni 2B",
        ),
    ];
    for (target_name, target, projector_name, projector_identity) in cases {
        let target_bytes = target.bytes();
        let projector_bytes = qwen4_fixtures::mmproj(projector_identity, 7).bytes();
        let root = Qwen4Root::new(&[
            (target_name, target_bytes.as_slice()),
            (projector_name, projector_bytes.as_slice()),
        ]);
        let catalog = root.catalog();
        assert_eq!(catalog.data.len(), 2, "{target_name}: {catalog:?}");
        let chat = catalog
            .data
            .iter()
            .find(|entry| entry.slug.ends_with(target_name))
            .expect("chat entry");
        assert_eq!(chat.kind, ModelKind::Llm, "{target_name}");
        assert!(chat.capabilities.chat, "{target_name}");
        assert_eq!(
            chat.capabilities.vision,
            honkbox_llm_worker::VISION_COMPILED,
            "{target_name}"
        );
        assert_eq!(
            chat.modality.input.contains(&"image".to_owned()),
            honkbox_llm_worker::VISION_COMPILED,
            "{target_name}"
        );
        assert!(
            !chat.modality.input.contains(&"audio".to_owned()),
            "{target_name}: audio input is not smoked, so it must not be advertised"
        );
        assert!(catalog.data.iter().any(|entry| {
            entry.slug.ends_with(projector_name)
                && entry.kind == ModelKind::VisionProjector
                && !entry.capabilities.chat
        }));

        let app = Arc::new(base_config(
            catalog,
            Arc::new(honkbox_sd_core::StubPipeline),
        ));
        let doc = get_capabilities(&app).await;
        assert_eq!(
            doc["features"]["vision"]["built"],
            honkbox_llm_worker::VISION_COMPILED
        );
        assert_eq!(
            doc["features"]["vision"]["models"],
            i32::from(honkbox_llm_worker::VISION_COMPILED),
            "{target_name}"
        );
    }
}

/// The downloads capability rows (FEAT-downloads-provider-capability-
/// surface): implemented providers carry their real integrity/resume
/// facts, reserved providers are honestly marked not implemented, and the
/// block is published only on `/v1/capabilities` (the `/v1/downloads*`
/// prefix stays all-admin verb routes, never a capability document).
#[tokio::test]
async fn downloads_capability_rows_are_honest() {
    let _guard = SLOT_LOCK.lock().await;
    let doc = get_capabilities(&app_with(catalog_with(&[]))).await;
    let rows = doc
        .get("downloads")
        .and_then(|block| block.get("providers"))
        .and_then(|providers| providers.as_array())
        .expect("downloads.providers array");
    let by_provider: std::collections::HashMap<&str, &Value> = rows
        .iter()
        .map(|row| (row["provider"].as_str().expect("provider id"), row))
        .collect();
    assert_eq!(
        by_provider.len(),
        9,
        "every DownloadProvider variant has a row"
    );

    let hf = by_provider["hf"];
    assert_eq!(hf["implemented"], json!(true));
    assert_eq!(hf["integrity"], json!("digest"));
    assert_eq!(hf["resume"], json!(true));
    assert_eq!(hf["rate_limit_policy"], json!("none"));

    let direct = by_provider["direct"];
    assert_eq!(direct["implemented"], json!(true));
    assert_eq!(direct["integrity"], json!("etag_only"));
    assert_eq!(direct["resume"], json!(true));

    let polyhaven = by_provider["polyhaven"];
    assert_eq!(polyhaven["implemented"], json!(true));
    assert_eq!(polyhaven["integrity"], json!("none"));
    assert_eq!(polyhaven["resume"], json!(true));

    let github_release = by_provider["github_release"];
    assert_eq!(github_release["implemented"], json!(true));
    assert_eq!(github_release["integrity"], json!("digest"));
    assert_eq!(github_release["resume"], json!(true));
    assert_eq!(github_release["rate_limit_policy"], json!("none"));

    let model_scope = by_provider["model_scope"];
    assert_eq!(model_scope["implemented"], json!(true));
    assert_eq!(model_scope["integrity"], json!("digest"));
    assert_eq!(model_scope["resume"], json!(true));

    let zenodo = by_provider["zenodo"];
    assert_eq!(zenodo["implemented"], json!(true));
    assert_eq!(zenodo["integrity"], json!("none"));
    assert_eq!(zenodo["resume"], json!(true));

    let ambient_cg = by_provider["ambient_cg"];
    assert_eq!(ambient_cg["implemented"], json!(true));
    assert_eq!(ambient_cg["integrity"], json!("none"));
    assert_eq!(ambient_cg["resume"], json!(true));

    for reserved in ["comfyui_node", "llama_server"] {
        let row = by_provider[reserved];
        assert_eq!(row["implemented"], json!(false), "{reserved} is reserved");
        assert_eq!(row["integrity"], json!("none"));
        assert_eq!(row["resume"], json!(false));
    }
}
