//! Integration suite for TASK-inference-cache-correctness: the chat and
//! embedding caches are keyed by verified content identity, so a same-path
//! weight replacement, a changed sibling mmproj, a catalog re-point, or a
//! changed output-affecting option reloads instead of replaying a stale
//! pipeline, and a replacement racing a load never commits bytes A under
//! identity B.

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
#[allow(dead_code)]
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

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use honkbox_api_types::{KeepAlive, ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::{
    ChatRequest, ChatResponse, EmbedPipeline, LlmError, LlmPipeline, StubLlm,
};
use listener::TestServer;
use routes::{AppConfig, AuthConfig};
use salvo::http::StatusCode;
use swap::{CachePolicy, EmbedCache, EmbedLoader, LlmLoader, SwapError, SwapManager, SwapSettings};

/// Serializes the residency-slot tests: they share the process-global GPU
/// slot, and cargo runs test fns in parallel threads.
static SLOT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Construction/drop counters: `loads` counts constructions, `live` the
/// pipelines not yet dropped.
#[derive(Debug, Default)]
struct Probe {
    loads: AtomicU64,
    live: AtomicU64,
}

/// A pipeline that answers with the file bytes it was loaded from — the
/// response body names the exact generation on disk.
struct FileLlm {
    text: String,
    probe: Arc<Probe>,
}

impl Drop for FileLlm {
    fn drop(&mut self) {
        self.probe.live.fetch_sub(1, Ordering::Relaxed);
    }
}

impl LlmPipeline for FileLlm {
    fn complete(&self, _req: &ChatRequest) -> Result<ChatResponse, LlmError> {
        Ok(ChatResponse {
            backend_id: "file-backed".to_owned(),
            text: self.text.clone(),
            tokens: 0,
            prompt_tokens: 0,
            tool_calls: Vec::new(),
            millis: 0,
            ..ChatResponse::default()
        })
    }

    fn complete_stream(
        &self,
        req: &ChatRequest,
        _sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        self.complete(req)
    }

    fn backend_id(&self) -> &'static str {
        "file-backed"
    }
}

/// Optional `on_load` hook type (fires before the loader reads the file).
type LoadHook = Arc<dyn Fn() + Send + Sync>;

/// Loader that resolves the slug through the shared catalog snapshot and
/// answers with the weights file's bytes; `hook` runs before each read so
/// a test can race the load with a replacement.
fn file_loader(
    catalog: &Arc<RwLock<Arc<ModelCatalog>>>,
    probe: &Arc<Probe>,
    hook: Option<LoadHook>,
) -> LlmLoader {
    let catalog = Arc::clone(catalog);
    let probe = Arc::clone(probe);
    Arc::new(move |slug: &str, _: Option<honkbox_llm_worker::KvQuant>| {
        if let Some(hook) = &hook {
            hook();
        }
        let path = catalog
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .data
            .iter()
            .find(|entry| entry.id == slug || entry.slug == slug)
            .map(|entry| entry.path.clone())
            .ok_or_else(|| SwapError::UnknownSlug(format!("unknown model {slug:?}")))?;
        let text = fs::read_to_string(&path)
            .map_err(|err| SwapError::Load(format!("reading {path:?} failed: {err}")))?;
        probe.loads.fetch_add(1, Ordering::Relaxed);
        probe.live.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(FileLlm {
            text,
            probe: Arc::clone(&probe),
        }) as Arc<dyn LlmPipeline>)
    })
}

fn settings(max_loaded: usize) -> SwapSettings {
    SwapSettings {
        llm_ttl: Duration::from_secs(3600),
        llm_max_loaded: max_loaded,
        max_ttl: Duration::from_secs(3600),
        pinned: HashSet::new(),
        max_resident_bytes: None,
        prefix_layout_diagnostics: false,
        estimator: None,
    }
}

fn identity_swap(
    catalog: &Arc<RwLock<Arc<ModelCatalog>>>,
    policy: CachePolicy,
    loader: LlmLoader,
    max_loaded: usize,
) -> Arc<SwapManager> {
    Arc::new(SwapManager::with_identity(
        settings(max_loaded),
        loader,
        swap::catalog_identity_resolver(Arc::clone(catalog), policy),
    ))
}

/// Unique scratch dir with a drop guard that removes it.
fn scratch(tag: &str) -> (PathBuf, DirGuard) {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-icc-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch dir created");
    (dir.clone(), DirGuard(dir))
}

struct DirGuard(PathBuf);

impl Drop for DirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_file(path: &Path, bytes: &[u8]) {
    let mut file = fs::File::create(path).expect("file created");
    file.write_all(bytes).expect("bytes written");
}

/// Same-length replacement with an unambiguous mtime.
fn replace_same_length(path: &Path, bytes: &[u8]) {
    write_file(path, bytes);
    fs::File::options()
        .write(true)
        .open(path)
        .expect("reopen")
        .set_modified(std::time::SystemTime::now() + Duration::from_secs(3600))
        .expect("mtime bumped");
}

fn entry(kind: ModelKind, id: &str, slug: &str, path: &Path) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        id: id.to_owned(),
        slug: slug.to_owned(),
        kind,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        modality: honkbox_api_types::ModelModalities::empty(),
        capabilities: honkbox_api_types::ModelCapabilities::for_kind(kind),
        category: "root".to_owned(),
        path: path.display().to_string(),
        bytes: fs::metadata(path).map_or(1, |m| m.len()),
        metadata: None,
        components: Vec::new(),
    }
}

type CatalogHandle = Arc<RwLock<Arc<ModelCatalog>>>;

fn catalog_handle(entry: ModelCatalogEntry) -> CatalogHandle {
    Arc::new(RwLock::new(Arc::new(ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry],
    })))
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "test helper takes the owned catalog handle from every caller"
)]
fn app_with(
    catalog: CatalogHandle,
    swap: Option<Arc<SwapManager>>,
    embed: Arc<EmbedCache>,
) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::clone(&catalog),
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
        swap,
        embed,
        swap_max_ttl: Duration::from_secs(3600),
        data_dir: None,
        artifacts: Arc::new(crate::artifacts::Registry::new(
            None,
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

/// `POST /v1/chat`; returns (status, body).
async fn chat(app: &Arc<AppConfig>, model: &str) -> (StatusCode, String) {
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.post_json("/v1/chat", &body).await;
    let body = response.text();
    server.shutdown().await;
    (response.status, body)
}

/// `POST /v1/embeddings`; returns (status, body).
async fn embed(app: &Arc<AppConfig>, model: &str) -> (StatusCode, String) {
    let body = serde_json::json!({"model": model, "input": "hi"});
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.post_json("/v1/embeddings", &body).await;
    let body = response.text();
    server.shutdown().await;
    (response.status, body)
}

fn counting_embed_loader(probe: &Arc<Probe>) -> EmbedLoader {
    let probe = Arc::clone(probe);
    Arc::new(move |_| {
        probe.loads.fetch_add(1, Ordering::Relaxed);
        probe.live.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(honkbox_llm_worker::StubEmbed) as Arc<dyn EmbedPipeline>)
    })
}

/// Chat modality, HTTP: a same-path weight replacement reloads the
/// pipeline and the new bytes reach the response body.
#[tokio::test]
async fn chat_route_same_path_replacement_reloads() {
    let _slot = SLOT_LOCK.lock().await;
    let (dir, _guard) = scratch("chat-replace");
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"contentAAA");
    let e = entry(ModelKind::Llm, "llm:m.gguf", "llm:m.gguf", &weights);
    let cat = catalog_handle(e);
    let probe = Arc::new(Probe::default());
    let mgr = identity_swap(
        &cat,
        CachePolicy::default(),
        file_loader(&cat, &probe, None),
        2,
    );
    let http = app_with(
        Arc::clone(&cat),
        Some(mgr),
        Arc::new(EmbedCache::new(
            swap::stub_embed_loader(),
            Duration::from_secs(3600),
        )),
    );
    let (status, body) = chat(&http, "llm:m.gguf").await;
    assert_eq!(status, StatusCode::OK, "first chat: {body}");
    assert!(body.contains("contentAAA"), "A generation served: {body}");
    replace_same_length(&weights, b"contentBBB");
    let (status, body) = chat(&http, "llm:m.gguf").await;
    assert_eq!(status, StatusCode::OK, "second chat: {body}");
    assert!(body.contains("contentBBB"), "B generation served: {body}");
    assert_eq!(probe.loads.load(Ordering::Relaxed), 2);
}

/// Embedding modality, HTTP: a same-path replacement reloads the embed
/// pipeline.
#[tokio::test]
async fn embeddings_route_same_path_replacement_reloads() {
    let _slot = SLOT_LOCK.lock().await;
    let (dir, _guard) = scratch("embed-replace");
    let weights = dir.join("embed.gguf");
    write_file(&weights, b"contentAAA");
    let e = entry(
        ModelKind::Embedding,
        "llm:embed.gguf",
        "llm:embed.gguf",
        &weights,
    );
    let cat = catalog_handle(e);
    let probe = Arc::new(Probe::default());
    let embed_cache = EmbedCache::with_identity(
        counting_embed_loader(&probe),
        Duration::from_secs(3600),
        swap::catalog_embed_identity_resolver(),
    );
    let http = app_with(cat, None, Arc::new(embed_cache));
    let (status, _) = embed(&http, "llm:embed.gguf").await;
    assert_eq!(status, StatusCode::OK);
    replace_same_length(&weights, b"contentBBB");
    let (status, _) = embed(&http, "llm:embed.gguf").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(probe.loads.load(Ordering::Relaxed), 2);
}

/// Manager-level: a catalog snapshot re-point (same slug, new file) must
/// miss and reload — the slug is only an alias.
#[tokio::test]
async fn catalog_repoint_misses_for_the_same_slug() {
    let (dir, _guard) = scratch("repoint");
    let weights_a = dir.join("a.gguf");
    let weights_b = dir.join("b.gguf");
    write_file(&weights_a, b"contentAAA");
    write_file(&weights_b, b"contentBBB");
    let cat = catalog_handle(entry(
        ModelKind::Llm,
        "llm:m.gguf",
        "llm:m.gguf",
        &weights_a,
    ));
    let probe = Arc::new(Probe::default());
    let mgr = identity_swap(
        &cat,
        CachePolicy::default(),
        file_loader(&cat, &probe, None),
        2,
    );
    let first = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("first load");
    let FileLlmProbe::Text(t) = FileLlmProbe::of(&*first);
    assert_eq!(t, "contentAAA");
    // Re-point the same slug at a different file (catalog refresh).
    {
        let mut snap = cat
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut data = (**snap).clone();
        data.data[0] = entry(ModelKind::Llm, "llm:m.gguf", "llm:m.gguf", &weights_b);
        *snap = Arc::new(data);
    }
    let second = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("reload after repoint");
    assert_eq!(probe.loads.load(Ordering::Relaxed), 2);
    let FileLlmProbe::Text(t) = FileLlmProbe::of(&*second);
    assert_eq!(t, "contentBBB");
    // One resident generation per slug: the re-pointed identity's
    // insertion evicted the stale generation, so the slug is listed
    // exactly once and the stale pipeline is dropped once both handles
    // are gone.
    let residents = mgr.residency();
    assert_eq!(residents.len(), 1);
    assert_eq!(residents[0].slug, "llm:m.gguf");
    drop(first);
    drop(second);
    assert_eq!(
        probe.live.load(Ordering::Relaxed),
        1,
        "stale generation dropped; only the new generation stays resident"
    );
}

/// Named probe over `dyn LlmPipeline` (no downcast surface on the trait).
enum FileLlmProbe {
    Text(String),
}

impl FileLlmProbe {
    /// Reads the generation marker back through a `complete` round-trip.
    fn of(pipe: &dyn LlmPipeline) -> FileLlmProbe {
        let req = ChatRequest::default();
        FileLlmProbe::Text(pipe.complete(&req).expect("probe completion").text)
    }
}

/// A changed sibling mmproj invalidates vision identity when the vision
/// path is compiled; without it the projector is not part of the loaded
/// inputs at all, so identity (honestly) does not change.
#[tokio::test]
async fn mmproj_change_invalidates_vision_identity() {
    let (dir, _guard) = scratch("mmproj-change");
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"contentAAA");
    write_file(&dir.join("mmproj-x.gguf"), b"mm1");
    let cat = catalog_handle(entry(ModelKind::Llm, "llm:m.gguf", "llm:m.gguf", &weights));
    let probe = Arc::new(Probe::default());
    let mgr = identity_swap(
        &cat,
        CachePolicy::default(),
        file_loader(&cat, &probe, None),
        2,
    );
    let _first = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("first load");
    replace_same_length(&dir.join("mmproj-x.gguf"), b"mm2");
    let _second = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("second get");
    if honkbox_llm_worker::VISION_COMPILED {
        assert_eq!(
            probe.loads.load(Ordering::Relaxed),
            2,
            "mmproj change reloads"
        );
    } else {
        assert_eq!(
            probe.loads.load(Ordering::Relaxed),
            1,
            "no projector is discovered or loaded without the `vision` feature, so mmproj bytes cannot affect identity (VISION_COMPILED = false)"
        );
    }
}

/// A changed output-affecting option (`n_ctx`) is part of the identity.
#[tokio::test]
async fn option_change_misses() {
    let (dir, _guard) = scratch("option-change");
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"contentAAA");
    let cat = catalog_handle(entry(ModelKind::Llm, "llm:m.gguf", "llm:m.gguf", &weights));
    let probe = Arc::new(Probe::default());
    let loader = file_loader(&cat, &probe, None);
    let knobs = |n_ctx: u32| {
        let mut by_slug = BTreeMap::new();
        by_slug.insert(
            "llm:m.gguf".to_owned(),
            crate::config::CacheConfig {
                n_ctx: Some(n_ctx),
                ..crate::config::CacheConfig::default()
            },
        );
        CachePolicy::new(by_slug, None)
    };
    let narrow = identity_swap(&cat, knobs(4096), Arc::clone(&loader), 2);
    let wide = identity_swap(&cat, knobs(8192), loader, 2);
    let _a = narrow
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("narrow load");
    let _b = wide
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("wide load");
    assert_eq!(probe.loads.load(Ordering::Relaxed), 2);
}

/// The loader hook replaces the weights on the FIRST load only: the load
/// races a replacement, the revalidation catches it, the retry succeeds
/// against the new identity, and the stale pipeline is dropped.
#[tokio::test]
async fn replacement_during_load_retries_against_the_new_identity() {
    let (dir, _guard) = scratch("race-replace");
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"contentAAA");
    let cat = catalog_handle(entry(ModelKind::Llm, "llm:m.gguf", "llm:m.gguf", &weights));
    let probe = Arc::new(Probe::default());
    let raced = Arc::new(AtomicBool::new(false));
    let raced_h = Arc::clone(&raced);
    let weights_h = weights.clone();
    let hook: LoadHook = Arc::new(move || {
        if !raced_h.swap(true, Ordering::Relaxed) {
            replace_same_length(&weights_h, b"contentBBB");
        }
    });
    let mgr = identity_swap(
        &cat,
        CachePolicy::default(),
        file_loader(&cat, &probe, Some(hook)),
        2,
    );
    let pipe = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("request survives the race");
    assert_eq!(probe.loads.load(Ordering::Relaxed), 2);
    let FileLlmProbe::Text(t) = FileLlmProbe::of(&*pipe);
    assert_eq!(t, "contentBBB", "the new generation is served");
    drop(pipe);
    assert_eq!(
        probe.live.load(Ordering::Relaxed),
        1,
        "only the resident (new) pipeline lives; the stale one was dropped"
    );
    assert_eq!(mgr.residency().len(), 1);
}

/// The loader replaces the weights on EVERY load: both revalidations
/// mismatch, the request fails by name, nothing is cached.
#[tokio::test]
async fn replacement_on_every_load_fails_by_name() {
    let (dir, _guard) = scratch("race-every");
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"contentAAA");
    let cat = catalog_handle(entry(ModelKind::Llm, "llm:m.gguf", "llm:m.gguf", &weights));
    let probe = Arc::new(Probe::default());
    let loads_count = Arc::new(AtomicU64::new(0));
    let loads_h = Arc::clone(&loads_count);
    let weights_h = weights.clone();
    let hook: LoadHook = Arc::new(move || {
        let n = loads_h.fetch_add(1, Ordering::Relaxed);
        let bytes = if n.is_multiple_of(2) {
            b"contentBBB"
        } else {
            b"contentCCC"
        };
        replace_same_length(&weights_h, bytes);
    });
    let mgr = identity_swap(
        &cat,
        CachePolicy::default(),
        file_loader(&cat, &probe, Some(hook)),
        2,
    );
    let Err(err) = mgr.get("llm:m.gguf", None, KeepAlive::Default).await else {
        panic!("every-load replacement must fail");
    };
    assert!(
        err.to_string().contains("changed on disk while loading"),
        "got: {err}"
    );
    assert!(matches!(err, SwapError::Load(_)));
    assert_eq!(probe.loads.load(Ordering::Relaxed), 2);
    assert_eq!(mgr.residency().len(), 0);
}

/// HTTP: an unverifiable identity fails the request by name (500) before
/// any load.
#[tokio::test]
async fn unverifiable_identity_fails_by_name_through_the_route() {
    let _slot = SLOT_LOCK.lock().await;
    let (dir, _guard) = scratch("unverifiable");
    let e = entry(
        ModelKind::Llm,
        "llm:m.gguf",
        "llm:m.gguf",
        &dir.join("absent.gguf"),
    );
    let cat = catalog_handle(e);
    let probe = Arc::new(Probe::default());
    let mgr = identity_swap(
        &cat,
        CachePolicy::default(),
        file_loader(&cat, &probe, None),
        2,
    );
    let http = app_with(
        cat,
        Some(mgr),
        Arc::new(EmbedCache::new(
            swap::stub_embed_loader(),
            Duration::from_secs(3600),
        )),
    );
    let (status, body) = chat(&http, "llm:m.gguf").await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(body.contains("cannot verify identity"), "got: {body}");
    assert_eq!(
        probe.loads.load(Ordering::Relaxed),
        0,
        "loader never called"
    );
}

/// HTTP: an unknown slug keeps the loader's 400 contract through the
/// identity-keyed manager.
#[tokio::test]
async fn unknown_slug_stays_a_client_error() {
    let _slot = SLOT_LOCK.lock().await;
    let (dir, _guard) = scratch("unknown");
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"contentAAA");
    let cat = catalog_handle(entry(ModelKind::Llm, "llm:m.gguf", "llm:m.gguf", &weights));
    let probe = Arc::new(Probe::default());
    let mgr = identity_swap(
        &cat,
        CachePolicy::default(),
        file_loader(&cat, &probe, None),
        2,
    );
    let http = app_with(
        cat,
        Some(mgr),
        Arc::new(EmbedCache::new(
            swap::stub_embed_loader(),
            Duration::from_secs(3600),
        )),
    );
    let (status, _) = chat(&http, "nope").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(probe.loads.load(Ordering::Relaxed), 0);
}
