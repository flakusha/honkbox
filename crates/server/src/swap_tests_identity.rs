//! Identity-wiring unit tests for [`super`]'s resolvers and the
//! identity-keyed [`super::EmbedCache`], kept in a `#[path]` sibling so
//! swap.rs stays under the size cap (test files are exempt).

use super::{
    CachePolicy, EmbedCache, EmbedIdentityResolver, EmbedLoader, ModelCatalog, ModelCatalogEntry,
    ResolvedIdentity, catalog_embed_identity_resolver, catalog_identity_resolver, identity_options,
    stub_embed_identity_resolver, stub_identity_resolver,
};
use std::fs;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

#[path = "swap_tests_identity/cache.rs"]
mod cache;
#[path = "swap_tests_identity/identity.rs"]
mod identity;
#[path = "swap_tests_identity/residency.rs"]
mod residency;

/// Unique scratch dir per test: the command line sets `TMPDIR` to the
/// worktree's `.tmp/`, so `std::env::temp_dir()` lands there.
fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("honkbox-swap-id-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch dir created");
    dir
}

fn write_file(path: &PathBuf, bytes: &[u8]) {
    let mut file = fs::File::create(path).expect("file created");
    file.write_all(bytes).expect("bytes written");
}

/// Bump a file's mtime a full hour past `now` so a same-length
/// replacement is unambiguous.
fn bump_mtime(path: &PathBuf) {
    fs::File::options()
        .write(true)
        .open(path)
        .expect("reopen")
        .set_modified(SystemTime::now() + Duration::from_secs(3600))
        .expect("mtime bumped");
}

/// A catalog entry pointing at real files on disk.
fn entry(
    id: &str,
    slug: &str,
    path: &PathBuf,
    kind: honkbox_api_types::ModelKind,
) -> ModelCatalogEntry {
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

fn catalog(entry: ModelCatalogEntry) -> Arc<std::sync::RwLock<Arc<ModelCatalog>>> {
    Arc::new(std::sync::RwLock::new(Arc::new(ModelCatalog {
        object: "list".to_owned(),
        data: vec![entry],
    })))
}

/// Weights file + catalog + production resolver, the common fixture.
fn fixture(tag: &str) -> (PathBuf, Arc<std::sync::RwLock<Arc<ModelCatalog>>>, String) {
    let dir = scratch(tag);
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"v1");
    let e = entry(
        "my-model",
        "llm:weights.gguf",
        &weights,
        honkbox_api_types::ModelKind::Llm,
    );
    let slug = e.slug.clone();
    (dir, catalog(e), slug)
}

fn knobs(
    slug: &str,
    n_ctx: Option<u32>,
    kv_quant: Option<crate::config::KvQuantConfig>,
) -> CachePolicy {
    let mut by_slug = std::collections::BTreeMap::new();
    by_slug.insert(
        slug.to_owned(),
        crate::config::CacheConfig {
            n_ctx,
            kv_quant,
            offload: None,
            n_gpu_layers: None,
        },
    );
    CachePolicy::new(by_slug, None)
}

/// Counting loader around [`honkbox_llm_worker::StubEmbed`]; the count is
/// shared with the test through the returned handle.
fn counting_loader() -> (EmbedLoader, Arc<AtomicUsize>) {
    let count = Arc::new(AtomicUsize::new(0));
    let handle = Arc::clone(&count);
    let loader: EmbedLoader = Arc::new(move |_| {
        handle.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(honkbox_llm_worker::StubEmbed))
    });
    (loader, count)
}

// --- 2b: SwapManager identity wiring -------------------------------

use crate::swap::{EvictOutcome, KeepAlive, SwapError, SwapManager, SwapSettings};
use honkbox_llm_worker::{ChatRequest, ChatResponse, KvQuant, LlmError, LlmPipeline};

/// A `LlmPipeline` stub that identifies its loading generation through
/// `backend_id` and counts live instances (`Drop`) so tests can observe
/// when an evicted/rejected pipeline is actually freed.
struct TestPipe {
    generation: u64,
    live: Arc<AtomicUsize>,
}

impl Drop for TestPipe {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

impl LlmPipeline for TestPipe {
    fn backend_id(&self) -> &'static str {
        "test-pipe"
    }

    fn complete(&self, _req: &ChatRequest) -> Result<ChatResponse, LlmError> {
        Ok(ChatResponse {
            backend_id: format!("gen-{}", self.generation),
            tokens: 0,
            prompt_tokens: 0,
            tool_calls: Vec::new(),
            millis: 0,
            text: String::new(),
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
}

/// Counting loader handing out monotonically numbered generations, with
/// the load and live-instance counters shared with the test.
type GenerationLoader =
    Arc<dyn Fn(&str, Option<KvQuant>) -> Result<Arc<dyn LlmPipeline>, SwapError> + Send + Sync>;

fn generation_loader() -> (GenerationLoader, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let loads = Arc::new(AtomicUsize::new(0));
    let live = Arc::new(AtomicUsize::new(0));
    let (loads_h, live_h) = (Arc::clone(&loads), Arc::clone(&live));
    let loader = Arc::new(move |_: &str, _: Option<KvQuant>| {
        let generation = loads_h.fetch_add(1, Ordering::SeqCst) as u64;
        live_h.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(TestPipe {
            generation,
            live: Arc::clone(&live_h),
        }) as Arc<dyn LlmPipeline>)
    });
    (loader, loads, live)
}

fn manager(loader: GenerationLoader) -> SwapManager {
    SwapManager::with_identity(
        SwapSettings {
            llm_ttl: Duration::from_secs(3600),
            llm_max_loaded: 4,
            max_ttl: Duration::from_secs(3600),
            pinned: std::collections::HashSet::new(),
            max_resident_bytes: None,
            prefix_layout_diagnostics: false,
            estimator: None,
        },
        loader,
        stub_identity_resolver(),
    )
}

fn settings() -> SwapSettings {
    SwapSettings {
        llm_ttl: Duration::from_secs(3600),
        llm_max_loaded: 4,
        max_ttl: Duration::from_secs(3600),
        pinned: std::collections::HashSet::new(),
        max_resident_bytes: None,
        prefix_layout_diagnostics: false,
        estimator: None,
    }
}

/// Restores the scratch dir's permissions so the temp dir cleans up.
struct RestorePerms(PathBuf);

impl Drop for RestorePerms {
    fn drop(&mut self) {
        let mut perms = fs::metadata(&self.0).expect("dir metadata").permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
        let _ = fs::set_permissions(&self.0, perms);
    }
}
