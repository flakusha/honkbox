//! Admit-before-register invariant guard (TASK-admit-then-register-invariant).
//!
//! `no_route_registers_before_admission` scans `crates/server/src`: every raw
//! `registry.register(...)` / `global().register(...)` outside the owned
//! allow-list must sit inside an `admit_then_register(...)` call.
//! `jobs_and_queue_readouts_agree_while_a_request_waits` proves it live: while
//! A parks holding the slot and B waits in the admission queue, B has NO
//! registry entry (admission precedes registration), both readouts agree with
//! the live registry, and `queued` reports B; after release both drain.
//!
//! Salvo in-process harness (`salvo_app::router` + `TestServer`): no
//! separate HTTP adapter is needed.
#![allow(
    dead_code,
    unused_variables,
    clippy::unused_async_trait_impl,
    clippy::redundant_closure_for_method_calls
)]
#[path = "../src/admission.rs"]
mod admission;
#[path = "../src/artifacts.rs"]
mod artifacts;
#[path = "../src/catalog.rs"]
mod catalog;
#[path = "../src/config.rs"]
mod config;
#[path = "../src/container.rs"]
mod container;
#[path = "../src/downloads.rs"]
mod downloads;
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/job_journal.rs"]
mod job_journal;
#[path = "../src/jobs.rs"]
mod jobs;
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[path = "support/listener.rs"]
mod listener;
#[path = "../src/metrics.rs"]
mod metrics;
#[path = "../src/ora.rs"]
mod ora;
#[path = "../src/raster.rs"]
mod raster;
#[path = "../src/routes.rs"]
mod routes;
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[path = "../src/salvo_version.rs"]
mod salvo_version;
#[path = "../src/svg.rs"]
mod svg;
#[path = "../src/swap.rs"]
mod swap;
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::{Duration, Instant};

use honkbox_api_types::{ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::{
    ChatRequest as WorkerChatRequest, ChatResponse, KvQuant, LlmError, LlmPipeline,
};
use listener::TestServer;
use routes::{AppConfig, AuthConfig};

/// Serializes the process-global GPU slot and admission global (see queue.rs).
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// Whole-file allows for raw `.register(` sites, each justified: the file
/// either OWNS registration or does not take GPU admission at all.
const REGISTER_OWNERS: &[(&str, &str)] = &[
    (
        "jobs_registry.rs",
        "owner of Registry::register and its unit tests",
    ),
    (
        "chat_prep.rs",
        "owner of the admit_then_register seam body itself",
    ),
    (
        "ocr_ingest.rs",
        "cache-hit replay registers for observability with NO lease by design",
    ),
    ("main.rs", "CLI entrypoint, not a request route"),
    (
        "fizgig.rs",
        "own JOBS map, separate from the shared registry",
    ),
    (
        "fizgig_run.rs",
        "own JOBS map, separate from the shared registry",
    ),
    ("python_sidecar.rs", "acquires without registration"),
    ("apps.rs", "acquires without registration"),
    ("swap_tests_identity.rs", "whole-file test module"),
    (
        "tests.rs",
        "external #[cfg(test)] mod tests; file, not a request route",
    ),
];

/// Spans of inline `#[cfg(test)]` items: from each attribute, brace-match the
/// following item (fn/mod) and mark the span skipped.
fn cfg_test_spans(lines: &[&str]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].trim_start().starts_with("#[cfg(test)]") {
            let mut depth = 0usize;
            let mut opened = false;
            let mut j = i;
            let mut end = i;
            while j < lines.len() {
                // Brace-less cfg item (e.g. `#[cfg(test)]\nmod x;`): a `;` at
                // depth 0 ends it before any `{` — never skip past it.
                if !opened && lines[j].contains(';') {
                    end = j;
                    break;
                }
                depth += lines[j].matches('{').count();
                depth -= lines[j].matches('}').count().min(depth);
                if lines[j].contains('{') {
                    opened = true;
                }
                if opened && depth == 0 {
                    end = j;
                    break;
                }
                end = j;
                j += 1;
            }
            spans.push((i, end));
            i = end + 1;
        } else {
            i += 1;
        }
    }
    spans
}

/// Walk backwards over balanced parentheses from the char before `.register(`
/// to the enclosing call's open paren; collect the callee text before it.
fn enclosing_callee(source: &str, idx: usize) -> String {
    let bytes = source.as_bytes();
    let mut depth = 0i32;
    let mut open = None;
    let mut i = idx;
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b')' => depth += 1,
            b'(' => {
                if depth == 0 {
                    open = Some(i);
                    break;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    let Some(open) = open else {
        return String::new();
    };
    let mut end = open;
    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let mut start = end;
    while start > 0 {
        let b = bytes[start - 1];
        if b.is_ascii_alphanumeric() || b == b'_' || b == b':' {
            start -= 1;
        } else {
            break;
        }
    }
    source[start..end].to_owned()
}

/// Outside the owned files and inline test modules, no raw `.register(` may
/// appear unless its enclosing call is `admit_then_register`.
fn scan_source(path: &std::path::Path, source: &str) -> Result<(), String> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    if REGISTER_OWNERS.iter().any(|(n, _)| *n == name) {
        return Ok(());
    }
    let lines: Vec<&str> = source.lines().collect();
    let spans = cfg_test_spans(&lines);
    for (idx, _) in source.match_indices(".register(") {
        let line_no = source[..idx].matches('\n').count() + 1;
        if spans.iter().any(|(a, b)| line_no > *a && line_no - 1 <= *b) {
            continue;
        }
        let callee = enclosing_callee(source, idx);
        if callee == "admit_then_register" {
            continue;
        }
        return Err(format!(
            "{}:{} registers outside the admit_then_register seam (callee {callee:?}): {}",
            path.display(),
            line_no,
            lines[line_no - 1].trim()
        ));
    }
    Ok(())
}

/// Negative self-test on inline sources: a raw `registry.register(` is
/// flagged; the seam call itself is not; a brace-less `#[cfg(test)]`
/// item exempts only its own lines, never the production code after it.
#[test]
fn scanner_flags_raw_register_and_spares_the_seam() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("admit-guard-selftest-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let bad = "fn route() {\n    let job = registry.register(JobKind::Chat, None, false);\n}";
    let path = dir.join("bad.rs");
    std::fs::write(&path, bad).unwrap();
    let err = scan_source(&path, bad).expect_err("raw register must be flagged");
    assert!(err.contains("bad.rs:2"), "{err}");

    let good = "fn route() {\n    let (lease, job) = match admit_then_register(\n        &registry, acquired, JobKind::Chat, None, true,\n    ) {\n        Ok(v) => v,\n        Err(e) => return e,\n    };\n}";
    let path = dir.join("good.rs");
    std::fs::write(&path, good).unwrap();
    scan_source(&path, good).expect("seam call must pass");

    // Brace-less cfg item: `mod helper;` ends the skip span; the register in
    // `prod()` AFTER it must still be flagged (at its own line, 4).
    let braceless = "#[cfg(test)]\nmod helper;\nfn prod() {\n    let job = registry.register(JobKind::Chat, None, false);\n}";
    let path = dir.join("braceless.rs");
    std::fs::write(&path, braceless).unwrap();
    let err = scan_source(&path, braceless)
        .expect_err("register after brace-less cfg item must be flagged");
    assert!(err.contains("braceless.rs:4"), "{err}");

    // Braced cfg item: the register INSIDE is exempted; nothing else to flag.
    let braced = "#[cfg(test)]\nmod tests {\n    fn t() { let j = registry.register(JobKind::Chat, None, false); }\n}\nfn prod() {}";
    let path = dir.join("braced.rs");
    std::fs::write(&path, braced).unwrap();
    scan_source(&path, braced).expect("register inside a braced cfg(test) mod must be exempt");

    std::fs::remove_dir_all(&dir).expect("cleanup self-test dir");
}

/// External test-only modules (`#[cfg(test)] mod tests;`) live in files named
/// `tests.rs`; their raw `register` calls are exempt, unlike normal sources.
#[test]
fn scanner_exempts_external_test_module_files() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("admit-guard-testfile-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let register = "fn t() { let job = registry.register(JobKind::Chat, None, false); }";
    let test_path = dir.join("tests.rs");
    std::fs::write(&test_path, register).unwrap();
    scan_source(&test_path, register).expect("external test module must be exempt");

    let prod_path = dir.join("route.rs");
    std::fs::write(&prod_path, register).unwrap();
    let err = scan_source(&prod_path, register).expect_err("normal source must be flagged");
    assert!(err.contains("route.rs:1"), "{err}");

    std::fs::remove_dir_all(&dir).expect("cleanup self-test dir");
}

#[test]
fn no_route_registers_before_admission() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut stack = vec![src];
    let mut scanned = 0usize;
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read_dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let source = std::fs::read_to_string(&path).expect("read source");
                scanned += 1;
                scan_source(&path, &source).unwrap_or_else(|err| {
                    panic!("{err}\nfix: wrap the call in admit_then_register")
                });
            }
        }
    }
    assert!(scanned > 20, "source scan covered only {scanned} files");
}

/// Chat double: the FIRST call parks on the gate (a long generation holding
/// the slot), later calls return immediately.
struct ParkOnceLlm {
    gate: Arc<Gate>,
    parked: AtomicBool,
}

struct Gate {
    open: std::sync::Mutex<bool>,
    signal: std::sync::Condvar,
}

impl Gate {
    fn open(&self) {
        let mut open = self.open.lock().expect("gate lock");
        *open = true;
        self.signal.notify_all();
    }

    fn wait(&self) {
        let mut open = self.open.lock().expect("gate lock");
        while !*open {
            open = self.signal.wait(open).expect("gate wait");
        }
    }
}
/// Opens the gate on EVERY exit path. A's `complete` parks on a std
/// condvar inside `spawn_blocking`; if the test body panics first (a
/// contention-sensitive assertion), the `#[tokio::test]` runtime drop
/// blocks in `BlockingPool::shutdown` waiting for that parked task, and
/// nothing would ever call `open` — a failed assertion becomes a
/// whole-process hang. The guard releases A even during unwinding.
struct GateGuard<'a>(&'a Gate);
impl Drop for GateGuard<'_> {
    fn drop(&mut self) {
        self.0.open();
    }
}

impl LlmPipeline for ParkOnceLlm {
    fn complete(&self, _req: &WorkerChatRequest) -> Result<ChatResponse, LlmError> {
        if !self.parked.swap(true, Ordering::SeqCst) {
            self.gate.wait();
        }
        Ok(ChatResponse {
            backend_id: self.backend_id().to_owned(),
            text: "ok".to_owned(),
            tokens: 1,
            prompt_tokens: 0,
            tool_calls: Vec::new(),
            millis: 0,
            ..ChatResponse::default()
        })
    }

    fn complete_stream(
        &self,
        _req: &WorkerChatRequest,
        _sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        Ok(ChatResponse {
            backend_id: self.backend_id().to_owned(),
            text: String::new(),
            tokens: 0,
            prompt_tokens: 0,
            tool_calls: Vec::new(),
            millis: 0,
            ..ChatResponse::default()
        })
    }

    fn backend_id(&self) -> &'static str {
        "park-once-test"
    }
}

fn catalog_entry(id: &str) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        id: id.to_owned(),
        slug: id.to_owned(),
        kind: ModelKind::Llm,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        capabilities: ModelCapabilities::for_kind(ModelKind::Llm),
        category: "root".to_owned(),
        path: format!("/models/{id}"),
        bytes: 1,
        metadata: None,
        components: Vec::new(),
    }
}

fn salvo_cfg(
    llm: Arc<dyn LlmPipeline>,
    swap_manager: Option<Arc<swap::SwapManager>>,
) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: vec![
                catalog_entry("llm:park.gguf"),
                catalog_entry("llm:beta.gguf"),
            ],
        }))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: Some("llm:park.gguf".to_owned()),
        stt_model: None,
        tts_model: None,
        llm,
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: swap_manager,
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

fn chat_body() -> serde_json::Value {
    serde_json::json!({
        "model": "llm:park.gguf",
        "messages": [{"role": "user", "content": "hi"}]
    })
}

async fn wait_parked(parked: &AtomicBool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !parked.load(Ordering::SeqCst) {
        assert!(Instant::now() < deadline, "first request never parked");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Owned-request chat POST: the spawned task holds only the address, so
/// nothing borrows the `TestServer` for 'static.
async fn post_chat(
    addr: std::net::SocketAddr,
    body: serde_json::Value,
) -> (reqwest::StatusCode, String) {
    let response = reqwest::Client::new()
        .post(format!("http://{addr}/v1/chat"))
        .json(&body)
        .send()
        .await
        .expect("chat request");
    let status = response.status();
    let text = response.text().await.expect("chat body");
    (status, text)
}

/// While A parks on the slot and B waits in the admission queue, B must NOT
/// appear in `GET /v1/jobs`; the readouts agree; `queued` reports B; after
/// release both requests complete and both readouts drain to empty.
// The test-ledger guard is deliberately held across awaits: whole-body
// isolation from sibling configure() calls IS the point of the lock, so
// the await-holding-lock lint is suppressed (same for the sibling test).
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn jobs_and_queue_readouts_agree_while_a_request_waits() {
    // Lock order (documented on TEST_LEDGER_LOCK): SLOT_LOCK first, the
    // shared test-ledger lock second; idol/demand suites take only the
    // ledger lock, so no holder takes the pair in the opposite order.
    let _slot = SLOT_LOCK.lock().await;
    let _ledger = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    admission::configure(Duration::from_secs(10));

    let gate = Arc::new(Gate {
        open: std::sync::Mutex::new(false),
        signal: std::sync::Condvar::new(),
    });
    let llm = Arc::new(ParkOnceLlm {
        gate: Arc::clone(&gate),
        parked: AtomicBool::new(false),
    });
    let _gate_guard = GateGuard(&gate);
    let cfg = salvo_cfg(llm.clone(), None);
    let server = TestServer::start(salvo_app::router(&cfg)).await;

    // A: takes the slot and parks. B: busy slot → waits in the queue.
    // Spawned tasks own their reqwest client + the server address, so no
    // borrow of the TestServer needs to be 'static.
    let addr = server.addr;
    let first = tokio::spawn(post_chat(addr, chat_body()));
    wait_parked(&llm.parked).await;
    let second = tokio::spawn(post_chat(addr, chat_body()));

    // Wait until B is actually queued before observing: B's enqueue races
    // the first readout under CPU contention, and an observation that
    // precedes it is a scheduler artifact, not an invariant breach.
    let queued_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let queue: serde_json::Value = server.get("/v1/queue").await.json().expect("queue json");
        if queue["queued"].as_u64() == Some(1) {
            break;
        }
        assert!(
            Instant::now() < queued_deadline,
            "waiting request B never appeared in the queue: {queue}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // Poll while B waits: A registered exactly once, B nowhere.
    for _ in 0..5 {
        let jobs = server.get("/v1/jobs").await;
        assert_eq!(jobs.status, reqwest::StatusCode::OK);
        let jobs: serde_json::Value = jobs.json().expect("jobs json");
        let data = jobs["data"].as_array().expect("jobs data");
        assert_eq!(
            data.len(),
            1,
            "only the parked job may be registered: {jobs}"
        );

        let queue = server.get("/v1/queue").await;
        assert_eq!(queue.status, reqwest::StatusCode::OK);
        let queue: serde_json::Value = queue.json().expect("queue json");
        let qjobs = queue["jobs"].as_array().expect("queue jobs");
        assert_eq!(qjobs.len(), data.len(), "readouts disagree: {queue}");
        for (q, j) in qjobs.iter().zip(data.iter()) {
            assert_eq!(q["id"], j["id"], "queue id mismatch: {queue}");
            assert_eq!(q["state"], "running", "registered job must read running");
        }
        assert_eq!(
            queue["queued"].as_u64(),
            Some(1),
            "waiting request B must show as queue depth: {queue}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Release A; both requests complete successfully.
    gate.open();
    let (a_status, a_body) = first.await.expect("first join");
    let (b_status, b_body) = second.await.expect("second join");
    assert_eq!(a_status, reqwest::StatusCode::OK, "A body: {a_body}");
    assert_eq!(b_status, reqwest::StatusCode::OK, "B body: {b_body}");

    // Both readouts drain to empty.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let jobs: serde_json::Value = server.get("/v1/jobs").await.json().expect("jobs json");
        let queue: serde_json::Value = server.get("/v1/queue").await.json().expect("queue json");
        let drained = jobs["data"].as_array().is_some_and(Vec::is_empty)
            && queue["jobs"].as_array().is_some_and(Vec::is_empty)
            && queue["queued"].as_u64() == Some(0);
        if drained || Instant::now() >= deadline {
            assert!(drained, "readouts did not drain: jobs={jobs} queue={queue}");
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    server.shutdown().await;
}

struct LabelledLlm(&'static str);
impl LlmPipeline for LabelledLlm {
    fn complete(&self, _req: &WorkerChatRequest) -> Result<ChatResponse, LlmError> {
        Ok(ChatResponse {
            backend_id: self.0.to_owned(),
            text: "ok".to_owned(),
            tokens: 1,
            prompt_tokens: 0,
            tool_calls: Vec::new(),
            millis: 0,
            ..ChatResponse::default()
        })
    }
    fn complete_stream(
        &self,
        req: &WorkerChatRequest,
        sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        let reply = self.complete(req)?;
        sink(&reply.text);
        Ok(reply)
    }
    fn backend_id(&self) -> &'static str {
        self.0
    }
}

#[allow(clippy::await_holding_lock)] // whole-body ledger isolation is the point
#[tokio::test]
async fn prefix_layout_admission_hit_miss_and_mismatch() {
    // Lock order (documented on TEST_LEDGER_LOCK): SLOT_LOCK first, the
    // shared test-ledger lock second; idol/demand suites take only the
    // ledger lock, so no holder takes the pair in the opposite order.
    let _slot = SLOT_LOCK.lock().await;
    let _ledger = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    admission::configure(Duration::from_secs(10));

    let loader: swap::LlmLoader =
        Arc::new(|_, _| Ok(Arc::new(LabelledLlm("fallback")) as Arc<dyn LlmPipeline>));
    let mgr = Arc::new(swap::SwapManager::with_identity(
        swap::SwapSettings {
            llm_ttl: Duration::from_hours(1),
            llm_max_loaded: 4,
            max_ttl: Duration::from_hours(24),
            pinned: HashSet::new(),
            max_resident_bytes: None,
            prefix_layout_diagnostics: false,
            estimator: None,
        },
        loader,
        swap::stub_identity_resolver(),
    ));
    let id = swap::stub_identity_resolver()("llm:park.gguf", None).expect("identity");
    mgr.seed_with_prefix(
        &id,
        swap::PrefixLayout {
            prefix_tokens: 128,
            layers: 8,
            kv_dim: 512,
            quant: KvQuant::Q8_0,
        },
        Arc::new(LabelledLlm("prefixed")),
    );
    let cfg = salvo_cfg(Arc::new(LabelledLlm("static")), Some(Arc::clone(&mgr)));
    let server = TestServer::start(salvo_app::router(&cfg)).await;

    let shape = serde_json::json!({
        "prefix_tokens": 128,
        "layers": 8,
        "kv_dim": 512,
        "quant": "q8_0"
    });
    let body = |model: &str, layout: serde_json::Value| {
        serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "prefix_layout": layout
        })
    };

    // Exact hit: the seeded pipeline serves the request.
    let (status, text) = post_chat(server.addr, body("llm:park.gguf", shape.clone())).await;
    assert_eq!(status, reqwest::StatusCode::OK, "{text}");
    let reply: serde_json::Value = serde_json::from_str(&text).expect("chat json");
    assert_eq!(reply["backend_id"], "prefixed", "{text}");

    // Mismatch: a different K/V layout is a named 409, never a replay.
    let mut wrong = shape.clone();
    wrong["quant"] = serde_json::json!("f16");
    let (status, text) = post_chat(server.addr, body("llm:park.gguf", wrong)).await;
    assert_eq!(status, reqwest::StatusCode::CONFLICT, "{text}");
    assert!(text.contains("layout mismatch"), "{text}");

    // Miss: another verified identity has no resident prefix. Ordinary
    // admission loads its own pipeline; no bare-slug reuse happens.
    let (status, text) = post_chat(server.addr, body("llm:beta.gguf", shape)).await;
    assert_eq!(status, reqwest::StatusCode::OK, "{text}");
    let reply: serde_json::Value = serde_json::from_str(&text).expect("chat json");
    assert_eq!(reply["backend_id"], "fallback", "{text}");

    // Diagnostics are read-only on the memory surface.
    let memory: serde_json::Value = server.get("/v1/memory").await.json().expect("memory json");
    let prefixes = memory["prefix_layouts"]
        .as_array()
        .expect("prefix diagnostics");
    assert_eq!(prefixes.len(), 1, "{memory}");
    assert_eq!(prefixes[0]["key"], id.key);
    assert_eq!(prefixes[0]["prefix_tokens"], 128);
    assert_eq!(prefixes[0]["quant"], "q8_0");
    server.shutdown().await;
}
