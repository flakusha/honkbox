//! TASK-api-compat-matrix: every claimed compat row is proven by a fixture
//! (`tests/fixtures/compat/*.json`) against the native route, and every
//! non-goal shim is listed there as rejected — probed on the wire where a
//! stub-observable answer exists, listed otherwise. One app serves all rows:
//! stub workers, a five-entry catalog, `data_dir: None` (no bundle writes).
//!
//! Requests that reserve the process-global GPU slot are serialized on
//! `SLOT_LOCK` (one slot for the whole binary; same pattern as `audio.rs`).

// No lib target on this binary crate, so include the modules directly.
// This binary exercises every compat surface of `routes.rs`; each included
// module carries `allow(dead_code)` for the unused rest.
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

// TASK-api-error-envelope-map: the representative error-envelope rows.
#[path = "compat_matrix/error_contract.rs"]
mod error_contract;
// TASK-audio-translations-route-contract: the mounted multipart contract.
#[path = "compat_matrix/audio_translations_contract.rs"]
mod audio_translations_contract;
// TASK-openai-compat-quirk-contracts: the request-shape quirks.
#[path = "compat_matrix/openai_compat_quirks.rs"]
mod openai_compat_quirks;

use honkbox_api_types::{ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts, encode_wav};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use routes::{AppConfig, AuthConfig};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Duration;

/// The six claimed rows, one fixture each (TASK-api-compat-matrix).
const FIXTURES: [&str; 6] = [
    include_str!("fixtures/compat/chat-completions-min.json"),
    include_str!("fixtures/compat/embeddings-min.json"),
    include_str!("fixtures/compat/stt-min.json"),
    include_str!("fixtures/compat/tts-min.json"),
    include_str!("fixtures/compat/images-native.json"),
    include_str!("fixtures/compat/models-list.json"),
];

/// Serializes the process-global GPU slot across this binary's tests:
/// parallel requests could otherwise race the one slot into a spurious
/// 429 (same pattern as `completions.rs`/`embeddings.rs`).
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// `SLOT_LOCK` plus the shared test-ledger lock: the idol/admission suites
/// reconfigure the process-global ledger capacities, so a slot holder must
/// exclude them too. Lock order (see `admission::TEST_LEDGER_LOCK`):
/// `SLOT_LOCK` first, the ledger lock second.
async fn slot_and_ledger() -> (
    tokio::sync::MutexGuard<'static, ()>,
    std::sync::MutexGuard<'static, ()>,
) {
    let slot = SLOT_LOCK.lock().await;
    let ledger = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (slot, ledger)
}

/// One fixture document: a claimed row plus the shims rejected for it.
#[derive(Deserialize)]
struct Fixture {
    row: String,
    cases: Vec<Case>,
    #[serde(default)]
    rejected: Vec<Rejection>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    request: WireRequest,
    expect: Expect,
    /// Hold the process-global GPU slot while the request is in flight so
    /// it meets real admission contention (the 429 rows).
    #[serde(default)]
    hold_slot: bool,
}

/// A non-goal shim: probed on the wire, or `listed_only` when it has no
/// stub-observable wire answer.
#[derive(Deserialize)]
struct Rejection {
    shim: String,
    #[serde(default)]
    listed_only: bool,
    #[serde(default)]
    request: Option<WireRequest>,
    #[serde(default)]
    expect: Option<Expect>,
}

/// Exactly one of `json` / `multipart` carries the body (neither for GET).
#[derive(Deserialize)]
struct WireRequest {
    method: String,
    path: String,
    #[serde(default)]
    json: Option<Value>,
    #[serde(default)]
    multipart: Option<Multipart>,
}

#[derive(Deserialize)]
struct Multipart {
    fields: BTreeMap<String, String>,
    file_field: String,
    file_name: String,
    file_content_type: String,
    /// Bytes attached as the file part: the WAV (default) or its bare s16
    /// samples (`pcm`, an `audio/pcm-s16le` upload with a `sample_rate`).
    #[serde(default)]
    file_kind: FileKind,
}

/// Which byte shape a multipart fixture attaches as its `file` part.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum FileKind {
    /// RIFF/WAVE container.
    #[default]
    Wav,
    /// Bare little-endian s16 samples, no container.
    Pcm,
}

/// Wire expectations. JSON pointers use RFC 6901 syntax; a `*` segment fans
/// out over an array, and every selected value must satisfy the rule.
#[derive(Deserialize)]
struct Expect {
    status: u16,
    #[serde(default)]
    content_type_prefix: Option<String>,
    #[serde(default)]
    body_prefix: Option<String>,
    #[serde(default)]
    body_suffix: Option<String>,
    #[serde(default)]
    equals: BTreeMap<String, Value>,
    #[serde(default)]
    prefix: BTreeMap<String, String>,
    #[serde(default)]
    positive: Vec<String>,
    #[serde(default)]
    registry_slugs: Vec<String>,
    #[serde(default)]
    includes: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    array_len: BTreeMap<String, usize>,
    #[serde(default)]
    non_empty_array: Vec<String>,
    #[serde(default)]
    absent: Vec<String>,
}

impl Expect {
    /// Whether any rule reads the JSON body.
    fn wants_json(&self) -> bool {
        !(self.equals.is_empty()
            && self.prefix.is_empty()
            && self.positive.is_empty()
            && self.registry_slugs.is_empty()
            && self.includes.is_empty()
            && self.array_len.is_empty()
            && self.non_empty_array.is_empty()
            && self.absent.is_empty())
    }
}

/// One fake catalog entry: served `id` == registry slug.
fn entry(id: &str, kind: ModelKind, embeddings: bool, modality: &str) -> ModelCatalogEntry {
    let mut capabilities = ModelCapabilities::for_kind(kind);
    capabilities.embeddings = embeddings;
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        id: id.to_owned(),
        slug: id.to_owned(),
        kind,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec![modality.to_owned()],
        capabilities,
        category: "root".to_owned(),
        path: format!("/models/{id}"),
        bytes: 1,
        metadata: None,
        components: Vec::new(),
    }
}

/// One app for every row: chat + embedding + STT + TTS + SD entries, all
/// stub workers, no data dir (no bundle or journal writes).
fn compat_app() -> Arc<AppConfig> {
    let catalog = ModelCatalog {
        object: "list".to_owned(),
        data: vec![
            entry("llm:fake.gguf", ModelKind::Llm, false, "text"),
            entry("llm:embed.gguf", ModelKind::Embedding, true, "text"),
            entry("llm:stt-fake.gguf", ModelKind::Llm, false, "text"),
            entry("llm:tts-fake.gguf", ModelKind::Llm, false, "text"),
            entry(
                "comfy:checkpoints/fake.safetensors",
                ModelKind::Sd,
                false,
                "image",
            ),
        ],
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
        stt_model: Some("llm:stt-fake.gguf".to_owned()),
        tts_model: Some("llm:tts-fake.gguf".to_owned()),
        sd_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        swap: None,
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

/// One second of a 440 Hz sine at half amplitude: 8 kHz mono s16, the
/// audio every multipart fixture uploads.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn test_sine() -> Vec<i16> {
    let rate = 8000_u32;
    (0..rate)
        .map(|i| {
            let t = f64::from(i) / f64::from(rate);
            (0.5 * (2.0 * std::f64::consts::PI * t * 440.0).sin() * f64::from(i16::MAX)) as i16
        })
        .collect()
}

/// A valid little-endian s16 mono WAV of [`test_sine`] (44-byte RIFF header).
fn test_wav() -> Vec<u8> {
    encode_wav(8000, &test_sine()).expect("encode wav")
}

/// [`test_sine`] as bare little-endian s16 samples: an `audio/pcm-s16le`
/// upload carries no container.
fn test_pcm() -> Vec<u8> {
    test_sine()
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect()
}

/// One multipart part: a field, or a file when `filename` is given.
fn part(
    out: &mut Vec<u8>,
    boundary: &str,
    name: &str,
    filename: Option<&str>,
    content_type: Option<&str>,
    data: &[u8],
) {
    out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    match filename {
        Some(filename) => out.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {}\r\n\r\n",
                content_type.unwrap_or("application/octet-stream")
            )
            .as_bytes(),
        ),
        None => out.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        ),
    }
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
}

/// Encode the fixture multipart spec (text fields, then the audio file).
fn multipart_body(spec: &Multipart) -> (String, Vec<u8>) {
    let boundary = "honkbox-compat-matrix";
    let mut body = Vec::new();
    for (name, value) in &spec.fields {
        part(&mut body, boundary, name, None, None, value.as_bytes());
    }
    let file = match spec.file_kind {
        FileKind::Wav => test_wav(),
        FileKind::Pcm => test_pcm(),
    };
    part(
        &mut body,
        boundary,
        &spec.file_field,
        Some(&spec.file_name),
        Some(&spec.file_content_type),
        &file,
    );
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

/// Send one fixture request; the response is returned raw (no decompress).
async fn send(server: &TestServer, request: &WireRequest) -> listener::ResponseEnvelope {
    let method = request.method.parse().expect("fixture method is valid");
    let mut builder = TestServer::client().request(method, server.url(&request.path));
    let body = match (&request.json, &request.multipart) {
        (Some(json), None) => {
            builder = builder.header("content-type", "application/json");
            json.to_string().into_bytes()
        }
        (None, Some(spec)) => {
            let (content_type, body) = multipart_body(spec);
            builder = builder.header("content-type", content_type);
            body
        }
        (Some(_), Some(_)) => panic!("fixture request sets both json and multipart"),
        (None, None) => Vec::new(),
    };
    server.request(builder.body(body)).await
}

/// Every value a JSON pointer selects; a `*` segment fans out over an array.
/// A pointer into nothing selects nothing (what `absent` relies on).
fn select<'a>(root: &'a Value, pointer: &str, out: &mut Vec<&'a Value>) {
    let mut current = vec![root];
    for segment in pointer.trim_start_matches('/').split('/') {
        let key = segment.replace("~1", "/").replace("~0", "~");
        let mut next = Vec::new();
        for node in current {
            match node {
                Value::Object(map) => next.extend(map.get(&key)),
                Value::Array(items) => {
                    if segment == "*" {
                        next.extend(items);
                    } else if let Ok(index) = key.parse::<usize>() {
                        next.extend(items.get(index));
                    }
                }
                _ => {}
            }
        }
        current = next;
    }
    out.extend(current);
}

/// All values `pointer` selects in `root`.
fn selected<'a>(root: &'a Value, pointer: &str) -> Vec<&'a Value> {
    let mut out = Vec::new();
    select(root, pointer, &mut out);
    out
}

/// The response body as lossy text, capped for failure messages.
fn excerpt(body: &[u8]) -> String {
    String::from_utf8_lossy(body).chars().take(300).collect()
}

/// Check the JSON-reading rules of `expect`; `Err` names the mismatch.
fn check_json(expect: &Expect, root: &Value, label: &str) -> Result<(), String> {
    for (pointer, want) in &expect.equals {
        let got = selected(root, pointer);
        if got.is_empty() {
            return Err(format!("{label}: {pointer} selects nothing"));
        }
        for value in got {
            if value != want {
                return Err(format!(
                    "{label}: {pointer} is {value}, fixture claims {want}"
                ));
            }
        }
    }
    for (pointer, text_prefix) in &expect.prefix {
        let got = selected(root, pointer);
        if got.is_empty() {
            return Err(format!("{label}: {pointer} selects nothing"));
        }
        for value in got {
            if !value
                .as_str()
                .is_some_and(|text| text.starts_with(text_prefix))
            {
                return Err(format!(
                    "{label}: {pointer} is {value}, fixture claims prefix {text_prefix:?}"
                ));
            }
        }
    }
    for pointer in &expect.positive {
        let got = selected(root, pointer);
        if got.is_empty()
            || got
                .iter()
                .any(|value| !value.as_f64().is_some_and(|n| n > 0.0))
        {
            return Err(format!("{label}: {pointer} is not all positive: {got:?}"));
        }
    }
    for pointer in &expect.registry_slugs {
        let got = selected(root, pointer);
        if got.is_empty()
            || got.iter().any(|value| {
                !value.as_str().is_some_and(|text| {
                    text.split_once(':')
                        .is_some_and(|(a, b)| !a.is_empty() && !b.is_empty())
                })
            })
        {
            return Err(format!(
                "{label}: {pointer} is not all registry slugs: {got:?}"
            ));
        }
    }
    for (pointer, len) in &expect.array_len {
        let got = selected(root, pointer);
        let actual = got.first().and_then(|value| value.as_array()).map(Vec::len);
        if got.len() != 1 || actual != Some(*len) {
            return Err(format!(
                "{label}: {pointer} has length {actual:?}, fixture claims {len}"
            ));
        }
    }
    for pointer in &expect.non_empty_array {
        let got = selected(root, pointer);
        if got.is_empty()
            || got
                .iter()
                .any(|value| value.as_array().is_none_or(Vec::is_empty))
        {
            return Err(format!(
                "{label}: {pointer} is not a non-empty array: {got:?}"
            ));
        }
    }
    for (pointer, want) in &expect.includes {
        let mut got: Vec<&str> = selected(root, pointer)
            .into_iter()
            .filter_map(Value::as_str)
            .collect();
        got.sort_unstable();
        let mut want_sorted = want.clone();
        want_sorted.sort_unstable();
        if got != want_sorted {
            return Err(format!(
                "{label}: {pointer} is {got:?}, fixture claims exactly {want_sorted:?}"
            ));
        }
    }
    for pointer in &expect.absent {
        if let Some(value) = selected(root, pointer).first() {
            return Err(format!("{label}: {pointer} must be absent, got {value}"));
        }
    }
    Ok(())
}

/// Apply one `expect` block; `Err` names the row/case and the mismatch.
fn check(
    expect: &Expect,
    response: &listener::ResponseEnvelope,
    label: &str,
) -> Result<(), String> {
    let status = response.status.as_u16();
    if status != expect.status {
        return Err(format!(
            "{label}: status {status}, fixture claims {}; body: {}",
            expect.status,
            excerpt(&response.body)
        ));
    }
    let content_type = response
        .headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if let Some(wanted) = &expect.content_type_prefix
        && !content_type.starts_with(wanted)
    {
        return Err(format!(
            "{label}: content-type {content_type:?}, fixture claims prefix {wanted:?}"
        ));
    }
    if let Some(wanted) = &expect.body_prefix
        && !response.body.starts_with(wanted.as_bytes())
    {
        return Err(format!("{label}: body does not start with {wanted:?}"));
    }
    if let Some(wanted) = &expect.body_suffix
        && !response.body.ends_with(wanted.as_bytes())
    {
        return Err(format!("{label}: body does not end with {wanted:?}"));
    }
    if !expect.wants_json() {
        return Ok(());
    }
    let root: Value = serde_json::from_slice(&response.body)
        .map_err(|err| format!("{label}: body is not JSON ({err})"))?;
    check_json(expect, &root, label)
}

/// Parse one fixture document.
fn fixture(source: &str) -> Fixture {
    serde_json::from_str(source).expect("fixture is a compat document")
}

/// Send every case of one fixture document through `server`; a `hold_slot`
/// case first takes the process-global GPU slot, so the request meets real
/// contention. Mismatches are collected under the row/case label.
async fn run_cases(server: &TestServer, source: &str, failures: &mut Vec<String>) {
    let fixture = fixture(source);
    for case in &fixture.cases {
        let _held = case.hold_slot.then(|| {
            honkbox_residency::global()
                .try_reserve()
                .expect("hold the slot")
        });
        let response = send(server, &case.request).await;
        let label = format!("{} / {}", fixture.row, case.name);
        if let Err(mismatch) = check(&case.expect, &response, &label) {
            failures.push(mismatch);
        }
    }
}

/// Every claimed row passes its fixture against the native route; all
/// mismatches are collected so one run reports the whole matrix.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn claimed_rows_pass_their_fixtures() {
    let (_slot, _ledger) = slot_and_ledger().await;
    let app = compat_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let mut failures = Vec::new();
    for source in FIXTURES {
        run_cases(&server, source, &mut failures).await;
    }
    server.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every fixture lists the shims it rejects; each one with a stub-observable
/// wire answer is probed and must answer as the fixture says (404, the
/// static UI fallback, or the named rejection) — never a served shim.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn rejected_shims_are_listed_and_not_served() {
    let (_slot, _ledger) = slot_and_ledger().await;
    let app = compat_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let mut failures = Vec::new();
    for source in FIXTURES {
        let fixture = fixture(source);
        assert!(
            !fixture.rejected.is_empty(),
            "{}: its non-goal shims must be listed",
            fixture.row
        );
        for rejection in &fixture.rejected {
            if rejection.listed_only {
                continue;
            }
            let label = format!("{} ! {}", fixture.row, rejection.shim);
            let (Some(request), Some(expect)) = (&rejection.request, &rejection.expect) else {
                panic!("{label}: needs a probe or `listed_only: true`");
            };
            let response = send(&server, request).await;
            if let Err(mismatch) = check(expect, &response, &label) {
                failures.push(mismatch);
            }
        }
    }
    server.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
