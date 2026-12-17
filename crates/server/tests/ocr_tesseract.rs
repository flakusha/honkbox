//! `engine: "tesseract"` on `POST /v1/ocr/ingest`: the supervised external
//! OCR engine (`TASK-ocr-tesseract-cli-engine`). A fake `tesseract` shell
//! script stands in for the binary: one page is one supervised process
//! group — explicit per-page argv, a thread cap through the environment, a
//! timeout, a memory cap, cancel without orphans — and every outcome, the
//! failed and cancelled ones included, still commits its log and sidecar.

#![cfg(unix)]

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

use std::collections::HashSet;
use std::io::Cursor;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use base64::Engine as _;
use honkbox_api_types::OcrResult;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_external_tools::{
    Capability, Config as ToolsConfig, Registry as ToolsRegistry, Status as ToolStatus, ToolId,
    Unavailable,
};
use honkbox_llm_worker::StubLlm;
use honkbox_residency::ResourceKind;
use listener::TestServer;
use reqwest::StatusCode;
use routes::ocr_tesseract::{self as engine, LOG_NAME, PageLimits};
use routes::{AppConfig, AuthConfig, TesseractEngine, set_registry_for_tests};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

/// The registry slot and the one OCR admission slot are process-global:
/// serialize the tests that install an engine or take the slot.
static LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// The version the injected probe reports.
const ENGINE_VERSION: &str = "5.3.0";

/// A Tesseract TSV page: two words with boxes and confidence.
const TSV_BODY: &str = "cat <<'TSV'\nlevel\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n1\t1\t0\t0\t0\t0\t0\t0\t0\t0\t-1\t\n5\t1\t1\t1\t1\t1\t10\t20\t40\t18\t96.500000\tHONK\n5\t1\t1\t1\t1\t2\t55\t20\t50\t18\t95.125000\tTESSERACT\nTSV\n";

/// An engine that fails loudly on stderr.
const FAIL_BODY: &str = "echo 'Failed loading language' >&2; exit 1";

/// An engine whose output is not a TSV.
const JUNK_BODY: &str = "echo 'this is not a TSV'";

/// A result file lands just before the job guard drops; wait for the
/// registry to clear so the next test starts with a free slot.
fn wait_idle() {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let busy: Vec<_> = jobs_registry::global()
            .list()
            .into_iter()
            .filter(|job| job.kind == "ocr")
            .collect();
        if busy.is_empty() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "OCR job never left the registry: {busy:?}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Live OCR leases in the ledger (the admission slot).
fn ocr_running() -> u64 {
    honkbox_residency::global()
        .resource_snapshot()
        .per_kind
        .iter()
        .find(|(kind, _)| *kind == ResourceKind::Ocr)
        .map_or(0, |(_, row)| row.running)
}

/// Serialize the tests sharing the registry slot and the OCR admission
/// slot, then reap anything a panicked sibling left running: a failed
/// assertion inside one test must not wedge the rest of the binary.
async fn lock_and_reset() -> tokio::sync::MutexGuard<'static, ()> {
    let lock = LOCK.lock().await;
    for job in jobs_registry::global()
        .list()
        .into_iter()
        .filter(|job| job.kind == "ocr")
    {
        jobs_registry::global().cancel(&job.id);
    }
    wait_idle();
    wait_until(|| ocr_running() == 0, "the OCR lease to drain");
    lock
}

fn scratch(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-ocr-tesseract-{tag}-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// An executable fake `tesseract`: the page branch records its argv and
/// thread cap next to the script, then runs `body`.
fn fake_tesseract(dir: &Path, body: &str) -> PathBuf {
    let binary = dir.join("tesseract");
    let dir_display = dir.display();
    std::fs::write(
        &binary,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{dir_display}/argv.log'\nprintf '%s\\n' \"$OMP_THREAD_LIMIT\" > '{dir_display}/threads.log'\n{body}\n",
        ),
    )
    .expect("fake tesseract script");
    std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755))
        .expect("executable fake tesseract");
    binary
}

/// Install (or drop) a probed `Tesseract` engine: the fake binary, the
/// tessdata dir the cache identity hashes and the installed languages.
async fn install_engine(binary: Option<&Path>, tessdata: Option<&Path>, languages: &[&str]) {
    let registry = binary.map(|binary| {
        ToolsRegistry::from_statuses(
            ToolsConfig {
                tesseract_path: Some(binary.to_path_buf()),
                tessdata_dir: tessdata.map(Path::to_path_buf),
                ..ToolsConfig::default()
            },
            vec![ToolStatus {
                id: ToolId::Tesseract,
                version: Some(ENGINE_VERSION.to_owned()),
                capabilities: std::iter::once(Capability::Ocr)
                    .chain(
                        languages
                            .iter()
                            .map(|code| Capability::detail(&format!("lang:{code}"))),
                    )
                    .collect(),
                devices: Vec::new(),
                unavailable: None,
            }],
        )
    });
    set_registry_for_tests(registry).await;
}

/// A plan over a fake binary with the probed `eng` language, bounded by the
/// limits the test chooses.
fn plan_for(binary: &Path, limits: PageLimits) -> engine::TesseractPlan {
    let record = TesseractEngine {
        version: ENGINE_VERSION.to_owned(),
        binary: binary.to_path_buf(),
        languages: vec!["eng".to_owned()],
        tessdata_dir: None,
    };
    let mut plan = engine::plan(&record, None).expect("the plan");
    plan.limits = limits;
    plan
}

fn png_bytes(fill: u8) -> Vec<u8> {
    let image = image::RgbImage::from_fn(8, 8, |_, _| image::Rgb([fill, fill, fill]));
    let mut bytes = Vec::new();
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
        .expect("encode png");
    bytes
}

fn png_request(fill: u8, language: &str) -> Value {
    json!({
        "data_uri": format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png_bytes(fill))
        ),
        "mode": "full_page",
        "engine": "tesseract",
        "language": language,
    })
}

fn base_config(data_dir: Option<PathBuf>) -> AppConfig {
    AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(std::sync::RwLock::new(Arc::new(
            honkbox_api_types::ModelCatalog {
                object: "list".to_owned(),
                data: Vec::<honkbox_api_types::ModelCatalogEntry>::new(),
            },
        ))),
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
        data_dir,
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    }
}

async fn post(app: &Arc<AppConfig>, body: &Value) -> (StatusCode, Value) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.post_json("/v1/ocr/ingest", body).await;
    server.shutdown().await;
    (response.status, response.json().unwrap_or(Value::Null))
}

fn error_code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or_default()
}

fn message(body: &Value) -> &str {
    body["error"]["message"].as_str().unwrap_or_default()
}

fn bundles(data_dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(data_dir.join("jobs")) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.join("ocr_result.json").exists())
        .collect();
    dirs.sort();
    dirs
}

fn wait_for_result(data_dir: &Path, before: &HashSet<PathBuf>) -> OcrResult {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(dir) = bundles(data_dir)
            .into_iter()
            .find(|dir| !before.contains(dir))
        {
            let bytes = std::fs::read(dir.join("ocr_result.json")).expect("read result");
            return serde_json::from_slice(&bytes).expect("parse result");
        }
        assert!(Instant::now() < deadline, "OCR job result never landed");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Poll until `done` holds (a pid file appears, a killed pid disappears).
fn wait_until(mut done: impl FnMut() -> bool, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Whether the pid is gone from procfs (Linux, like the RSS cap).
fn process_gone(pid: u32) -> bool {
    std::fs::metadata(format!("/proc/{pid}")).is_err()
}

/// The pid a fake engine parked in `<dir>/helper.pid` before hanging.
fn helper_pid(dir: &Path) -> u32 {
    std::fs::read_to_string(dir.join("helper.pid"))
        .expect("helper pid")
        .trim()
        .parse()
        .expect("numeric pid")
}

#[tokio::test]
async fn missing_or_unprobed_tool_is_a_named_501_naming_tesseract() {
    let _lock = lock_and_reset().await;
    let dir = scratch("missing");
    let app = Arc::new(base_config(Some(dir.clone())));
    let body = png_request(7, "eng");
    // No startup discovery ran: the tool is not installed.
    set_registry_for_tests(None).await;
    let (status, error) = post(&app, &body).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{error}");
    assert_eq!(error_code(&error), "ocr_engine_unavailable");
    assert!(message(&error).contains("tesseract"), "{error}");

    // A present-but-misbehaving binary: the 501 carries the probe reason.
    set_registry_for_tests(Some(ToolsRegistry::from_statuses(
        ToolsConfig::default(),
        vec![ToolStatus {
            id: ToolId::Tesseract,
            version: None,
            capabilities: Vec::new(),
            devices: Vec::new(),
            unavailable: Some(Unavailable::ProbeFailed(
                "no traineddata language".to_owned(),
            )),
        }],
    )))
    .await;
    let (status, error) = post(&app, &body).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{error}");
    assert!(
        message(&error).contains("no traineddata language"),
        "{error}"
    );
    set_registry_for_tests(None).await;
    // Refused before admission: no job, no bundle.
    assert_eq!(bundles(&dir).len(), 0);
}

#[tokio::test]
async fn unknown_engine_is_a_named_501() {
    let _lock = lock_and_reset().await;
    let dir = scratch("unknown-engine");
    let app = Arc::new(base_config(Some(dir.clone())));
    let mut body = png_request(7, "eng");
    body["engine"] = json!("paddleocr");
    let (status, error) = post(&app, &body).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{error}");
    assert_eq!(error_code(&error), "ocr_engine_unsupported");
    assert!(message(&error).contains("paddleocr") && message(&error).contains("tesseract"));
    assert_eq!(bundles(&dir).len(), 0);
}

#[tokio::test]
async fn language_hints_are_validated_before_admission() {
    let _lock = lock_and_reset().await;
    let dir = scratch("language");
    let tools = scratch("language-tools");
    let app = Arc::new(base_config(Some(dir.clone())));
    let binary = fake_tesseract(&tools, TSV_BODY);
    install_engine(Some(&binary), None, &["eng", "deu"]).await;
    // A BCP-47 tag is not a Tesseract code; an uninstalled code is a 501.
    for (hint, status, code) in [
        (
            "en",
            StatusCode::BAD_REQUEST,
            "ocr_tesseract_language_invalid",
        ),
        (
            "fra",
            StatusCode::NOT_IMPLEMENTED,
            "ocr_tesseract_language_unavailable",
        ),
    ] {
        let (got, error) = post(&app, &png_request(7, hint)).await;
        assert_eq!(got, status, "{error}");
        assert_eq!(error_code(&error), code, "{error}");
    }
    set_registry_for_tests(None).await;
    // Rejected before admission: the engine never ran and nothing landed.
    assert!(!tools.join("argv.log").exists());
    assert_eq!(bundles(&dir).len(), 0);
    assert!(
        jobs_registry::global()
            .list()
            .iter()
            .all(|job| job.kind != "ocr")
    );
}

#[tokio::test]
async fn image_page_runs_the_engine_without_in_process_weights() {
    let _lock = lock_and_reset().await;
    let dir = scratch("happy");
    let tools = scratch("happy-tools");
    // The config carries the stub recognition backend: no `ocrs` weights.
    let app = Arc::new(base_config(Some(dir.clone())));
    let binary = fake_tesseract(&tools, TSV_BODY);
    install_engine(Some(&binary), None, &["eng"]).await;
    let (status, accepted) = post(&app, &png_request(7, "eng")).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{accepted}");
    let result = wait_for_result(&dir, &HashSet::new());
    assert_eq!(result.engine.id, engine::ENGINE_ID);
    assert_eq!(result.engine.version.as_deref(), Some(ENGINE_VERSION));
    assert!(result.engine.bbox_support && result.engine.confidence_support);
    assert_eq!(result.page_count, 1);
    assert_eq!(result.pages[0].text, "HONK TESSERACT");
    assert_eq!(
        result.pages[0].regions[0].bbox,
        Some([10.0, 20.0, 50.0, 38.0])
    );
    assert!((result.pages[0].regions[1].confidence.unwrap() - 0.95125).abs() < 1e-6);
    assert_eq!(result.engine_note, None);
    // Per-page argv, and the thread cap through the environment (never argv).
    let argv = std::fs::read_to_string(tools.join("argv.log")).expect("recorded argv");
    assert_eq!(argv, "page.png\nstdout\n-l\neng\n--psm\n3\ntsv\n");
    let threads: u32 = std::fs::read_to_string(tools.join("threads.log"))
        .expect("recorded thread cap")
        .trim()
        .parse()
        .expect("numeric thread cap");
    assert!((1..=4).contains(&threads), "thread cap {threads}");
    // Every outcome commits its log next to the result; the page dir is gone.
    let bundles = bundles(&dir);
    assert_eq!(bundles.len(), 1);
    let log = std::fs::read_to_string(bundles[0].join(LOG_NAME)).expect("engine log");
    assert!(
        log.contains("languages=eng") && log.contains(&format!("threads={threads}")),
        "{log}"
    );
    assert!(
        log.contains("page 0 argv: page.png stdout -l eng --psm 3 tsv"),
        "{log}"
    );
    assert!(log.contains("Exited(0)"), "{log}");
    let job_id = accepted["job_id"].as_str().expect("job id");
    assert!(
        !engine::work_dir(job_id).exists(),
        "the page dir outlived the run"
    );
    set_registry_for_tests(None).await;
}

#[tokio::test]
async fn cache_identity_follows_the_traineddata_and_is_unknown_without_it() {
    let _lock = lock_and_reset().await;
    let dir = scratch("cache");
    let tools = scratch("cache-tools");
    let app = Arc::new(base_config(Some(dir.clone())));
    let binary = fake_tesseract(&tools, TSV_BODY);
    let tessdata = tools.join("tessdata");
    std::fs::create_dir_all(&tessdata).expect("tessdata dir");
    std::fs::write(tessdata.join("eng.traineddata"), b"eng-v1").expect("traineddata");
    install_engine(Some(&binary), Some(&tessdata), &["eng"]).await;
    let body = png_request(7, "eng");
    assert_eq!(post(&app, &body).await.0, StatusCode::ACCEPTED);
    assert!(!wait_for_result(&dir, &HashSet::new()).cache_hit);
    let before: HashSet<PathBuf> = bundles(&dir).into_iter().collect();
    assert_eq!(post(&app, &body).await.0, StatusCode::ACCEPTED);
    assert!(wait_for_result(&dir, &before).cache_hit);

    // A replaced model file is a new identity: honest re-execution.
    std::fs::write(tessdata.join("eng.traineddata"), b"eng-v2").expect("traineddata");
    let before: HashSet<PathBuf> = bundles(&dir).into_iter().collect();
    assert_eq!(post(&app, &body).await.0, StatusCode::ACCEPTED);
    assert!(!wait_for_result(&dir, &before).cache_hit);

    // An unlocatable traineddata has no identity: nothing is ever cached.
    std::fs::remove_file(tessdata.join("eng.traineddata")).expect("drop traineddata");
    std::fs::write(tessdata.join("deu.traineddata"), b"deu").expect("traineddata");
    for _ in 0..2 {
        let before: HashSet<PathBuf> = bundles(&dir).into_iter().collect();
        assert_eq!(post(&app, &body).await.0, StatusCode::ACCEPTED);
        assert!(!wait_for_result(&dir, &before).cache_hit);
    }
    set_registry_for_tests(None).await;
}

#[tokio::test]
async fn cancel_kills_the_group_releases_the_lease_and_still_commits_the_log() {
    let _lock = lock_and_reset().await;
    let dir = scratch("cancel");
    let tools = scratch("cancel-tools");
    let app = Arc::new(base_config(Some(dir.clone())));
    let binary = fake_tesseract(
        &tools,
        &format!(
            "sleep 30 & echo $! > '{}/helper.pid'; wait",
            tools.display()
        ),
    );
    install_engine(Some(&binary), None, &["eng"]).await;
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .post_json("/v1/ocr/ingest", &png_request(7, "eng"))
        .await;
    assert_eq!(response.status, StatusCode::ACCEPTED);
    let job_id = response.json::<Value>().expect("job id")["job_id"]
        .as_str()
        .expect("job id")
        .to_owned();
    // The single OCR slot is held while the engine runs: assert on the
    // ledger's live running count, not a zero-demand `try_acquire` (the
    // default per-kind demand is 0 GPU slots, so it is granted even beside a
    // one-slot lease).
    wait_until(|| tools.join("helper.pid").exists(), "the engine to start");
    wait_until(|| ocr_running() > 0, "the OCR lease to be held");
    let helper = helper_pid(&tools);
    let cancel = server
        .request(TestServer::client().post(server.url(&format!("/v1/jobs/{job_id}/cancel"))))
        .await;
    assert_eq!(cancel.status, StatusCode::OK, "{}", cancel.text());
    server.shutdown().await;
    let result = wait_for_result(&dir, &HashSet::new());
    assert!(result.cancelled);
    assert_eq!(result.pages.len(), 0);
    assert_eq!(
        result.engine_note.as_deref(),
        Some("cancelled: the process group was killed")
    );
    // No orphan: the helper the engine spawned died with the group.
    wait_until(|| process_gone(helper), "the killed helper to be reaped");
    // The lease died with the run: the slot is free again.
    wait_until(|| ocr_running() == 0, "the OCR lease to be released");
    let bundles = bundles(&dir);
    assert_eq!(bundles.len(), 1);
    let log = std::fs::read_to_string(bundles[0].join(LOG_NAME)).expect("engine log");
    assert!(
        log.contains("Cancelled") && log.contains("cancelled: the process group was killed"),
        "{log}"
    );
    assert!(
        !engine::work_dir(&job_id).exists(),
        "the page dir outlived the cancel"
    );
    set_registry_for_tests(None).await;
}

#[tokio::test]
async fn availability_is_reported_with_the_probed_version() {
    let _lock = lock_and_reset().await;
    let dir = scratch("report");
    let tools = scratch("report-tools");
    let app = Arc::new(base_config(Some(dir)));
    let binary = fake_tesseract(&tools, TSV_BODY);
    install_engine(Some(&binary), None, &["eng", "deu"]).await;
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server.get("/v1/external-tools/tesseract").await;
    server.shutdown().await;
    assert_eq!(response.status, StatusCode::OK);
    let tool = response.json::<Value>().expect("tool row");
    assert_eq!(tool["id"], "tesseract");
    assert_eq!(tool["version"], ENGINE_VERSION);
    assert_eq!(tool["available"], true);
    let capabilities: Vec<&str> = tool["capabilities"]
        .as_array()
        .expect("capabilities")
        .iter()
        .map(|capability| capability.as_str().expect("capability text"))
        .collect();
    for expected in ["ocr", "lang:eng", "lang:deu"] {
        assert!(capabilities.contains(&expected), "{capabilities:?}");
    }
    set_registry_for_tests(None).await;
}

#[test]
fn a_timeout_kills_the_group_and_reports_the_deadline() {
    let dir = scratch("timeout");
    let binary = fake_tesseract(
        &dir,
        &format!("sleep 30 & echo $! > '{}/helper.pid'; wait", dir.display()),
    );
    let plan = plan_for(
        &binary,
        PageLimits {
            timeout: Duration::from_millis(300),
            ..PageLimits::default()
        },
    );
    let work = engine::work_dir("timeout");
    let outcome = engine::run(&plan, &png_bytes(7), &work, &CancellationToken::new(), None);
    assert!(!outcome.successful && !outcome.cancelled && outcome.pages.is_empty());
    assert_eq!(
        outcome.note.as_deref(),
        Some("the page exceeded its 300ms deadline; the process group was killed")
    );
    assert!(outcome.log.contains("TimedOut"), "{}", outcome.log);
    // No orphan: the helper the engine spawned died with the group.
    wait_until(
        || process_gone(helper_pid(&dir)),
        "the killed helper to be reaped",
    );
    assert!(!work.exists(), "the page dir outlived the run");
}

#[test]
fn the_memory_cap_kills_the_group() {
    let dir = scratch("memory");
    let binary = fake_tesseract(&dir, "exec sleep 30");
    let plan = plan_for(
        &binary,
        PageLimits {
            rss_limit_bytes: 1,
            ..PageLimits::default()
        },
    );
    let work = engine::work_dir("memory");
    let outcome = engine::run(&plan, &png_bytes(7), &work, &CancellationToken::new(), None);
    assert!(!outcome.successful && !outcome.cancelled);
    assert_eq!(
        outcome.note.as_deref(),
        Some("the page exceeded its 1-byte memory cap; the process group was killed")
    );
    assert!(outcome.log.contains("RssExceeded"), "{}", outcome.log);
    assert!(!work.exists(), "the page dir outlived the run");
}

#[test]
fn engine_failures_are_terminal_outcomes_that_keep_the_diagnostic() {
    let dir = scratch("failed");
    let image = png_bytes(7);
    let token = CancellationToken::new();
    for (tag, body, expected) in [
        (
            "exit",
            Some(FAIL_BODY),
            "tesseract exited with code 1: Failed loading language",
        ),
        (
            "junk",
            Some(JUNK_BODY),
            "the TSV output is malformed: tesseract TSV line 1 is malformed: fewer than 11 columns",
        ),
        ("spawn", None, "cannot start tesseract: cannot start "),
    ] {
        let binary = body.map_or_else(
            || dir.join("absent-tesseract"),
            |body| fake_tesseract(&dir, body),
        );
        let plan = plan_for(&binary, PageLimits::default());
        let work = engine::work_dir(tag);
        let outcome = engine::run(&plan, &image, &work, &token, None);
        assert!(!outcome.successful && !outcome.cancelled, "{tag}");
        let note = outcome.note.as_deref().expect("a failure note");
        assert!(note.starts_with(expected), "{tag}: {note}");
        assert!(!outcome.log.is_empty() && !work.exists(), "{tag}");
    }
}

/// `HELLO` in a 5x7 block font, 16 px per cell, on a white page.
fn block_hello_png() -> Vec<u8> {
    const GLYPHS: [&str; 4] = [
        "#...#\n#...#\n#...#\n#####\n#...#\n#...#\n#...#",
        "#####\n#....\n#....\n####.\n#....\n#....\n#####",
        "#....\n#....\n#....\n#....\n#....\n#....\n#####",
        "#####\n#...#\n#...#\n#...#\n#...#\n#...#\n#####",
    ];
    const CELL: u32 = 16;
    let mut image = image::GrayImage::from_pixel(560, 220, image::Luma([255]));
    for (position, glyph) in [0usize, 1, 2, 2, 3].into_iter().enumerate() {
        for (row, cells) in GLYPHS[glyph].split('\n').enumerate() {
            for (column, cell) in cells.bytes().enumerate() {
                if cell == b'#' {
                    let left = 40 + u32::try_from(position * 6 + column).expect("fits") * CELL;
                    let top = 40 + u32::try_from(row).expect("fits") * CELL;
                    for down in 0..CELL {
                        for across in 0..CELL {
                            image.put_pixel(left + across, top + down, image::Luma([0]));
                        }
                    }
                }
            }
        }
    }
    let mut bytes = Vec::new();
    image::DynamicImage::ImageLuma8(image)
        .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
        .expect("encode png");
    bytes
}

/// Opt-in real run (`--ignored`): needs a `tesseract` binary and its `eng`
/// traineddata; `HONKBOX_TEST_TESSERACT=<path>` overrides the binary. The
/// real probe, then one real page through the supervisor.
#[test]
#[ignore = "needs a real tesseract binary and its eng traineddata"]
fn real_tesseract_recognizes_a_page_under_the_supervisor() {
    use honkbox_external_tools::tesseract;
    let binary = std::env::var_os("HONKBOX_TEST_TESSERACT")
        .map_or_else(|| PathBuf::from("tesseract"), PathBuf::from);
    let status = tesseract::status(&binary, Duration::from_secs(20));
    assert!(status.is_available(), "{status:?}");
    let record = TesseractEngine {
        version: status.version.clone().expect("probed version"),
        binary,
        languages: tesseract::languages(&status),
        tessdata_dir: tesseract::resolve_tessdata_dir(None),
    };
    let plan = engine::plan(&record, Some("eng")).expect("the plan");
    let work = engine::work_dir("real");
    let outcome = engine::run(
        &plan,
        &block_hello_png(),
        &work,
        &CancellationToken::new(),
        None,
    );
    assert!(outcome.successful, "{}", outcome.log);
    assert_eq!(outcome.note, None);
    let page = &outcome.pages[0];
    assert!(!page.text.trim().is_empty(), "{}", outcome.log);
    assert!(
        page.regions.iter().all(|region| {
            region.bbox.is_some()
                && region
                    .confidence
                    .is_some_and(|confidence| (0.0..=1.0).contains(&confidence))
        }),
        "{}",
        outcome.log
    );
    assert!(!work.exists(), "the page dir outlived the run");
}
