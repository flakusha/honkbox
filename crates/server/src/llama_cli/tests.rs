//! Fixture-only tests: a shell shim stands in for the vendored tools, so no
//! model bytes, GPU, network, or installed `llama.cpp` binary is needed.

use super::*;
use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::sync::atomic::{AtomicU64, Ordering};

// E2E auto-download support (`tests/support/` harness helpers), used
// only by the opt-in live gate below.
#[path = "../../tests/support/fixture_model.rs"]
pub(crate) mod fixture_model;
#[path = "../../tests/support/listener.rs"]
pub(crate) mod listener;

static NEXT: AtomicU64 = AtomicU64::new(0);

/// Serialize these fixture tests: the kernel refuses to exec a file that has
/// an open write fd, and a sibling test's fork can inherit ours between open
/// and close. Held by the fixture for the whole test (poison-tolerant: a
/// failed test must not wedge the rest of the binary).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Fixture(
    PathBuf,
    // Held for the test's lifetime to serialize the fixture tests; only its
    // Drop matters, so the field is never read.
    #[allow(dead_code)] std::sync::MutexGuard<'static, ()>,
);

impl Fixture {
    fn new() -> Self {
        let serial = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!(
                "honkbox-llama-cli-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&dir).expect("fixture dir");
        Self(dir, serial)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// Executable shim printing its argv and a known stdout payload. Written
    /// under a staging name and renamed into place: the exec'd path only ever
    /// names a fully written file whose write handle is closed.
    fn shim(&self, name: &str, body: &str) -> PathBuf {
        let path = self.path(name);
        let staging = self.path(&format!(".{name}.staging"));
        fs::write(&staging, format!("#!/bin/sh\n{body}\n")).expect("write shim");
        let mut perms = fs::metadata(&staging).expect("shim metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&staging, perms).expect("chmod shim");
        fs::rename(&staging, &path).expect("install shim");
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Minimal GGUF header: magic, version, no tensors, one `general.file_type`.
fn gguf(path: &Path, file_type: u32) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&17u64.to_le_bytes());
    bytes.extend_from_slice(b"general.file_type");
    bytes.extend_from_slice(&4u32.to_le_bytes()); // GGUF u32
    bytes.extend_from_slice(&file_type.to_le_bytes());
    fs::write(path, bytes).expect("write gguf fixture");
}

const ECHO_ARGV: &str =
    "for a in \"$@\"; do printf 'ARG:%s\\n' \"$a\"; done\nprintf 'stdout-payload\\n'";

#[test]
fn quantize_passes_every_flag_and_stdout_byte_identically() {
    let fixture = Fixture::new();
    let input = fixture.path("in.gguf");
    let output = fixture.path("out.gguf");
    let imatrix = fixture.path("imatrix.dat");
    gguf(&input, 1); // F16: no requantize guard
    let shim = fixture.shim("llama-quantize", ECHO_ARGV);

    let mut stdout = Vec::new();
    quantize_to(
        QuantizeArgs {
            input: input.clone(),
            output: output.clone(),
            quant_type: "Q4_K_M".to_owned(),
            imatrix: Some(imatrix.clone()),
            allow_requantize: false,
            tensor_type: vec!["blk.*=Q8_0".to_owned(), "output.weight=Q6_K".to_owned()],
            keep_split: true,
            override_kv: vec!["general.name=fixture".to_owned()],
            leave_output_tensor: true,
            pure: true,
            binary: Some(shim),
        },
        &mut stdout,
    )
    .expect("delegation");
    assert_eq!(
        stdout,
        format!(
            "ARG:{}\nARG:{}\nARG:Q4_K_M\nARG:--imatrix\nARG:{}\nARG:--tensor-type\nARG:blk.*=Q8_0\nARG:--tensor-type\nARG:output.weight=Q6_K\nARG:--override-kv\nARG:general.name=fixture\nARG:--keep-split\nARG:--leave-output-tensor\nARG:--pure\nstdout-payload\n",
            input.display(),
            output.display(),
            imatrix.display()
        )
        .as_bytes()
    );
}

#[test]
fn quantize_guard_refuses_before_spawn_unless_allow_requantize() {
    let fixture = Fixture::new();
    let input = fixture.path("already.gguf");
    gguf(&input, 15); // Q4_K_M
    let marker = fixture.path("spawned");
    let shim = fixture.shim(
        "llama-quantize",
        &format!("printf 'ran' > '{}'", marker.display()),
    );
    let make_args = |allow| QuantizeArgs {
        input: input.clone(),
        output: fixture.path("out.gguf"),
        quant_type: "Q4_K_M".to_owned(),
        imatrix: None,
        allow_requantize: allow,
        tensor_type: Vec::new(),
        keep_split: false,
        override_kv: Vec::new(),
        leave_output_tensor: false,
        pure: false,
        binary: Some(shim.clone()),
    };

    assert_eq!(
        honkbox_registry::probe_quant_label(&input),
        Some("Q4_K_M"),
        "fixture quant label"
    );
    let mut stdout = Vec::new();
    let err = quantize_to(make_args(false), &mut stdout).expect_err("guarded requantize");
    assert_eq!(
        err,
        "already quantized to Q4_K_M: pass --allow-requantize to requantize"
    );
    assert_eq!(stdout.len(), 0);
    assert!(!marker.exists(), "guarded requantize must not spawn");

    quantize_to(make_args(true), &mut stdout).expect("allowed requantize");
    assert_eq!(stdout.len(), 0); // this shim signals via the marker file
    assert!(marker.exists());
}

#[test]
fn export_lora_passes_flags_and_writes_a_probeable_gguf() {
    let fixture = Fixture::new();
    let source = fixture.path("merge.gguf");
    let base = fixture.path("base.gguf");
    let output = fixture.path("merged.gguf");
    gguf(&source, 1); // F16
    let shim = fixture.shim(
        "llama-export-lora",
        &format!(
            "cp '{}' '{}'\n{ECHO_ARGV}",
            source.display(),
            output.display()
        ),
    );
    let mut stdout = Vec::new();
    export_lora_to(
        ExportLoraArgs {
            model: base.clone(),
            lora: Some("a.gguf,b.gguf".to_owned()),
            lora_scaled: Some("c.gguf:0.5".to_owned()),
            output: Some(output.clone()),
            binary: Some(shim),
        },
        &mut stdout,
    )
    .expect("delegation");
    assert_eq!(
        stdout,
        format!(
            "ARG:-m\nARG:{}\nARG:--lora\nARG:a.gguf,b.gguf\nARG:--lora-scaled\nARG:c.gguf:0.5\nARG:-o\nARG:{}\nstdout-payload\n",
            base.display(),
            output.display()
        )
        .as_bytes()
    );
    assert_eq!(honkbox_registry::probe_quant_label(&output), Some("F16"));
}

#[test]
fn nonzero_child_status_is_a_named_error() {
    let fixture = Fixture::new();
    let shim = fixture.shim("fail", "exit 7");
    let mut stdout = Vec::new();
    let err = run(&shim, &[OsString::from("x")], &mut stdout).expect_err("nonzero status");
    assert!(err.contains("exited with"), "{err}");
    assert_eq!(stdout.len(), 0);
}
/// Two-step symmetric logits fixture (hand-computed stats live with the
/// scorer; the CLI test only pins plumbing, not arithmetic).
const TINY_JSONL: &str = concat!(
    "{\"step\":0,\"correct\":1,\"base\":[[0,0.0],[1,0.0]],\"candidate\":[[0,0.0],[1,0.6931471805599453]]}\n",
    "{\"step\":1,\"correct\":0,\"base\":[[0,0.0],[1,0.0]],\"candidate\":[[0,0.6931471805599453],[1,0.0]]}\n",
);

fn offline_args(jsonl: PathBuf, scoreboard: PathBuf) -> PerplexityArgs {
    PerplexityArgs {
        from_logits: Some(jsonl),
        from_dumps: None,
        tokens: None,
        label: Some("tiny".to_owned()),
        quant: Some("Q4_K_M".to_owned()),
        size_bytes: Some(1000),
        scoreboard: Some(scoreboard),
        model: None,
        prompt: None,
        ctx_size: None,
        batch_size: None,
        kl_divergence: false,
        kl_divergence_base: None,
        show_statistics: false,
        no_ppl: false,
        output_frequency: None,
        save_frequency: None,
        in_file: None,
        nextn: None,
        extra: Vec::new(),
        binary: None,
    }
}

#[test]
fn perplexity_passes_mirrored_flags_and_stdout_byte_identically() {
    let fixture = Fixture::new();
    let model = fixture.path("model.gguf");
    gguf(&model, 0);
    let base = fixture.path("base.json");
    let matrix = fixture.path("imatrix.dat");
    let shim = fixture.shim("llama-perplexity", ECHO_ARGV);

    let mut stdout = Vec::new();
    perplexity_to(
        PerplexityArgs {
            from_logits: None,
            from_dumps: None,
            tokens: None,
            label: None,
            quant: None,
            size_bytes: None,
            scoreboard: None,
            model: Some(model.clone()),
            prompt: None,
            ctx_size: Some(512),
            batch_size: Some(128),
            kl_divergence: true,
            kl_divergence_base: Some(base.clone()),
            show_statistics: true,
            no_ppl: true,
            output_frequency: Some(10),
            save_frequency: Some(20),
            in_file: Some(matrix.clone()),
            nextn: Some(4),
            extra: vec![OsString::from("--extra"), OsString::from("1")],
            binary: Some(shim),
        },
        &mut stdout,
    )
    .expect("delegation");
    assert_eq!(
        stdout,
        format!(
            "ARG:--model\nARG:{}\nARG:--ctx-size\nARG:512\nARG:--batch-size\nARG:128\nARG:--kl-divergence\nARG:--kl-divergence-base\nARG:{}\nARG:--show-statistics\nARG:--no-ppl\nARG:--output-frequency\nARG:10\nARG:--save-frequency\nARG:20\nARG:--in-file\nARG:{}\nARG:--nextn\nARG:4\nARG:--extra\nARG:1\nstdout-payload\n",
            model.display(),
            base.display(),
            matrix.display()
        )
        .as_bytes()
    );
}

#[test]
fn perplexity_offline_scores_fixture_and_appends_scoreboard() {
    let fixture = Fixture::new();
    let jsonl = fixture.path("tiny.jsonl");
    fs::write(&jsonl, TINY_JSONL).expect("fixture");
    let scoreboard = fixture.path("scoreboard.jsonl");

    let mut stdout = Vec::new();
    perplexity_to(offline_args(jsonl, scoreboard.clone()), &mut stdout).expect("offline scoring");
    let printed = String::from_utf8(stdout).expect("utf8 row");
    let row: serde_json::Value = serde_json::from_str(printed.trim()).expect("row parses");
    assert_eq!(row["model"], "tiny");
    assert_eq!(row["quant"], "Q4_K_M");
    assert_eq!(row["size_bytes"], serde_json::json!(1000));
    assert_eq!(row["steps"], serde_json::json!(2));
    assert!((row["ppl_mean"].as_f64().expect("ppl") - 1.5).abs() < 1e-12);
    let stored = fs::read_to_string(&scoreboard).expect("scoreboard written");
    assert_eq!(stored.trim(), printed.trim(), "appended row matches stdout");
}
/// Operator data dir (mirrors the config load precedence: env data dir,
/// then the XDG state home).
fn live_data_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("HONKBOX_DATA_DIR") {
        return PathBuf::from(dir);
    }
    let state = match std::env::var_os("XDG_STATE_HOME") {
        Some(home) => PathBuf::from(home),
        None => PathBuf::from(std::env::var_os("HOME").expect("HOME or XDG_STATE_HOME"))
            .join(".local")
            .join("state"),
    };
    state.join("honkbox")
}

/// Release-shaped config rooted at the operator data dir with the managed
/// model folders as scan roots, so an auto-downloaded fixture is
/// re-discoverable by `GET /v1/models` after the rescan.
fn live_config(
    data_dir: &Path,
    mgr: std::sync::Arc<crate::downloads::DownloadManager>,
) -> crate::routes::AppConfig {
    let models = data_dir.join("models");
    crate::routes::AppConfig {
        auth: crate::routes::AuthConfig::default(),
        recognition: std::sync::Arc::new(honkbox_recognition_worker::StubRecognition),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: std::sync::Arc::new(std::sync::RwLock::new(std::sync::Arc::new(
            honkbox_api_types::ModelCatalog {
                object: "list".to_owned(),
                data: Vec::new(),
            },
        ))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: vec![models.join("llm")],
            comfyui_dirs: vec![models.join("sd")],
            stt_dirs: vec![models.join("stt")],
            tts_dirs: vec![models.join("tts")],
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: None,
        tts_model: None,
        sd_model: None,
        llm: std::sync::Arc::new(honkbox_llm_worker::StubLlm::default()),
        stt: std::sync::Arc::new(honkbox_audio_worker::StubStt),
        tts: std::sync::Arc::new(honkbox_audio_worker::StubTts),
        sd: std::sync::Arc::new(honkbox_sd_core::StubPipeline),
        swap: None,
        embed: std::sync::Arc::new(crate::swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_secs(60),
        data_dir: Some(data_dir.to_path_buf()),
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            Some(data_dir.to_path_buf()),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: mgr,
    }
}

/// Map `ensure_model`'s result to the live-smoke model path: `Ok(None)` is
/// the skip-by-default path (`AutoDownloadDisabled` only); every other
/// failure stays an error and is never downgraded to a skip.
fn resolve_auto_download_outcome(
    outcome: Result<PathBuf, fixture_model::EnsureError>,
) -> Result<Option<PathBuf>, fixture_model::EnsureError> {
    match outcome {
        Ok(path) => Ok(Some(path)),
        Err(fixture_model::EnsureError::AutoDownloadDisabled) => Ok(None),
        Err(err) => Err(err),
    }
}

/// Fallback when `HONKBOX_LIVE_GGUF` is unset: fetch the tiny pinned LLM
/// fixture through honkbox's own `POST /v1/downloads` path (gated by
/// `HONKBOX_E2E_AUTO_DOWNLOAD=1` + `HONKBOX_E2E_DOWNLOAD_MAX_BYTES`; with
/// the flags off the helper refuses, so the gate stays skip-by-default).
/// `None` means the smoke skipped because the auto-download gate is off.
fn auto_download_live_model() -> Option<PathBuf> {
    let data_dir = live_data_dir();
    let mgr = std::sync::Arc::new(
        crate::downloads::DownloadManager::new(Some(data_dir.join("models")))
            .expect("download manager"),
    );
    let config = std::sync::Arc::new(live_config(&data_dir, std::sync::Arc::clone(&mgr)));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let outcome = runtime.block_on(async move {
        tokio::spawn(crate::routes::rescan_on_downloads(
            (*config).clone(),
            mgr.rescan_signal(),
        ));
        let server = listener::TestServer::start(crate::salvo_app::router(&config)).await;
        let fx =
            fixture_model::known_model("tiny-llm-stories260k").expect("tiny LLM fixture entry");
        let outcome = fixture_model::ensure_model(&server, fx, &data_dir).await;
        server.shutdown().await;
        resolve_auto_download_outcome(outcome)
    });
    match outcome {
        Ok(Some(path)) => Some(path),
        Ok(None) => {
            eprintln!(
                "SKIP live_perplexity_passthrough_smoke: auto-download fixture unavailable \
                 (model absent and {} is off); set {}=1 and {}=<bytes> to enable the \
                 fetch, or HONKBOX_LIVE_GGUF to a local GGUF",
                fixture_model::AUTO_DOWNLOAD_ENV,
                fixture_model::AUTO_DOWNLOAD_ENV,
                fixture_model::MAX_BYTES_ENV,
            );
            None
        }
        Err(err) => panic!(
            "auto-download fixture unavailable: {err}; set HONKBOX_LIVE_GGUF to a local GGUF instead"
        ),
    }
}

/// Live gate: the real vendored tool on a real GGUF (`HONKBOX_LIVE_GGUF`).
/// Ignored by default: needs the binary on `PATH` and a model file. With no
/// path set, the e2e auto-download flags fetch the pinned tiny LLM fixture
/// through honkbox's own download endpoint.
#[test]
#[ignore = "needs HONKBOX_LIVE_GGUF + vendored llama-perplexity, or the e2e auto-download flags"]
fn live_perplexity_passthrough_smoke() {
    let model = match std::env::var_os("HONKBOX_LIVE_GGUF") {
        Some(path) => PathBuf::from(path),
        None => match auto_download_live_model() {
            Some(path) => path,
            None => return,
        },
    };
    let _fixture = Fixture::new();
    let mut stdout = Vec::new();
    perplexity_to(
        PerplexityArgs {
            from_logits: None,
            from_dumps: None,
            tokens: None,
            label: None,
            quant: None,
            size_bytes: None,
            scoreboard: None,
            model: Some(model),
            prompt: None,
            ctx_size: Some(32),
            batch_size: None,
            kl_divergence: false,
            kl_divergence_base: None,
            show_statistics: true,
            no_ppl: false,
            output_frequency: None,
            save_frequency: None,
            in_file: None,
            nextn: None,
            extra: Vec::new(),
            binary: None,
        },
        &mut stdout,
    )
    .expect("live perplexity runs");
    assert!(!stdout.is_empty(), "vendored tool prints statistics");
}
#[test]
fn auto_download_skips_only_when_gate_disabled() {
    use fixture_model::EnsureError;
    let ready =
        resolve_auto_download_outcome(Ok(PathBuf::from("/tmp/model.gguf"))).expect("ready path");
    assert_eq!(ready, Some(PathBuf::from("/tmp/model.gguf")));
    let skipped = resolve_auto_download_outcome(Err(EnsureError::AutoDownloadDisabled))
        .expect("disabled gate is a skip");
    assert_eq!(skipped, None);
    for err in [
        EnsureError::Misconfigured("cap missing".to_owned()),
        EnsureError::TooLarge {
            bytes_total: 2,
            max_bytes: 1,
        },
        EnsureError::NoSizeReported,
        EnsureError::Download("503".to_owned()),
        EnsureError::SlugTimeout("llm:x".to_owned()),
    ] {
        let outcome = resolve_auto_download_outcome(Err(err));
        assert!(
            outcome.is_err(),
            "real failure must stay an error: {outcome:?}"
        );
    }
}
#[test]
fn perplexity_from_dumps_pairs_and_scores() {
    let fixture = Fixture::new();
    let base = fixture.path("base.json");
    let candidate = fixture.path("cand.json");
    let tokens = fixture.path("tokens.txt");
    let dump = "{\"steps\":[{\"top_k\":[[0,0.0],[1,0.0]]}]}";
    fs::write(&base, dump).expect("base dump");
    fs::write(&candidate, dump).expect("candidate dump");
    fs::write(&tokens, "1\n").expect("token ids");
    let scoreboard = fixture.path("scoreboard.jsonl");

    let mut stdout = Vec::new();
    perplexity_to(
        PerplexityArgs {
            from_logits: None,
            from_dumps: Some(vec![base, candidate]),
            tokens: Some(tokens),
            label: Some("paired".to_owned()),
            quant: None,
            size_bytes: None,
            scoreboard: Some(scoreboard.clone()),
            model: None,
            prompt: None,
            ctx_size: None,
            batch_size: None,
            kl_divergence: false,
            kl_divergence_base: None,
            show_statistics: false,
            no_ppl: false,
            output_frequency: None,
            save_frequency: None,
            in_file: None,
            nextn: None,
            extra: Vec::new(),
            binary: None,
        },
        &mut stdout,
    )
    .expect("pair scoring");
    let printed = String::from_utf8(stdout).expect("utf8 row");
    let row: serde_json::Value = serde_json::from_str(printed.trim()).expect("row parses");
    assert_eq!(row["model"], "paired");
    assert_eq!(row["quant"], "unknown");
    assert_eq!(row["size_bytes"], serde_json::json!(0));
    assert_eq!(row["steps"], serde_json::json!(1));
    assert!((row["ppl_mean"].as_f64().expect("ppl") - 2.0).abs() < 1e-12);
    let stored = fs::read_to_string(&scoreboard).expect("scoreboard written");
    assert_eq!(stored.trim(), printed.trim());
}

#[test]
fn perplexity_rejects_two_offline_sources() {
    let fixture = Fixture::new();
    let jsonl = fixture.path("tiny.jsonl");
    fs::write(&jsonl, TINY_JSONL).expect("fixture");
    let mut stdout = Vec::new();
    let err = perplexity_to(
        PerplexityArgs {
            from_logits: Some(jsonl),
            from_dumps: Some(vec![PathBuf::from("a"), PathBuf::from("b")]),
            tokens: None,
            label: None,
            quant: None,
            size_bytes: None,
            scoreboard: None,
            model: None,
            prompt: None,
            ctx_size: None,
            batch_size: None,
            kl_divergence: false,
            kl_divergence_base: None,
            show_statistics: false,
            no_ppl: false,
            output_frequency: None,
            save_frequency: None,
            in_file: None,
            nextn: None,
            extra: Vec::new(),
            binary: None,
        },
        &mut stdout,
    )
    .expect_err("both sources rejected");
    assert_eq!(
        err,
        "perplexity_one_source: pass --from-logits or --from-dumps, not both"
    );
}
