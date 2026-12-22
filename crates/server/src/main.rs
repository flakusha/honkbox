//! `honkbox` binary: serve the HTTP API + UI, or print the `OpenAPI` document.

#![allow(clippy::duplicate_mod)] // bin + bin-test include the same files twice by design
mod admission;

mod artifacts;
mod backends;
mod camera_path;
mod catalog;
mod cli_out;
use crate::cli_out::{errln, outln};
mod config;
mod container;
mod downloads;
mod engine_bundle;
mod formats;
mod gguf_merge_cli;
mod job_journal;
#[cfg(test)]
mod job_journal_stub;
mod jobs;
mod jobs_registry;
mod llama_cli;
mod llm_attached;
mod logging;
mod metrics;
#[allow(unused_imports)]
// module lives under routes; root re-export keeps crate::model_formats docs resolving
pub(crate) use routes::model_formats;
mod ora;
mod perplexity;
#[allow(dead_code)] // persistence seam; the chat route admission stays on the prefix-layout cut
mod prompt_kv;
#[allow(dead_code)] // explicit family seam; no HTTP route is added by this slice
mod qwen_image21_admission;
mod raster;
mod routes;
#[allow(dead_code)] // wired into the salvo server at the route cutover
mod salvo_app;
#[allow(dead_code)] // wired into the salvo server at the route cutover
mod salvo_middleware;
#[allow(dead_code)] // route batch modules land with their endpoints
mod salvo_routes;
#[allow(dead_code)] // helpers land with the salvo route batches
mod salvo_support;
mod salvo_version;
mod sd_routing;
mod svg;
#[allow(dead_code)] // bin copy; mounted via salvo_routes::specials at GET /v1/chat/websocket
#[path = "routes/ws_chat.rs"]
mod ws_chat;
use salvo::conn::Listener as _;
mod swap;
mod texture_postprocess;
#[allow(dead_code)]
// stage contract; the realtime transport is owned by the envelope/stream tickets
mod voice_barge_in;
#[allow(dead_code)] // internal turn-detection contract; exercised by integration tests
mod voice_turn_detection;

use std::fmt::Write as _;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use backends::{LlmBackend, SdBackend, SttBackend, TtsBackend};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use routes::{ApiDoc, AppConfig};
use sd_routing::ImageFamily;
use tracing::{info, warn};
use utoipa::OpenApi as _;

/// Effective GC settings: explicit CLI flags win over loaded config (which
/// already applies env/file/default precedence).
fn resolve_gc_settings(
    max_age_secs: Option<u64>,
    max_bytes: Option<u64>,
    jobs: &config::JobsConfig,
) -> (Duration, u64) {
    let age = max_age_secs.map_or(jobs.gc_ttl, Duration::from_secs);
    let bytes = max_bytes.unwrap_or(jobs.gc_max_bytes);
    (age, bytes)
}

/// Local-first generative studio.
#[derive(Debug, Parser)]
#[command(name = "honkbox", version, about = "Local-first generative studio")]
struct Cli {
    /// What to run.
    #[command(subcommand)]
    command: Command,
    /// Config file (all sections, e.g. [core]/[models]/[server]/...); defaults to `<data-dir>/honkbox.toml`.
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Data dir root; config/env/log/jobs/models/registry/artifacts derive from it
    /// unless a more specific knob is set. Precedence: --data-dir > `HONKBOX_DATA_DIR` >
    /// [core] `data_dir` > `$XDG_STATE_HOME/honkbox` (fallback `$HOME/.local/state/honkbox`).
    /// [core] `data_dir` cannot relocate the config file already read (one-pass). On
    /// Windows/macOS prefer an explicit --data-dir or `HONKBOX_DATA_DIR` (XDG/HOME fallback is Unix-style).
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,
    /// Env file (dotenv KEY=VALUE); real process env always wins. `--env-file` may be
    /// relative; `HONKBOX_ENV_FILE` must be absolute (a relative value is ignored).
    /// No explicit file: ./honkbox.env then <data-dir>/honkbox.env (first key wins).
    /// Picks one file when --env-file/HONKBOX_ENV_FILE is set.
    #[arg(long, global = true)]
    env_file: Option<PathBuf>,
}

/// Subcommands: the only entry points of the binary.
#[derive(Debug, Subcommand)]
enum Command {
    /// Serve the HTTP API + UI.
    Serve(ServeArgs),
    /// Print the codegen envelope: unmerged `utoipa`/`salvo` `OpenAPI` JSON strings plus served paths (the codegen script merges them).
    Codegen,
    /// Inspect discovered model files.
    Models {
        /// What to do with the model list.
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Show or allocate the XDG-state env file (dotenv: KEY=VALUE, for secrets like `HF_TOKEN`).
    Env(EnvArgs),
    /// Render an image into `<data-dir>/jobs/{ulid}/` (sync; picks `--backend`).
    Generate(GenerateArgs),
    /// Chat once via the LLM pipeline; prints `ChatResponse` JSON.
    Chat(ChatArgs),
    /// Dump deterministic greedy top-k logits for a fixed prompt (the KLD
    /// gate's input; needs a GGUF file path, no registry involvement).
    Logits(LogitsArgs),
    /// Score dumped-logits fixtures into a perplexity/KLD scoreboard row
    /// (offline default), or delegate to the vendored `llama-perplexity`
    /// tool (passthrough, no re-computation).
    Perplexity(llama_cli::PerplexityArgs),
    /// Offline GGUF quantization via the vendored `llama-quantize` binary.
    Quantize(llama_cli::QuantizeArgs),
    /// Offline LoRA→GGUF merge via the vendored `llama-export-lora` binary.
    ExportLora(llama_cli::ExportLoraArgs),
    /// Merge split GGUF parts (`*-00001-of-000NN.gguf`) via the vendored
    /// `llama-gguf-split --merge`; output lands beside the parts.
    GgufMerge(gguf_merge_cli::GgufMergeArgs),
    /// Transcribe a wav file; prints `Transcript` JSON.
    Transcribe(TranscribeArgs),
    /// Synthesize text to wav; writes `--out`, prints a JSON summary.
    Synthesize(SynthesizeArgs),
    /// Run job-bundle GC once: expire old bundles, enforce the size cap,
    /// sweep `*.part` and stale scratch PNGs in the honkbox tmp `sd-*` buckets.
    Gc {
        /// Age (seconds) past which job bundles and temp files are removed.
        /// Defaults to the loaded config/env GC TTL when omitted.
        #[arg(long)]
        max_age_secs: Option<u64>,
        /// Total size cap across job bundles (bytes); oldest evicted first.
        /// Defaults to the loaded config/env GC max bytes when omitted.
        #[arg(long)]
        max_bytes: Option<u64>,
    },
    /// Revalidate and explicitly resume an interrupted or failed inference journal.
    JobJournalResume {
        /// Registered job id whose journal should resume.
        job_id: String,
        /// Exact plan hash recorded by the original submission.
        #[arg(long)]
        plan_sha256: String,
    },
}

/// Top-level help groups, in display order: `(heading, subcommands)`.
/// Single source of truth for how `honkbox --help` groups subcommands; every
/// subcommand must appear exactly once.
const COMMAND_GROUPS: &[(&str, &[&str])] = &[
    ("Server & API", &["serve", "codegen"]),
    ("Models & registry", &["models", "env"]),
    ("Image generation", &["generate"]),
    ("LLM", &["chat", "logits", "perplexity"]),
    (
        "Model tooling (offline GGUF)",
        &["quantize", "export-lora", "gguf-merge"],
    ),
    ("Audio", &["transcribe", "synthesize"]),
    ("Maintenance", &["gc", "job-journal-resume"]),
    ("Help", &["help"]),
];

/// Render the grouped subcommand section for top-level help.
fn render_command_groups(cmd: &clap::Command) -> String {
    let longest = COMMAND_GROUPS
        .iter()
        .flat_map(|(_, names)| names.iter())
        .filter_map(|name| cmd.find_subcommand(name))
        .map(|sub| sub.get_name().len())
        .max()
        .unwrap_or(2);
    let mut out = String::new();
    for (i, &(heading, names)) in COMMAND_GROUPS.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(heading);
        out.push_str(":\n");
        for &name in names {
            let Some(sub) = cmd.find_subcommand(name) else {
                continue;
            };
            let about = sub.get_about().map_or(String::new(), ToString::to_string);
            let _ = writeln!(out, "  {name:<longest$}  {about}");
        }
    }
    out.pop();
    out
}

/// Root clap command with grouped top-level help; subcommand help is left to clap.
fn top_level_command() -> clap::Command {
    let mut cmd = Cli::command();
    let default_help = cmd.render_help().to_string();
    let marker = "\nCommands:\n";
    let start = default_help
        .find(marker)
        .expect("default help has a Commands section");
    let rest = &default_help[start + marker.len()..];
    let tail = &rest[rest.find("\n\n").unwrap_or(rest.len())..];
    let help = format!(
        "{}\n{}{}",
        &default_help[..start],
        render_command_groups(&cmd),
        tail
    );
    cmd.override_help(help)
}
/// `serve` flags (one struct: the handler takes a single argument).
#[derive(Debug, clap::Args)]
struct ServeArgs {
    /// Port to listen on.
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Bind address: an IP (`127.0.0.1`, `::1`, `0.0.0.0`, ...) or
    /// `localhost` (binds the IPv4 loopback). Non-loopback binds with
    /// `[server] auth = "none"` refuse to start unless
    /// `--allow-unauthenticated-bind` is passed (REQ-7, fail-closed).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Explicit acknowledgement that a non-loopback bind without auth is
    /// intended (REQ-7 escape hatch; the warning-worthy choice).
    #[arg(long)]
    allow_unauthenticated_bind: bool,
    /// Serve the web-dist directory from disk (Vite dev flow).
    #[arg(long)]
    dev: bool,
    /// Directory served in dev mode.
    #[arg(long, default_value = "web-dist")]
    web_dist_dir: PathBuf,
    /// Serve log file (JSONL); --log-file beats `HONKBOX_LOG_FILE`, which beats
    /// <data-dir>/logs/honkbox.log. Only this FLAG is serve-only; `HONKBOX_LOG_FILE`
    /// and the default path also apply to gc/generate/chat/transcribe/synthesize.
    #[arg(long)]
    log_file: Option<PathBuf>,
    /// Chat backend (`stub` needs no model/GPU). The preferred path is a managed
    /// or attached `llama-server`: a real server process owns the model and its
    /// VRAM. The in-process llama.cpp wrapper (`llama-cpp`) is the
    /// legacy/fallback path (CPU-only hosts, offline tools, the logits dump).
    /// Precedence: `--llm-backend` > `HONKBOX_LLM_BACKEND` > `[llm] backend`;
    /// with none set, a configured and healthy llama-server is selected.
    #[arg(long, value_enum)]
    llm_backend: Option<LlmBackend>,
    /// Transcription backend (`stub` needs no model/GPU).
    #[arg(long, value_enum, default_value = "stub")]
    stt_backend: SttBackend,
    /// audio.cpp family for `--stt-backend audio-cpp` (eSpeak-free ASR set;
    /// default `qwen3_asr`, compiled by the server's `audio-cpp` feature; an
    /// unknown family is a loud exit-1 naming the compiled set).
    #[arg(long, default_value = "qwen3_asr")]
    stt_audiocpp_family: String,
    /// Synthesis backend (`stub` needs no model/GPU).
    #[arg(long, value_enum, default_value = "stub")]
    tts_backend: TtsBackend,
    /// audio.cpp TTS family for `--tts-backend audio-cpp` (eSpeak-free set only).
    #[arg(long, default_value = "moss_tts_nano")]
    tts_audiocpp_family: String,
    /// Registry slug for the chat model (file backends only).
    #[arg(long)]
    llm_model: Option<String>,
    /// Registry slug for the transcription model (file backends only).
    #[arg(long)]
    stt_model: Option<String>,
    /// Registry slug for the synthesis model (file backends only).
    #[arg(long)]
    tts_model: Option<String>,
    /// Image backend (`stub` needs no model/GPU) serving
    /// `POST /v1/images/generations` (REQ-10).
    #[arg(long, value_enum, default_value = "stub")]
    sd_backend: SdBackend,
    /// Registry slug for the image checkpoint (file backends only).
    #[arg(long)]
    sd_model: Option<String>,
    /// Image family for automatic backend routing.
    #[arg(long, value_enum, default_value = "other")]
    sd_family: ImageFamily,
}

/// `generate` flags (one struct: the handler takes a single argument).
#[derive(Debug, clap::Args)]
struct GenerateArgs {
    /// Model slug from `models show`.
    #[arg(long)]
    model: String,
    /// Text prompt.
    #[arg(long)]
    prompt: String,
    /// RNG seed; same seed = byte-identical output on either backend (both deterministic).
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Diffusion steps.
    #[arg(long, default_value_t = 20)]
    steps: u32,
    /// Image size as `WxH`; longest edge capped at 2048.
    #[arg(long, default_value = "1024x1024")]
    size: String,
    /// Image container (`final_00` extension + sidecar `format`).
    #[arg(long, value_enum, default_value = "png")]
    format: Format,
    /// Which pipeline samples the image (`sd-cpp` decodes the real checkpoint).
    #[arg(long, value_enum, default_value = "sd-cpp")]
    backend: SdBackend,
    /// Image family for automatic backend routing.
    #[arg(long, value_enum, default_value = "other")]
    sd_family: ImageFamily,
    /// Text-encoder slug from `models show` (new archs: Qwen-VL-class file).
    #[arg(long)]
    clip: Option<String>,
    /// Standalone VAE slug from `models show`.
    #[arg(long)]
    vae: Option<String>,
    /// Directory with CLIP `vocab.json` and `merges.txt` (ash backend).
    #[cfg(feature = "ash-sd")]
    #[arg(long)]
    clip_vocab_dir: Option<PathBuf>,
}

/// `generate` output containers (clap-level; mapped to sd-core).
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum Format {
    Png,
    Jpeg,
    Webp,
}

impl From<Format> for honkbox_sd_core::OutputFormat {
    fn from(format: Format) -> Self {
        match format {
            Format::Png => Self::Png,
            Format::Jpeg => Self::Jpeg,
            Format::Webp => Self::Webp,
        }
    }
}

/// `chat` flags: one prompt through the chat pipeline.
#[derive(Debug, clap::Args)]
struct ChatArgs {
    /// Model slug from `models show` (file backends only; stub ignores it).
    #[arg(long)]
    model: String,
    /// User prompt.
    #[arg(long)]
    prompt: String,
    /// Max completion tokens (default 512).
    #[arg(long)]
    max_tokens: Option<u32>,
    /// Sampling temperature (default 0.7).
    #[arg(long)]
    temperature: Option<f32>,
    /// GPU layers to offload (default: all layers). Overrides the
    /// model cache config when set. `0` requests CPU placement
    /// (still pays the Vulkan-attempt fallback at this rev).
    #[arg(long)]
    n_gpu_layers: Option<u32>,
    /// Which pipeline answers (`stub` needs no model/GPU).
    #[arg(long, value_enum, default_value = "stub")]
    llm_backend: LlmBackend,
}

/// `logits` flags: one deterministic greedy prefill (+ optional decode
/// steps) through the real backend, dumping top-k logits per step.
#[derive(Debug, clap::Args)]
struct LogitsArgs {
    /// GGUF model file path (direct path; the registry is not consulted).
    #[arg(long)]
    model: PathBuf,
    /// Prompt: a file path (read verbatim) or a literal prompt string.
    #[arg(long)]
    prompt: String,
    /// Top-k tokens recorded per step.
    #[arg(long, default_value_t = 64)]
    top_k: usize,
    /// Greedy decode steps recorded after the prefill.
    #[arg(long, default_value_t = 1)]
    max_tokens: u32,
    /// JSON dump destination (pretty-printed, object keys sorted).
    #[arg(long)]
    out: PathBuf,
    /// Which pipeline computes the logits (`llama-cpp` by default).
    #[arg(long, value_enum, default_value = "llama-cpp")]
    llm_backend: LlmBackend,
    /// GPU layers to offload (default: all layers). `0` requests CPU
    /// placement (still pays the Vulkan-attempt fallback at this rev).
    #[arg(long)]
    n_gpu_layers: Option<u32>,
}
/// `transcribe` flags: wav file in, transcript JSON out.
#[derive(Debug, clap::Args)]
struct TranscribeArgs {
    /// Model slug from `models show` (file backends only; stub ignores it).
    #[arg(long)]
    model: String,
    /// Input `.wav` file (PCM16).
    #[arg(long)]
    input: PathBuf,
    /// Language hint (e.g. `en`).
    #[arg(long)]
    language: Option<String>,
    /// Which pipeline transcribes (`stub` needs no model/GPU).
    #[arg(long, value_enum, default_value = "stub")]
    stt_backend: SttBackend,
    /// audio.cpp family for `--stt-backend audio-cpp` (see `serve`; unknown
    /// family is a loud exit-1 naming the compiled set).
    #[arg(long, default_value = "qwen3_asr")]
    stt_audiocpp_family: String,
    /// Also write the transcript JSON to this file.
    #[arg(long)]
    out: Option<PathBuf>,
}

/// `synthesize` flags: text in, wav file + JSON summary out.
#[derive(Debug, clap::Args)]
struct SynthesizeArgs {
    /// Model slug from `models show` (file backends only; stub ignores it).
    #[arg(long)]
    model: String,
    /// Text to speak.
    #[arg(long)]
    text: String,
    /// Voice hint (backend-specific).
    #[arg(long)]
    voice: Option<String>,
    /// WAV output path.
    #[arg(long, default_value = "synthesize.wav")]
    out: PathBuf,
    /// Which pipeline synthesizes (`stub` needs no model/GPU).
    #[arg(long, value_enum, default_value = "stub")]
    tts_backend: TtsBackend,
    /// audio.cpp TTS family for `--tts-backend audio-cpp` (eSpeak-free set only).
    #[arg(long, default_value = "moss_tts_nano")]
    tts_audiocpp_family: String,
    /// Output sample rate hint (backend may keep its native rate).
    #[arg(long)]
    sample_rate: Option<u32>,
}

/// Model-list actions.
/// `env` flags.
#[derive(Debug, clap::Args)]
struct EnvArgs {
    /// What to do with the env file.
    #[command(subcommand)]
    action: EnvAction,
}

/// `env` actions.
#[derive(Debug, Subcommand)]
enum EnvAction {
    /// Print candidate env file paths in load order (exists/missing; first existing marked wins; all existing files load, first key wins).
    Path,
    /// Create the env file template if missing (never overwrites).
    Init,
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// Show discovered models as a table, or `--json` for the catalog.
    Show {
        /// Registry slug of one model for the detail view (exact match;
        /// unknown slug exits 1). Omit for the full list.
        slug: Option<String>,
        /// Emit the `GET /v1/models` catalog JSON (`{object, data}`) instead of the human table.
        /// With a slug, emits that single catalog entry object.
        #[arg(long)]
        json: bool,
        /// Human-table width in columns (`0` = auto: `COLUMNS`, then the
        /// terminal size, then 100; clamped to 20..=1000).
        #[arg(long)]
        width: Option<u16>,
    },
    /// Inspect an `ash-sd` checkpoint, its stage widths and device readiness.
    #[cfg(feature = "ash-sd")]
    InspectAsh {
        /// Registry slug of the safetensors checkpoint.
        slug: String,
        /// Print every missing tensor instead of the first three.
        #[arg(long)]
        all_missing: bool,
    },
}

/// Eager startup LLM admission decision (TASK-llm-load-plan-admission):
/// the local-weight backends (llama.cpp, Ash) build a real pipeline from
/// registry GGUF bytes at startup, so the construction goes through the
/// same residency admission as the swap path: the concrete `LlmLoadPlan`
/// admits to the process GPU slot BEFORE any model bytes are touched and
/// the caller holds the returned lease across the load, dropping it on
/// every return path. Backends that touch no local weights (stub,
/// attached/managed llama-server) are [`EagerAdmission::NotApplicable`]
/// and keep their exact previous behaviour. The slug resolves through
/// `swap::catalog_llm_inputs` — the one source the swap loader uses — so
/// eager and swap admission can never disagree about the plan.
pub(crate) enum EagerAdmission {
    /// Admitted: hold the lease across the construction.
    Admitted(honkbox_residency::Lease<'static>),
    /// No startup local load happens for this backend; nothing to admit.
    NotApplicable,
    /// The GPU slot is busy: refuse the eager load (the swap path's
    /// `SwapError::Busy`, a 429 on the request route).
    Busy,
    /// The plan can never fit the configured capacity: refuse (the swap
    /// path's `SwapError::OverBudget`, a 503 on the request route).
    Oversized {
        /// What part of the configured capacity the demand overshoots.
        what: String,
    },
    /// The slug is not a resolvable LLM catalog entry: the construction
    /// keeps its existing fail-by-name path, unadmitted.
    Unresolved,
}

impl EagerAdmission {
    /// Whether this decision refuses the eager construction (the server
    /// then starts without an eager LLM, logged).
    #[must_use]
    pub(crate) fn refused(&self) -> bool {
        matches!(
            self,
            EagerAdmission::Busy | EagerAdmission::Oversized { .. }
        )
    }
}

/// Classify the eager startup LLM construction: admit the concrete load
/// plan to the process GPU slot when this backend will load local weights.
pub(crate) fn admit_eager_llm(
    llm_backend: backends::LlmBackend,
    llm_model: Option<&str>,
    catalog: &Arc<RwLock<Arc<honkbox_api_types::ModelCatalog>>>,
    cache_policy: &swap::CachePolicy,
) -> EagerAdmission {
    if !matches!(
        llm_backend,
        backends::LlmBackend::LlamaCpp | backends::LlmBackend::Ash
    ) {
        // Stub and the llama-server forms touch no local weights at
        // startup: nothing to admit.
        return EagerAdmission::NotApplicable;
    }
    let Some(slug) = llm_model else {
        // No model configured: `make_llm` keeps its existing loud
        // fail-by-name path; there is nothing to admit.
        return EagerAdmission::Unresolved;
    };
    let Ok((entry, opts)) = swap::catalog_llm_inputs(catalog, cache_policy, slug, None) else {
        // Not a resolvable LLM catalog entry (unknown slug, or weights of
        // another kind): keep the construction's existing behaviour; it
        // fails by name at the same point it always did.
        return EagerAdmission::Unresolved;
    };
    // Admit the concrete load BEFORE touching the model file — identical
    // ordering to `swap::catalog_llm_loader`.
    admit_eager_llm_path(llm_backend, std::path::Path::new(&entry.path), opts)
}

/// The one plan-admission core for every local-weight LLM load (serve
/// eager, CLI `chat`/`logits`): build the concrete
/// [`honkbox_llm_worker::LlmLoadPlan`] from the resolved path + options
/// and admit it BEFORE the load. `Ok(None)` = non-local backend (stub /
/// attached / llama-server touch no local weights — the serve stub
/// classification, zero demand), `Ok(Some(lease))` = admitted (hold
/// across load+run), `Err` = the ledger's named `Busy`/`Oversized`
/// refusal, pre-load.
pub(crate) fn admit_llm_path<'a>(
    ledger: &'a honkbox_residency::Ledger,
    llm_backend: backends::LlmBackend,
    path: &std::path::Path,
    opts: honkbox_llm_worker::LlmOptions,
) -> Result<Option<honkbox_residency::Lease<'a>>, honkbox_residency::AcquireError> {
    if !matches!(
        llm_backend,
        backends::LlmBackend::LlamaCpp | backends::LlmBackend::Ash
    ) {
        return Ok(None);
    }
    let quant = honkbox_registry::probe_quant_label(path);
    let plan = honkbox_llm_worker::LlmLoadPlan::new(path.to_path_buf(), opts).with_quant(quant);
    plan.admit(ledger).map(Some)
}

/// Serve-eager wrapper over [`admit_llm_path`] against the process ledger.
fn admit_eager_llm_path(
    llm_backend: backends::LlmBackend,
    path: &std::path::Path,
    opts: honkbox_llm_worker::LlmOptions,
) -> EagerAdmission {
    match admit_llm_path(honkbox_residency::global(), llm_backend, path, opts) {
        Ok(Some(lease)) => EagerAdmission::Admitted(lease),
        Ok(None) => EagerAdmission::NotApplicable,
        Err(honkbox_residency::AcquireError::Busy) => EagerAdmission::Busy,
        Err(honkbox_residency::AcquireError::Oversized { what }) => EagerAdmission::Oversized {
            what: what.to_string(),
        },
    }
}

/// CLI (`chat`/`logits`) plan admission: mirror the serve eager path —
/// sibling-mmproj discovery exactly as `make_llm` applies it, plan admit
/// before the load, lease held by the caller across load+run, refusals
/// exit-1 with the same named shapes as serve (`Busy` = gpu slot busy,
/// `Oversized` carries the ledger `what`). Stub/attached/llama-server
/// are `NotApplicable` (no lease), like serve.
fn admit_cli_llm(
    llm_backend: backends::LlmBackend,
    path: &std::path::Path,
    mut opts: honkbox_llm_worker::LlmOptions,
    label: &str,
) -> Option<honkbox_residency::Lease<'static>> {
    opts.mmproj_path = honkbox_llm_worker::VISION_COMPILED
        .then(|| honkbox_registry::sibling_mmproj(path))
        .flatten();
    match admit_llm_path(honkbox_residency::global(), llm_backend, path, opts) {
        Ok(lease) => lease,
        Err(honkbox_residency::AcquireError::Busy) => or_exit(Err(format!(
            "gpu slot busy: another load or inference is running; not loading {label}"
        ))),
        Err(honkbox_residency::AcquireError::Oversized { what }) => or_exit(Err(format!(
            "resource demand for the load exceeds the configured capacity ({what}); \
             no admission queue can ever grant it; not loading {label}"
        ))),
    }
}
/// P1 swap manager for the chat modality: load-on-demand + TTL/LRU
/// eviction, active only with the real llama backend (a stub server keeps
/// its single zero-cost stub pipeline; SD/audio stay startup-loaded — their
/// constructors and eviction costs differ). Entries are keyed by verified
/// content identity: the same catalog resolver that fingerprints the
/// weights also guards every lookup, so a same-path replacement, a changed
/// sibling mmproj, or a changed cache knob reloads instead of replaying.
/// The eager startup load is retained as a pre-warmed cache entry (the
/// llama-swap `preload` analog): the configured slug answers instantly,
/// and idle TTL eviction frees it like any other entry. Startup seeding
/// requires the identity resolved before construction to still match after
/// it; a model whose identity cannot be verified or changed across the load
/// is logged and skipped (the request path will fail by name or reload, never
/// replay an unverified pipeline).
fn build_swap_manager(
    swap_cfg: &config::SwapConfig,
    llm_backend: backends::LlmBackend,
    catalog: &Arc<RwLock<Arc<honkbox_api_types::ModelCatalog>>>,
    llm: &Arc<dyn honkbox_llm_worker::LlmPipeline>,
    llm_model: Option<&str>,
    cache_policy: swap::CachePolicy,
    startup: swap::StartupSeed,
) -> Option<Arc<swap::SwapManager>> {
    let swap::StartupSeed {
        resolver: identity,
        startup_identity,
    } = startup;
    if !(swap_cfg.enabled && matches!(llm_backend, backends::LlmBackend::LlamaCpp)) {
        return None;
    }
    let manager = Arc::new(swap::SwapManager::with_identity(
        swap::SwapSettings {
            llm_ttl: swap_cfg.llm_ttl,
            llm_max_loaded: swap_cfg.llm_max_loaded,
            max_ttl: swap_cfg.max_ttl,
            pinned: swap_cfg.pin.iter().cloned().collect(),
            max_resident_bytes: swap_cfg.max_resident_bytes,
            prefix_layout_diagnostics: swap_cfg.prefix_layout_diagnostics,
            estimator: Some(swap::bytes::catalog_byte_estimator(catalog)),
        },
        swap::catalog_llm_loader(Arc::clone(catalog), cache_policy),
        Arc::clone(&identity),
    ));
    if let (Some(slug), Some(before)) = (llm_model, startup_identity) {
        match identity(slug, None) {
            Ok(after) if after.key == before.key => manager.seed(&after, Arc::clone(llm)),
            Ok(_) => {
                tracing::warn!(
                    slug,
                    "startup model not cached: its bytes changed while loading"
                );
            }
            Err(err) => {
                tracing::warn!(slug, %err, "startup model not cached: its identity could not be revalidated");
            }
        }
    }
    // The reaper runs detached for the server's lifetime; the handle is
    // dropped on purpose (a missed idle sweep only delays a free, and the
    // process's exit tears the task down anyway).
    drop(swap::spawn_reaper(Arc::clone(&manager)));
    Some(manager)
}

#[tokio::main]
async fn main() {
    // P1 probe child (env-triggered, before clap/env-file/serve): this
    // process exists only to attempt one real GPU load in isolation so a
    // loader SIGSEGV cannot kill a serving process. Exit code is the verdict.
    if honkbox_llm_worker::probe::probe_child_requested() {
        std::process::exit(honkbox_llm_worker::probe::run_probe_child());
    }
    let matches = top_level_command().get_matches();
    let Cli {
        command,
        config,
        data_dir,
        env_file,
    } = Cli::from_arg_matches(&matches).unwrap_or_else(|err| err.exit());
    let env_file_arg = env_file;
    let located_data_dir = config::located_data_dir(data_dir.clone());
    let env_files = load_env_files(env_file_arg.clone(), located_data_dir.as_deref());
    match command {
        Command::Serve(args) => {
            serve(args, config, data_dir).await;
            // Exit explicitly: serve() drained HTTP and stopped managed
            // apps, but dropping the tokio runtime waits on detached
            // background loops (download rescan, swap reaper) and the
            // un-cancellable spawn_blocking admission hashing, so a plain
            // return lingers past the SIGTERM grace window (>45s observed
            // after `server stopped` on an idle stub serve).
            let _ = std::io::Write::flush(&mut std::io::stdout());
            std::process::exit(0);
        }
        Command::Codegen => codegen(),
        Command::Generate(args) => generate(args, config, data_dir),
        Command::Chat(args) => chat(args, config, data_dir),
        Command::Logits(args) => logits(args, config, data_dir),
        Command::Perplexity(args) => or_exit(llama_cli::perplexity(args)),
        Command::Quantize(args) => or_exit(llama_cli::quantize(args)),
        Command::ExportLora(args) => or_exit(llama_cli::export_lora(args)),
        Command::GgufMerge(args) => or_exit(gguf_merge_cli::gguf_merge(args)),
        Command::Transcribe(args) => transcribe(args, config, data_dir),
        Command::Synthesize(args) => synthesize(args, config, data_dir),
        Command::JobJournalResume {
            job_id,
            plan_sha256,
        } => {
            let loaded = or_exit(config::load(config, data_dir));
            let data_dir = or_exit(
                loaded
                    .data_dir
                    .ok_or_else(|| "no data dir: inference job journals are disabled".to_owned()),
            );
            resume_job_journal(&data_dir, &job_id, &plan_sha256);
        }
        Command::Gc {
            max_age_secs,
            max_bytes,
        } => {
            let loaded = or_exit(config::load(config, data_dir));
            let (gc_ttl, gc_max_bytes) =
                resolve_gc_settings(max_age_secs, max_bytes, &loaded.models.jobs);
            let data_dir = loaded.data_dir;
            logging::init(None, data_dir.as_deref());
            emit_config_warnings(&loaded.warnings);
            if let Some(dir) = data_dir.as_deref() {
                info!("honkbox data dir: {}", dir.display());
            }
            info!(
                "honkbox gc max_age={}s max_bytes={gc_max_bytes}",
                gc_ttl.as_secs()
            );
            let jobs_root = data_dir.as_deref().map(|base| base.join("jobs"));
            jobs::gc_jobs(jobs_root.as_deref(), gc_ttl, gc_max_bytes);
            outln!("gc done");
        }
        Command::Models { action } => match action {
            ModelsAction::Show { slug, json, width } => {
                models_show(config, data_dir, slug.as_deref(), json, width);
            }
            #[cfg(feature = "ash-sd")]
            ModelsAction::InspectAsh { slug, all_missing } => {
                models_inspect_ash(config, data_dir, &slug, all_missing);
            }
        },
        Command::Env(args) => env_command(
            &args.action,
            &env_files,
            env_file_arg,
            located_data_dir.as_deref(),
        ),
    }
}

/// Resolve and load every candidate env file (highest precedence first).
fn load_env_files(
    cli: Option<PathBuf>,
    located_data_dir: Option<&std::path::Path>,
) -> Vec<PathBuf> {
    let repo_dir = std::env::current_dir().ok();
    let files = config::resolve_env_files(
        cli,
        std::env::var_os(config::ENV_FILE_ENV),
        located_data_dir,
        repo_dir.as_deref(),
    );
    for path in &files {
        or_exit(config::load_env_file(path).map(|_| ()));
    }
    files
}

/// Report or allocate env files; `init` targets the XDG-state file by default.
fn env_command(
    action: &EnvAction,
    env_files: &[PathBuf],
    explicit: Option<PathBuf>,
    located_data_dir: Option<&std::path::Path>,
) {
    match action {
        EnvAction::Path => {
            let winner = env_files.iter().find(|path| path.exists());
            for path in env_files {
                let state = if path.exists() { "exists" } else { "missing" };
                let wins = if winner == Some(path) { " (wins)" } else { "" };
                outln!("{}{wins}\t{state}", path.display());
            }
        }
        EnvAction::Init => {
            let path = or_exit(
                config::resolve_env_file(
                    explicit,
                    std::env::var_os(config::ENV_FILE_ENV),
                    located_data_dir,
                )
                .ok_or_else(|| "no data dir: cannot resolve env file path".to_owned()),
            );
            let created = or_exit(config::init_env_file(&path));
            if created {
                outln!("created {}", path.display());
            } else {
                outln!("exists {}", path.display());
            }
        }
    }
}

/// Verify reusable stage evidence from any inference journal (Blender,
/// image or chat) and print the plan. Re-dispatch is a fresh job submission;
/// verification never mutates the journal.
fn resume_job_journal(data_dir: &std::path::Path, job_id: &str, plan_sha256: &str) {
    let mut journal = or_exit(job_journal::Journal::load(data_dir, job_id));
    let plan = or_exit(journal.resume(plan_sha256, |stage, expected| {
        let parts = job_journal::stage_evidence(data_dir, job_id, stage)?;
        let slices: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
        if job_journal::hash_parts(&slices) == expected {
            Ok(())
        } else {
            Err(format!("journal stage {stage} output hash mismatch"))
        }
    }));
    outln!(
        "{}",
        serde_json::to_string_pretty(&plan).expect("serialize resume plan")
    );
}
/// Print both documents as raw JSON strings plus salvo-served paths. The
/// script merges them so the original utoipa key order survives regeneration.
fn codegen() {
    let utoipa = serde_json::to_string_pretty(&ApiDoc::openapi()).expect("serialize openapi");
    let salvo = salvo::oapi::OpenApi::new("honkbox", env!("CARGO_PKG_VERSION"))
        .merge_router(&salvo_version::router())
        .merge_router(&salvo_routes::specials::router());
    let salvo = salvo.to_pretty_json().expect("serialize salvo openapi");

    let envelope = serde_json::json!({
        "utoipa": utoipa,
        "salvo": salvo,
        "routes": salvo_version::served_paths(),
    });
    outln!(
        "{}",
        serde_json::to_string_pretty(&envelope).expect("serialize codegen envelope")
    );
}
/// `serve`: load config (loud exit-1 on error), resolve the data dir, then
/// install logging, scan, and serve the HTTP API + UI.
/// Resolve the serve bind address + auth (REQ-7): parse `--host` into an
/// `IpAddr`, then fail-closed — `auth = "none"` on a non-loopback host is a
/// refused start unless the operator passed the explicit acknowledgement
/// flag. Bearer mode logs its env-var NAME (never any value).
fn resolve_bind(
    host: &str,
    port: u16,
    auth: config::AuthConfig,
    allow_unauthenticated_bind: bool,
) -> Result<(SocketAddr, config::AuthConfig), String> {
    let bind_ip: IpAddr = config::parse_bind_host(host)?;
    config::check_bind_auth(auth.mode, host, allow_unauthenticated_bind)?;
    if auth.mode == config::AuthMode::Bearer {
        info!(
            "bearer auth enabled (key read per request from {})",
            auth.api_key_env
        );
    }
    Ok((SocketAddr::new(bind_ip, port), auth))
}

/// Startup GC of job bundles + stale temp files, off the async runtime;
/// removals log at `debug!`.
fn spawn_startup_gc(jobs: &config::JobsConfig, data_dir: Option<&std::path::Path>) {
    let gc_ttl = jobs.gc_ttl;
    let gc_max_bytes = jobs.gc_max_bytes;
    let jobs_root = data_dir.map(|base| base.join("jobs"));
    tokio::task::spawn_blocking(move || {
        jobs::gc_jobs(jobs_root.as_deref(), gc_ttl, gc_max_bytes);
    });
}

/// Install the REQ-6 Option A admission queue from the resolved config and
/// log the operator-visible state (disabled = the pre-REQ-6 immediate 429).
fn install_admission_queue(queue_wait: Duration) {
    crate::admission::configure(queue_wait);
    if queue_wait.is_zero() {
        info!("GPU admission queue: disabled (busy requests 429 immediately)");
    } else {
        info!(
            "GPU admission queue: one waiter, {}s bound",
            queue_wait.as_secs_f64()
        );
    }
}

/// Install the resolved `[ledger]` settings onto the process-wide resource
/// ledger (TASK-resource-ledger-bounded-queue) and log the operator-visible
/// state. Called at serve startup, before the router accepts traffic. The
/// queue TTL is the SAME `[server] queue_wait_secs` knob the admission 429
/// names, so the ledger eviction clock and the "gave up waiting" message
/// agree; the queue caps come from `[ledger] queue_cap` (+ per-kind
/// `[ledger.queue_caps]`).
fn install_resource_ledger(ledger: &config::LedgerSettings, queue_wait: Duration) {
    honkbox_residency::global().configure(config::residency_config(ledger, queue_wait));
    if ledger.vram_budget_bytes == 0 {
        info!(
            "resource ledger: {} GPU slot(s), budgets unmanaged, queue cap {} per kind",
            ledger.gpu_slots, ledger.queue_cap
        );
    } else {
        info!(
            "resource ledger: {} GPU slot(s), VRAM budget {} B (headroom {} B), \
             queue cap {} per kind",
            ledger.gpu_slots, ledger.vram_budget_bytes, ledger.oom_headroom_bytes, ledger.queue_cap
        );
    }
}

/// SIGTERM budgets: HTTP drain + managed-apps teardown must finish inside
/// the dogfood harness's 10s SIGKILL window (`stopServe` in
/// `scripts/dogfood-e2e.ts`). The old 30s drain alone blew it, and the
/// unbounded `apps.shutdown()` after it had no ceiling at all.
const GRACEFUL_DRAIN_BUDGET: Duration = Duration::from_secs(5);
const APPS_SHUTDOWN_BUDGET: Duration = Duration::from_secs(3);

/// Run `fut` to completion or abandon it at `budget` (dropping the
/// future); `false` means it elapsed. A hung teardown phase must never
/// hold process exit hostage.
async fn bound_within<F: Future>(fut: F, budget: Duration) -> bool {
    tokio::time::timeout(budget, fut).await.is_ok()
}

/// Resolve on the first SIGINT (`ctrl_c`, all platforms) or SIGTERM (unix).
/// Registration failure degrades to SIGINT-only with a warning, never a crash.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            Err(err) => {
                warn!("SIGTERM handler unavailable ({err}); SIGINT only");
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[allow(clippy::too_many_arguments)]
// Startup wiring reads long but stays linear: args → config → pipelines → router.
#[allow(clippy::too_many_lines)]
async fn serve(args: ServeArgs, config: Option<PathBuf>, data_dir_flag: Option<PathBuf>) {
    let ServeArgs {
        port,
        host,
        allow_unauthenticated_bind,
        dev,
        web_dist_dir,
        log_file,
        llm_backend: llm_backend_flag,
        stt_backend,
        stt_audiocpp_family,
        tts_backend,
        tts_audiocpp_family,
        llm_model,
        stt_model,
        tts_model,
        sd_backend,
        sd_model,
        sd_family,
    } = args;
    // Config loads BEFORE logging: the file-refined data dir relocates
    // the log too, and config-parse errors go to stderr via `or_exit`.
    let loaded = or_exit(config::load(config, data_dir_flag));
    // License gates read one immutable `[licenses]` snapshot for the process.
    config::install_licenses(loaded.licenses.clone());
    // Remote-image gates read one immutable `[vision]` snapshot the same way.
    config::install_vision(loaded.vision.clone());
    // Command-block catalog conflicts and unbounded fields fail startup,
    // before any HTTP route can serve an ambiguous descriptor.
    routes::command_blocks::validate_registry();
    // Publish the read-only runtime facts snapshot before any `loaded`
    // field moves, so every feature lane reads one complete configuration.
    routes::runtime_config::configure(&loaded);
    let download_defaults = loaded.downloads.clone();
    let data_dir = loaded.data_dir;
    logging::init(log_file, data_dir.as_deref());
    emit_config_warnings(&loaded.warnings);
    crate::routes::status::set_warnings(loaded.warnings.clone());
    // Preferred backend: explicit flag > `HONKBOX_LLM_BACKEND` > `[llm] backend`;
    // with none of those, a configured-and-healthy llama-server is preferred.
    let choice = or_exit(backends::resolve_llm_backend(
        llm_backend_flag,
        loaded.llm.backend.as_deref(),
    ));
    if let Some(dir) = data_dir.as_deref() {
        info!("honkbox data dir: {}", dir.display());
    } else {
        info!("honkbox data dir: <unresolved>");
    }
    // The attached-backend endpoint is config-only; clone before the tools
    // snapshot moves into the startup probe.
    let attach_url = loaded.tools.llama_server_url.clone();
    // A configured attached endpoint is preferred only when it answers
    // `/health`; an explicit `--llm-backend` keeps its own loud probe path.
    let attached_health = if choice.explicit {
        None
    } else {
        attach_url.as_deref().map(|url| {
            let result = crate::llm_attached::probe_health(url);
            if let Err(err) = &result {
                warn!("[tools] llama_server_url is configured but not healthy: {err}");
            }
            result.is_ok()
        })
    };
    let comfyui_url = loaded
        .tools
        .comfyui_url
        .clone()
        .unwrap_or_else(|| honkbox_external_tools::DEFAULT_COMFYUI_URL.to_owned());
    let cfg = loaded.models;
    // REQ-6 Option A: install the resolved admission-queue bound before any
    // route can acquire the GPU slot.
    install_admission_queue(loaded.server.queue_wait);
    // TASK-resource-ledger-bounded-queue: install the resolved ledger
    // capacities/bounds before any route can reserve capacity.
    install_resource_ledger(&loaded.ledger, loaded.server.queue_wait);
    // TASK-external-tool-registry: probe once at startup. The capabilities
    // document and `/v1/external-tools*` read this cached snapshot.
    routes::init_external_tools(loaded.tools).await;
    // Managed CLI apps are declare-only at startup: no process starts until an
    // admin calls POST /v1/apps/{id}/start. The manager owns readiness, logs,
    // process-group teardown and the ledger lease for each app lifetime.
    // Managed llama-server ownership (design 3.1/3.5): one ownership mode.
    let managed_apps_enabled = loaded.apps.llama_server.enabled;
    let managed_auto_start = loaded.apps.llama_server.auto_start;
    let managed_embedding = loaded.apps.llama_server.embedding;
    let managed_health_timeout = loaded.apps.llama_server.health_timeout_secs;
    let managed_port_desc = loaded
        .apps
        .llama_server
        .port
        .map_or_else(|| "ephemeral".to_owned(), |p| p.to_string());
    // The preference step needs `enabled` AND `auto_start` (the operator's
    // "serve should run it" signal) plus a TCP host; `enabled` alone only
    // means the app may be started (design 3.1).
    let managed_preferred = !choice.explicit
        && attached_health != Some(true)
        && managed_apps_enabled
        && managed_auto_start
        && loaded.apps.llama_server.host != "unix";
    let managed_chat =
        matches!(choice.backend, backends::LlmBackend::LlamaServer) || managed_preferred;
    if choice.explicit && matches!(choice.backend, backends::LlmBackend::LlamaServer) {
        if attach_url.is_some() {
            errln!(
                "error: --llm-backend llama-server (managed [apps.llama_server]) conflicts with [tools] llama_server_url (BYO attached): set one ownership mode"
            );
            std::process::exit(1);
        }
        if !managed_apps_enabled {
            errln!(
                "error: --llm-backend llama-server requires [apps.llama_server] enabled = true (managed ownership); for a BYO server use [tools] llama_server_url with --llm-backend attached: set one ownership mode"
            );
            std::process::exit(1);
        }
        if loaded.apps.llama_server.host == "unix" {
            errln!(
                "error: managed chat requires a TCP loopback host; [apps.llama_server] host = \"unix\" is usable only for standalone managed apps, not --llm-backend llama-server"
            );
            std::process::exit(1);
        }
    } else if choice.explicit
        && matches!(choice.backend, backends::LlmBackend::Attached)
        && attach_url.is_none()
        && managed_apps_enabled
    {
        errln!(
            "error: --llm-backend attached requires [tools] llama_server_url, but only managed [apps.llama_server] enabled = true is configured: set one ownership mode (use --llm-backend llama-server for managed)"
        );
        std::process::exit(1);
    }
    let mut llm_backend = if choice.explicit {
        choice.backend
    } else if attached_health == Some(true) {
        info!("preferring attached llama-server at [tools] llama_server_url");
        backends::LlmBackend::Attached
    } else if managed_preferred {
        info!("preferring managed llama-server ([apps.llama_server] enabled + auto_start)");
        backends::LlmBackend::LlamaServer
    } else {
        backends::preferred_llm_backend(attached_health, None, llm_model.is_some())
    };
    if !choice.explicit && attached_health == Some(false) && !managed_preferred {
        warn!(
            "[tools] llama_server_url is not healthy; using {}",
            llm_backend.as_str()
        );
    }
    if !choice.explicit && attached_health.is_none() && managed_apps_enabled && !managed_auto_start
    {
        info!(
            "[apps.llama_server] is enabled without auto_start: not preferred as the chat backend"
        );
    }
    let apps = Arc::new(or_exit(routes::ManagedAppManager::new_with_gpu_slot_flag(
        loaded.apps.clone(),
        data_dir.clone(),
        &comfyui_url,
        !managed_chat,
    )));
    routes::install_manager(Arc::clone(&apps));
    if managed_chat && managed_auto_start {
        let started = apps
            .start_await_ready("llama_server", Duration::from_secs(managed_health_timeout))
            .await;
        match started {
            Ok(()) => {}
            Err(detail) if choice.explicit => {
                errln!(
                    "error: managed llama-server auto_start did not become Ready within {managed_health_timeout}s (port {managed_port_desc}): {detail}"
                );
                std::process::exit(1);
            }
            Err(detail) => {
                let _ = apps.stop("llama_server").await;
                llm_backend = backends::preferred_llm_backend(
                    attached_health,
                    Some(false),
                    llm_model.is_some(),
                );
                warn!(
                    "managed llama-server did not become Ready within {managed_health_timeout}s (port {managed_port_desc}): {detail}; using {}",
                    llm_backend.as_str()
                );
            }
        }
    }
    // Mesh discovery observes configured upstreams; it never reserves a slot.
    let (mesh_enabled, _, mesh_ttl, mesh_cap) = routes::runtime_config::mesh_facts();
    if mesh_enabled {
        routes::mesh_discovery::configure(
            mesh_enabled,
            loaded.mesh.upstreams.len(),
            mesh_ttl,
            mesh_cap,
        );
    }
    // Mesh proxy (TASK-mesh-client-spike): opt-in via `[mesh]`. Startup
    // line names upstreams only — bearer tokens are never logged. Route
    // consumption of the client lands with the reroute ticket.
    if loaded.mesh.enabled {
        let names: Vec<&str> = loaded
            .mesh
            .upstreams
            .iter()
            .map(|upstream| upstream.name.as_str())
            .collect();
        info!(
            upstreams = names.len(),
            "mesh proxy enabled: {}",
            names.join(", ")
        );
    }
    spawn_startup_gc(&cfg.jobs, data_dir.as_deref());
    if let Some(dir) = data_dir.as_deref() {
        for err in job_journal::reconcile(dir) {
            warn!("job journal reconciliation: {err}");
        }
    }
    let (addr, auth) = or_exit(resolve_bind(
        &host,
        port,
        loaded.auth,
        allow_unauthenticated_bind,
    ));
    info!("honkbox serving on http://{addr} (dev: {dev})");
    let acceptor = salvo::conn::tcp::TcpListener::new(addr).bind().await;
    // Clone the swap tunables out before `cfg` is partially moved into the
    // registry roots below.
    let swap_cfg = cfg.swap.clone();
    // VRAM budget for the curated catalog's fit pills (`Copy`).
    let vram_budget = cfg.vram_budget_bytes;
    // One registry scan feeds both slug resolution for file backends (stubs
    // never call `resolve`) and the `/v1/models` catalog. The roots stay in
    // `AppConfig` so `POST /v1/models/refresh` can re-scan them on demand.
    let roots = honkbox_registry::ModelRoots {
        llm_dirs: cfg.llm_dirs,
        comfyui_dirs: cfg.comfyui_dirs,
        stt_dirs: cfg.stt_dirs,
        tts_dirs: cfg.tts_dirs,
        ocr_dirs: cfg.ocr_dirs,
    };
    let found = honkbox_registry::scan_roots(&roots);
    info!("discovered {} models across configured roots", found.len());
    // Scan → cache → catalog (REQ-2): operator bindings are validated hard
    // (an alias conflict is a startup error), the SQLite cache stays
    // best-effort, and an empty scan serves the cached fallback catalog.
    // Same pipeline as `POST /v1/models/refresh`.
    let model_entries = cfg.entries.clone();
    // The per-slug LLM cache knobs (the `[models.entry.cache]` blocks).
    let cache_knobs = cfg.cache.clone();
    let catalog = Arc::new(RwLock::new(Arc::new(or_exit(routes::refresh_catalog(
        &found,
        data_dir.as_deref(),
        &model_entries,
    )))));
    let resolve = |slug: &str| resolve_model(&found, slug);
    // Pipelines are built from the configured slugs before the strings move
    // into `AppConfig` (they are accepted as request `model` values alongside
    // the catalog).
    // The per-slug LLM cache policy: the operator's per-entry knobs plus the
    // global VRAM ceiling the KV cache is clamped to, and the `[llm]` MoE
    // expert-cache knobs (config-only, TASK-llm-moe-cache-exposure).
    let moe_cache = loaded.llm.moe_settings();
    let llm_kv_quant = loaded.llm.kv_cache_quant;
    let llm_spec_decode = loaded.llm.spec_decode.clone();
    let llm_prefix_kv_reuse = loaded.llm.prefix_kv_reuse;
    let cache_policy = swap::CachePolicy::new(cache_knobs, vram_budget)
        .with_moe_cache(moe_cache)
        .with_llm_kv_quant(llm_kv_quant)
        .with_spec_decode(llm_spec_decode.clone())
        .with_prefix_kv_reuse(loaded.llm.prefix_kv_reuse);
    // Fingerprint the eager model before construction and revalidate after
    // it: a stable same-path replacement across the load must never seed the
    // old pipeline under the new bytes' identity.
    let swap_identity = swap::catalog_identity_resolver(Arc::clone(&catalog), cache_policy.clone());
    let mut startup_identity = if swap_cfg.enabled
        && matches!(llm_backend, backends::LlmBackend::LlamaCpp)
    {
        llm_model.as_deref().and_then(|slug| match swap_identity(slug, None) {
            Ok(identity) => Some(identity),
            Err(err) => {
                tracing::warn!(slug, %err, "startup model identity could not be verified before loading");
                None
            }
        })
    } else {
        None
    };
    // The seeded pipeline is the model the swap manager would load, so it
    // gets the same knobs: the catalog resolves the requested id (an alias)
    // to the registry slug the operator keyed the knobs by.
    let llm_cache = {
        let snapshot = catalog.read().expect("catalog lock");
        cache_policy.for_request(&snapshot, llm_model.as_deref().unwrap_or(""))
    };
    // Eager LLM admission (TASK-llm-load-plan-admission): the local-weight
    // backends load real model bytes at startup, so the construction is
    // admitted to the GPU slot BEFORE any model bytes are touched and the
    // lease is held across the load, dropped on every return path — the
    // same ordering as `swap::catalog_llm_loader`. A refusal starts the
    // server without an eager LLM and logs, matching how the swap path
    // reports its `Busy` (429) / over-budget (503) refusals.
    let eager = admit_eager_llm(llm_backend, llm_model.as_deref(), &catalog, &cache_policy);
    if eager.refused() {
        // Refused: never seed the refused construction into the swap cache.
        startup_identity = None;
        match &eager {
            EagerAdmission::Busy => warn!(
                slug = llm_model.as_deref().unwrap_or(""),
                "startup model not loaded eagerly: gpu slot busy: another load or inference \
                 is running; retry later; starting without an eager model"
            ),
            EagerAdmission::Oversized { what } => warn!(
                slug = llm_model.as_deref().unwrap_or(""),
                %what,
                "startup model not loaded eagerly: resource demand for the eager load exceeds \
                 the configured capacity; no admission queue can ever grant it; starting \
                 without an eager model"
            ),
            _ => {}
        }
    }
    let llm = match eager {
        // Admitted: hold the lease across the construction and release it
        // on return, exactly like the swap loader holds it across
        // `LlamaCppLlm::load`.
        EagerAdmission::Admitted(lease) => {
            let built = backends::make_llm(
                llm_backend,
                llm_model.as_deref(),
                attach_url.as_deref(),
                &resolve,
                llm_cache,
                vram_budget,
                moe_cache,
                llm_kv_quant,
                llm_spec_decode.clone(),
                llm_prefix_kv_reuse,
            );
            drop(lease);
            built
        }
        EagerAdmission::Busy | EagerAdmission::Oversized { .. } => {
            Arc::new(honkbox_llm_worker::StubLlm::default())
        }
        // The Attached construction probes loopback HTTP with a blocking
        // client; keep it off the async startup worker. No local weights
        // are touched, so there is nothing to admit.
        EagerAdmission::NotApplicable if matches!(llm_backend, backends::LlmBackend::Attached) => {
            let url = attach_url.clone();
            let model = llm_model.clone();
            let found = found.clone();
            let spec_decode = llm_spec_decode.clone();
            or_exit(
                tokio::task::spawn_blocking(move || {
                    backends::make_llm(
                        backends::LlmBackend::Attached,
                        model.as_deref(),
                        url.as_deref(),
                        &|slug| resolve_model(&found, slug),
                        llm_cache,
                        vram_budget,
                        moe_cache,
                        llm_kv_quant,
                        spec_decode,
                        llm_prefix_kv_reuse,
                    )
                })
                .await,
            )
        }
        // Stub, llama-server, and the unresolved-slug fail-by-name paths
        // keep their existing inline construction unchanged.
        EagerAdmission::NotApplicable | EagerAdmission::Unresolved => backends::make_llm(
            llm_backend,
            llm_model.as_deref(),
            attach_url.as_deref(),
            &resolve,
            llm_cache,
            vram_budget,
            moe_cache,
            llm_kv_quant,
            llm_spec_decode.clone(),
            llm_prefix_kv_reuse,
        ),
    };
    let stt = backends::make_stt(
        stt_backend,
        stt_model.as_deref(),
        Some(stt_audiocpp_family.as_str()),
        &resolve,
    );
    let tts = backends::make_tts(
        tts_backend,
        tts_model.as_deref(),
        Some(tts_audiocpp_family.as_str()),
        &resolve,
    );
    let sd = backends::make_sd(sd_backend, sd_family, sd_model.as_deref(), &resolve, None);
    let swap = build_swap_manager(
        &swap_cfg,
        llm_backend,
        &catalog,
        &llm,
        llm_model.as_deref(),
        cache_policy,
        swap::StartupSeed {
            resolver: swap_identity,
            startup_identity,
        },
    );
    // Swap routes never read AppConfig.llm. Release the eager Arc after seeding
    // so an identity mismatch drops the stale pipeline instead of retaining
    // its weights alongside the first corrected reload.
    let llm: Arc<dyn honkbox_llm_worker::LlmPipeline> = if swap.is_some() {
        Arc::new(honkbox_llm_worker::StubLlm::default())
    } else {
        llm
    };
    // POST /v1/embeddings (REQ-4): load-once cache keyed by verified
    // identity; the idle reuse window reuses `[swap] max_ttl` (see
    // `EmbedCache::catalog`).
    let embed = if managed_chat && managed_embedding {
        Arc::new(crate::swap::EmbedCache::new(
            crate::llm_attached::ManagedEmbed::loader(Arc::clone(&apps)),
            swap_cfg.max_ttl,
        ))
    } else {
        Arc::new(crate::swap::EmbedCache::catalog(swap_cfg.max_ttl))
    };
    // Managed download supervisor: fetches into <data_dir>/models and fires
    // a rescan on every commit. Orphaned *.part files past the age threshold
    // are swept at startup; live-job partials stay for resume.
    let models_root = data_dir.as_deref().map(|base| base.join("models"));
    let downloads = std::sync::Arc::new(
        crate::downloads::DownloadManager::new(models_root.clone())
            .expect("download manager")
            .with_download_defaults(
                download_defaults.hf_token_env,
                download_defaults.civitai_token_env,
                download_defaults.github_token_env,
                download_defaults.modelscope_token_env,
                download_defaults.zenodo_token_env,
            ),
    );
    let counted = crate::downloads::count_stale_parts(models_root.as_deref());
    let sweep = crate::downloads::sweep_stale_parts(
        models_root.as_deref(),
        Some(crate::downloads::STALE_PART_MAX_AGE),
        &downloads.live_destinations(),
        std::time::SystemTime::now(),
    );
    info!(
        counted,
        swept = sweep.removed.len(),
        kept_live = sweep.kept_live,
        kept_young = sweep.kept_young,
        "download *.part files (resume kept; orphans swept past the age threshold)"
    );
    // Binary artifact store (TASK-binary-artifact-api): content-addressed
    // blobs + resumable chunk uploads under `<data_dir>/artifacts`.
    let artifacts = std::sync::Arc::new(crate::artifacts::Registry::new(
        data_dir.clone(),
        loaded.artifact_max_bytes,
    ));
    // TASK-reroute-policy: install the resolved [mesh] config once before the
    // router is built; the mounted reroute handler reads it from this slot.
    routes::install_mesh_config(loaded.mesh.clone());
    // The [llm] MoE knobs ride the same slot pattern: capabilities reads
    // them from here instead of widening AppConfig (tests rebuild that).
    routes::capabilities::install_moe_cache_settings(moe_cache);
    routes::capabilities::install_spec_decode_settings(llm_spec_decode);
    let catalog_for_recognition = catalog.clone();
    let app_config = AppConfig {
        dev,
        web_dist_dir,
        catalog,
        roots,
        llm_model,
        stt_model,
        tts_model,
        sd_model,
        llm,
        stt,
        tts,
        sd,
        swap,
        embed,
        swap_max_ttl: swap_cfg.max_ttl,
        data_dir,
        vram_budget,
        model_entries,
        downloads,
        artifacts,
        auth,
        recognition: crate::backends::make_recognition(&found, catalog_for_recognition),
    };
    let rescan_signal = app_config.downloads.rescan_signal();
    tokio::spawn(routes::rescan_on_downloads(
        app_config.clone(),
        rescan_signal,
    ));
    // Deferred admission hashing: unstamped loose files hash+stamp in the
    // background (the startup scan never hashes, so listen is not gated on
    // hashing hundreds of GB); the fill rescans when it verifies any.
    tokio::spawn(routes::admit_pending_catalog(app_config.clone()));
    let server = salvo::Server::new(acceptor);
    let handle = server.handle();
    tokio::spawn(async move {
        shutdown_signal().await;
        info!("shutdown signal received: draining HTTP, then stopping managed apps");
        handle.stop_graceful(Some(GRACEFUL_DRAIN_BUDGET));
    });
    server
        .serve(salvo_app::router(&std::sync::Arc::new(app_config)))
        .await;
    // Every managed app dies with the server; no helper survives shutdown.
    // Bounded (see GRACEFUL_DRAIN_BUDGET): teardown that outlives the
    // budget is abandoned — process exit is imminent either way.
    if bound_within(apps.shutdown(), APPS_SHUTDOWN_BUDGET).await {
        info!("managed apps stopped");
    } else {
        warn!("managed-apps shutdown exceeded budget; exiting anyway");
    }
}

/// Emit the non-fatal notices `config::load` collected, now that the
/// subscriber exists (so they land in `honkbox.log` too). `load` runs before
/// `logging::init` — installing a second global subscriber afterwards would
/// fail, so the warnings travel on `LoadedConfig` instead.
fn emit_config_warnings(warnings: &[String]) {
    for warning in warnings {
        warn!("{warning}");
    }
}

#[path = "models_cmds.rs"]
mod models_cmds;

#[path = "models_table.rs"]
mod models_table;

#[path = "support.rs"]
mod support;

#[cfg(feature = "ash-sd")]
use models_cmds::models_inspect_ash;
use models_cmds::{models_show, or_exit, resolve_model};

/// `generate`: slug check, single-slot reserve, sample, bundle write.
///
/// Every failure is a loud exit-1 naming the cause; success prints the job dir.
#[allow(clippy::too_many_lines)] // one linear CLI pipeline: load → reserve → sample → bundle
fn generate(args: GenerateArgs, config: Option<PathBuf>, data_dir_flag: Option<PathBuf>) {
    let GenerateArgs {
        model,
        prompt,
        seed,
        steps,
        size,
        format,
        backend,
        sd_family,
        clip,
        vae,
        #[cfg(feature = "ash-sd")]
        clip_vocab_dir,
    } = args;
    let loaded = or_exit(config::load(config, data_dir_flag));
    let data_dir = loaded.data_dir;
    let cfg = loaded.models;
    logging::init(None, data_dir.as_deref());
    emit_config_warnings(&loaded.warnings);
    if let Some(dir) = data_dir.as_deref() {
        info!("honkbox data dir: {}", dir.display());
    }
    let started = std::time::Instant::now();
    info!(
        "honkbox generate model={model} seed={seed} steps={steps} size={size} backend={backend:?}"
    );
    #[cfg(feature = "vulkan")]
    if matches!(backend, SdBackend::SdCpp) && std::env::var_os("GGML_VK_VISIBLE_DEVICES").is_none()
    {
        errln!(
            "hint: GGML_VK_VISIBLE_DEVICES unset — sd.cpp uses Vulkan device 0 (on multi-GPU boxes this may be the iGPU: slow, and 1024² aborts with context-lost; export the dGPU index, e.g. 1)"
        );
    }
    let (width, height) = or_exit(jobs::parse_size(&size));
    let found = honkbox_registry::scan_roots(&honkbox_registry::ModelRoots {
        llm_dirs: cfg.llm_dirs,
        comfyui_dirs: cfg.comfyui_dirs,
        stt_dirs: cfg.stt_dirs,
        tts_dirs: cfg.tts_dirs,
        ocr_dirs: cfg.ocr_dirs,
    });
    // Optional split-file inputs: same registry, unknown slug is a loud exit-1.
    let clip = clip.as_deref().map(|s| resolve_model(&found, s));
    let vae = vae.as_deref().map(|s| resolve_model(&found, s));
    let _lease = or_exit(honkbox_residency::global().try_reserve());
    #[cfg(not(feature = "ash-sd"))]
    let clip_vocab_dir: Option<&std::path::Path> = None;
    #[cfg(feature = "ash-sd")]
    let clip_vocab_dir = clip_vocab_dir.as_deref();
    // CLI and HTTP both select through the one constructor in `backends`.
    let pipeline = backends::make_sd(
        backend,
        sd_family,
        Some(&model),
        &|slug| resolve_model(&found, slug),
        clip_vocab_dir,
    );
    let img = or_exit(pipeline.generate(
        &honkbox_sd_core::Txt2ImgRequest {
            prompt: prompt.clone(),
            seed,
            steps,
            width,
            height,
            model_slug: model.clone(),
            clip,
            vae,
            // CLI keeps the fixed recipe (no recipe flags on `generate`).
            sampler: None,
            scheduler: None,
            cfg_scale: None,
            negative_prompt: None,
            loras: None,
            init_image: None,
            mask_image: None,
            strength: None,
            hires: None,
            control_net: None,
            control_image: None,
            controlnet_strength: None,
            control_type: None,
        },
        // CLI `generate` has nobody to cancel it: a fresh false flag.
        &AtomicBool::new(false),
    ));
    let format = honkbox_sd_core::OutputFormat::from(format);
    let bytes = or_exit(honkbox_sd_core::encode_image(img, format));
    let base = data_dir.unwrap_or_else(|| {
        errln!(
            "error: cannot resolve data directory (set --data-dir, $HONKBOX_DATA_DIR, or $HOME/$XDG_STATE_HOME)"
        );
        std::process::exit(1);
    });
    let inputs = jobs::BundleInputs {
        model_slug: model,
        prompt,
        seed,
        steps,
        width,
        height,
        format,
        backend_id: pipeline.backend_id(),
        // No catalog on the CLI path: the model may be any weight the
        // backend accepts, and provenance lookup needs the scan
        // machinery — record null (TASK-determinism-contract: never a
        // fabricated hash). The vendored engine identity still maps
        // from the backend id (None for the stub).
        model_sha256: None,
        engine_version: honkbox_sd_core::engine_version_for(pipeline.backend_id()),
        sampler: honkbox_sd_core::SAMPLER.to_string(),
        executed_kernel: None,
        scheduler: honkbox_sd_core::SCHEDULER.to_string(),
        cfg_scale: 7.0,
        negative_prompt: None,
        loras: Vec::new(),
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: None,
        recipe: None,
        hires: None,
        annotations: Vec::new(),
        provenance: None,
    };
    let record = jobs::image_metadata::generation_record(&inputs);
    let bytes = or_exit(jobs::image_metadata::embed_record(&bytes, format, &record));
    let dir = or_exit(jobs::write_bundle(
        &base,
        &inputs,
        &bytes,
        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    ));
    outln!("{}", dir.display());
}

/// Registry scan for file backends (stubs never reach here: no model/GPU).
fn scan_models(cfg: config::ModelConfig) -> Vec<honkbox_registry::FoundModel> {
    honkbox_registry::scan_roots(&honkbox_registry::ModelRoots {
        llm_dirs: cfg.llm_dirs,
        comfyui_dirs: cfg.comfyui_dirs,
        stt_dirs: cfg.stt_dirs,
        tts_dirs: cfg.tts_dirs,
        ocr_dirs: cfg.ocr_dirs,
    })
}

/// `chat`: one prompt through the chat pipeline; prints `ChatResponse` JSON.
///
/// Every failure is a loud exit-1 naming the cause.
fn chat(args: ChatArgs, config: Option<PathBuf>, data_dir_flag: Option<PathBuf>) {
    let loaded = or_exit(config::load(config, data_dir_flag));
    let cfg = loaded.models;
    logging::init(None, loaded.data_dir.as_deref());
    emit_config_warnings(&loaded.warnings);
    let ChatArgs {
        model,
        prompt,
        max_tokens,
        temperature,
        n_gpu_layers,
        llm_backend,
    } = args;
    info!("honkbox chat model={model} backend={llm_backend:?}");
    // The cache knobs for the requested model (the CLI addresses the model
    // by its registry slug; an alias gets the backend defaults) plus the
    // global VRAM ceiling.
    let mut llm_cache = cfg.cache.get(model.as_str()).copied().unwrap_or_default();
    llm_cache.n_gpu_layers = n_gpu_layers.or(llm_cache.n_gpu_layers);
    let vram_budget = cfg.vram_budget_bytes;
    let found = match llm_backend {
        LlmBackend::Stub | LlmBackend::Attached | LlmBackend::LlamaServer => Vec::new(),
        LlmBackend::LlamaCpp | LlmBackend::Ash => scan_models(cfg),
    };
    let resolve = |slug: &str| resolve_model(&found, slug);
    // Plan-admit BEFORE the model loads (TASK-llm-load-plan-admission):
    // for the local-weight backends build the concrete `LlmLoadPlan`
    // from the resolved file + the same options `make_llm` will use and
    // admit it (Busy/Oversized refused by name pre-load, lease held
    // across load+inference); stub/attached/llama-server touch no
    // weights and are NotApplicable, exactly like the serve eager path.
    let _lease = if matches!(llm_backend, LlmBackend::LlamaCpp | LlmBackend::Ash) {
        let path = resolve_model(&found, &model);
        let opts = swap::llm_options(
            llm_cache,
            vram_budget,
            loaded.llm.moe_settings(),
            loaded.llm.kv_cache_quant,
            loaded.llm.spec_decode.clone(),
            loaded.llm.prefix_kv_reuse,
        );
        admit_cli_llm(llm_backend, &path, opts, &model)
    } else {
        None
    };
    let pipe = backends::make_llm(
        llm_backend,
        Some(model.as_str()),
        loaded.tools.llama_server_url.as_deref(),
        &resolve,
        llm_cache,
        vram_budget,
        loaded.llm.moe_settings(),
        loaded.llm.kv_cache_quant,
        loaded.llm.spec_decode.clone(),
        loaded.llm.prefix_kv_reuse,
    );
    // The lease taken before the load above stays held across the
    // inference: the chat CLI is an `llm` job in the ledger's fixed kind
    // vocabulary.
    let reply = or_exit(pipe.complete(&honkbox_llm_worker::ChatRequest {
        model,
        messages: vec![honkbox_llm_worker::ChatMessage {
            role: honkbox_llm_worker::Role::User,
            content: prompt,
            ..honkbox_llm_worker::ChatMessage::default()
        }],
        max_tokens,
        temperature,
        ..Default::default()
    }));
    outln!(
        "{}",
        serde_json::to_string_pretty(&honkbox_api_types::ChatResponse {
            backend_id: reply.backend_id,
            text: reply.text,
            tokens: reply.tokens,
            millis: reply.millis,
            prefill_ms: reply.prefill_ms,
            decode_ms: reply.decode_ms,
            sampler_ms: reply.sampler_ms,
            projector_ms: reply.projector_ms,
            drafted: reply.drafted,
            accepted: reply.accepted,
        })
        .expect("serialize chat response")
    );
}

/// `logits`: one greedy pass over a fixed prompt on the real backend; the
/// top-k logit dump goes to `--out` as pretty JSON with sorted object keys
/// (`serde_json`'s default `BTreeMap` map). Determinism contract: same model
/// file + prompt + `--top-k` + `--max-tokens` ⇒ byte-identical output, so a
/// vendor patch can be KLD-gated against the unpatched build.
///
/// Every failure is a loud exit-1 naming the cause.
fn logits(args: LogitsArgs, config: Option<PathBuf>, data_dir_flag: Option<PathBuf>) {
    let loaded = or_exit(config::load(config, data_dir_flag));
    logging::init(None, loaded.data_dir.as_deref());
    emit_config_warnings(&loaded.warnings);
    let LogitsArgs {
        model,
        prompt,
        top_k,
        max_tokens,
        out,
        llm_backend,
        n_gpu_layers,
    } = args;
    info!(
        "honkbox logits model={} backend={llm_backend:?} top_k={top_k} max_tokens={max_tokens}",
        model.display()
    );
    // `--prompt` doubles as a file path (the KLD gate pins its prompt file);
    // anything that is not a readable file stands as the literal prompt.
    let prompt_text = match std::fs::read_to_string(&prompt) {
        Ok(text) => text,
        Err(_) => prompt.clone(),
    };
    // Plan-admit BEFORE the model loads (TASK-llm-load-plan-admission),
    // mirroring `chat` and the serve eager path: the direct model path +
    // the same options `make_llm` will use build the concrete
    // `LlmLoadPlan`; Busy/Oversized are refused by name pre-load and the
    // lease is held across load+run. Stub/attached/llama-server touch no
    // local weights and are NotApplicable (previously this acquired the
    // slot unconditionally for every backend).
    let _lease = if matches!(llm_backend, LlmBackend::LlamaCpp | LlmBackend::Ash) {
        let opts = swap::llm_options(
            crate::config::CacheConfig {
                n_gpu_layers,
                ..Default::default()
            },
            None,
            loaded.llm.moe_settings(),
            loaded.llm.kv_cache_quant,
            loaded.llm.spec_decode.clone(),
            loaded.llm.prefix_kv_reuse,
        );
        admit_cli_llm(llm_backend, &model, opts, &model.display().to_string())
    } else {
        None
    };
    // Construct through the shared `backends::make_llm` seam so every
    // `--llm-backend` flows through the same constructor. The CLI addresses
    // the model by direct path, so the resolver returns it verbatim without
    // scanning the registry. Honor `[llm]` config/env knobs (KV cache quant,
    // MoE, spec_decode) so `honkbox logits` can measure KLD across KV types
    // and perf knobs.
    let model_label = model.display().to_string();
    let resolve = |_: &str| model.clone();
    let pipe = backends::make_llm(
        llm_backend,
        Some(model_label.as_str()),
        loaded.tools.llama_server_url.as_deref(),
        &resolve,
        crate::config::CacheConfig {
            n_gpu_layers,
            ..Default::default()
        },
        None,
        loaded.llm.moe_settings(),
        loaded.llm.kv_cache_quant,
        loaded.llm.spec_decode.clone(),
        loaded.llm.prefix_kv_reuse,
    );
    let dump = or_exit(
        pipe.logits_topk(&prompt_text, top_k, max_tokens)
            .map_err(|err| err.to_string()),
    );
    let steps = dump
        .steps
        .iter()
        .map(|step| {
            serde_json::json!({
                "sampled": step.sampled,
                "top_k": step
                    .top_k
                    .iter()
                    .map(|(id, logit)| serde_json::json!([id, logit]))
                    .collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>();
    let document = serde_json::json!({
        "backend_id": dump.backend_id,
        "model": model.display().to_string(),
        "n_vocab": dump.n_vocab,
        "prompt_hash": job_journal::hash_parts(&[prompt_text.as_bytes()]),
        "prompt_tokens": dump.prompt_tokens,
        "steps": steps,
        "top_k": top_k,
    });
    let rendered = serde_json::to_string_pretty(&document).expect("serialize logits dump");
    or_exit(
        std::fs::write(&out, format!("{rendered}\n"))
            .map_err(|err| format!("write {}: {err}", out.display())),
    );
    outln!(
        "logits dump written to {} ({} steps)",
        out.display(),
        steps.len()
    );
}
/// `transcribe`: decode the `<input>` wav, run the STT pipeline, print
/// `Transcript` JSON (`--out` also writes it to a file).
///
/// Every failure is a loud exit-1 naming the cause.
fn transcribe(args: TranscribeArgs, config: Option<PathBuf>, data_dir_flag: Option<PathBuf>) {
    let loaded = or_exit(config::load(config, data_dir_flag));
    let cfg = loaded.models;
    logging::init(None, loaded.data_dir.as_deref());
    emit_config_warnings(&loaded.warnings);
    let TranscribeArgs {
        model,
        input,
        language,
        stt_backend,
        stt_audiocpp_family,
        out,
    } = args;
    info!("honkbox transcribe model={model} backend={stt_backend:?}");
    let bytes =
        or_exit(std::fs::read(&input).map_err(|err| format!("read {}: {err}", input.display())));
    let (sample_rate, pcm) = or_exit(honkbox_audio_worker::decode_wav(&bytes));
    let found = match stt_backend {
        SttBackend::Stub => Vec::new(),
        // File backends address the model by registry slug; scanning is what
        // lets `resolve` map it to a path.
        SttBackend::AudioCpp | SttBackend::Whisper => scan_models(cfg),
    };
    let resolve = |slug: &str| resolve_model(&found, slug);
    // Reserve BEFORE the model loads. Audio pipelines share the `llm`
    // admission bucket (the fixed ledger vocabulary has no audio kind; see
    // `run_transcription` in routes.rs). The CLI takes the fast path only:
    // a busy slot exits loudly instead of queueing, as it always has.
    let _lease =
        or_exit(honkbox_residency::global().try_acquire(honkbox_residency::ResourceKind::Llm));
    let pipe = backends::make_stt(
        stt_backend,
        Some(model.as_str()),
        Some(stt_audiocpp_family.as_str()),
        &resolve,
    );
    let out_tx = or_exit(pipe.transcribe(
        &pcm,
        sample_rate,
        &honkbox_audio_worker::TranscribeRequest {
            model,
            language,
            translate: false, // the CLI transcribes; translations are HTTP-only
        },
    ));
    let transcript = honkbox_api_types::Transcript {
        backend_id: out_tx.backend_id,
        text: out_tx.text,
        segments: out_tx
            .segments
            .into_iter()
            .map(|segment| honkbox_api_types::TranscriptSegment {
                start_ms: segment.start_ms,
                end_ms: segment.end_ms,
                text: segment.text,
            })
            .collect(),
        millis: out_tx.millis,
    };
    let json = serde_json::to_string_pretty(&transcript).expect("serialize transcript");
    if let Some(path) = out {
        or_exit(
            std::fs::write(&path, &json).map_err(|err| format!("write {}: {err}", path.display())),
        );
    }
    outln!("{json}");
}

/// `synthesize`: run the TTS pipeline, write WAV to `--out`, print a JSON summary.
///
/// Every failure is a loud exit-1 naming the cause.
fn synthesize(args: SynthesizeArgs, config: Option<PathBuf>, data_dir_flag: Option<PathBuf>) {
    let loaded = or_exit(config::load(config, data_dir_flag));
    let cfg = loaded.models;
    logging::init(None, loaded.data_dir.as_deref());
    emit_config_warnings(&loaded.warnings);
    let SynthesizeArgs {
        model,
        text,
        voice,
        out,
        tts_backend,
        tts_audiocpp_family,
        sample_rate,
    } = args;
    info!("honkbox synthesize model={model} backend={tts_backend:?}");
    let found = match tts_backend {
        TtsBackend::Stub => Vec::new(),
        TtsBackend::Kokoro | TtsBackend::AudioCpp => scan_models(cfg),
    };
    let resolve = |slug: &str| resolve_model(&found, slug);
    // Audio pipelines share the `llm` admission bucket (see the transcribe
    // CLI comment above); fast path only, a busy slot exits loudly.
    // Reserved BEFORE the construct, held across load+run.
    let _lease =
        or_exit(honkbox_residency::global().try_acquire(honkbox_residency::ResourceKind::Llm));
    let pipe = backends::make_tts(
        tts_backend,
        Some(model.as_str()),
        Some(tts_audiocpp_family.as_str()),
        &resolve,
    );
    let started = std::time::Instant::now();
    let audio = or_exit(pipe.synthesize(&honkbox_audio_worker::SynthesizeRequest {
        model,
        text,
        voice,
        sample_rate,
    }));
    let millis = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let wav = or_exit(
        honkbox_audio_worker::encode_wav(audio.sample_rate, &audio.pcm16)
            .map_err(|err| err.to_string()),
    );
    or_exit(std::fs::write(&out, &wav).map_err(|err| format!("write {}: {err}", out.display())));
    outln!(
        "{}",
        serde_json::json!({
            "backend_id": pipe.backend_id(),
            "sample_rate": audio.sample_rate,
            "samples": audio.pcm16.len(),
            "millis": millis,
            "out": out,
        })
    );
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

/// Unit tests for the eager startup admission decision
/// (TASK-llm-load-plan-admission): stub/llama-server backends are never
/// admitted, a held GPU slot refuses the eager load, and the admitted
/// lease holds the slot across the construction. Serialized on
/// `TEST_LEDGER_LOCK` like every suite that leases the process ledger.
#[cfg(test)]
mod eager_admission_tests {
    use super::*;

    fn llm_catalog(path: &std::path::Path) -> Arc<RwLock<Arc<honkbox_api_types::ModelCatalog>>> {
        Arc::new(RwLock::new(Arc::new(honkbox_api_types::ModelCatalog {
            object: "list".to_owned(),
            data: vec![honkbox_api_types::ModelCatalogEntry {
                provenance: None,
                aliases: Vec::new(),
                modality: honkbox_api_types::ModelModalities::empty(),
                id: "llm:eager.gguf".to_owned(),
                slug: "llm:eager.gguf".to_owned(),
                kind: honkbox_api_types::ModelKind::Llm,
                owned_by: "local".to_owned(),
                context_length: None,
                max_output: None,
                thinking: false,
                tool_calling: false,
                modalities: vec!["text".to_owned()],
                capabilities: honkbox_api_types::ModelCapabilities::for_kind(
                    honkbox_api_types::ModelKind::Llm,
                ),
                category: "root".to_owned(),
                path: path.display().to_string(),
                bytes: 8,
                metadata: None,
                components: Vec::new(),
            }],
        })))
    }

    /// A few bytes of non-model scratch under the honkbox temp root: the
    /// admission path stats it for the weight estimate and never loads it.
    fn tiny_model_file() -> std::path::PathBuf {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = honkbox_residency::tmp_root().join("eager-admission-tests");
        std::fs::create_dir_all(&dir).expect("scratch dir");
        // Per-call unique name: admission tests run in parallel and each
        // removes its scratch file, so a shared name races (a deleted
        // file stats as zero demand and wrongly fits any budget).
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!("eager-{}-{seq}.gguf", std::process::id()));
        std::fs::write(&path, b"not-a-checkpoint").expect("write scratch model");
        path
    }

    #[test]
    fn stub_and_llama_server_backends_are_never_admitted() {
        for backend in [
            backends::LlmBackend::Stub,
            backends::LlmBackend::Attached,
            backends::LlmBackend::LlamaServer,
        ] {
            let catalog = llm_catalog(std::path::Path::new("/models/unused.gguf"));
            let decision = admit_eager_llm(
                backend,
                Some("llm:eager.gguf"),
                &catalog,
                &swap::CachePolicy::default(),
            );
            assert!(matches!(decision, EagerAdmission::NotApplicable));
            assert!(!decision.refused());
        }
    }

    #[test]
    fn refusal_classification_covers_busy_and_oversized() {
        assert!(EagerAdmission::Busy.refused());
        assert!(
            (EagerAdmission::Oversized {
                what: "vram".to_owned(),
            })
            .refused()
        );
        assert!(!EagerAdmission::NotApplicable.refused());
        assert!(!EagerAdmission::Unresolved.refused());
    }

    #[test]
    fn held_slot_refuses_eager_load_and_free_slot_admits_then_holds() {
        let _ledger = crate::admission::TEST_LEDGER_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let path = tiny_model_file();
        let catalog = llm_catalog(&path);
        let policy = swap::CachePolicy::default();
        // Slot already held: the eager load is refused with `Busy` before
        // any load, exactly like the swap loader's busy refusal.
        let holder = honkbox_residency::global()
            .try_reserve()
            .expect("reserve the slot as a competing job");
        let refused = admit_eager_llm(
            backends::LlmBackend::LlamaCpp,
            Some("llm:eager.gguf"),
            &catalog,
            &policy,
        );
        assert!(matches!(refused, EagerAdmission::Busy));
        drop(holder);
        // Slot free: the eager load is admitted and the lease holds the
        // slot across the construction (a concurrent job now sees Busy).
        let admitted = admit_eager_llm(
            backends::LlmBackend::LlamaCpp,
            Some("llm:eager.gguf"),
            &catalog,
            &policy,
        );
        let EagerAdmission::Admitted(lease) = admitted else {
            panic!("a free slot must admit the eager load");
        };
        assert!(
            honkbox_residency::global().is_busy(),
            "the admitted lease must hold the GPU slot across the load"
        );
        drop(lease);
        assert!(
            !honkbox_residency::global().is_busy(),
            "dropping the lease must free the slot"
        );
        let _ = std::fs::remove_file(&path);
    }

    fn tiny_ledger(vram_bytes: u64) -> honkbox_residency::Ledger {
        let ledger = honkbox_residency::Ledger::new();
        ledger.configure_devices(vec![honkbox_residency::DeviceSlot::with_capacity(
            honkbox_residency::DeviceId::new(0),
            "gpu:0",
            1,
            vram_bytes,
        )]);
        ledger
    }

    #[test]
    fn cli_path_nonlocal_backends_are_not_applicable() {
        // Stub/attached/llama-server classify zero-demand N/A on the CLI
        // paths too, exactly like serve (no lease taken).
        let ledger = tiny_ledger(1 << 20);
        let path = tiny_model_file();
        for backend in [
            backends::LlmBackend::Stub,
            backends::LlmBackend::Attached,
            backends::LlmBackend::LlamaServer,
        ] {
            let decision = admit_llm_path(
                &ledger,
                backend,
                &path,
                honkbox_llm_worker::LlmOptions::default(),
            );
            assert!(matches!(decision, Ok(None)), "{backend:?} must be N/A");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn cli_path_over_budget_refused_by_name_pre_load() {
        // 1-byte VRAM budget vs the tiny file's x4 demand: both local
        // backends are refused Oversized (named `what`) before any load.
        let ledger = tiny_ledger(1);
        let path = tiny_model_file();
        for backend in [backends::LlmBackend::LlamaCpp, backends::LlmBackend::Ash] {
            let refusal = admit_llm_path(
                &ledger,
                backend,
                &path,
                honkbox_llm_worker::LlmOptions::default(),
            );
            match refusal {
                Err(honkbox_residency::AcquireError::Oversized { what }) => {
                    assert!(!what.is_empty(), "oversized refusal must name its cause");
                }
                other => panic!("{backend:?} over-budget plan must be Oversized, got {other:?}"),
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn cli_path_fitting_plan_admitted_and_holds_slot() {
        // 1 MiB budget fits the tiny file's demand: admitted, and the
        // lease holds the slot (a second admission sees Busy) until dropped.
        let ledger = tiny_ledger(1 << 20);
        let path = tiny_model_file();
        for backend in [backends::LlmBackend::LlamaCpp, backends::LlmBackend::Ash] {
            let admitted = admit_llm_path(
                &ledger,
                backend,
                &path,
                honkbox_llm_worker::LlmOptions::default(),
            );
            let Some(lease) = admitted.expect("fitting plan must admit") else {
                panic!("{backend:?} is a local backend and must take a lease");
            };
            let second = admit_llm_path(
                &ledger,
                backend,
                &path,
                honkbox_llm_worker::LlmOptions::default(),
            );
            assert!(
                matches!(second, Err(honkbox_residency::AcquireError::Busy)),
                "held lease must refuse a concurrent load with Busy"
            );
            drop(lease);
        }
        let _ = std::fs::remove_file(&path);
    }
}
