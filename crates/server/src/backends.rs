//! Backend constructors: stub zero-cost vs file backends via registry slug.
//!
//! Every worker touch-point lives here so the frozen-contract wiring stays in
//! one place. Worker crates keep their own DTOs (no `api-types` reuse), so
//! this module converts at the boundary in both directions.

use std::sync::Arc;

#[cfg(feature = "ocr-ocrs")]
use std::path::PathBuf;

use clap::ValueEnum as _;

use honkbox_audio_worker::{KokoroTts, SttPipeline, StubStt, StubTts, TtsPipeline, WhisperStt};
use honkbox_llm_worker::{LlamaCppLlm, LlmPipeline, StubLlm};

/// `true` when this build compiles the Ash LLM constructor.
#[allow(dead_code)]
pub const ASH_LLM_COMPILED: bool = cfg!(feature = "ash-llm");

/// `--llm-backend` values: instant stub, the legacy/fallback in-process
/// llama.cpp wrapper, attached `llama-server`, the managed `llama-server`, or
/// the opt-in direct-Vulkan Ash LLM pipeline. The `llama-server` values are
/// the preferred path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum LlmBackend {
    /// Instant deterministic stub (no model, no GPU).
    #[default]
    Stub,
    /// Legacy/fallback in-process inference via llama.cpp on a registry
    /// GGUF. The managed/attached `llama-server` is the preferred path.
    LlamaCpp,
    /// Consume an already-running, health-proved `llama-server` over loopback.
    /// The endpoint comes from `[tools] llama_server_url`; no process is started.
    Attached,
    /// Consume the honkbox-managed `llama-server` child (`[apps.llama_server]`)
    /// lazily per request; no probe at construction, honest 503 until Ready.
    LlamaServer,
    /// Direct-Vulkan LLM via `honkbox-ash-backend` (opt-in `ash-llm` cargo
    /// feature; loud exit-1 naming the absence when compiled out, mirroring
    /// `SttBackend::AudioCpp`).
    Ash,
}

impl LlmBackend {
    /// Stable CLI spelling; also the name used in preference/fallback logs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stub => "stub",
            Self::LlamaCpp => "llama-cpp",
            Self::Attached => "attached",
            Self::LlamaServer => "llama-server",
            Self::Ash => "ash",
        }
    }
}

/// Every accepted `--llm-backend` spelling, in declaration order.
fn llm_backend_names() -> String {
    LlmBackend::value_variants()
        .iter()
        .filter_map(clap::ValueEnum::to_possible_value)
        .map(|value| value.get_name().to_owned())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Parse one `--llm-backend` spelling (case-insensitive). `Err` names every
/// accepted value.
pub fn parse_llm_backend(raw: &str) -> Result<LlmBackend, String> {
    LlmBackend::from_str(raw, true)
        .map_err(|_| format!("must be one of {}: got {raw:?}", llm_backend_names()))
}

/// Resolved serve backend plus whether the operator named it explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmBackendChoice {
    /// The selected backend.
    pub backend: LlmBackend,
    /// `true` when the flag, env or `[llm] backend` named it; `false` is the
    /// bare default, which lets the llama-server preference step run.
    pub explicit: bool,
}

/// Resolve the serve backend: explicit flag > `HONKBOX_LLM_BACKEND` >
/// `[llm] backend` > `stub`. An unknown file spelling is fatal; an unknown
/// env spelling keeps the file value as a warning (the env pattern).
pub fn resolve_llm_backend(
    flag: Option<LlmBackend>,
    configured: Option<&str>,
) -> Result<LlmBackendChoice, String> {
    let env = std::env::var("HONKBOX_LLM_BACKEND").ok();
    resolve_llm_backend_with(flag, configured, env.as_deref())
}

/// [`resolve_llm_backend`] with the env value passed in (deterministic tests).
fn resolve_llm_backend_with(
    flag: Option<LlmBackend>,
    configured: Option<&str>,
    env: Option<&str>,
) -> Result<LlmBackendChoice, String> {
    let configured = configured
        .map(|raw| parse_llm_backend(raw).map_err(|err| format!("[llm] backend {err}")))
        .transpose()?;
    let env_backend = match env {
        Some("") | None => None,
        Some(raw) => match parse_llm_backend(raw) {
            Ok(value) => Some(value),
            Err(err) => {
                tracing::warn!("[llm] ignoring invalid HONKBOX_LLM_BACKEND: {err}");
                None
            }
        },
    };
    Ok(match flag.or(env_backend).or(configured) {
        Some(backend) => LlmBackendChoice {
            backend,
            explicit: true,
        },
        None => LlmBackendChoice {
            backend: LlmBackend::default(),
            explicit: false,
        },
    })
}

/// Implicit preference step when nothing explicit was configured: a
/// configured-and-healthy `llama-server` wins over the in-process wrapper.
///
/// `attached` is `Some(healthy)` only when `[tools] llama_server_url` is
/// configured; `managed` is `Some(healthy)` only after an enabled
/// `[apps.llama_server]` with `auto_start` was actually started (never from
/// `enabled` alone: that only means the app may be started). A configured
/// but unhealthy server falls back explicitly to the wrapper when a model is
/// available, else to the stub.
pub fn preferred_llm_backend(
    attached: Option<bool>,
    managed: Option<bool>,
    wrapper_available: bool,
) -> LlmBackend {
    if attached == Some(true) {
        return LlmBackend::Attached;
    }
    if managed == Some(true) {
        return LlmBackend::LlamaServer;
    }
    if attached.is_some() || managed.is_some() {
        return if wrapper_available {
            LlmBackend::LlamaCpp
        } else {
            LlmBackend::Stub
        };
    }
    LlmBackend::Stub
}

/// `--stt-backend` values: instant stub or the real pipeline.
#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
pub enum SttBackend {
    /// Instant deterministic stub (no model, no GPU).
    #[default]
    Stub,
    /// Real transcription via whisper on a registry model.
    Whisper,
    /// Real transcription via the audio.cpp engine (TASK-audiocpp-stt-provider).
    /// Requires the server's `audio-cpp` cargo feature; without it the
    /// constructor arm is a loud named error (honest absence, same posture
    /// as `controlnet_available` on the SD side).
    AudioCpp,
}

/// `--tts-backend` values: instant stub or the real kokoro pipeline.
#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
pub enum TtsBackend {
    /// Instant deterministic stub (no model, no GPU).
    #[default]
    Stub,
    /// Real synthesis via kokoro on a registry voice/model file.
    Kokoro,
    /// audio.cpp engine (`audio-cpp` feature, eSpeak-free families only).
    AudioCpp,
}

/// Chat pipeline: stub, file backend via `resolve` slug→path, or an attached
/// `llama-server` proved over loopback HTTP.
///
/// `resolve` is `main::resolve_model` (unknown slug is a loud exit-1); a
/// missing slug with a file backend is a loud exit-1 too. `attach_url` is
/// config-only and required by the `Attached` arm.
#[must_use]
/// `--llm-backend` pipeline construction. The knobs are a plain tuple now
/// (cache + VRAM ceiling + Moe + the `[llm]` KV type default); a settings
/// struct is only worth it when a seventh knob arrives.
#[allow(clippy::too_many_arguments)]
pub fn make_llm(
    backend: LlmBackend,
    model: Option<&str>,
    attach_url: Option<&str>,
    resolve: &dyn Fn(&str) -> std::path::PathBuf,
    cache: crate::config::CacheConfig,
    vram_budget_bytes: Option<u64>,
    moe_cache: honkbox_llm_worker::MoeCacheSettings,
    llm_kv_quant: Option<crate::config::KvQuantConfig>,
    spec_decode: Option<honkbox_llm_worker::SpecDecodeSettings>,
    prefix_kv_reuse: bool,
) -> Arc<dyn LlmPipeline> {
    match backend {
        LlmBackend::Stub => Arc::new(StubLlm::default()),
        LlmBackend::LlamaCpp => {
            let slug = model.unwrap_or_else(|| {
                eprintln!("error: --llm-model <slug> is required with --llm-backend llama-cpp");
                std::process::exit(1);
            });
            let path = resolve(slug);
            // The cache knobs: the declared ones, else the backend defaults;
            // the VRAM ceiling clamps the KV cache (see `swap::llm_options`).
            let mut opts = crate::swap::llm_options(
                cache,
                vram_budget_bytes,
                moe_cache,
                llm_kv_quant,
                spec_decode,
                prefix_kv_reuse,
            );
            // Vision chat (REQ-8): a sibling mmproj projector (HF
            // `mmproj*.gguf` convention) upgrades the static pipeline to
            // multimodal — when the build compiles the mtmd path at all
            // (`llm-vision` feature; the catalog mirrors the same flag so
            // `/v1/models` never advertises vision this build cannot
            // serve). None means text-only.
            opts.mmproj_path = honkbox_llm_worker::VISION_COMPILED
                .then(|| honkbox_registry::sibling_mmproj(&path))
                .flatten();
            Arc::new(crate::or_exit(LlamaCppLlm::load(&path, &opts)))
        }
        LlmBackend::Attached => {
            let url = attach_url.unwrap_or_else(|| {
                eprintln!(
                    "error: [tools] llama_server_url is required with --llm-backend attached"
                );
                std::process::exit(1);
            });
            Arc::new(crate::or_exit(crate::llm_attached::AttachedLlm::new(
                url, model,
            )))
        }
        LlmBackend::LlamaServer => {
            let manager = crate::routes::manager().unwrap_or_else(|| {
                eprintln!("error: --llm-backend llama-server requires the serve() managed-apps manager, which is not installed in this context");
                std::process::exit(1);
            });
            Arc::new(crate::llm_attached::ManagedLlm::new(manager, model))
        }
        LlmBackend::Ash => {
            #[cfg(not(feature = "ash-llm"))]
            {
                let _ = (model, resolve);
                eprintln!(
                    "error: --llm-backend ash requires the `ash-llm` cargo feature, \
                     which is not compiled into this build; rebuild with \
                     `cargo build --locked -p honkbox-server --features ash-llm`"
                );
                std::process::exit(1);
            }
            #[cfg(feature = "ash-llm")]
            {
                let slug = model.unwrap_or_else(|| {
                    eprintln!("error: --llm-model <slug> is required with --llm-backend ash");
                    std::process::exit(1);
                });
                let path = resolve(slug);
                let device = Arc::new(crate::or_exit(
                    honkbox_ash_backend::device::VulkanDevice::headless(),
                ));
                // Opt-in like the llama.cpp path: the flag alone is not
                // enough, the `[models] vram_budget_bytes` ceiling must
                // bound the cache too (0 = off).
                let prefix_cache_budget = if prefix_kv_reuse {
                    vram_budget_bytes.unwrap_or(0)
                } else {
                    0
                };
                Arc::new(
                    crate::or_exit(honkbox_ash_backend::llm::AshLlmPipeline::load(
                        &path, device,
                    ))
                    .with_prefix_cache_budget(prefix_cache_budget),
                )
            }
        }
    }
}

/// `true` when this build compiles the Ash SD constructor. Asserted by the
/// promotion contract test; the capability route uses the same compile fact
/// via a local constant so standalone route test crates need no `backends`.
#[allow(dead_code)]
pub const ASH_SD_COMPILED: bool = cfg!(feature = "ash-sd");

/// Families the compiled Ash SD pipeline actually implements (its
/// checkpoint gate admits SD 1.5 only). Broader than this is the
/// `sd_routing` priority policy, not implemented support; the support
/// verdict reads this list for the `ash-sd` leg.
pub const SD_FAMILIES: &[&str] = &["sd15"];

/// `--sd-backend` values: instant stub, real diffusion-rs pipeline, the
/// opt-in direct-Vulkan Ash pipeline, or an automatic routing mode.
#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
pub enum SdBackend {
    /// Instant deterministic stub (no model, no GPU).
    #[default]
    Stub,
    /// Real txt2img via stable-diffusion.cpp on a registry checkpoint.
    SdCpp,
    /// Direct-Vulkan SD 1.5 via `honkbox-ash-backend` (opt-in feature).
    #[cfg(feature = "ash-sd")]
    AshSd,
    /// Prefer the native backend for a priority family, else sd.cpp.
    AutomaticPriority,
    /// sd.cpp only: never construct a native family pipeline.
    AutomaticNonPriority,
}

impl SdBackend {
    /// The preflight routing mode, or `None` for the instant stub.
    fn routing_mode(self) -> Option<crate::sd_routing::RoutingMode> {
        match self {
            Self::Stub => None,
            Self::SdCpp => Some(crate::sd_routing::RoutingMode::ExplicitSdCpp),
            #[cfg(feature = "ash-sd")]
            Self::AshSd => Some(crate::sd_routing::RoutingMode::StrictAsh),
            Self::AutomaticPriority => Some(crate::sd_routing::RoutingMode::AutomaticPriority),
            Self::AutomaticNonPriority => {
                Some(crate::sd_routing::RoutingMode::AutomaticNonPriority)
            }
        }
    }
}
/// Image pipeline: stub unit struct, or the preflight-routed real backend.
/// `family` classifies the model for automatic routing; `vocab_dir` is the
/// optional CLIP tokenizer directory passed by `generate` (HTTP passes
/// `None`). The routing decision happens BEFORE any pipeline is constructed
/// and is recorded through the existing bundle `backend_id`.
#[allow(clippy::needless_pass_by_value)] // consumed only under `ash-sd`
#[must_use]
pub fn make_sd(
    backend: SdBackend,
    family: crate::sd_routing::ImageFamily,
    model: Option<&str>,
    resolve: &dyn Fn(&str) -> std::path::PathBuf,
    vocab_dir: Option<&std::path::Path>,
) -> Arc<dyn honkbox_sd_core::SdPipeline> {
    #[cfg(not(feature = "ash-sd"))]
    let _ = vocab_dir;
    let Some(mode) = backend.routing_mode() else {
        return Arc::new(honkbox_sd_core::StubPipeline);
    };
    // Preflight admission: the native arm exists only when compiled, sd.cpp is
    // always constructible here, and ComfyUI needs an operator-pinned typed
    // workflow this process does not carry.
    let admission = crate::sd_routing::Admission {
        ash: cfg!(feature = "ash-sd"),
        ..crate::sd_routing::Admission::sd_cpp_only()
    };
    let decision = match crate::sd_routing::route(mode, family, admission) {
        Ok(decision) => decision,
        Err(error) => {
            eprintln!("error: {error} (code {})", error.code());
            std::process::exit(1);
        }
    };
    tracing::debug!(
        family = family.label(),
        backend = ?decision.backend,
        reason = decision.reason,
        "image backend routing decision"
    );
    match decision.backend {
        crate::sd_routing::RoutedBackend::SdCpp => {
            let slug = model.unwrap_or_else(|| {
                eprintln!("error: --sd-model <slug> is required with the sd.cpp image backend");
                std::process::exit(1);
            });
            let path = resolve(slug);
            Arc::new(honkbox_sd_core::SdCppPipeline::new(path))
        }
        crate::sd_routing::RoutedBackend::AshSd => {
            #[cfg(feature = "ash-sd")]
            {
                let slug = model.unwrap_or_else(|| {
                    eprintln!("error: --sd-model <slug> is required with --sd-backend ash-sd");
                    std::process::exit(1);
                });
                let path = resolve(slug);
                let device = Arc::new(crate::or_exit(
                    honkbox_ash_backend::device::VulkanDevice::headless(),
                ));
                Arc::new(honkbox_ash_backend::sd::AshSdPipeline::new_with_vocab_dir(
                    device,
                    path,
                    vocab_dir.map(std::path::Path::to_path_buf),
                ))
            }
            #[cfg(not(feature = "ash-sd"))]
            {
                // The route only selects Ash when `admission.ash` (the same
                // feature fact), so this arm is unreachable; refuse loudly
                // rather than fabricate a pipeline if that ever drifts.
                eprintln!("error: ash-sd routing was selected but the backend is not compiled");
                std::process::exit(1);
            }
        }
        crate::sd_routing::RoutedBackend::ComfyUi => {
            eprintln!(
                "error: explicit ComfyUI routing needs an operator-pinned typed workflow; none is wired in this process"
            );
            std::process::exit(1);
        }
    }
}

/// Transcription pipeline: stub unit struct, or file backend via slug→path.
/// `family` selects the audio.cpp family for `SttBackend::AudioCpp` (ignored
/// by the other arms).
#[must_use]
pub fn make_stt(
    backend: SttBackend,
    model: Option<&str>,
    family: Option<&str>,
    resolve: &dyn Fn(&str) -> std::path::PathBuf,
) -> Arc<dyn SttPipeline> {
    match backend {
        SttBackend::Stub => Arc::new(StubStt),
        SttBackend::Whisper => {
            let slug = model.unwrap_or_else(|| {
                eprintln!("error: --stt-model <slug> is required with --stt-backend whisper");
                std::process::exit(1);
            });
            let path = resolve(slug);
            Arc::new(crate::or_exit(WhisperStt::load(&path)))
        }
        SttBackend::AudioCpp => {
            let family = family.unwrap_or(honkbox_audio_worker::AUDIOCPP_DEFAULT_FAMILY);
            #[cfg(not(feature = "audio-cpp"))]
            {
                // Name the families THIS build actually has (none without
                // the engine) instead of leaving the request hanging.
                let compiled = if honkbox_audio_worker::AUDIOCPP_STT_FAMILIES.is_empty() {
                    "none".to_owned()
                } else {
                    honkbox_audio_worker::AUDIOCPP_STT_FAMILIES.join(", ")
                };
                eprintln!(
                    "error: --stt-backend audio-cpp requires the `audio-cpp` cargo feature, \
                     which is not compiled into this build (family `{family}` requested; \
                     compiled families: {compiled} — enable `audio-cpp` + \
                     `audio-cpp-qwen3-asr` for `qwen3_asr`); rebuild with \
                     `cargo build -p honkbox-server --features audio-cpp` \
                     after `bun scripts/vendor-patches.ts sync`"
                );
                std::process::exit(1);
            }
            #[cfg(feature = "audio-cpp")]
            {
                let slug = model.unwrap_or_else(|| {
                    eprintln!("error: --stt-model <slug> is required with --stt-backend audio-cpp");
                    std::process::exit(1);
                });
                let path = resolve(slug);
                Arc::new(crate::or_exit(honkbox_audio_worker::AudioCppStt::load(
                    &path, family,
                )))
            }
        }
    }
}

/// Synthesis pipeline: stub unit struct, or file backend via slug→path.
#[must_use]
pub fn make_tts(
    backend: TtsBackend,
    model: Option<&str>,
    family: Option<&str>,
    resolve: &dyn Fn(&str) -> std::path::PathBuf,
) -> Arc<dyn TtsPipeline> {
    let family = family.unwrap_or(honkbox_audio_worker::AUDIOCPP_DEFAULT_TTS_FAMILY);
    match backend {
        TtsBackend::Stub => Arc::new(StubTts),
        TtsBackend::Kokoro => {
            let slug = model.unwrap_or_else(|| {
                eprintln!("error: --tts-model <slug> is required with --tts-backend kokoro");
                std::process::exit(1);
            });
            let path = resolve(slug);
            Arc::new(crate::or_exit(KokoroTts::load(&path)))
        }
        TtsBackend::AudioCpp => {
            #[cfg(not(feature = "audio-cpp"))]
            {
                let _ = (model, resolve);
                eprintln!(
                    "error: --tts-backend audio-cpp requires the `audio-cpp` cargo feature, \
                     which is not compiled into this build (family `{family}` requested); \
                     rebuild with `cargo build -p honkbox-server --features audio-cpp` \
                     after `bun scripts/vendor-patches.ts sync`"
                );
                std::process::exit(1);
            }
            #[cfg(feature = "audio-cpp")]
            {
                let slug = model.unwrap_or_else(|| {
                    eprintln!("error: --tts-model <slug> is required with --tts-backend audio-cpp");
                    std::process::exit(1);
                });
                let path = resolve(slug);
                Arc::new(crate::or_exit(honkbox_audio_worker::AudioCppTts::load(
                    &path, family,
                )))
            }
        }
    }
}

/// Shared live catalog snapshot handle (`AppConfig.catalog`): readers clone
/// the snapshot `Arc` under a short read lock; refresh/rescan swaps it
/// wholesale — the generation signal the OCR router watches.
pub(crate) type CatalogHandle = Arc<std::sync::RwLock<Arc<honkbox_api_types::ModelCatalog>>>;

/// Recognition pipeline, feature-off build: the rxing barcode backend when
/// compiled, otherwise the stub. OCR is not in the wire vocabulary of this
/// build (no `ocrs-rten` engine exists here).
#[cfg(not(feature = "ocr-ocrs"))]
#[must_use]
pub fn make_recognition(
    _found: &[honkbox_registry::FoundModel],
    _catalog: CatalogHandle,
) -> Arc<dyn honkbox_recognition_worker::RecognitionPipeline> {
    if honkbox_recognition_worker::BARCODE_COMPILED {
        Arc::new(honkbox_recognition_worker::BarcodeRecognition)
    } else {
        Arc::new(honkbox_recognition_worker::StubRecognition)
    }
}

/// Dispatch by kind so enabling OCR never takes barcode away. `backend_id`
/// names `ocrs-rten` whenever that engine is compiled: the route's first-gate
/// 501 for absent OCR weights must name the missing engine, not rxing.
#[cfg(feature = "ocr-ocrs")]
use honkbox_recognition_worker::OcrRecognition;

#[cfg(feature = "ocr-ocrs")]
struct RecognitionRouter {
    /// Live catalog handle shared with `AppConfig`: a completed download's
    /// rescan swaps the snapshot, which is how weights landing in
    /// `models/ocr` after startup reach the engine without a restart.
    catalog: CatalogHandle,
    /// Generation-checked OCR engine cache (see `ocr_engine`).
    cache: std::sync::Mutex<Option<OcrCache>>,
    barcode: Option<Arc<dyn honkbox_recognition_worker::RecognitionPipeline>>,
    id: &'static str,
}

/// Cached OCR engine plus the snapshot generation and weight pair it was
/// built from. Rebuilt only when a swapped snapshot names a different pair.
#[cfg(feature = "ocr-ocrs")]
struct OcrCache {
    snapshot: Arc<honkbox_api_types::ModelCatalog>,
    pair: (Option<PathBuf>, Option<PathBuf>),
    engine: Arc<OcrRecognition>,
}

/// (detection, recognition) weight pair named by a catalog snapshot: the
/// `ocr:` entries whose file names carry the `text-detection` / `text-rec`
/// prefixes (the startup-scan contract). Catalog data is sorted by id, so
/// first match per role is deterministic.
#[cfg(feature = "ocr-ocrs")]
fn ocr_pair(snapshot: &honkbox_api_types::ModelCatalog) -> (Option<PathBuf>, Option<PathBuf>) {
    let mut detection = None;
    let mut recognition = None;
    for entry in snapshot.data.iter().filter(|e| e.slug.starts_with("ocr:")) {
        let name = std::path::Path::new(&entry.path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if name.starts_with("text-detection") {
            detection = detection.or(Some(PathBuf::from(&entry.path)));
        } else if name.starts_with("text-rec") {
            recognition = recognition.or(Some(PathBuf::from(&entry.path)));
        }
    }
    (detection, recognition)
}

#[cfg(feature = "ocr-ocrs")]
impl RecognitionRouter {
    /// Engine for the current catalog generation: fast path when the
    /// snapshot `Arc` is unchanged; on swap, rebuild only if the OCR
    /// weight pair changed (an unrelated refresh never reloads the engine).
    /// Lock ordering: the catalog read guard drops before the cache lock.
    fn ocr_engine(&self) -> Arc<OcrRecognition> {
        let snapshot = Arc::clone(&self.catalog.read().expect("catalog lock poisoned"));
        let mut cache = self.cache.lock().expect("ocr engine cache lock poisoned");
        if let Some(cached) = cache.as_ref()
            && Arc::ptr_eq(&cached.snapshot, &snapshot)
        {
            return Arc::clone(&cached.engine);
        }
        let pair = ocr_pair(&snapshot);
        let engine = match cache.as_ref() {
            Some(cached) if cached.pair == pair => Arc::clone(&cached.engine),
            _ => Arc::new(OcrRecognition::new(pair.0.as_deref(), pair.1.as_deref())),
        };
        *cache = Some(OcrCache {
            snapshot,
            pair,
            engine: Arc::clone(&engine),
        });
        engine
    }
}

#[cfg(feature = "ocr-ocrs")]
impl honkbox_recognition_worker::RecognitionPipeline for RecognitionRouter {
    fn backend_id(&self) -> &'static str {
        self.id
    }

    fn backend_id_for(&self, kind: honkbox_recognition_worker::RecKind) -> &'static str {
        use honkbox_recognition_worker::RecKind;
        match kind {
            RecKind::Barcode => self
                .barcode
                .as_ref()
                .map_or(self.id, |backend| backend.backend_id_for(kind)),
            RecKind::Ocr => self.ocr_engine().backend_id_for(kind),
            // No server-side face backend yet (worker `FaceDetection` exists but the router does not construct it — weight discovery + construction is an open follow-up); the router names itself so the 501 names the missing kind, not a wrong engine.
            RecKind::Face => self.id,
            // Tagging spike is worker-side only: no wire route until promoted.
            RecKind::Tag => self.id,
        }
    }

    fn kinds(&self) -> &'static [honkbox_recognition_worker::RecKind] {
        &[
            honkbox_recognition_worker::RecKind::Barcode,
            honkbox_recognition_worker::RecKind::Ocr,
        ]
    }

    fn serves(&self, kind: honkbox_recognition_worker::RecKind) -> bool {
        match kind {
            honkbox_recognition_worker::RecKind::Barcode => {
                self.barcode.as_ref().is_some_and(|b| b.serves(kind))
            }
            honkbox_recognition_worker::RecKind::Ocr => self.ocr_engine().serves(kind),
            // Unserved until the router constructs the worker backend (open follow-up: feature + weight discovery + construction).
            honkbox_recognition_worker::RecKind::Face => false,
            // Worker-only spike kind: no server route advertises it.
            honkbox_recognition_worker::RecKind::Tag => false,
        }
    }

    fn recognize(
        &self,
        req: &honkbox_recognition_worker::RecognizeRequest,
    ) -> Result<honkbox_recognition_worker::RecognizeOutput, honkbox_recognition_worker::RecError>
    {
        use honkbox_recognition_worker::{RecError, RecKind};
        match req.kind {
            RecKind::Barcode => self.barcode.as_ref().map_or_else(
                || {
                    Err(RecError::Unsupported {
                        kind: req.kind,
                        backend: self.id,
                    })
                },
                |b| b.recognize(req),
            ),
            RecKind::Ocr => self.ocr_engine().recognize(req),
            // No constructed face backend yet — honest 501 (open follow-up: wire worker `FaceDetection` here).
            RecKind::Face => Err(RecError::Unsupported {
                kind: req.kind,
                backend: self.id,
            }),
            // No tag route in the spike — honest 501, never a silent fallback.
            RecKind::Tag => Err(RecError::Unsupported {
                kind: req.kind,
                backend: self.id,
            }),
        }
    }

    fn cancel(&self) {
        if let Ok(cache) = self.cache.lock()
            && let Some(cached) = cache.as_ref()
        {
            cached.engine.cancel();
        }
        if let Some(barcode) = &self.barcode {
            barcode.cancel();
        }
    }
}

/// Recognition pipeline, `ocr-ocrs` build: the OCR engine is built lazily
/// from the live catalog snapshot (generation-checked in the router), so
/// weights present at startup serve immediately and weights downloaded
/// later go live on the next catalog refresh — no restart. Missing weights
/// leave it absent — `serves(Ocr)` is false and the named 501 follows from
/// the same predicate. Barcode dispatch is preserved when compiled.
#[cfg(feature = "ocr-ocrs")]
#[must_use]
pub fn make_recognition(
    _found: &[honkbox_registry::FoundModel],
    catalog: CatalogHandle,
) -> Arc<dyn honkbox_recognition_worker::RecognitionPipeline> {
    use honkbox_recognition_worker::{BarcodeRecognition, OCRS_BACKEND_ID, RecognitionPipeline};

    let barcode: Option<Arc<dyn RecognitionPipeline>> =
        if honkbox_recognition_worker::BARCODE_COMPILED {
            Some(Arc::new(BarcodeRecognition))
        } else {
            None
        };
    Arc::new(RecognitionRouter {
        catalog,
        cache: std::sync::Mutex::new(None),
        barcode,
        id: OCRS_BACKEND_ID,
    })
}

#[cfg(all(test, feature = "ocr-ocrs"))]
#[path = "backends/ocr_tests.rs"]
mod ocr_tests;

#[cfg(test)]
mod llm_backend_tests {
    use super::*;

    #[test]
    fn parse_and_resolve_prefer_the_explicit_flag() {
        assert!(matches!(
            parse_llm_backend("llama-server"),
            Ok(LlmBackend::LlamaServer)
        ));
        let err = parse_llm_backend("llama-cppp").expect_err("typo rejected");
        assert!(err.contains("llama-cppp"), "{err}");
        assert!(err.contains("llama-server"), "{err}");
        // Flag > env > file > stub.
        let choice = resolve_llm_backend_with(
            Some(LlmBackend::Ash),
            Some("llama-server"),
            Some("attached"),
        )
        .expect("resolves");
        assert_eq!(choice.backend, LlmBackend::Ash);
        assert!(choice.explicit);
        assert_eq!(
            resolve_llm_backend_with(None, Some("llama-server"), Some("attached"))
                .expect("resolves")
                .backend,
            LlmBackend::Attached
        );
        assert_eq!(
            resolve_llm_backend_with(None, Some("llama-server"), None)
                .expect("resolves")
                .backend,
            LlmBackend::LlamaServer
        );
        let bare = resolve_llm_backend_with(None, None, None).expect("resolves");
        assert_eq!(bare.backend, LlmBackend::Stub);
        assert!(!bare.explicit);
        // An unknown file spelling is fatal; an unknown env keeps the file value.
        let err = resolve_llm_backend_with(None, Some("nope"), None).expect_err("typo rejected");
        assert!(err.contains("[llm] backend"), "{err}");
        assert_eq!(
            resolve_llm_backend_with(None, Some("llama-server"), Some("nope"))
                .expect("resolves")
                .backend,
            LlmBackend::LlamaServer
        );
    }

    #[test]
    fn preference_matrix_prefers_a_healthy_server_only() {
        use LlmBackend::{Attached, LlamaCpp, LlamaServer, Stub};
        // Nothing configured: the bare default never changes.
        assert_eq!(preferred_llm_backend(None, None, false), Stub);
        assert_eq!(preferred_llm_backend(None, None, true), Stub);
        // Attached configured: healthy wins, unhealthy falls back honestly.
        assert_eq!(preferred_llm_backend(Some(true), None, false), Attached);
        assert_eq!(preferred_llm_backend(Some(false), None, true), LlamaCpp);
        assert_eq!(preferred_llm_backend(Some(false), None, false), Stub);
        // Managed configured (enabled + auto_start already folded in).
        assert_eq!(preferred_llm_backend(None, Some(true), false), LlamaServer);
        assert_eq!(preferred_llm_backend(None, Some(false), true), LlamaCpp);
        // A healthy managed child still wins when the attached URL is down,
        // and a healthy attached server wins over a healthy managed one.
        assert_eq!(
            preferred_llm_backend(Some(false), Some(true), false),
            LlamaServer
        );
        assert_eq!(
            preferred_llm_backend(Some(true), Some(true), false),
            Attached
        );
    }
}
