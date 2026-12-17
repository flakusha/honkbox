//! Capability-contract route, extracted from `routes.rs`.
//!
//! The router registration stays in `routes.rs`: the `OpenAPI` coverage gate
//! scans that file for `.route()` calls. Only the handler and the capability
//! document builder live here.

use honkbox_api_types::{
    AudioCppCapabilities, AuthCapabilities, CancelCheckpointsCapability, Capabilities,
    CompressionRange, ControlNetFeature, DeterminismCapability, FeatureFlags, FormatLimits,
    Formats, ImageOpKind, ImageOpsCapability, LicenseCapability, LicenseSummaryRow, ModelKind,
    OutputFormatCapability, QueueCapabilities, QueueKindCapacity, RealtimeTransport,
    RecognitionFeature, ServerInfo, SpecDecodingCapability, StorageCapability, TokenizeCapability,
    ToolCallingCapability, VisionFeature,
};
use honkbox_audio_worker::{
    AUDIOCPP_COMPILED, AUDIOCPP_DIAR_FAMILIES, AUDIOCPP_STT_FAMILIES, AUDIOCPP_TTS_FAMILIES,
    VAD_COMPILED,
};
use honkbox_recognition_worker::RecKind as WorkerRecKind;
use std::sync::OnceLock;

use salvo::http::StatusCode;
use salvo::prelude::*;

/// Whether the Ash Stable Diffusion backend is compiled in.
///
/// Mirrors the compile-reachable `backends::make_sd` Ash arm: the
/// `ash-sd` feature is the single switch that enables that arm, so
/// this flag can never disagree with the backend the server can
/// actually build. Declared locally (instead of reading
/// `crate::backends`) so the route module also compiles in the
/// standalone route-module test crates, which do not declare a
/// `backends` module.
const ASH_SD_COMPILED: bool = cfg!(feature = "ash-sd");

/// Native SD subset vs sd.cpp fallback, reported separately
/// (`TASK-ash-image-backend-routing-policy`): one merged flag would hide
/// which engine is native and which is a fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SdBackendFacts {
    /// The native Ash SD backend is compiled into this build.
    pub native_ash_sd: bool,
    /// The sd.cpp pipeline is the one serving image requests.
    pub sd_cpp_fallback: bool,
}

/// Split the compile/runtime facts instead of merging them into one flag.
#[must_use]
pub(crate) fn sd_backend_facts(ash_compiled: bool, backend_id: &str) -> SdBackendFacts {
    SdBackendFacts {
        native_ash_sd: ash_compiled,
        sd_cpp_fallback: backend_id == honkbox_sd_core::SD_CPP_BACKEND_ID,
    }
}

/// `GET /v1/capabilities`: the machine-readable server contract (FEAT-
/// capabilities-api). Everything is DERIVED at request time — compiled
/// features, runtime config, the live catalog snapshot, and the resource
/// ledger's actual admission knobs — never a prose hard-code, so the
/// document is always true of the process answering and `/v1/models/refresh`
/// or a download commit are reflected with no cache to invalidate.
///
/// Includes `tools`, the chat tool-choice fidelity note (REQ-3): which
/// `tool_choice` values `/v1/chat/completions` honors verbatim vs clamps
/// to `auto`, and that `parallel_tool_calls` is accepted but ignored —
/// disclosed here instead of silently downgraded at request time.
#[utoipa::path(
    get,
    path = "/v1/capabilities",
    responses((status = 200, description = "Server capability contract (feature flags, formats, queue knobs, and the chat tool-choice fidelity note)", body = Capabilities))
)]
pub(crate) async fn get_capabilities(config: super::AppConfig) -> Response {
    let mut res = Response::new();
    res.status_code(StatusCode::OK);
    res.render(Json(capabilities_document(&config)));
    res
}

/// The route that admits a job of each admission kind. A kind WITHOUT an
/// entry has no admitting route: the ledger still carries its queue
/// capacity, so `/v1/capabilities` advertises it as a RESERVED row
/// (`reserved: true`) — capacity for a job class that does not exist yet.
/// The contract test cross-checks every entry against the generated
/// `OpenAPI` document, so a row can never claim a route the server does
/// not serve.
pub const ADMITTING_ROUTES: &[(&str, &str)] = &[
    ("sd", "/v1/images/generations"),
    ("llm", "/v1/chat/completions"),
    ("embed", "/v1/embeddings"),
    // The CPU-only bucket: image ops and the audio routes take the `rag`
    // bucket (0 GPU slots) — the fixed 9-kind vocabulary has no CPU kind.
    ("rag", "/v1/image-ops"),
    // Blender asset jobs (`POST /v1/jobs/blender`): the route admits a job
    // of the `blender` kind, so the reserved row becomes callable.
    ("blender", "/v1/jobs/blender"),
    // OpenSCAD prop jobs (`POST /v1/jobs/openscad`) share the `3d` admission
    // bucket with other mesh work; that bucket claims one GPU slot.
    ("3d", "/v1/jobs/openscad"),
    // OCR ingest (`POST /v1/ocr/ingest`) is the first real consumer of the
    // `ocr` admission bucket; the route keys its 501 on the same `serves()`
    // predicate this document reports as `recognition.ocr`.
    ("ocr", "/v1/ocr/ingest"),
    // Long Fizgig training runs take the dedicated exclusive lease; this
    // route is their only admission point.
    ("training", "/v1/fizgig/train"),
    // Linear command plans (`POST /v1/commands`) admit CPU-only chains on
    // `ResourceKind::Cpu` (0 GPU slots) and GPU chains on `ResourceKind::Sd`.
    ("cpu", "/v1/commands"),
];

/// The route that admits a job of `kind`, if any (see [`ADMITTING_ROUTES`]).
pub fn admitting_route(kind: honkbox_residency::ResourceKind) -> Option<&'static str> {
    let label = kind.label();
    ADMITTING_ROUTES
        .iter()
        .find_map(|(candidate, path)| (*candidate == label).then_some(*path))
}

/// Build the format half of the capability document from the registry so a
/// missing encoder never appears as writable.
fn formats_capability(config: &super::AppConfig) -> Formats {
    // The router-wide audio ceiling and the artifact upload route's raised
    // ceiling are both real; advertise the larger one instead of a number
    // that understates what this binary accepts.
    let audio_limit = u64::try_from(super::AUDIO_BODY_LIMIT_BYTES).unwrap_or(u64::MAX);
    let artifact_limit = config
        .artifacts
        .max_artifact_bytes()
        .saturating_add(crate::artifacts::CHUNK_MAX_BYTES);
    Formats {
        // The registry (`crate::formats`) is the single source of truth:
        // `read` = rows the SD ingest validators accept (edits `image`/
        // `mask`, ControlNet `control_image` — magic-sniffed through
        // `identify_png`); vision chat bytes pass through to the
        // projector's own loader and are deliberately not listed.
        read: crate::formats::sd_ingest_names()
            .map(str::to_owned)
            .collect(),
        // `write` = the registry's compiled-encoder rows (locked to
        // sd-core `OutputFormat::ALL` by a routes-level unit test) — a
        // missing encoder never appears as writable. EXR/SVG/ORA are
        // image-ops-only INPUTS: EXR has no product encoder, so it stays
        // out of `write`; `read` is the PNG-only SD ingest contract, not
        // an image-ops input inventory.
        write: crate::formats::output_rows()
            .map(|row| OutputFormatCapability {
                format: row.name.to_owned(),
                compression: row.output_compression,
            })
            .collect(),
        limits: FormatLimits {
            output_compression: CompressionRange {
                min: 0,
                max: 100,
                applies_to: "jpeg".to_owned(),
            },
            // Largest upload any route accepts (audio ceiling or artifact
            // route ceiling, whichever is higher).
            body_bytes: audio_limit.max(artifact_limit),
        },
    }
}

/// Env-key arm liveness, read at request time like the middleware does: an
/// unset/empty key env var means only the JWT arm can admit (fail-closed).
fn env_key_usable(config: &super::AppConfig) -> bool {
    std::env::var(&config.auth.api_key_env).is_ok_and(|key| !key.is_empty())
}

/// The `[llm]` `MoE` expert-cache knobs installed once at startup.
/// `AppConfig` is deliberately rebuilt in tests (same reasoning as the mesh
/// runtime config), so the operator's settings live here instead of
/// widening that struct.
static MOE_CACHE_SETTINGS: OnceLock<honkbox_llm_worker::MoeCacheSettings> = OnceLock::new();

/// Install the startup `[llm]` settings before the router is built. Later
/// calls are no-ops (the router is built once).
#[allow(dead_code)] // only main.rs installs it; #[path] test harnesses omit main
pub(crate) fn install_moe_cache_settings(settings: honkbox_llm_worker::MoeCacheSettings) {
    let _ = MOE_CACHE_SETTINGS.set(settings);
}

/// Runtime `[llm]` settings for the capability document; unconfigured when
/// unset (tests).
pub(crate) fn runtime_moe_cache_settings() -> &'static honkbox_llm_worker::MoeCacheSettings {
    MOE_CACHE_SETTINGS.get_or_init(honkbox_llm_worker::MoeCacheSettings::default)
}

/// The `[llm.spec_decode]` settings installed once at startup (same slot
/// pattern as `MOE_CACHE_SETTINGS`).
static SPEC_DECODE_SETTINGS: OnceLock<Option<honkbox_llm_worker::SpecDecodeSettings>> =
    OnceLock::new();

/// Install the startup `[llm.spec_decode]` settings before the router is
/// built. Later calls are no-ops.
#[allow(dead_code)] // only main.rs installs it; #[path] test harnesses omit main
pub(crate) fn install_spec_decode_settings(
    settings: Option<honkbox_llm_worker::SpecDecodeSettings>,
) {
    let _ = SPEC_DECODE_SETTINGS.set(settings);
}

/// Runtime `[llm.spec_decode]` settings for the capability document; `None`
/// when unset (tests).
pub(crate) fn runtime_spec_decode_settings()
-> Option<&'static honkbox_llm_worker::SpecDecodeSettings> {
    SPEC_DECODE_SETTINGS.get_or_init(|| None).as_ref()
}

/// The pure `features.moe_cache` builder: compiled feature AND configured
/// knobs (config-only; no request override), and only on a backend that owns
/// a llama.cpp-style expert cache. Split out so the bin unittests can pin the
/// truth table without a live `AppConfig`.
#[must_use]
pub(crate) fn moe_cache_feature(
    compiled: bool,
    settings: &honkbox_llm_worker::MoeCacheSettings,
) -> bool {
    compiled && settings.is_configured()
}

/// Whether the real llama.cpp pipeline backs this build's chat routes: the
/// static pipeline's backend id (`llama-cpp-vulkan` / `llama-cpp-cuda`) or
/// an active swap manager (whose loader always builds `LlamaCppLlm`). Stub,
/// attached and Ash backends advertise none of the llama.cpp-only features
/// (`KV`-quant types beyond `f16`, speculative decoding, the expert cache).
pub(crate) fn llama_cpp_serves_chat(config: &super::AppConfig) -> bool {
    llama_cpp_serves(config.llm.backend_id(), config.swap.is_some())
}

/// The pure backend predicate behind [`llama_cpp_serves_chat`]: a
/// `llama-cpp*` static pipeline, or any static pipeline with an active swap
/// manager (whose loader always builds `LlamaCppLlm`).
#[must_use]
pub(crate) fn llama_cpp_serves(backend_id: &str, swap_active: bool) -> bool {
    backend_id.starts_with("llama-cpp") || swap_active
}

/// Managed llama-server chat: backend id is `llama-server-managed`.
#[must_use]
pub(crate) fn managed_llama_serves(backend_id: &str) -> bool {
    // Literal, not the llm_attached const: standalone route test harnesses
    // include this file without that module (same local-const pattern as
    // ASH_SD_COMPILED in backends.rs).
    backend_id == "llama-server-managed"
}

/// Vision advertisement (design \u00a75): in-process mtmd only when compiled and
/// not Ash/managed; otherwise only a managed child with a resolved mmproj.
#[must_use]
#[allow(clippy::fn_params_excessive_bools)] // four independent compile/backend facts
pub(crate) fn vision_built(compiled: bool, ash: bool, managed: bool, mmproj: bool) -> bool {
    (compiled && !ash && !managed) || (managed && mmproj)
}

/// Whether the direct-Vulkan Ash LLM pipeline backs this build's chat routes
/// (no llama.cpp swap manager overriding it).
pub(crate) fn ash_llm_serves_chat(config: &super::AppConfig) -> bool {
    config.llm.backend_id() == "ash-llm" && config.swap.is_none()
}

/// The pure `features.kv_quant` builder: `f16` is always advertised (the
/// backend default every build serves); the widened types only when the
/// real llama.cpp pipeline is in play. Sorted, lowercase wire vocabulary.
#[must_use]
pub(crate) fn kv_quant_types(llama: bool) -> Vec<&'static str> {
    let mut types: Vec<&'static str> = honkbox_llm_worker::KvQuant::ALL
        .into_iter()
        .map(honkbox_llm_worker::KvQuant::label)
        .filter(|label| *label == "f16" || llama)
        .collect();
    types.sort_unstable();
    types
}

/// The compile probe for the (server-forwarded, default-OFF)
/// speculative-decoding feature — the same pattern as `VISION_COMPILED` /
/// `MOE_CACHE_COMPILED`, so `/v1/capabilities` stays compiled truth.
pub(crate) const SPEC_DECODE_COMPILED: bool = cfg!(feature = "llm-spec-decode");

/// The advertisement the chat routes validate `features.*` requests
/// against: exactly what `capabilities_document` publishes, derived from
/// config + compile probes so the gate and the document can never drift.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LlmFeatureAdvertisement {
    /// Advertised `features.kv_quant` (sorted, always has `f16`).
    pub kv_quant: Vec<&'static str>,
    /// Advertised `features.spec_decoding.enabled`.
    pub spec_enabled: bool,
    /// Advertised `features.spec_decoding.max_draft` (the configured
    /// `n_draft_max`; `0` = speculative decoding unavailable).
    pub spec_max_draft: u32,
    /// Advertised `features.spec_decoding.modes` (see [`spec_decode_modes`]).
    pub spec_modes: Vec<&'static str>,
}

/// The pure `features.spec_decoding.modes` builder: every draft mechanism
/// the `llm-spec-decode` wiring constructs (`SpecType::ALL`, wire order),
/// advertised only when that wiring is compiled AND the llama.cpp pipeline
/// serves chat. A build without the feature, or one where another backend
/// serves chat, advertises none.
#[must_use]
pub(crate) fn spec_decode_modes(compiled: bool, llama: bool) -> Vec<&'static str> {
    if compiled && llama {
        honkbox_llm_worker::SpecType::ALL
            .into_iter()
            .map(honkbox_llm_worker::SpecType::label)
            .collect()
    } else {
        Vec::new()
    }
}

/// Derive the advertisement for a config (see [`LlmFeatureAdvertisement`]).
pub(crate) fn llm_feature_advertisement(config: &super::AppConfig) -> LlmFeatureAdvertisement {
    // Speculative decoding: compiled truth AND a configured
    // `[llm.spec_decode]` block. The bound is the configured `n_draft_max`
    // (the request `features.spec_decoding.max_draft` may only narrow it).
    let spec = runtime_spec_decode_settings();
    let llama = llama_cpp_serves_chat(config);
    let ash = ash_llm_serves_chat(config);
    // Speculative decoding is a llama.cpp compile/config fact: advertised
    // only when the llama.cpp pipeline actually serves chat.
    let spec_configured = SPEC_DECODE_COMPILED && spec.is_some() && llama;
    let spec_modes = spec_decode_modes(SPEC_DECODE_COMPILED, llama);
    LlmFeatureAdvertisement {
        // Ash LLM does not expose KV-cache quantization knobs yet; advertise
        // none so per-request `features.kv_cache_quant` fails closed with 400.
        kv_quant: if ash {
            Vec::new()
        } else {
            kv_quant_types(llama)
        },
        spec_enabled: spec_configured,
        spec_max_draft: if spec_configured {
            spec.map_or(0, |s| s.n_draft_max)
        } else {
            0
        },
        spec_modes,
    }
}

/// Build the capability document (see [`get_capabilities`]). `pub(crate)`
/// so the contract tests can assert on the exact structure the route
/// serves.
// Flat, exhaustive field mapping: splitting it adds indirection without
// making the capability contract any clearer.
#[allow(clippy::too_many_lines)]
pub(crate) fn capabilities_document(config: &super::AppConfig) -> Capabilities {
    // The LIVE catalog snapshot: vision/controlnet model counts refresh
    // with `/v1/models/refresh` and download commits for free.
    let catalog = config.catalog_snapshot();
    let vision_models = u64::try_from(
        catalog
            .data
            .iter()
            .filter(|entry| entry.capabilities.vision)
            .count(),
    )
    .unwrap_or(u64::MAX);
    let controlnet_models = u64::try_from(
        catalog
            .data
            .iter()
            .filter(|entry| entry.kind == ModelKind::ControlNet)
            .count(),
    )
    .unwrap_or(u64::MAX);
    // ControlNet is honest about the 501: the flag is `true` only when the
    // configured SD pipeline actually executes control requests (the sd-cpp
    // backend loads the named weights, applies the conditioning type, and
    // unloads after; `resolve_controlnet` answers `controlnet_unsupported`
    // for everything else) AND conditioning targets exist in the catalog.
    // Native subset and sd.cpp fallback are two separate facts (the routing
    // policy contract), never one merged flag.
    let sd_facts = sd_backend_facts(ASH_SD_COMPILED, config.sd.backend_id());
    let controlnet_available = controlnet_models > 0 && sd_facts.sd_cpp_fallback;
    let ledger = honkbox_residency::global().admission_info();
    // Derived at request time: the JWT arm counts when `[auth] jwt_*`
    // configures material, the env-key arm counts while its env var holds a
    // value — so rotation/unset flips `both` to `jwt` with no restart.
    let ash_llm = ash_llm_serves_chat(config);
    let managed_llm = managed_llama_serves(config.llm.backend_id());
    let managed_mmproj = managed_llm && super::manager().and_then(|m| m.llama_mmproj()).is_some();
    let vision_is_built = vision_built(
        honkbox_llm_worker::VISION_COMPILED,
        ash_llm,
        managed_llm,
        managed_mmproj,
    );
    let auth_mode = match config.auth.mode {
        super::AuthMode::None => "none",
        super::AuthMode::Bearer => match (env_key_usable(config), config.auth.jwt.enabled()) {
            (true, true) => "both",
            (false, true) => "jwt",
            _ => "bearer",
        },
    };
    Capabilities {
        api_version: honkbox_api_types::API_VERSION.to_owned(),
        server: ServerInfo {
            name: "honkbox".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
        },
        features: FeatureFlags {
            // Same compile probe the catalog's `capabilities.vision` uses
            // (routes' vision gate) and the named `vision_unsupported` 400
            // backs — a text-only build reports `false` here, and the Ash
            // LLM backend advertises no vision support until its multimodal
            // path lands.
            vision: VisionFeature {
                built: vision_is_built,
                models: if ash_llm || (managed_llm && !managed_mmproj) { 0 } else { vision_models },
                // The fetch posture mirrors the route gate predicate: the
                // flag never promises answers the gate refuses (a
                // vision-less model 400s before any fetch).
                remote_urls: crate::config::vision().remote_image_urls,
            },
            controlnet: ControlNetFeature {
                available: controlnet_available,
                models: controlnet_models,
            },
            // Per-request LoRA stacks: accepted and validated on BOTH image
            // routes (`resolve_loras`); the contract test cross-checks the
            // flag against the generated OpenAPI paths.
            lora: true,
            // Per-request vae/clip files: applied by the sd-cpp pipeline
            // only (`resolve_vae_clip` answers `vae_clip_unsupported` for
            // everything else) — the flag is the same backend truth, so the
            // document and the admission gate cannot drift.
            vae_clip: sd_facts.sd_cpp_fallback,
            // No video generation route exists yet (the job class in
            // `jobs_registry::video_jobs` is route-less); the FEAT
            // ticket pins this `false`.
            video: false,
            // System-one decision endpoint: true exactly when the stub
            // pipeline serves canned decisions (no swap manager owns chat),
            // mirroring the route's own serving predicate so the flag never
            // promises answers the route 501s.
            decisions: super::systemone::systemone_serves_stub(config),
            // Compile-time audio.cpp surface from the worker's OWN features,
            // never a prose copy: the family lists are the same constants
            // the named load error cites, so no family here is unloadable.
            audio_cpp: AudioCppCapabilities {
                built: AUDIOCPP_COMPILED,
                stt_families: AUDIOCPP_STT_FAMILIES
                    .iter()
                    .map(|family| (*family).to_owned())
                    .collect(),
                tts_families: AUDIOCPP_TTS_FAMILIES
                    .iter()
                    .map(|family| (*family).to_owned())
                    .collect(),
                diarization: AUDIOCPP_DIAR_FAMILIES
                    .iter()
                    .map(|family| (*family).to_owned())
                    .collect(),
            },

            // Unconditional routes (`GET /v1/jobs`, `GET /v1/events`); the
            // contract test cross-checks both against the OpenAPI paths.
            jobs: true,
            events: true,
            // Realtime carriers: SSE and the chat WebSocket are mounted
            // unconditionally (the WS adapter forwards SSE payloads
            // byte-for-byte); WebTransport, binary frames and datagrams do
            // not exist in v1, so all three stay `false`.
            realtime: RealtimeTransport {
                sse: true,
                websocket: true,
                webtransport: false,
                binary_frames: false,
                datagrams: false,
            },
            // MoE expert cache: compile truth (`llm-moe-cache` feature,
            // forwarded to the worker's `moe-cache`) AND an operator
            // `[llm] moe_cache_*` knob being set — config-only knobs, no
            // request override (TASK-llm-moe-cache-exposure).
            moe_cache: moe_cache_feature(
                honkbox_llm_worker::MOE_CACHE_COMPILED && llama_cpp_serves_chat(config),
                runtime_moe_cache_settings(),
            ),
            // KV quantization types + speculative decoding: the SAME
            // derived advertisement the chat routes gate
            // `features.*` requests against (`llm_feature_advertisement`),
            // so the document and the admission gate cannot drift
            // (TASK-llm-kv-type-widening, TASK-llm-inference-feature-gating).
            kv_quant: llm_feature_advertisement(config)
                .kv_quant
                .into_iter()
                .map(str::to_owned)
                .collect(),
            spec_decoding: {
                let advert = llm_feature_advertisement(config);
                SpecDecodingCapability {
                    enabled: advert.spec_enabled,
                    max_draft: advert.spec_max_draft,
                    modes: advert.spec_modes.into_iter().map(str::to_owned).collect(),
                }
            },
            vad: VAD_COMPILED,
            experimental_ash_sd: sd_facts.native_ash_sd,
            // Blender engine jobs (`POST /v1/jobs/blender`): `true` only
            // when a Blender engine is installed and probed — the route
            // answers a named 501 otherwise, so the flag never promises
            // an engine the server cannot drive.
            blender: super::external_tools::blender_engine().is_some(),
            // OpenSCAD engine jobs use the same probe-honest gate as Blender:
            // an unavailable engine makes the route answer a named 501.
            openscad: super::external_tools::openscad_engine().is_some(),
            // Artifact delivery stores generated bytes in the binary
            // artifact registry, which needs a resolved data dir.
            artifact_delivery: config.data_dir.is_some(),
            // Same gate the rerank route uses: the Python switch alone
            // would promise a route that answers a named 501.
            rerank: super::runtime_config::rerank_supported(),
            // The RAG routes are mounted unconditionally; the answer label
            // (not this flag) tells clients whether a stub backend answered.
            rag: true,
            // The sidecar flag keeps its Python-switch semantics.
            python_sidecar: super::runtime_config::python_enabled(),
            fizgig: super::fizgig::available(),
            texture_postprocess: crate::texture_postprocess::capability().available,
            // The existing unload/running routes only mean something with a
            // swap manager installed (the same fact `runtime.rs` gates on).
            residency_control: config.swap.is_some(),
        },
        formats: formats_capability(config),
        auth: AuthCapabilities {
            mode: auth_mode.to_owned(),
        },
        queue: QueueCapabilities {
            gpu_slots: ledger.gpu_slots,
            // The LIVE admission bound — 0 = queueing disabled.
            queue_wait_secs: crate::admission::queue_wait_secs(),
            retry_after_secs: crate::admission::RETRY_AFTER_HINT_SECS,
            kinds: ledger
                .queue_caps
                .into_iter()
                .map(|(kind, cap)| QueueKindCapacity {
                    kind: kind.label().to_owned(),
                    queue_cap: u64::try_from(cap).unwrap_or(u64::MAX),
                    ttl_secs: ledger.queue_ttl.as_secs(),
                    // A kind with no admitting route is RESERVED capacity:
                    // the ledger carries the queue, but no route accepts a
                    // job of that kind (the closed job registry has none).
                    reserved: admitting_route(kind).is_none(),
                })
                .collect(),
            devices: (!ledger.devices.is_empty()).then_some(ledger.devices),
        },
        // Offline model provenance surface (TASK-model-provenance-contract):
        // the versions in effect plus the closed vocabularies every
        // per-entry provenance block uses.
        provenance: Some(honkbox_api_types::CapabilitiesProvenance {
            schema_version: honkbox_registry::provenance::PROVENANCE_SCHEMA_VERSION,
            probe_version: honkbox_registry::provenance::PROBE_VERSION,
            identity_statuses: vec!["identified", "ambiguous", "unknown"],
            confidence_levels: vec!["high", "medium", "low", "unknown"],
            policy_results: vec!["allowed", "refused", "unknown"],
            enforced_for_curated_bundling: true,
        }),
        openapi: "/v1/openapi.json".to_owned(),
        models: "/v1/models".to_owned(),

        // Only backends implementing the tokenizer seam advertise it: the
        // route is mounted for every build, but an Ash/Attached chat backend
        // must not claim an exact tokenizer it cannot serve.
        // Managed llama-server prompt cache: the launch-time feature
        // detection verdict, never a config echo (absent until first start).
        llama_prompt_cache: super::apps::cache_status_dto(
            super::apps::manager()
                .and_then(|manager| manager.status("llama_server"))
                .and_then(|status| status.prompt_cache),
        ),
        tokenize: Some(TokenizeCapability {
            enabled: config.llm.backend_id() == "stub-llm"
                || config.llm.backend_id().starts_with("llama-cpp"),
            path: "/v1/tokenize".to_owned(),
        }),
        image_ops: Some(ImageOpsCapability {
            // The closed vocabulary, derived from the enum itself (never a
            // prose copy — add an op to `ImageOpKind` and this follows).
            ops: ImageOpKind::ALL
                .iter()
                .map(|op| op.label().to_owned())
                .collect(),
            // Sidecar liveness, read at request time like the other
            // availability flags: loop-lore `resolveMattingProvider`
            // reads this as its first choice (local providers are the
            // fallback when `false`).
            matting_available: super::image_ops_exec::matting_sidecar_url().is_some(),
        }),
        // Tool-choice fidelity (TASK-llm-tool-choice-contract): derived
        // from the `ToolChoiceSpec` vocabulary consts — the same type the
        // `resolve_constraints` clamp is defined against — so the document
        // cannot drift from what `/v1/chat/completions` actually does.
        // Omitted when the Ash LLM backend serves chat (no tool-calling yet).
        tools: (!ash_llm).then(ToolCallingCapability::chat_routes),
        // Recognition honesty: the SAME `serves` predicate the route uses
        // for its named 501 drives both flags. A stub fallback therefore
        // advertises nothing, and `ocr` stays false until a real backend is
        // compiled and selected.
        recognition: Some(RecognitionFeature {
            barcode: config.recognition.serves(WorkerRecKind::Barcode),
            // Engine list (incl. `vlm-mtmd`) is derived from the same
            // catalog/local-engine probes the route gates on.
            ocr: super::vlm_ocr::ocr_capability(config),
            // Live only when every face gate passes (compiled + weights +
            // opt-in + data dir) — the same predicate the route 403s on.
            face: super::recognition::face_serving(config),
        }),
        external_tools: Some(super::external_tools::external_tools_capability()),
        // Additive probe so clients can check storage before using artifact
        // delivery; derived from the same config fact as the feature flag.
        storage: Some(StorageCapability {
            data_dir_present: config.data_dir.is_some(),
        }),
        // Derived from the server-owned registries, never a hand-written
        // id list: registration is NOT runtime availability.
        command_blocks: Some(super::command_blocks::capability()),
        nsfw: {
            let (enabled, policy, model_version, threshold, _) =
                super::runtime_config::nsfw_facts();
            Some(honkbox_api_types::NsfwCapability {
                available: enabled,
                policy,
                model_version,
                threshold,
            })
        },
        mesh: Some(super::mesh_discovery::capability()),
        signed_urls: {
            let (enabled, ttl_secs, _) = super::runtime_config::signed_url_facts();
            Some(honkbox_api_types::SignedUrlCapability { enabled, ttl_secs })
        },
        scopes: {
            let (enabled, scopes) = super::runtime_config::scope_facts();
            Some(honkbox_api_types::ScopeCapability {
                enabled,
                scopes: scopes.into_iter().map(|(name, _)| name).collect(),
            })
        },
        texture_postprocess: Some(crate::texture_postprocess::capability()),
        // Read-only remote catalog search: exactly the implemented source
        // (`FEAT-remote-model-catalog-search`).
        model_catalog_search: Some(crate::routes::model_catalog_search::search_capability()),
        // Per-provider download facts (FEAT-downloads-provider-capability-
        // surface): what the download routes enforce, never a wish list.
        downloads: Some(crate::routes::downloads::download_capability()),
        // Curated license records are the authoritative, review-controlled
        // catalog: the same rows the model-license gate and bundle sidecars
        // read. Additive so older clients ignore the block entirely.
        licenses: Some(LicenseCapability {
            rows: crate::catalog::licenses::records()
                .map(|record| LicenseSummaryRow {
                    license: record.license.clone(),
                    license_url: record.license_url.clone(),
                    territory: record.territory.clone(),
                    commercial_terms: record.commercial_terms.clone(),
                    gated: record.gated,
                    source_url: record.source_url.clone(),
                    sha256: record.sha256.clone(),
                    attribution_text: record.attribution_text.clone(),
                })
                .collect(),
        }),
        // The job route constants are the single source of truth: these
        // values are the bounds that route actually enforces.
        blender_limits: Some(super::blender::limits()),
        // The OpenSCAD route owns these bounds too; advertise its constants
        // rather than keeping a second copy in the capability document.
        openscad_limits: Some(super::openscad::limits()),
        // Derived directly from `JobKind::ALL`, so a new job kind cannot
        // land without naming its cancel checkpoint class.
        cancel_checkpoints: Some(CancelCheckpointsCapability {
            rows: crate::jobs_registry::JobKind::ALL
                .iter()
                .map(|kind| kind.checkpoint_row())
                .collect(),
            note: "Cancellation is cooperative: a cancel mark alone never implies an interruption; only interruptible kinds stop at their published checkpoint.".to_owned(),
        }),
        // Reproducibility profile per active backend (TASK-determinism-profile).
        determinism: Some(DeterminismCapability {
            backends: vec![
                crate::jobs::determinism::backend_entry(
                    "sd",
                    config.sd.backend_id(),
                    honkbox_sd_core::engine_version_for(config.sd.backend_id()).map(str::to_owned),
                ),
                crate::jobs::determinism::backend_entry("llm", config.llm.backend_id(), if managed_llama_serves(config.llm.backend_id()) { super::manager().and_then(|m| m.status("llama_server")).and_then(|s| s.version) } else { None }),
                crate::jobs::determinism::backend_entry("image_ops", "image-rs", None),
            ],
        }),
    }
}

#[cfg(test)]
mod managed_tests {
    use super::*;

    #[test]
    fn managed_vision_built_only_with_mmproj() {
        assert!(vision_built(true, false, false, false));
        assert!(!vision_built(true, true, false, false));
        assert!(!vision_built(true, false, true, false));
        assert!(vision_built(false, false, true, true));
        assert!(managed_llama_serves("llama-server-managed"));
        assert!(!managed_llama_serves("llama-server-http"));
        assert!(!managed_llama_serves("stub-llm"));
    }

    #[test]
    fn managed_stays_fail_closed_for_llama_only_features() {
        assert!(!llama_cpp_serves("llama-server-managed", false));
        assert_eq!(kv_quant_types(false), ["f16"]);
        assert_eq!(spec_decode_modes(true, false).len(), 0);
    }
}

#[cfg(test)]
mod moe_cache_tests {
    use super::*;

    /// The flag is the AND of compile truth and explicit config: compiled
    /// out → always false; compiled in → false until a knob is set.
    #[test]
    fn moe_cache_flag_needs_compile_and_config() {
        let unconfigured = honkbox_llm_worker::MoeCacheSettings::default();
        let configured = honkbox_llm_worker::MoeCacheSettings {
            bytes: Some(1 << 20),
            cpu_share: None,
        };
        let share_only = honkbox_llm_worker::MoeCacheSettings {
            bytes: None,
            cpu_share: Some(0.5),
        };
        assert!(!moe_cache_feature(false, &configured));
        assert!(!moe_cache_feature(true, &unconfigured));
        assert!(moe_cache_feature(true, &configured));
        assert!(moe_cache_feature(true, &share_only));
    }

    /// Truth table for the advertised KV-quant list: `f16` always; the
    /// widened types only when the real llama.cpp pipeline serves chat;
    /// sorted output.
    #[test]
    fn kv_quant_types_advertise_by_backend_truth() {
        let llama = kv_quant_types(true);
        assert_eq!(
            llama,
            vec!["bf16", "f16", "iq4_nl", "q4_0", "q8_0"],
            "sorted, every widenable type advertised on the real backend"
        );
        assert_eq!(kv_quant_types(false), vec!["f16"]);
        // The pure builder matches the worker vocabulary exactly.
        for label in &llama {
            assert!(
                honkbox_llm_worker::KvQuant::parse(label).is_some(),
                "{label}"
            );
        }
    }

    /// The spec-decode advertisement struct carries both compile probes
    /// verbatim (the feature lands with step 5, so `enabled`/`max_draft`
    /// are `false`/`0` in this build and nothing unserveable is advertised).
    #[test]
    fn spec_decoding_advertisement_is_compiled_truth() {
        let advert = LlmFeatureAdvertisement {
            kv_quant: kv_quant_types(true),
            spec_enabled: SPEC_DECODE_COMPILED,
            spec_max_draft: 0,
            spec_modes: spec_decode_modes(SPEC_DECODE_COMPILED, true),
        };
        assert_eq!(advert.spec_enabled, SPEC_DECODE_COMPILED);
        assert_eq!(advert.spec_max_draft, 0);
        assert!(advert.kv_quant.contains(&"f16"));
        if SPEC_DECODE_COMPILED {
            assert_eq!(advert.spec_modes, vec!["mtp", "eagle3", "dflash"]);
        } else {
            assert!(
                advert.spec_modes.is_empty(),
                "compiled out: no draft mode advertised"
            );
        }
    }

    /// Truth table for the advertised draft modes: every wired mechanism in
    /// wire order only when the feature is compiled AND llama.cpp serves
    /// chat; a compiled-out feature or another chat backend advertises none.
    #[test]
    fn spec_decoding_modes_advertise_only_wired_mechanisms() {
        let wired = spec_decode_modes(true, true);
        assert_eq!(
            wired,
            vec!["mtp", "eagle3", "dflash"],
            "wire-vocabulary order"
        );
        assert!(
            wired
                .iter()
                .all(|mode| honkbox_llm_worker::SpecType::parse(mode).is_some()),
            "every advertised mode is a configured vocabulary word"
        );
        assert!(spec_decode_modes(false, true).is_empty(), "compiled out");
        assert!(
            spec_decode_modes(true, false).is_empty(),
            "another backend serves chat"
        );
        assert_eq!(spec_decode_modes(false, false).len(), 0);
    }

    /// Every non-llama.cpp backend is excluded from the llama.cpp-only
    /// feature set ([`kv_quant_types`] widening, speculative decoding, the
    /// expert cache all key on this predicate): the stub, the attached
    /// `llama-server`, and the `ash-llm` placeholder all report `false`.
    #[test]
    fn non_llama_backends_do_not_serve_llama_cpp_features() {
        assert!(!llama_cpp_serves("stub-llm", false));
        assert!(!llama_cpp_serves("llama-server-attached", false));
        assert!(!llama_cpp_serves("ash-llm", false));
        assert!(llama_cpp_serves("llama-cpp-vulkan", false));
        assert!(llama_cpp_serves("llama-cpp-cuda", false));
        // An active swap manager always loads llama.cpp.
        assert!(llama_cpp_serves("stub-llm", true));
    }
}

#[cfg(test)]
mod sd_backend_facts_tests {
    use super::sd_backend_facts;

    /// Native and fallback are separate facts: an Ash build still has sd.cpp
    /// as an available fallback, and a fallback-only build has no native SD.
    #[test]
    fn native_subset_and_fallback_are_reported_separately() {
        let native = sd_backend_facts(true, honkbox_sd_core::SD_CPP_BACKEND_ID);
        assert!(native.native_ash_sd);
        assert!(native.sd_cpp_fallback);

        let fallback_only = sd_backend_facts(false, honkbox_sd_core::SD_CPP_BACKEND_ID);
        assert!(!fallback_only.native_ash_sd);
        assert!(fallback_only.sd_cpp_fallback);

        let native_only = sd_backend_facts(true, "ash-sd");
        assert!(native_only.native_ash_sd);
        assert!(
            !native_only.sd_cpp_fallback,
            "ash is not the sd.cpp fallback"
        );
    }
}
