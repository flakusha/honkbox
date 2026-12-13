//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{
    CancelCheckpointsCapability, CommandBlocksCapability, DeterminismCapability,
    ExternalToolsCapability, ImageOpsCapability, LlamaCacheStatus, RealtimeTransport,
    RecognitionFeature, Serialize, TS, ToSchema, TokenizeCapability, ToolCallingCapability,
};

/// Wire-contract version of the HTTP API (surfaced as `api_version` on
/// `GET /v1/capabilities`). This is the CONTRACT version, deliberately
/// independent of the crate version: crate `version` tracks releases, not
/// the wire shape.
///
/// API version policy (also embedded in the [`Capabilities`] schema
/// description, so clients discover it from the generated OpenAPI):
/// bump `api_version` when the wire contract changes incompatibly — a DTO
/// field removal or type change, an error-code change, or a semantic change
/// to an advertised capability flag. Purely ADDITIVE optional fields may
/// land under the existing `api_version` (the `codegen:check` idempotence
/// gate keeps the generated schema honest).
///
/// Deliberately NO `min_client_api_version`: the server serves exactly one
/// contract and additive optional fields are feature-detected by presence
/// (`skip_serializing_if`), so a min field would just duplicate
/// `api_version` until the first breaking bump. Introduce it only if a
/// bump ships with a real compatibility window (see `docs/README.md`,
/// "API version policy").
pub const API_VERSION: &str = "v1";

/// Machine-readable server contract (`GET /v1/capabilities`). Everything is
/// DERIVED at request time from compiled features, runtime config, and the
/// live catalog snapshot — never a prose hard-code — so the document is
/// always true of the process answering.
///
/// API version policy: `api_version` is the wire-contract version,
/// independent of the crate version. Bump it when the contract changes
/// incompatibly (DTO field removal/type change, error-code change, or an
/// advertised-flag semantic change); purely additive optional fields may
/// land under the existing version. Crate `version` tracks releases, not
/// the wire contract.
// No `Eq`: `nsfw` carries an `f64` threshold, and `Eq` is not derivable
// for a struct containing one.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct Capabilities {
    /// Wire-contract version (`"v1"`); see the version policy above.
    pub api_version: String,
    /// Server identity (name + crate version).
    pub server: ServerInfo,
    /// Feature flags derived from compile features, runtime config, and the
    /// live catalog.
    pub features: FeatureFlags,
    /// Image containers accepted on ingest and producible on output, with
    /// the size/quality limits the server actually enforces.
    pub formats: Formats,
    /// Auth mode in effect (`"none"` or `"bearer"`); the key VALUE is never
    /// exposed.
    pub auth: AuthCapabilities,
    /// Resource-ledger admission knobs a client needs to plan retries:
    /// per-kind queue caps, the queue wait bound, and the `Retry-After`
    /// hint the server's 429s carry.
    pub queue: QueueCapabilities,
    /// CPU image-ops surface (`POST /v1/image-ops`): the supported op
    /// vocabulary. Present whenever the ops route is compiled (always
    /// today) — additive optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_ops: Option<ImageOpsCapability>,
    /// Managed llama-server persistent prompt cache (additive optional field):
    /// present only once the app has been started at least once, because the
    /// flag is verified against the deployed binary at launch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llama_prompt_cache: Option<LlamaCacheStatus>,
    /// Chat tool-calling fidelity of the `OpenAI` chat surface (REQ-3):
    /// which `tool_choice` values are honored vs clamped, and whether
    /// `parallel_tool_calls` is honored. Present whenever the chat routes
    /// are mounted (always today) — additive optional field per the
    /// version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<ToolCallingCapability>,
    /// Recognition surface (`POST /v1/recognize`): probe-driven flags per
    /// kind. Present whenever the recognize route is mounted (always
    /// today) — additive optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recognition: Option<RecognitionFeature>,
    /// Externally discovered engines (`GET /v1/external-tools`): versions,
    /// probed capabilities and honest availability reasons. Additive optional
    /// field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_tools: Option<ExternalToolsCapability>,
    /// Local storage surface: whether a data dir is configured, so a client
    /// can probe artifact delivery before using it. Additive optional field
    /// per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub storage: Option<StorageCapability>,
    /// Texture post-processing surface (`oiiotool`/`maketx`): whether the
    /// server can run texture conversion passes, and which tool versions
    /// are present. Additive optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture_postprocess: Option<TexturePostprocessCapability>,
    /// NSFW classification surface: the policy in effect, the model
    /// version, and the score threshold. Additive optional field per the
    /// version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nsfw: Option<NsfwCapability>,
    /// External mesh surface: what is enabled, which upstreams and models
    /// are known, and how fresh the observation is. Additive optional field
    /// per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshExternalCapability>,
    /// Signed-URL delivery surface: whether signed URLs are enabled and
    /// their time-to-live. Additive optional field per the version policy
    /// above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signed_urls: Option<SignedUrlCapability>,
    /// Scope surface: whether scoped credentials are enabled and which
    /// scopes exist. Additive optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scopes: Option<ScopeCapability>,
    /// Machine-readable model/asset license records from the live curated
    /// catalog. Additive optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub licenses: Option<LicenseCapability>,
    /// Enforced Blender job bounds (`POST /v1/jobs/blender`): the input-byte
    /// cap, the output-byte cap and the wall-clock timeout bounds the route
    /// enforces. Read from the route’s own constants, so the advertisement
    /// cannot drift from the enforcement. Additive optional field per the
    /// version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blender_limits: Option<BlenderLimitsCapability>,
    /// Enforced `OpenSCAD` prop-job bounds (`POST /v1/jobs/openscad`): output
    /// bytes, wall-clock timeouts, dimensions and cylinder resolution. The
    /// values are read from the route's own limits so the advertisement
    /// cannot drift from enforcement. Additive optional field per the API
    /// version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openscad_limits: Option<OpenScadLimitsCapability>,
    /// Command-block registry surface: registered ids derived from the
    /// server-owned catalog, NOT a runtime-availability claim. Additive
    /// optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command_blocks: Option<CommandBlocksCapability>,
    /// Tokenize route advertisement (`POST /v1/tokenize`): whether the
    /// configured chat backend implements the tokenizer seam. Additive
    /// optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenize: Option<TokenizeCapability>,
    /// Cancel checkpoint taxonomy (`TASK-cancel-checkpoint-taxonomy`): one
    /// row per job kind naming where a cancel mark can stop it, whether
    /// `interruptible` is true, and the resulting disposition. Additive
    /// optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancel_checkpoints: Option<CancelCheckpointsCapability>,
    /// Reproducibility profiles per active backend (`TASK-determinism-profile-surface`): honest `seeded`/`contract` reporting, deterministic-kernel availability and slowdown, and pinned-version gate for `bitexact`. Additive optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub determinism: Option<DeterminismCapability>,
    /// Where the generated `OpenAPI` document lives.
    pub openapi: String,
    /// Where the model catalog lives.
    pub models: String,
    /// Offline model provenance surface (`TASK-model-provenance-contract`).
    // Additive optional field per the version policy above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<CapabilitiesProvenance>,
    /// Read-only remote model catalog search (`GET /v1/model-catalog/search`):
    /// the providers this server can query. Additive optional field per the
    /// version policy above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_catalog_search: Option<super::catalog_search::ModelCatalogSearchCapability>,
    /// Managed-download capability (`FEAT-downloads-provider-capability-surface`): per provider, what integrity, resume and rate-limit
    /// behaviour the download routes actually have — including the reserved
    /// providers, honestly marked not implemented. Additive optional field
    /// per the version policy above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downloads: Option<DownloadCapability>,
}

/// `Capabilities.downloads`: one row per download provider, implemented or
/// reserved. Everything here is a fact about the compiled routes — a
/// reserved provider is listed so a client can distinguish "not yet"
/// from "hidden".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct DownloadCapability {
    /// One row per `DownloadProvider` variant, in vocabulary order.
    pub providers: Vec<DownloadProviderCapability>,
}

/// Integrity guarantee one provider actually enforces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DownloadIntegrity {
    /// A source-published SHA-256 is enforced on commit (HF LFS metadata).
    Digest,
    /// The only automatic validator is the response validator (`ETag`);
    /// a digest is enforced only when the caller supplies one.
    EtagOnly,
    /// No integrity claim is available.
    None,
}

/// One provider row of [`DownloadProviderCapability`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct DownloadProviderCapability {
    /// Provider id (`hf`, `direct`, `comfyui_node`, `llama_server`).
    pub provider: super::downloads::DownloadProvider,
    /// Whether the download routes accept this provider today.
    pub implemented: bool,
    /// Integrity the provider path enforces (see [`DownloadIntegrity`]).
    pub integrity: DownloadIntegrity,
    /// Whether interrupted pulls can resume from stored sidecars.
    pub resume: bool,
    /// Rate-limit behaviour honkbox itself applies. `"none"`: the
    /// download supervisor does no client-side throttling; provider-side
    /// limits are the source's own and are never worked around.
    pub rate_limit_policy: String,
}

/// Machine-readable model/asset license surface (`Capabilities::licenses`):
/// one summary row per curated license record. Additive optional field per
/// the API version policy above.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct LicenseCapability {
    /// One summary row per curated license record.
    pub rows: Vec<LicenseSummaryRow>,
}

/// One curated license record published on `GET /v1/capabilities`. Nullable
/// source facts stay absent on the wire, never fabricated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct LicenseSummaryRow {
    /// Curated license id (SPDX-style where one exists).
    pub license: String,
    /// License terms URL, when curated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license_url: Option<String>,
    /// Territory restriction tag, when curated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub territory: Option<String>,
    /// `commercial` / `non-commercial` / `all-rights-reserved`.
    pub commercial_terms: String,
    /// Whether the upstream weights are gated behind accepted terms/token.
    pub gated: bool,
    /// Upstream source URL, when curated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    /// Published weight digest, when known (never fabricated).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Required attribution text, for CC-BY-family sources.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attribution_text: Option<String>,
}

/// Local storage surface (`Capabilities::storage`): whether the server has
/// a data dir, i.e. can persist artifacts for `X-Honkbox-Delivery: artifact`.
/// A `false` here means artifact mode is unavailable, not merely degraded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct StorageCapability {
    /// A data dir is configured and writable.
    pub data_dir_present: bool,
}

/// Enforced Blender job bounds (`Capabilities::blender_limits`): the byte
/// and timeout caps the `POST /v1/jobs/blender` route enforces. Every value
/// is read from the route’s own constants, so the advertisement cannot
/// drift from the enforcement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct BlenderLimitsCapability {
    /// Largest mesh the route hands to Blender, in bytes.
    pub max_input_bytes: u64,
    /// Largest artifact set a job may produce, in bytes.
    pub max_output_bytes: u64,
    /// Wall-clock bound applied when the request names no timeout, in seconds.
    pub default_timeout_secs: u64,
    /// Largest wall-clock bound a request may ask for, in seconds.
    pub max_timeout_secs: u64,
}

/// Enforced `OpenSCAD` prop-job bounds (`Capabilities::openscad_limits`).
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct OpenScadLimitsCapability {
    /// Largest STL artifact set a job may produce, in bytes.
    pub max_output_bytes: u64,
    /// Wall-clock bound applied when the request names no timeout, in seconds.
    pub default_timeout_secs: u64,
    /// Largest wall-clock bound a request may ask for, in seconds.
    pub max_timeout_secs: u64,
    /// Smallest box dimension or cylinder diameter/height, in millimetres.
    pub min_dimension_mm: f64,
    /// Largest box dimension or cylinder diameter/height, in millimetres.
    pub max_dimension_mm: f64,
    /// Smallest cylinder segment count.
    pub min_segments: u32,
    /// Largest cylinder segment count.
    pub max_segments: u32,
}
/// Compile-time audio.cpp surface (`Capabilities::features.audio_cpp`).
/// Family lists come from the audio-worker crate's own features, so the
/// document cannot advertise a family this binary cannot load.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct AudioCppCapabilities {
    /// The audio.cpp engine is compiled into this binary.
    pub built: bool,
    /// Speech-to-text families compiled in (empty when `built` is false).
    pub stt_families: Vec<String>,
    /// Text-to-speech families compiled in (empty: no audio.cpp TTS exists).
    pub tts_families: Vec<String>,
    /// Speaker-diarization families compiled in (empty when the family is not built).
    pub diarization: Vec<String>,
}

/// Server identity (`Capabilities::server`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ServerInfo {
    /// Binary name, always `"honkbox"` (mirrors `GET /api/version`).
    pub name: String,
    /// Crate version, from `CARGO_PKG_VERSION` (release version, NOT the
    /// wire-contract version).
    pub version: String,
}

/// Feature flags (`Capabilities::features`). Every `true` here is backed by
/// a working route (contract-tested); `video` stays `false` until a real
/// video job class lands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
#[allow(clippy::struct_excessive_bools)] // the wire contract IS a flag map (llama-swap shape)
pub struct FeatureFlags {
    /// Vision chat (mtmd/mmproj image parts).
    pub vision: VisionFeature,
    /// ControlNet-conditioned renders on `POST /v1/images/generations`.
    pub controlnet: ControlNetFeature,
    /// Per-request `LoRA` stacks on image generations AND edits.
    pub lora: bool,
    /// Per-request `vae`/`clip` split-component files on image generations
    /// AND edits. `true` only when the configured SD pipeline applies them
    /// (the sd-cpp backend); otherwise valid slugs get the named 501
    /// (`vae_clip_unsupported`) and this flag is `false`.
    pub vae_clip: bool,
    /// Video generation. Always `false` today — there is no video job
    /// class; a client must not probe for video routes.
    pub video: bool,
    /// System-one decision endpoint. `false` until that endpoint lands.
    pub decisions: bool,
    /// Compile-time audio.cpp surface. Default builds report `built: false`
    /// and empty family lists.
    pub audio_cpp: AudioCppCapabilities,
    /// Job registry (`GET /v1/jobs`, cancel/delete routes).
    pub jobs: bool,
    /// Server-sent event stream (`GET /v1/events`).
    pub events: bool,
    /// Realtime envelope transports (`GET /v1/events`, chat stream, chat
    /// WebSocket): which carriers serve the documented envelope set.
    pub realtime: RealtimeTransport,
    /// `MoE` expert cache: `true` only when the build compiled the
    /// `llm-moe-cache` feature AND a `[llm]` `moe_cache_*` knob is set —
    /// the knobs are config-only (no request override); the worker refuses
    /// a configured cache loudly when the feature is compiled out.
    pub moe_cache: bool,
    /// KV cache element types this server accepts on a chat request
    /// (`features.kv_cache_quant`), sorted, always containing `f16`. The
    /// quantized/`bf16` types appear only when the real llama.cpp pipeline
    /// backs the chat route; a request naming anything outside this list
    /// is the named `capability_unavailable` 400.
    pub kv_quant: Vec<String>,
    /// Speculative decoding (`features.spec_decoding`). `enabled` is
    /// compiled-and-configured truth (the `llm-spec-decode` wiring compiled,
    /// a `[llm.spec_decode]` block configured, the llama.cpp pipeline serving
    /// chat); `max_draft` is the advertised draft bound (`0` = none
    /// advertised → any requested depth above 0 is the named 400); `modes`
    /// lists the draft mechanisms this build can wire.
    pub spec_decoding: SpecDecodingCapability,
    /// Silero VAD in the audio worker (compile feature `vad`).
    pub vad: bool,
    /// Experimental ash SD backend (compile feature
    /// `experimental-ash-sd`); empty until that backend's first code lands.
    pub experimental_ash_sd: bool,
    /// Typed Blender asset jobs (`POST /v1/jobs/blender`). `true` only when
    /// a Blender engine is installed and probed: the route answers a named
    /// 501 otherwise.
    pub blender: bool,
    /// Typed `OpenSCAD` prop jobs (`POST /v1/jobs/openscad`). `true` only when
    /// a compatible `OpenSCAD` engine is installed and probed; the route
    /// answers a named 501 otherwise.
    pub openscad: bool,
    /// Artifact delivery (artifact store routes). `true` exactly when the
    /// artifact store (data dir) is present; without a resolved data dir
    /// there is nowhere to store or serve generated bytes, so the flag never
    /// promises delivery the server cannot perform.
    pub artifact_delivery: bool,
    /// Rerank surface (`POST /v1/rerank`): whether a rerank route is
    /// mounted and backed by a model.
    pub rerank: bool,
    /// Local RAG surface (`/v1/rag`): the index/query/eval routes are mounted.
    /// Answers are labelled `stub` until real model seams replace the
    /// deterministic local embedder, reranker and answerer.
    pub rag: bool,
    /// Python sidecar surface: whether a Python worker sidecar is
    /// available to this build.
    pub python_sidecar: bool,
    /// Fizgig `LoRA` training (`POST /v1/fizgig/train`). `true` only when the
    /// backend is enabled AND its pinned CLI passed the startup probe;
    /// the route answers a named 501 otherwise.
    pub fizgig: bool,
    /// Texture post-processing: whether `oiiotool`/`maketx` passes can
    /// run in this build.
    pub texture_postprocess: bool,
    /// Residency control (`GET /running`, `POST /api/models/unload`): `true`
    /// exactly when a swap manager exists, so the warm-set readout and
    /// explicit unload have something to act on. The control routes never
    /// take a GPU slot themselves.
    pub residency_control: bool,
}

/// Speculative-decoding capability (`FeatureFlags::spec_decoding`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct SpecDecodingCapability {
    /// `true` only when this build compiles the `llm-spec-decode` wiring.
    /// A request asking for spec decoding against `false` is the named
    /// `capability_unavailable` 400 — never a silently ignored knob.
    pub enabled: bool,
    /// Advertised maximum draft depth; `0` = none advertised (any
    /// requested depth above 0 is a 400). Grows when step 5 measures and
    /// wires the draft sessions.
    pub max_draft: u32,
    /// Draft mechanisms this build can wire, in wire-vocabulary order
    /// (`mtp`, `eagle3`, `dflash`): exactly the draft sessions compiled by
    /// the `llm-spec-decode` feature, advertised only while the llama.cpp
    /// pipeline serves chat. Empty otherwise — a mode compiled out of the
    /// build is never advertised.
    pub modes: Vec<String>,
}

/// Vision chat capability (`FeatureFlags::vision`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct VisionFeature {
    /// `true` when THIS build compiles the mtmd path (`llm-vision`). A
    /// text-only build reports `false`; scan-derived entries then never
    /// advertise vision, and image parts on any entry whose
    /// `capabilities.vision` is `false` get the named `vision_unsupported`
    /// 400 — the gate and `/v1/models` key on the same catalog flag, so
    /// `models` counts exactly the entries the routes accept as
    /// vision-capable. Operator-declared vision overrides still win over
    /// the build probe (a real pipeline fails loudly at model load).
    pub built: bool,
    /// Catalog entries currently advertising `capabilities.vision` (what
    /// `/v1/models` serves and the web UI's model picker consumes).
    pub models: u64,
    /// Opt-in remote image URLs (`[vision] remote_image_urls`): `true`
    /// exactly when the chat routes fetch allowlisted `http(s)` image URLs
    /// (default off — `data:`-only). The vision gate still applies, so a
    /// vision-less model 400s before any fetch is attempted.
    pub remote_urls: bool,
}

/// `ControlNet` capability (`FeatureFlags::controlnet`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ControlNetFeature {
    /// `true` only when the configured SD pipeline applies control images
    /// (the sd-cpp backend) AND the catalog holds at least one
    /// `controlnet`-kind entry; otherwise valid pairs get the named 501
    /// (`controlnet_unsupported`) and this flag is `false`.
    pub available: bool,
    /// `controlnet`-kind entries in the live catalog (conditioning inputs
    /// resolve by slug/alias against exactly these).
    pub models: u64,
}

/// Image container support (`Capabilities::formats`), derived from the
/// compiled encoders/validators — a missing decoder never appears.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct Formats {
    /// Containers the server validates on ingest (image edits' `image`/
    /// `mask` and `ControlNet` `control_image` are PNG magic-sniffed).
    pub read: Vec<String>,
    /// Containers producible on output (`output_format` on both image
    /// routes); one entry per compiled encoder.
    pub write: Vec<OutputFormatCapability>,
    /// Size/quality limits the server enforces.
    pub limits: FormatLimits,
}

/// One writable container (`Formats::write`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct OutputFormatCapability {
    /// `output_format` wire value (`png` | `jpeg` | `webp`).
    pub format: String,
    /// `true` when `output_compression` affects this container (JPEG
    /// quality only; PNG is deterministic and WebP encodes lossless-only).
    pub compression: bool,
}

/// Size/quality limits (`Formats::limits`), read from the validation code
/// that enforces them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct FormatLimits {
    /// `output_compression` accepted range (JPEG quality, rejected not
    /// clamped outside it).
    pub output_compression: CompressionRange,
    /// Request-body ceiling applied by the router (largest upload the
    /// server accepts, multipart framing included).
    pub body_bytes: u64,
}

/// Inclusive integer range (`FormatLimits::output_compression`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct CompressionRange {
    /// Smallest accepted value (inclusive).
    pub min: u32,
    /// Largest accepted value (inclusive).
    pub max: u32,
    /// The container the knob applies to (`"jpeg"`).
    pub applies_to: String,
}

/// Auth mode (`Capabilities::auth`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct AuthCapabilities {
    /// `"none"` (loopback-only operation), `"bearer"` (env-key required on
    /// every route except the probes), `"jwt"` (JWT only — the key env
    /// var is unset), or `"both"` (either arm admits). Derived at request
    /// time. The key VALUE is never in this document.
    pub mode: String,
}

/// Resource-ledger admission knobs (`Capabilities::queue`), read live from
/// the ledger + admission config — the same values the 429 contract uses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct QueueCapabilities {
    /// Shared GPU slots the ledger admits against.
    pub gpu_slots: u32,
    /// Admission-queue wait bound in seconds (`[server] queue_wait_secs`);
    /// `0` = queueing disabled (busy requests 429 immediately). Doubles as
    /// the queued-waiter TTL.
    pub queue_wait_secs: u64,
    /// The `Retry-After` hint (seconds) the server's 429 responses carry.
    pub retry_after_secs: u64,
    /// One row per admission kind (fixed vocabulary), with its bounded
    /// queue length and TTL — a client can size its own retry cadence.
    pub kinds: Vec<QueueKindCapacity>,
    /// Configured GPU device ids exposed by the residency ledger (e.g.
    /// `["gpu:0"]`); additive field, omitted when empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub devices: Option<Vec<String>>,
}

/// Per-kind admission queue row (`QueueCapabilities::kinds`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct QueueKindCapacity {
    /// Fixed kind label (`sd`, `llm`, `ocr`, `embed`, `rag`, `comfy`,
    /// `blender`, `3d`, `training`) — never user data.
    pub kind: String,
    /// Bounded queue length for the kind.
    pub queue_cap: u64,
    /// Queue TTL in seconds (a waiter un-admitted after this long is
    /// evicted); `0` = never expires.
    pub ttl_secs: u64,
    /// The kind is RESERVED: the ledger carries capacity for it, but no
    /// route admits a job of that kind — the row is capacity only, never a
    /// callable job kind. Additive field: `api_version` is unchanged (a
    /// reserved row hides a job class, it does not change one).
    pub reserved: bool,
}

/// Texture post-processing capability (`Capabilities::texture_postprocess`):
/// whether the server can run texture conversion passes, and the tool
/// versions it found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct TexturePostprocessCapability {
    /// `true` when the texture post-processing tools are present and
    /// usable.
    pub available: bool,
    /// Version of the `oiiotool` binary, when found.
    pub oiiotool_version: Option<String>,
    /// Version of the `maketx` binary, when found.
    pub maketx_version: Option<String>,
}

/// NSFW classification capability (`Capabilities::nsfw`): the policy in
/// effect, the classifier model version, and the score threshold above
/// which content is flagged.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct NsfwCapability {
    /// `true` when NSFW classification is available in this build.
    pub available: bool,
    /// Policy applied to scores (for example `"flag"` or `"block"`).
    pub policy: String,
    /// Version of the classifier model in use.
    pub model_version: String,
    /// Score threshold above which content is flagged.
    pub threshold: f64,
}

/// External mesh capability (`Capabilities::mesh`): the external mesh
/// generators/upstreams this server knows about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct MeshExternalCapability {
    /// `true` when the external mesh surface is enabled.
    pub enabled: bool,
    /// Number of reachable upstreams.
    pub upstreams: usize,
    /// Known external mesh model ids.
    pub models: Vec<String>,
    /// Age of the last successful observation, Unix milliseconds; absent
    /// when no observation has been made yet.
    pub last_observation_ms: Option<u64>,
    /// `true` when the last observation is older than the freshness
    /// bound, i.e. the upstream view may be out of date.
    pub stale: bool,
}

/// Signed-URL capability (`Capabilities::signed_urls`): whether artifact
/// URLs can be signed, and how long a signature stays valid.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct SignedUrlCapability {
    /// `true` when signed URLs are enabled.
    pub enabled: bool,
    /// Signature time-to-live in seconds.
    pub ttl_secs: u64,
}

/// Scope capability (`Capabilities::scopes`): whether scoped credentials
/// are enabled, and which scopes the server recognizes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ScopeCapability {
    /// `true` when scoped credentials are enabled.
    pub enabled: bool,
    /// Recognized scope names.
    pub scopes: Vec<String>,
}

/// One NSFW annotation attached to a job's output (`JobEvent::annotations`).
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct NsfwAnnotation {
    /// Classifier score for the annotated content (higher is more likely
    /// NSFW).
    pub score: f64,
    /// Classes the classifier assigned.
    pub classes: Vec<String>,
    /// Version of the classifier model that produced the annotation.
    pub model_version: String,
}

/// Provenance surface advertisement (`Capabilities::provenance`): the
/// schema/probe versions in effect and the closed vocabularies the per-entry
/// `ModelProvenance` block uses, so clients can decode additive fields
/// without guessing. Additive optional field per the version policy above.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct CapabilitiesProvenance {
    /// Version of the persisted provenance record shape.
    pub schema_version: u32,
    /// Version of the header/path probe logic.
    pub probe_version: u32,
    /// `ModelIdentityStatus` vocabulary.
    pub identity_statuses: Vec<&'static str>,
    /// `ModelConfidence` vocabulary.
    pub confidence_levels: Vec<&'static str>,
    /// `ModelProvenancePolicyResult` vocabulary.
    pub policy_results: Vec<&'static str>,
    /// Whether curated/bundle paths refuse unknown/ambiguous provenance
    /// with a named `model_provenance_*` error.
    pub enforced_for_curated_bundling: bool,
}
