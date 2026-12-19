//! LLM sessions (llama-cpp flavors, token streaming); sync only, no HTTP/DB.

mod backend;
pub mod bounded_prompt;
mod embed;
pub mod kv_spill;
pub mod load_plan;
pub mod moe_tier;
pub mod paged_kv;
pub mod prefix_kv;
pub mod probe;
pub mod spec_decode;
pub mod speculative;

pub use backend::{LlamaCppLlm, LogitsDump, LogitsStep};
pub use embed::LlamaCppEmbed;
pub use kv_spill::{KvSpill, SpillFile, SpillPlan, SpillStats, plan_prompt_kv};
pub use load_plan::LlmLoadPlan;
pub use prefix_kv::{PrefixKvConfig, PrefixKvStore};
pub use spec_decode::{DraftDepth, SpecDecodeRequest, SpecDecodeSettings, SpecStats, SpecType};

/// Schema→GBNF conversion is part of the constrained-output contract
/// (`REQ-3`); the eval harness (and the server) use the same call the
/// backends make, never a divergent copy.
pub use llama_cpp_4::chat::json_schema_to_grammar;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// Role of a single chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Human / caller turn.
    User,
    /// Model turn.
    Assistant,
    /// System instructions.
    System,
    /// Tool result turn (`REQ-3`); pairs with `tool_call_id`.
    Tool,
}

/// One chat message: a role plus its text (empty for assistant turns that
/// consist only of tool calls).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// Who said it.
    pub role: Role,
    /// Message text (already normalized to empty when the caller sent
    /// `content: null`). For vision requests the server has already spliced
    /// the projector's media marker into this text, once per
    /// [`ChatMessage::images`] entry, at the offsets the client's content
    /// parts occupied.
    pub content: String,
    /// `role: Tool`: the assistant `tool_call` id this message answers.
    pub tool_call_id: Option<String>,
    /// `role: Assistant`: tool calls already made (`REQ-3`).
    pub tool_calls: Vec<ToolCallSpec>,
    /// Image attachments for this message, in marker order (vision chat).
    /// Decoded bytes (the server strips the `data:` URI envelope); formats
    /// are whatever `stb_image` decodes — JPEG/PNG/BMP/GIF in practice.
    pub images: Vec<ChatImage>,
}

impl Default for ChatMessage {
    fn default() -> Self {
        Self {
            role: Role::User,
            content: String::new(),
            tool_call_id: None,
            tool_calls: Vec::new(),
            images: Vec::new(),
        }
    }
}

/// One decoded image attachment (vision chat). A newtype over the bytes
/// only so `Debug` prints a length, never half a megabyte of pixels.
#[derive(Clone, PartialEq, Eq)]
pub struct ChatImage {
    /// Encoded image file bytes (JPEG/PNG/…; `MtmdBitmap::from_buf`
    /// sniffs the format).
    pub bytes: Vec<u8>,
}

impl ChatImage {
    /// Wrap encoded image bytes.
    #[must_use]
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    /// Encoded image byte count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// `true` when the attachment is empty (nothing to embed).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl std::fmt::Debug for ChatImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ChatImage({} bytes)", self.bytes.len())
    }
}

/// A tool call crossing the worker boundary (`REQ-3`). `arguments` is a
/// JSON-encoded string; `id` may be empty (the server assigns response
/// ids).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallSpec {
    /// Client-side call id (echoed assistant turns); may be empty.
    pub id: String,
    /// Function name.
    pub name: String,
    /// JSON-encoded arguments string.
    pub arguments: String,
}

/// Chat completion request (the server converts its own DTOs into this).
///
/// The constraint fields (`REQ-3`) are honored on the llama.cpp backend:
/// `grammar` / `json_schema` / `json_object` become GBNF grammar samplers,
/// `tools_json` switches onto the model's tool-capable chat template and
/// enables tool-call parsing. The stub emulates all of them
/// deterministically.
///
/// Vision (`REQ-8`): image attachments ride per-message
/// ([`ChatMessage::images`]), with the projector's media marker already
/// spliced into the message text at the right offsets. [`LlamaCppLlm`]
/// evaluates them through the loaded mmproj; a text-only model (no
/// `LlmOptions::mmproj_path`) refuses with [`LlmError::Vision`].
///
/// `Default` exists for partial construction (`..Default::default()` on
/// call sites like the CLI); an empty `model`/`messages` request is an
/// [`LlmError::InvalidRequest`] downstream, never a silent default model.
#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    /// Model id (informational; [`LlamaCppLlm`] already holds its loaded file).
    pub model: String,
    /// Conversation turns.
    pub messages: Vec<ChatMessage>,
    /// Max tokens to generate (default 512).
    pub max_tokens: Option<u32>,
    /// Sampling temperature (default 0.7).
    pub temperature: Option<f32>,
    /// Deterministic sampling seed. `Some(seed)` makes the sampler chain
    /// reproducible (same prompt + seed ⇒ same tokens); `None` keeps the
    /// wall-clock-derived seed.
    pub seed: Option<u64>,
    /// Raw GBNF grammar; generation is constrained to it verbatim.
    pub grammar: Option<String>,
    /// JSON Schema text; converted to GBNF (unsupported schema =
    /// [`LlmError::InvalidRequest`]).
    pub json_schema: Option<String>,
    /// Constrain output to any valid JSON object (`response_format:
    /// json_object`).
    pub json_object: bool,
    /// `OpenAI` `tools` array JSON. Present ⇒ tool-capable chat template +
    /// tool-call parsing.
    pub tools_json: Option<String>,
    /// `true` = `tool_choice: "none"`: tools are rendered for context but
    /// no call is requested and none is parsed out.
    pub tool_choice_none: bool,
    /// Extended sampler knobs (`REQ-3`); `None` per knob = llama.cpp
    /// default / off.
    pub sampler: SamplerParams,
    /// Per-request model-based speculative decoding
    /// (`features.spec_decoding`, admission-validated by the server).
    /// `None` (the default) = the plain path; `Some` asks the backend for a
    /// draft-verify session (only honored when the build compiles
    /// `spec-decode` AND `[llm] spec_decode` is configured - otherwise the
    /// plain path runs; the capability gate keeps this reachable only when
    /// both hold).
    pub spec_decoding: Option<spec_decode::SpecDecodeRequest>,
    /// The server-verified identity key for this request (`swap` path only;
    /// `None` = no verified identity). Prefix/KV reuse keys its store on
    /// this: `None` keeps the store inert for the request.
    pub prefix_kv_identity: Option<String>,
}

/// Extended sampler parameters crossing the worker boundary (`REQ-3`).
/// Every knob is wired into the llama.cpp sampler chain when present.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplerParams {
    /// Distinct tokens considered per step (`<= 0` disables).
    pub top_k: Option<i32>,
    /// Nucleus probability mass retained before temperature (`0 < top_p <= 1`).
    pub top_p: Option<f32>,
    /// Minimum probability for a token to be kept.
    pub min_p: Option<f32>,
    /// Locally-typical sampling mass.
    pub typical_p: Option<f32>,
    /// Repetition penalty (1.0 = off).
    pub repeat_penalty: Option<f32>,
    /// Probability of excising the top token on a close runner-up (0 = off).
    pub xtc_probability: Option<f32>,
    /// DRY repetition penalty strength (0 = off).
    pub dry_multiplier: Option<f32>,
    /// DRY penalty exponent base.
    pub dry_base: Option<f32>,
    /// DRY sequence length below which no penalty applies.
    pub dry_allowed_length: Option<u32>,
    /// Dynamic temperature range (0 = off).
    pub dynatemp_range: Option<f32>,
    /// Dynamic temperature exponent.
    pub dynatemp_exponent: Option<f32>,
}

/// Chat completion response.
#[derive(Debug, Clone, Default)]
pub struct ChatResponse {
    /// Which backend produced this (`stub-llm` | `llama-cpp-vulkan` | `llama-cpp-cuda` | `llama-cpp-cpu`).
    pub backend_id: String,
    /// Generated text (assistant `content`; empty when the reply is only
    /// tool calls).
    pub text: String,
    /// Number of generated tokens.
    pub tokens: u32,
    /// Number of prompt tokens after tokenization (llama.cpp path reports
    /// the real count; the stub reports 0).
    pub prompt_tokens: u32,
    /// Tool calls parsed from the constrained output (`REQ-3`); empty =
    /// none (the reply's `finish_reason` is then stop/length as usual).
    pub tool_calls: Vec<ToolCallOut>,
    /// Wall-clock time in milliseconds.
    pub millis: u64,
    /// Prompt prefill time in milliseconds (includes vision projector eval when present).
    pub prefill_ms: u64,
    /// Token decode loop time in milliseconds (includes sampling).
    pub decode_ms: u64,
    /// Cumulative sampler time in milliseconds (subset of `decode_ms`).
    pub sampler_ms: u64,
    /// Multimodal projector evaluation time in milliseconds (`None` on text-only requests).
    pub projector_ms: Option<u64>,
    /// Speculative tokens drafted during this request (`0` when speculative decoding is off).
    pub drafted: u32,
    /// Speculative tokens accepted during this request (`0` when speculative decoding is off).
    pub accepted: u32,
}

pub(crate) fn duration_ms(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
}

/// Input to the shared tokenizer seam. `prompt` and `messages` are mutually
/// exclusive; a message list is rendered with the model chat template on the
/// real backend and joined deterministically on the stub.
#[derive(Debug, Clone, Default)]
pub struct TokenizeRequest {
    /// Model id (informational, like [`ChatRequest::model`]).
    pub model: String,
    /// Raw text to tokenize without a chat template.
    pub prompt: Option<String>,
    /// Conversation turns to render before tokenizing.
    pub messages: Vec<ChatMessage>,
}

/// Exact token ids from the model tokenizer, with no inference or sampling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizeResult {
    /// Token ids, BOS included where the model policy requires it.
    pub tokens: Vec<u32>,
    /// Number of token ids.
    pub count: u32,
}

/// Deterministic over-size ceiling used by [`StubLlm`] for the tokenize seam.
pub const STUB_TOKENIZE_LIMIT: u32 = 4096;

/// One parsed tool call on a worker reply (`REQ-3`). The server assigns
/// the `OpenAI` response `id`; the parser does not surface one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallOut {
    /// Function name.
    pub name: String,
    /// JSON-encoded arguments string ("{}" when the model passed none).
    pub arguments: String,
}

/// Whether this build compiles the mtmd vision path (feature `vision`): the
/// catalog derives `capabilities.vision` from sibling-mmproj discovery
/// AND this flag, so `GET /v1/models` never advertises vision a build
/// cannot serve.
pub const VISION_COMPILED: bool = cfg!(feature = "vision");

/// The exact vendored llama.cpp engine identity: the `llama-cpp-sys-4`
/// crate version plus the sha256 of the vendored tarball that
/// `vendor.manifest.toml` pins — that manifest is the source of truth, so
/// keep this string in sync when the pin moves. No llama.cpp build number
/// is claimed: the vendored tarball carries no verified build number.
pub const LLAMA_CPP_ENGINE_VERSION: &str = "llama-cpp-sys-4 0.12.0 (vendored tarball sha256 c682290d4dc7eeda1d446ffdd4cf471a830dc0ac16493972abe13e5b74b604a7)";

/// Whether this build compiles the `MoE` expert-cache wiring (feature
/// `moe-cache`; the server forwards it as `llm-moe-cache`, default ON):
/// `/v1/capabilities` derives `features.moe_cache` from this flag AND the
/// `[llm]` config, so a build without the feature never advertises it.
pub const MOE_CACHE_COMPILED: bool = cfg!(feature = "moe-cache");

/// Whether this build compiles the speculative-decoding wiring (feature
/// `spec-decode`, forwarded by the server as `llm-spec-decode`; default
/// OFF): `/v1/capabilities` derives `features.spec_decoding` from this
/// flag, so a build without it never advertises spec decoding and a
/// request asking for it is a named 400 (TASK-llm-inference-feature-gating).
pub const SPEC_DECODE_COMPILED: bool = cfg!(feature = "spec-decode");

/// The `MoE` expert-cache knobs ([`LlmOptions::moe_cache`]).
///
/// `bytes` maps to `llama_context_params.moe_cache_size` (`None` = upstream
/// default: disabled); `cpu_share` maps to
/// `llama_context_params.moe_cache_cpu_share` (`None` = upstream default:
/// all misses uploaded). Both fields exist in `include/llama.h` of the
/// vendored `llama-cpp-sys-4-0.12.0` tree; the builders are
/// `with_moe_cache_size` (crate 0.12.0) and `with_moe_cache_cpu_share`
/// (vendored patch `1100`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MoeCacheSettings {
    /// Device cache budget for host-resident experts, in bytes.
    pub bytes: Option<u64>,
    /// Share of cache misses computed on the CPU instead of uploaded,
    /// in `[0.0, 1.0]`.
    pub cpu_share: Option<f32>,
}

impl MoeCacheSettings {
    /// `true` when any knob is explicitly configured.
    #[must_use]
    pub fn is_configured(&self) -> bool {
        self.bytes.is_some() || self.cpu_share.is_some()
    }
}

/// The `MoE` expert-cache budget for one load, in bytes (the pure policy
/// behind [`LlmOptions::moe_cache`]).
///
/// - An explicit `configured_mib` wins: `Some(0)` means disabled (`None`),
///   any other value is taken verbatim, in bytes.
/// - Otherwise the AUTO arm: the spare VRAM the ledger sees — capacity
///   minus this load's planned VRAM — when BOTH figures are known and the
///   spare is positive. Any missing figure means no derivation (`None` =
///   upstream default), never a guess.
/// - No heat profile, no persisted state (TASK-llm-moe-cache-exposure).
#[must_use]
pub fn moe_cache_bytes(
    configured_mib: Option<u64>,
    vram_capacity_bytes: Option<u64>,
    planned_vram_bytes: Option<u64>,
) -> Option<u64> {
    if let Some(mib) = configured_mib {
        return (mib > 0).then_some(mib.saturating_mul(1024 * 1024));
    }
    match (vram_capacity_bytes, planned_vram_bytes) {
        (Some(capacity), Some(planned)) if capacity > planned => Some(capacity - planned),
        _ => None,
    }
}
/// Options for [`LlamaCppLlm::load`].
#[derive(Debug, Clone)]
pub struct LlmOptions {
    /// Context size in tokens. This is the KV cache's size: the cache holds
    /// `n_ctx` tokens of K and V, so the context size IS the cache budget.
    /// [`LlmOptions::vram_budget_bytes`] clamps it further.
    pub n_ctx: u32,
    /// The element type the KV cache is stored in. `F16` is llama.cpp's
    /// default; `Q8_0` halves the cache bytes at a small quality cost.
    pub kv_quant: KvQuant,
    /// Whether the KV cache is offloaded to the GPU. `false` keeps the cache
    /// in RAM (the cache-in-RAM placement) and leaves the VRAM to the
    /// weights.
    pub offload_kqv: bool,
    /// The VRAM ceiling for the KV cache, in bytes. `Some` clamps `n_ctx`
    /// so the cache stays inside the ceiling (see [`clamp_n_ctx`]); `None`
    /// means the operator declared no ceiling.
    pub vram_budget_bytes: Option<u64>,
    /// GPU layers to offload (`u32::MAX` = all).
    pub n_gpu_layers: u32,
    /// CPU threads.
    pub threads: u32,
    /// Multimodal projector (mmproj) GGUF to load alongside the model
    /// (vision chat). `None` = text-only: image-bearing requests are
    /// rejected with [`LlmError::Vision`]. A configured-but-unloadable
    /// projector is a [`LlmError::Load`] — never a silent text-only start.
    pub mmproj_path: Option<std::path::PathBuf>,
    /// Opt-in ngram speculative hook. `None` (the default) keeps the generation loop byte-for-byte unchanged; `Some` observes emitted token ids, drafts up to the configured k, and reports the accepted prefix plus any rejection.
    pub speculative: Option<speculative::SpeculativeConfig>,
    /// Model-based speculative decoding (`[llm] spec_decode`,
    /// TASK-llm-speculative-model-draft). `None` (the default) keeps the
    /// generation loop byte-for-byte unchanged; `Some` builds a wrapper
    /// draft-verify session per request that asks for it. Only wired when
    /// this build compiles the `spec-decode` feature; a build without it
    /// refuses a configured value loudly (see `LlamaCppLlm::load`). The
    /// ngram hook above stays the draftless path; the two are independent.
    pub spec_decode: Option<spec_decode::SpecDecodeSettings>,
    /// Over-budget prompt policy ([`kv_spill::KvSpill`]). The default
    /// [`kv_spill::KvSpill::Refuse`] is byte-identical to the historical
    /// clamp + named failure; [`kv_spill::KvSpill::DropOldest`] is the
    /// lossy opt-in (`[llm] kv_spill = "drop_oldest"`): oldest prompt tokens
    /// are permanently dropped, never restored. Generation-only, explicitly
    /// warned on the response path; never full-prompt attention.
    /// [`kv_spill::KvSpill::PagedRestore`] (`paged_restore`,
    /// FEAT-llm-paged-kv-restore) requires full attention over paged prefix
    /// KV and refuses by name when the backend cannot page (the in-process
    /// `llama.cpp` wrapper cannot; see [`paged_kv`]).
    pub kv_spill: kv_spill::KvSpill,
    /// Opt-in prefix/KV reuse store configuration
    /// (`[llm] prefix_kv_reuse`, TASK-llm-prefix-kv-reuse). Default off:
    /// absent configuration means per-request fresh contexts.
    pub prefix_kv: prefix_kv::PrefixKvConfig,
    /// `MoE` expert-cache knobs (`moe_cache_size` + `moe_cache_cpu_share`).
    /// Defaults to [`MoeCacheSettings::default`] (upstream defaults). Only
    /// wired when this build compiles the `moe-cache` feature; a build
    /// without it refuses a configured value loudly (see `LlamaCppLlm::load`).
    pub moe_cache: MoeCacheSettings,
    /// Tiered `MoE` expert offload (TASK-llm-moe-tier-offload). `n_gpu_layers`
    /// above is the GPU tier; [`moe_tier::MoeTierSettings`] carries the
    /// host tiers. Defaults unconfigured: byte-identical behavior. A
    /// configured value on a build without the `moe-cache` feature refuses
    /// loudly at load (same honest-refusal rule as [`Self::moe_cache`]).
    pub moe_tier: moe_tier::MoeTierSettings,
}

impl Default for LlmOptions {
    fn default() -> Self {
        Self {
            n_ctx: 8192,
            kv_quant: KvQuant::F16,
            offload_kqv: true,
            vram_budget_bytes: None,
            n_gpu_layers: u32::MAX,
            threads: std::thread::available_parallelism()
                .map_or(4, |n| u32::try_from(n.get()).unwrap_or(u32::MAX)),
            mmproj_path: None,

            speculative: None,
            spec_decode: None,
            kv_spill: kv_spill::KvSpill::Refuse,
            prefix_kv: prefix_kv::PrefixKvConfig::default(),
            moe_cache: MoeCacheSettings::default(),
            moe_tier: moe_tier::MoeTierSettings::default(),
        }
    }
}

/// The element type the attention (KV) cache is stored in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvQuant {
    /// 16-bit floats — llama.cpp's default.
    #[default]
    F16,
    /// 8-bit quantized: half the cache bytes, a little perplexity.
    Q8_0,
    /// 4-bit quantized (block scale): about a third of the cache bytes;
    /// the largest quality step of the quantized set — measured before it
    /// can become a default (TASK-llm-kv-type-widening).
    Q4_0,
    /// 16-bit brain floats: the same bytes per element as [`KvQuant::F16`],
    /// a wider dynamic range at a coarser mantissa.
    Bf16,
    /// 4-bit non-linear i-quant: the same footprint as [`KvQuant::Q4_0`]
    /// with a different codebook.
    Iq4Nl,
}

impl KvQuant {
    /// Every KV cache type this build can serve, in wire-vocabulary order
    /// (`/v1/capabilities` filters, never extends, this list).
    pub const ALL: [Self; 5] = [Self::F16, Self::Q8_0, Self::Q4_0, Self::Bf16, Self::Iq4Nl];

    /// The lowercase wire/config vocabulary for this type (`f16`, `q8_0`,
    /// `q4_0`, `bf16`, `iq4_nl`).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Bf16 => "bf16",
            Self::Iq4Nl => "iq4_nl",
        }
    }

    /// Parse the lowercase wire/config vocabulary ([`Self::label`]).
    #[must_use]
    pub fn parse(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|quant| quant.label() == label)
    }

    /// Bytes per cached element, ROUNDED UP so cache sizing stays
    /// conservative (the VRAM clamp may over-estimate, never
    /// under-estimate): 2 for the 16-bit floats, 1 for `q8_0`; the 4-bit
    /// types are 0.625 bytes/element on the wire and round up to 1.
    #[must_use]
    pub fn bytes_per_element(self) -> u64 {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 | Self::Q4_0 | Self::Iq4Nl => 1,
        }
    }
}

/// The KV cache's bytes per cached token: the K and the V cache each hold
/// `n_embd` elements per layer, so one token costs
/// `n_layer * n_embd * 2 * bytes_per_element` bytes.
///
/// The estimate ignores grouped-query attention (where the V cache is
/// narrower than the K cache), so it OVER-estimates the real cache — the
/// clamp below is therefore conservative, never optimistic.
#[must_use]
pub fn kv_cache_bytes_per_token(n_embd: u32, n_layer: u32, quant: KvQuant) -> u64 {
    u64::from(n_layer) * u64::from(n_embd) * 2 * quant.bytes_per_element()
}

/// The KV cache's total bytes for `n_ctx` cached tokens.
#[must_use]
pub fn kv_cache_bytes(n_ctx: u32, n_embd: u32, n_layer: u32, quant: KvQuant) -> u64 {
    u64::from(n_ctx) * kv_cache_bytes_per_token(n_embd, n_layer, quant)
}

/// Clamp the context size so the KV cache stays inside `budget_bytes`.
///
/// `None` budget means the operator declared no ceiling: the context size is
/// returned unchanged. The result is never 0 — a budget too small for a
/// single token keeps one token, and the request then fails with the usual
/// "prompt fills `n_ctx`" error instead of a zero-sized context.
#[must_use]
pub fn clamp_n_ctx(
    n_ctx: u32,
    budget_bytes: Option<u64>,
    n_embd: u32,
    n_layer: u32,
    quant: KvQuant,
) -> u32 {
    let Some(budget) = budget_bytes else {
        return n_ctx;
    };
    let per_token = kv_cache_bytes_per_token(n_embd, n_layer, quant);
    if per_token == 0 {
        return n_ctx;
    }
    let affordable = u32::try_from(budget / per_token).unwrap_or(u32::MAX);
    n_ctx.min(affordable.max(1))
}

/// Errors from [`LlmPipeline`] backends (hand-rolled, no thiserror).
#[derive(Debug)]
pub enum LlmError {
    /// Model file missing, backend init failed, or load failed.
    Load(String),
    /// Chat template rendering failed.
    ChatTemplate(String),
    /// Tokenization failed.
    Tokenizer(String),
    /// Context creation failed, or the prompt does not fit `n_ctx`.
    Context(String),
    /// Prompt decode or token generation failed.
    Decode(String),
    /// Vision request the loaded pipeline cannot serve: image content on
    /// a model without an mmproj projector (`REQ-8` refusal; the server
    /// gates this before the call — this is defense in depth).
    Vision(String),
    /// Request is unusable (e.g. no messages).
    InvalidRequest(String),
    /// Requested capability is not supported by this backend (e.g. raw
    /// `logits_topk` on a backend that cannot expose vocabulary logits).
    Unsupported(String),
    /// The caller cancelled this request (client disconnect or job cancel).
    /// Never a partial reply presented as a completed generation.
    Cancelled,
    /// Attached HTTP backend failed (upstream status + bounded reason).
    Upstream {
        /// Upstream HTTP status (400/502/503 classes).
        status: u16,
        /// Bounded upstream reason; never a key or credential-bearing URL.
        message: String,
    },
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Load(e) => write!(f, "failed to load model: {e}"),
            Self::ChatTemplate(e) => write!(f, "chat template failed: {e}"),
            Self::Tokenizer(e) => write!(f, "tokenizer failed: {e}"),
            Self::Context(e) => write!(f, "context failed: {e}"),
            Self::Decode(e) => write!(f, "decode failed: {e}"),
            Self::Vision(e) => write!(f, "vision unsupported: {e}"),
            Self::Upstream { status, message } => {
                write!(f, "upstream llama-server {status}: {message}")
            }
            Self::Cancelled => write!(f, "chat cancelled"),
            Self::InvalidRequest(e) => write!(f, "invalid request: {e}"),
            Self::Unsupported(e) => write!(f, "unsupported: {e}"),
        }
    }
}

impl std::error::Error for LlmError {}

/// The one fail-closed vision refusal (`REQ-8`): message text names the
/// missing mmproj projector / text-only model limitation (and, for a
/// non-`vision` build, the compiled-out feature) — never a silent text
/// reply where an image was attached.
pub const VISION_REFUSAL: &str = "image content requires an mmproj projector; this model is text-only (or this build lacks the llm-worker `vision` feature)";

/// Fail-closed vision gate shared by every backend (`REQ-8`): a request
/// whose messages carry image attachments on a pipeline without a
/// multimodal projector is an explicit [`LlmError::Vision`] refusal, never
/// a flattened or dropped image. `supports_vision` is backend truth: a
/// loaded mmproj projector on the llama.cpp path, always `false` for the
/// stub-emulation boundary and non-`vision` builds.
///
/// # Errors
///
/// [`LlmError::Vision`] with [`VISION_REFUSAL`] whenever images are
/// present and `supports_vision` is `false`.
pub fn validate_vision_input(supports_vision: bool, req: &ChatRequest) -> Result<(), LlmError> {
    if supports_vision || req.messages.iter().all(|m| m.images.is_empty()) {
        return Ok(());
    }
    Err(LlmError::Vision(VISION_REFUSAL.to_owned()))
}

/// Per-request cancellation token for [`LlmPipeline::complete_stream_cancellable`].
///
/// Clones share one flag. A fresh token is not cancelled; [`Self::cancel`]
/// affects only streams started with that token, never other requests
/// sharing the same pipeline. Backends that cannot observe it keep the
/// legacy [`LlmPipeline::complete_stream`] behavior.
#[derive(Clone, Debug, Default)]
pub struct RequestCancel {
    flag: Arc<AtomicBool>,
}

impl RequestCancel {
    /// Create an uncancelled token for one request.
    #[must_use]
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Mark this request cancelled. Idempotent; safe from any thread.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    /// Whether this request was cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }
}

/// Sync LLM pipeline: full completion plus token-streaming completion.
pub trait LlmPipeline: Send + Sync {
    /// Run one chat completion.
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, LlmError>;
    /// Run one chat completion, pushing each decoded piece to `sink` as it arrives.
    ///
    /// Token pieces stream through `sink`; the returned [`ChatResponse`] is
    /// the final event and carries the final accounting, including
    /// `prompt_tokens` (the OpenAI-style usage surface reads it from there).
    fn complete_stream(
        &self,
        req: &ChatRequest,
        sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError>;
    /// Best-effort cancel of any in-flight generation on this pipeline.
    ///
    /// Contract:
    /// - returns promptly (atomics only; no locks the worker holds, no join);
    /// - must not panic when no generation is running (a no-op is valid);
    /// - ordering relative to `complete`/`complete_stream` is relaxed: the
    ///   abort is observed at the generation's next internal checkpoint, and
    ///   an abort arriving before the run captures its generation may be
    ///   missed (the caller still owns shutdown semantics).
    ///
    /// Legacy backends return the partial result as `Ok` rather than an
    /// error; a backend using [`Self::complete_stream_cancellable`] instead
    /// reports [`LlmError::Cancelled`], never a partial reply as complete.
    fn abort(&self) {}
    /// Stream one completion with a per-request cancellation token.
    ///
    /// A backend that observes `cancel` returns [`LlmError::Cancelled`] once
    /// cancellation is seen — never a partial reply as `Ok`. The default
    /// forwards to [`Self::complete_stream`], preserving legacy behavior for
    /// backends without a per-request seam.
    fn complete_stream_cancellable(
        &self,
        req: &ChatRequest,
        sink: &mut dyn FnMut(&str),
        cancel: &RequestCancel,
    ) -> Result<ChatResponse, LlmError> {
        let _ = cancel;
        self.complete_stream(req, sink)
    }
    /// One greedy prefill + up to `max_tokens` greedy decode steps, recording
    /// each step's top-k logits (ties break to the lower token id).
    ///
    /// The default implementation returns [`LlmError::Unsupported`] naming
    /// this backend's id; backends that expose raw vocabulary logits
    /// (currently [`LlamaCppLlm`]) override it.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::Unsupported`] for backends without a logits path,
    /// [`LlmError::InvalidRequest`] for `top_k == 0` or an empty prompt, and
    /// [`LlmError::Tokenizer`] / [`LlmError::Context`] / [`LlmError::Decode`]
    /// on inference failure.
    fn logits_topk(
        &self,
        _prompt: &str,
        _top_k: usize,
        _max_tokens: u32,
    ) -> Result<LogitsDump, LlmError> {
        Err(LlmError::Unsupported(format!(
            "logits_topk is not supported by backend `{}`",
            self.backend_id()
        )))
    }

    /// Exact token ids for one prompt, from the SAME tokenizer call the
    /// `n_ctx` guard uses. No inference, sampler, or KV state is touched.
    /// Backends without a tokenizer seam report [`LlmError::Unsupported`].
    fn tokenize(&self, _request: &TokenizeRequest) -> Result<TokenizeResult, LlmError> {
        Err(LlmError::Unsupported(format!(
            "tokenize is not supported by backend `{}`",
            self.backend_id()
        )))
    }
    /// Backend id (`stub-llm` | `llama-cpp-vulkan` | `llama-cpp-cuda` | `llama-cpp-cpu` | `ash-llm`).
    fn backend_id(&self) -> &'static str;
}

/// Shared abort state for backends: a generation counter. [`AbortState::abort`]
/// bumps it; a run that captured the counter at entry is cancelled once it
/// changed. Atomics only, so `abort` can never deadlock with the worker.
#[derive(Debug, Default)]
pub(crate) struct AbortState {
    generation: AtomicU64,
}

impl AbortState {
    /// Capture the generation at run start.
    fn begin(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    /// True once an `abort` happened after `generation` was captured.
    fn aborted_since(&self, generation: u64) -> bool {
        self.generation.load(Ordering::Relaxed) != generation
    }

    /// Cancel the current (or next) generation.
    fn abort(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }
}

/// Deterministic stub backend: canned text, no model, no GPU. Emulates the
/// `REQ-3` request surface deterministically: `tools` (when not suppressed
/// by `tool_choice_none`) make it call the first offered tool with
/// schema-shaped arguments; `grammar`/`json_schema`/`json_object` make it
/// answer with a parseable JSON object. Image attachments (`REQ-8` vision
/// chat) are accepted and — like every other request feature here —
/// emulated: the reply is the same canned text, no vision inference
/// happens (the real gate lives in [`LlamaCppLlm`]).
#[derive(Debug, Default, Clone)]
pub struct StubLlm {
    abort: Arc<AbortState>,
}

/// Text the stub tokenizes: raw prompt, or message contents joined by
/// newlines. Exactly one input shape is accepted.
fn stub_tokenize_text(request: &TokenizeRequest) -> Result<String, LlmError> {
    match (&request.prompt, request.messages.is_empty()) {
        (Some(prompt), true) => Ok(prompt.clone()),
        (None, false) => Ok(request
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")),
        _ => Err(LlmError::InvalidRequest(
            "provide exactly one of `prompt` or `messages`".to_owned(),
        )),
    }
}

impl LlmPipeline for StubLlm {
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, LlmError> {
        let start = Instant::now();
        let prefill_start = Instant::now();
        let base_text = match req.messages.last() {
            Some(m) => format!("stub reply to: {}", m.content),
            None => "stub reply".to_string(),
        };
        validate_tool_catalog(req)?;
        let projector_ms = if req.messages.iter().any(|m| !m.images.is_empty()) {
            let projector_start = Instant::now();
            Some(duration_ms(projector_start.elapsed()).max(1))
        } else {
            None
        };
        let prefill_ms = duration_ms(prefill_start.elapsed()).max(projector_ms.unwrap_or(0));
        let decode_start = Instant::now();
        let tool = req
            .tools_json
            .as_deref()
            .and_then(stub_first_tool)
            .filter(|_| !req.tool_choice_none);
        let constrained = req.json_object || req.json_schema.is_some() || req.grammar.is_some();
        let sampler_start = Instant::now();
        let (text, tool_calls) = if let Some((name, arguments)) = tool {
            // A tool is on the table and not suppressed: the stub always
            // calls it and puts nothing next to the call.
            (String::new(), vec![ToolCallOut { name, arguments }])
        } else if constrained {
            (stub_constrained_text(req, &base_text)?, Vec::new())
        } else {
            (base_text, Vec::new())
        };
        let sampler_elapsed = sampler_start.elapsed();
        let decode_ms = duration_ms(decode_start.elapsed());
        let sampler_ms = duration_ms(sampler_elapsed).min(decode_ms);
        let millis = duration_ms(start.elapsed()).max(prefill_ms.saturating_add(decode_ms));
        Ok(ChatResponse {
            backend_id: self.backend_id().to_string(),
            tokens: u32::try_from(text.split_whitespace().count()).unwrap_or(u32::MAX),
            prompt_tokens: 0,
            tool_calls,
            millis,
            prefill_ms,
            decode_ms,
            sampler_ms,
            projector_ms,
            drafted: 0,
            accepted: 0,
            text,
        })
    }

    fn complete_stream(
        &self,
        req: &ChatRequest,
        sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        let start = Instant::now();
        let generation = self.abort.begin();
        let resp = self.complete(req)?;
        let stream_decode_start = Instant::now();
        // Token-by-word stream so an abort is observable between pieces.
        // Tool-call replies stream nothing (the route frames the parsed
        // call); the response still carries the parsed calls.
        let mut text = String::new();
        let mut tokens = 0u32;
        for word in resp.text.split_inclusive(' ') {
            if self.abort.aborted_since(generation) {
                break;
            }
            sink(word);
            text.push_str(word);
            tokens += 1;
        }
        let decode_ms = resp
            .decode_ms
            .saturating_add(duration_ms(stream_decode_start.elapsed()));
        let millis = duration_ms(start.elapsed())
            .max(resp.millis)
            .max(resp.prefill_ms.saturating_add(decode_ms));
        Ok(ChatResponse {
            backend_id: resp.backend_id,
            tokens,
            prompt_tokens: resp.prompt_tokens,
            tool_calls: resp.tool_calls,
            millis,
            prefill_ms: resp.prefill_ms,
            decode_ms,
            sampler_ms: resp.sampler_ms.min(decode_ms),
            projector_ms: resp.projector_ms,
            drafted: resp.drafted,
            accepted: resp.accepted,
            text,
        })
    }

    fn abort(&self) {
        self.abort.abort();
    }

    fn tokenize(&self, request: &TokenizeRequest) -> Result<TokenizeResult, LlmError> {
        let text = stub_tokenize_text(request)?;
        let tokens = text
            .as_bytes()
            .iter()
            .map(|byte| u32::from(*byte))
            .collect::<Vec<_>>();
        if tokens.is_empty() {
            return Err(LlmError::InvalidRequest(
                "prompt tokenized to zero tokens".to_owned(),
            ));
        }
        if u64::try_from(tokens.len()).unwrap_or(u64::MAX) > u64::from(STUB_TOKENIZE_LIMIT) {
            return Err(LlmError::Context(format!(
                "prompt ({} tokens) exceeds stub tokenize limit ({})",
                tokens.len(),
                STUB_TOKENIZE_LIMIT
            )));
        }
        let count = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        Ok(TokenizeResult { tokens, count })
    }
    fn backend_id(&self) -> &'static str {
        "stub-llm"
    }
}

/// Refuse a catalog miss before the stub can substitute its first tool.
fn validate_tool_catalog(req: &ChatRequest) -> Result<(), LlmError> {
    let Some(tools_json) = req.tools_json.as_deref() else {
        return Ok(());
    };
    let tools: serde_json::Value = serde_json::from_str(tools_json)
        .map_err(|err| LlmError::InvalidRequest(format!("invalid tools JSON: {err}")))?;
    let names: Vec<&str> = tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| tool.get("function")?.get("name")?.as_str())
        .collect();
    for message in &req.messages {
        for call in &message.tool_calls {
            if !names.contains(&call.name.as_str()) {
                return Err(LlmError::InvalidRequest(format!(
                    "unknown tool `{}`: not in the request tool catalog",
                    call.name
                )));
            }
        }
    }
    Ok(())
}

/// Deterministic JSON shaped by the requested schema, or a named refusal
/// when llama.cpp cannot map it (the same conversion the native path uses).
fn stub_constrained_text(req: &ChatRequest, base_text: &str) -> Result<String, LlmError> {
    let generic = || serde_json::json!({ "reply": base_text }).to_string();
    let Some(schema) = req.json_schema.as_deref() else {
        return Ok(generic());
    };
    json_schema_to_grammar(schema, false).map_err(|err| {
        LlmError::InvalidRequest(format!("json_schema is not convertible: {err:?}"))
    })?;
    let schema: serde_json::Value = serde_json::from_str(schema)
        .map_err(|err| LlmError::InvalidRequest(format!("invalid JSON schema: {err}")))?;
    let mut object = serde_json::Map::new();
    if let Some(properties) = schema
        .get("properties")
        .and_then(serde_json::Value::as_object)
    {
        for (key, value) in properties {
            object.insert(key.clone(), stub_property_value(value));
        }
    }
    if object.is_empty() {
        object.insert(
            "reply".to_owned(),
            serde_json::Value::String(base_text.to_owned()),
        );
    }
    Ok(serde_json::Value::Object(object).to_string())
}

/// First tool of an `OpenAI` `tools` array JSON, as a deterministic
/// (name, arguments) pair: the arguments object fills each declared
/// property with `"stub"` in declaration order, so a request schema is
/// honored shape-wise without running inference.
fn stub_first_tool(tools_json: &str) -> Option<(String, String)> {
    let tools = serde_json::from_str::<serde_json::Value>(tools_json).ok()?;
    let function = tools.get(0)?.get("function")?;
    let name = function.get("name")?.as_str()?.to_owned();
    let mut arguments = serde_json::Map::new();
    if let Some(props) = function
        .get("parameters")
        .and_then(|p| p.get("properties"))
        .and_then(serde_json::Value::as_object)
    {
        for (key, value) in props {
            arguments.insert(key.clone(), stub_property_value(value));
        }
    }
    let arguments = serde_json::Value::Object(arguments).to_string();
    Some((name, arguments))
}

/// Deterministic filler for one schema property: `"stub"` for most types,
/// `true`/`0`/`null` where the JSON type demands it.
fn stub_property_value(schema: &serde_json::Value) -> serde_json::Value {
    match schema.get("type").and_then(serde_json::Value::as_str) {
        Some("boolean") => serde_json::Value::Bool(true),
        Some("number" | "integer") => serde_json::Value::from(0),
        Some("null") => serde_json::Value::Null,
        _ => serde_json::Value::String("stub".to_owned()),
    }
}

/// Sync embedding pipeline: batched inputs → L2-normalized vectors
/// (REQ-4). Deliberately separate from [`LlmPipeline`]: chat and embedding
/// models are different artifacts (different GGUFs, different context
/// flags), never interchangeable.
pub trait EmbedPipeline: Send + Sync {
    /// Embed each input. `result[i]` corresponds to `inputs[i]` (batch
    /// order preserved) and is L2-normalized (unit length; the all-zero
    /// degenerate case maps onto the first basis vector).
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] for a broken model, [`LlmError::Tokenizer`] for
    /// a non-UTF8-safe input, [`LlmError::Context`] when an input does not
    /// fit the embedding context.
    fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, LlmError>;
    /// Sum of the inputs' token counts (the `usage.prompt_tokens`
    /// surface): the real tokenizer on the llama.cpp path, a deterministic
    /// word count on the stub.
    fn prompt_tokens(&self, inputs: &[String]) -> u32;
    /// Backend id (`stub-embed` | `llama-cpp-embed-vulkan` | `llama-cpp-embed-cuda` | `llama-cpp-embed-cpu`).
    fn backend_id(&self) -> &'static str;
}

/// Embedding dimension of [`StubEmbed`]: small so tests stay fast, big
/// enough that per-input vectors are distinguishable.
const STUB_EMBED_DIM: usize = 16;

/// Deterministic stub embedding backend: a content-hashed, L2-normalized
/// 16-dim vector per input. No model, no GPU; identical inputs always
/// produce identical vectors, distinct inputs (almost always) distinct
/// ones.
#[derive(Debug, Default, Clone)]
pub struct StubEmbed;

/// Deterministic unit vector for `input`: byte contributions accumulated
/// per dimension, then L2-normalized (the all-zero input maps onto the
/// first basis vector).
fn stub_vector(input: &str) -> Vec<f32> {
    let mut vector = [0.0_f32; STUB_EMBED_DIM];
    for (position, byte) in input.bytes().enumerate() {
        vector[position % STUB_EMBED_DIM] += f32::from(byte).mul_add(0.01, -1.28);
    }
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        vector.iter().map(|x| x / norm).collect()
    } else {
        let mut unit = vec![0.0_f32; STUB_EMBED_DIM];
        unit[0] = 1.0;
        unit
    }
}

impl EmbedPipeline for StubEmbed {
    fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, LlmError> {
        Ok(inputs.iter().map(|input| stub_vector(input)).collect())
    }

    fn prompt_tokens(&self, inputs: &[String]) -> u32 {
        inputs
            .iter()
            .map(|input| u32::try_from(input.split_whitespace().count()).unwrap_or(u32::MAX))
            .sum()
    }

    fn backend_id(&self) -> &'static str {
        "stub-embed"
    }
}

const _: fn() = || {
    fn assert_pipeline<T: LlmPipeline>() {}
    fn assert_embed<T: EmbedPipeline>() {}
    assert_pipeline::<StubLlm>();
    assert_pipeline::<LlamaCppLlm>();
    assert_embed::<StubEmbed>();
    assert_embed::<LlamaCppEmbed>();
};

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
#[path = "kv_loss_contract.rs"]
mod kv_loss_contract;
