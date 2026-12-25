//! Direct-Vulkan Ash LLM seam over the dense Qwen3.5 reference.
//!
//! [`AshLlmPipeline`] is a real [`LlmPipeline`]: it loads a `qwen35` or
//! `qwen4exp` GGUF bundle (dispatching on `general.architecture`), renders
//! the chat template with the bundle tokenizer, prefills and decodes through
//! the matching portable reference state, samples with the deterministic Ash
//! sampler and streams
//! decoded pieces. Every dense projection in the request session - the
//! transformer body (GDN, attention, FFN per layer) and the output head -
//! dispatches on the bound [`VulkanDevice`] ([`MatMul`]), and the output head is
//! prepared once per request. The session also owns the device-bound decoder
//! primitives (RMSNorm/QK norm, RoPE, SwiGLU, short convolution) once and
//! threads them through every layer via [`qwen35::DecoderOps`]; the embedding
//! gather, GDN recurrent scan, attention masking/softmax and KV expansion,
//! gating, residual math and sampling stay on the host by default, and the
//! fused masked-attention kernel is opt-in through [`AshLlmOptions`]. The GPU path fails
//! loudly instead of falling back to CPU when a dispatch errors.
//!
//! Cancellation: every request runs on its own [`RequestCancel`] checkpointed
//! before each prefill/decode step and around every sink call, so a cancelled
//! stream returns [`LlmError::Cancelled`] and never a partial reply as `Ok`.
//! [`LlmPipeline::abort`] bumps a generation counter that the next checkpoint
//! of every in-flight request on this pipeline observes.

use crate::attention::MaskedAttention;
use crate::checkpoint::GgufMap;
use crate::decoder_ops_gpu::{RmsNorm, Rope, ShortConv, SwiGlu};
use crate::device::VulkanDevice;
use crate::llm::qwen4::Qwen4State;
use crate::llm::qwen4::loader::Qwen4Model;
use crate::llm::qwen4::mtp::{DEFAULT_MTP_DRAFT_MAX, MtpAdmission, MtpPolicy, MtpState};
use crate::llm::qwen35::loader::{self, Qwen35Model, Qwen35Tokenizer};
use crate::llm::qwen35::{
    DecoderOps, Qwen35DenseState, ResidentWeights, prepare_logits, project_logits_gpu_prepared,
};
use crate::llm::sampling::{StopRules, TokenSampler, validate_request};
use crate::matmul::{MatMul, PreparedMatMul};
use crate::tokenizer::{ChatMessage as TemplateMessage, ChatRole, Tokenizer};
use honkbox_llm_worker::{
    ChatMessage, ChatRequest, ChatResponse, LlmError, LlmPipeline, LogitsDump, LogitsStep,
    RequestCancel, Role,
};
use std::cell::Cell;
use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub mod muse_glimmer;
pub mod nemochonk;
pub mod qwen35;
pub mod qwen4;

/// Architectures [`AshLlmPipeline::load`] dispatches, derived from the
/// loader consts it matches on. The server support verdict reads this;
/// adding a family is one dispatch arm plus this list (pinned by test).
pub const ASH_LLM_ARCHES: &[&str] = &[
    loader::ARCHITECTURE,
    qwen4::ARCHITECTURE,
    muse_glimmer::ARCHITECTURE,
    muse_glimmer::CANONICAL_ARCHITECTURE,
    inkling2::ARCHITECTURE,
    nemochonk::ARCHITECTURE,
];
pub mod recovery_harness;
pub mod sampling;
pub mod state;

/// Loaded model, tokenizer and EOS policy shared by every request.
#[derive(Debug)]
struct Runtime {
    model: RuntimeModel,
    tokenizer: Qwen35Tokenizer,
}

/// The loaded dense reference behind [`Runtime`].
#[derive(Debug)]
enum RuntimeModel {
    Qwen35(Box<Qwen35Model>),
    Qwen4(Box<Qwen4Model>),
    MuseGlimmer(Box<muse_glimmer::MuseGlimmerModel>),
    Inkling2(Arc<inkling2::Inkling2Model>),
    Nemochonk(Arc<nemochonk::NemochonkModel>),
}

impl Runtime {
    fn max_tokens(&self) -> usize {
        match &self.model {
            RuntimeModel::Qwen35(model) => model.geometry.max_tokens,
            RuntimeModel::Qwen4(model) => model.geometry.max_tokens,
            RuntimeModel::MuseGlimmer(model) => {
                model.geometry.context.min(muse_glimmer::MAX_CONTEXT_TOKENS)
            }
            RuntimeModel::Inkling2(model) => model.geometry.context,
            RuntimeModel::Nemochonk(model) => {
                model.geometry.context.min(nemochonk::loader::MAX_KV_TOKENS)
            }
        }
    }

    fn vocab(&self) -> usize {
        match &self.model {
            RuntimeModel::Qwen35(model) => model.weights.embedding.len() / model.geometry.hidden,
            RuntimeModel::Qwen4(model) => model.weights.embedding.len() / model.geometry.hidden,
            RuntimeModel::MuseGlimmer(model) => model.geometry.vocab,
            RuntimeModel::Inkling2(model) => model.geometry.vocab_unpadded,
            RuntimeModel::Nemochonk(model) => model.geometry.vocab,
        }
    }
}

/// Session-construction options for [`AshLlmPipeline`].
#[derive(Debug, Clone, Copy, Default)]
pub struct AshLlmOptions {
    /// KV cache dtype for Qwen3.5 attention state. Default: F32.
    pub qwen35_kv_dtype: qwen35::Qwen35KvDtype,
    /// Fused device attention for Qwen3.5 decode. Default: false (host reference).
    pub qwen35_gpu_attention: bool,
    /// MTP speculative decode for Qwen4 (requires a draft sidecar and greedy
    /// sampling). Default: false.
    pub qwen4_mtp: bool,
}

/// Identity of the model, geometry and session options a cached prefix
/// belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefixIdentity(u64);

/// Hash the loaded model identity: family, geometry, vocabulary, context and
/// the session options that shape decode state (KV dtype, attention, MTP).
fn prefix_identity(runtime: &Runtime, options: AshLlmOptions) -> PrefixIdentity {
    let mut hasher = DefaultHasher::new();
    match &runtime.model {
        RuntimeModel::Qwen35(model) => {
            loader::ARCHITECTURE.hash(&mut hasher);
            format!("{:?}", model.geometry).hash(&mut hasher);
        }
        RuntimeModel::Qwen4(model) => {
            qwen4::ARCHITECTURE.hash(&mut hasher);
            format!("{:?}", model.geometry).hash(&mut hasher);
        }
        RuntimeModel::MuseGlimmer(model) => {
            muse_glimmer::ARCHITECTURE.hash(&mut hasher);
            format!("{:?}", model.geometry).hash(&mut hasher);
        }
        RuntimeModel::Inkling2(model) => {
            inkling2::ARCHITECTURE.hash(&mut hasher);
            format!("{:?}", model.geometry).hash(&mut hasher);
            format!("{:?}", model.placement).hash(&mut hasher);
        }
        RuntimeModel::Nemochonk(model) => {
            nemochonk::ARCHITECTURE.hash(&mut hasher);
            format!("{:?}", model.geometry).hash(&mut hasher);
            format!("{:?}", model.placement).hash(&mut hasher);
        }
    }
    runtime.vocab().hash(&mut hasher);
    runtime.max_tokens().hash(&mut hasher);
    format!("{options:?}").hash(&mut hasher);
    PrefixIdentity(hasher.finish())
}

/// Copy-on-write decode state owned by one cached prefix.
#[derive(Debug, Clone)]
enum CachedState {
    Qwen35(Qwen35DenseState),
    Qwen4(Qwen4State),
    MuseGlimmer(muse_glimmer::MuseGlimmerState),
}

impl CachedState {
    /// Committed token count of the cached state.
    fn len(&self) -> usize {
        match self {
            Self::Qwen35(state) => state.len(),
            Self::Qwen4(state) => state.len(),
            Self::MuseGlimmer(state) => state.len(),
        }
    }

    /// Persistent state bytes (KV/recurrent payloads, positions, metadata).
    fn bytes(&self) -> Result<u64, LlmError> {
        match self {
            Self::Qwen35(state) => state.bytes().map_err(|error| decode_error(&error)),
            Self::Qwen4(state) => state.bytes().map_err(|error| decode_error(&error)),
            Self::MuseGlimmer(state) => Ok(u64::try_from(state.kv_bytes()).unwrap_or(u64::MAX)),
        }
    }
}

/// One cached prompt prefix: the exact tokens, the COW state positioned after
/// them and the last token's logits.
///
/// Rewind contract: an entry is only stored after a forward prefill that
/// committed exactly `tokens.len()` tokens ([`PrefixCache::put`]), and reuse
/// only extends that state forward. Sliding-window retention, recurrent
/// checkpoints and the rewind journal are therefore a pure function of the
/// committed token count - identical to a fresh prefill of the same prefix -
/// so any rewind a fresh state performs exactly, the reused state performs
/// exactly too. A state whose length disagrees with its token list is never
/// served ([`Self::reusable_prefix`]).
#[derive(Debug)]
struct PrefixEntry {
    identity: PrefixIdentity,
    tokens: Vec<u32>,
    state: CachedState,
    logits: Vec<f32>,
    bytes: u64,
}

impl PrefixEntry {
    /// Length of the cached token prefix when `tokens` extends it exactly and
    /// the entry belongs to `identity`; any mismatch is a miss.
    fn reusable_prefix(&self, identity: PrefixIdentity, tokens: &[u32]) -> Option<usize> {
        if self.identity != identity
            || self.tokens.is_empty()
            || self.tokens.len() > tokens.len()
            || self.state.len() != self.tokens.len()
        {
            return None;
        }
        self.tokens
            .iter()
            .eq(tokens[..self.tokens.len()].iter())
            .then_some(self.tokens.len())
    }
}

/// A prefix the cache served: a COW state after `prefix` tokens plus the
/// cached logits of the last prefix token.
struct PrefixReuse {
    state: CachedState,
    prefix: usize,
    logits: Vec<f32>,
}

/// Cumulative prefix-reuse counters reported by
/// [`AshLlmPipeline::prefix_cache_stats`].
///
/// Every counter is monotonic over a cache lifetime except
/// [`Self::bytes_resident`], which is a gauge of the entry currently held;
/// [`AshLlmPipeline::clear_prefix_cache`] resets the whole record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    /// Requests that started from a cached prefix.
    pub hits: u64,
    /// Requests that prefilled from scratch.
    pub misses: u64,
    /// Prefixes admitted into the cache.
    pub stores: u64,
    /// Cached prefixes dropped because a store exceeded the byte budget.
    pub evictions: u64,
    /// Prompt tokens served from cached state instead of prefill.
    pub reused_tokens: u64,
    /// State bytes those reused tokens had already paid for.
    pub reused_bytes: u64,
    /// Bytes held by the cached prefix right now (0 when empty).
    pub bytes_resident: u64,
    /// Largest [`Self::bytes_resident`] ever reached.
    pub bytes_high_water: u64,
}

/// Bounded store of at most one prompt prefix (explicit byte budget).
#[derive(Debug)]
struct PrefixCache {
    entry: Option<PrefixEntry>,
    stats: PrefixCacheStats,
    budget_bytes: u64,
}

#[allow(clippy::derivable_impls)] // explicit: budget 0 = disabled (no silent cross-request retention)
impl Default for PrefixCache {
    fn default() -> Self {
        Self {
            entry: None,
            stats: PrefixCacheStats::default(),
            budget_bytes: 0,
        }
    }
}

impl PrefixCache {
    /// Clone the COW state when `tokens` extends the cached prefix exactly.
    /// A miss never returns a partial state.
    fn take(&mut self, identity: PrefixIdentity, tokens: &[u32]) -> Option<PrefixReuse> {
        let Some(entry) = &self.entry else {
            self.stats.misses += 1;
            return None;
        };
        let Some(prefix) = entry.reusable_prefix(identity, tokens) else {
            self.stats.misses += 1;
            return None;
        };
        self.stats.hits += 1;
        self.stats.reused_tokens = self.stats.reused_tokens.saturating_add(prefix as u64);
        self.stats.reused_bytes = self.stats.reused_bytes.saturating_add(entry.bytes);
        Some(PrefixReuse {
            state: entry.state.clone(),
            prefix,
            logits: entry.logits.clone(),
        })
    }

    /// Replace the cached prefix when `state` covers exactly `tokens` and
    /// fits the byte budget.
    ///
    /// Single-slot policy, preserved from the first implementation: the
    /// newest prefix wins. A store that cannot fit evicts the held entry
    /// (and counts one eviction) instead of keeping a stale smaller one -
    /// exact-prefix matching makes an old entry unlikely to ever hit again,
    /// while a rejected store must leave the accounting honest either way.
    fn put(
        &mut self,
        identity: PrefixIdentity,
        tokens: &[u32],
        state: CachedState,
        logits: Vec<f32>,
    ) {
        if tokens.is_empty() || state.len() != tokens.len() {
            return;
        }
        let Ok(bytes) = state.bytes() else {
            // Byte-accounting overflow only skips the cache; the request is
            // unaffected.
            return;
        };
        if bytes > self.budget_bytes {
            if self.entry.take().is_some() {
                self.stats.evictions = self.stats.evictions.saturating_add(1);
            }
            self.stats.bytes_resident = 0;
            return;
        }
        self.entry = Some(PrefixEntry {
            identity,
            tokens: tokens.to_vec(),
            state,
            logits,
            bytes,
        });
        self.stats.stores = self.stats.stores.saturating_add(1);
        self.stats.bytes_resident = bytes;
        self.stats.bytes_high_water = self.stats.bytes_high_water.max(bytes);
    }
}

fn lock_prefix(cache: &Mutex<PrefixCache>) -> std::sync::MutexGuard<'_, PrefixCache> {
    cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Direct-Vulkan chat pipeline (backend id `ash-llm`).
#[derive(Debug)]
pub struct AshLlmPipeline {
    device: Arc<VulkanDevice>,
    runtime: Arc<Runtime>,
    abort: Arc<AtomicU64>,
    options: AshLlmOptions,
    prefix: Mutex<PrefixCache>,
}

/// One request's cancellation: the caller's token plus the pipeline-level
/// `abort` generation, folded into a single checkpoint flag.
struct RunCancel {
    abort: Arc<AtomicU64>,
    generation: u64,
    token: RequestCancel,
}

impl RunCancel {
    fn new(abort: &Arc<AtomicU64>, caller: &RequestCancel) -> Self {
        Self {
            abort: Arc::clone(abort),
            generation: abort.load(Ordering::Relaxed),
            token: caller.clone(),
        }
    }

    /// Fold a pipeline-level `abort` into this request's checkpoint flag.
    fn observe(&self) {
        if self.abort.load(Ordering::Relaxed) != self.generation {
            self.token.cancel();
        }
    }

    fn token(&self) -> &RequestCancel {
        &self.token
    }
}

fn decode_error(error: &crate::VkError) -> LlmError {
    LlmError::Decode(error.to_string())
}

/// A failed step on a cancelled request is reported as `Cancelled`, never
/// as a decode error.
fn step_error(error: &crate::VkError, cancel: &RequestCancel) -> LlmError {
    if cancel.is_cancelled() {
        LlmError::Cancelled
    } else {
        decode_error(error)
    }
}

fn last_row(rows: &[f32], hidden: usize) -> &[f32] {
    &rows[rows.len() - hidden..]
}

fn context_limit(max_tokens: usize) -> Result<u32, LlmError> {
    u32::try_from(max_tokens).map_err(|_| LlmError::Context("context exceeds u32".to_owned()))
}

fn elapsed_ms(started: &Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn chat_messages(messages: &[ChatMessage]) -> Result<Vec<TemplateMessage>, LlmError> {
    messages
        .iter()
        .map(|message| {
            let role = match message.role {
                Role::System => ChatRole::System,
                Role::User => ChatRole::User,
                Role::Assistant => ChatRole::Assistant,
                Role::Tool => {
                    return Err(LlmError::InvalidRequest(
                        "ash-llm does not support role=tool yet".to_owned(),
                    ));
                }
            };
            Ok(TemplateMessage {
                role,
                content: message.content.clone(),
            })
        })
        .collect()
}

/// Per-token piece assembly over a byte-level vocabulary. A token can carry
/// the leading bytes of a codepoint, so an incomplete UTF-8 tail is held
/// back until the codepoint completes, the way llama.cpp's detokenizer
/// concatenates pieces before decoding them. A tail still incomplete when
/// generation ends is dropped.
struct PieceBuffer<'a> {
    tokenizer: &'a Tokenizer,
    pending: Vec<u8>,
}

impl<'a> PieceBuffer<'a> {
    fn new(tokenizer: &'a Tokenizer) -> Self {
        Self {
            tokenizer,
            pending: Vec::new(),
        }
    }

    fn push(&mut self, token: u32) -> Result<String, LlmError> {
        let mut bytes = std::mem::take(&mut self.pending);
        bytes.extend(
            self.tokenizer
                .decode_bytes(&[token])
                .map_err(|error| LlmError::Decode(error.to_string()))?,
        );
        let error = match String::from_utf8(bytes) {
            Ok(text) => return Ok(text),
            Err(error) => error,
        };
        let utf8 = error.utf8_error();
        if utf8.error_len().is_some() {
            return Err(LlmError::Decode(
                "generated pieces are not valid UTF-8".to_owned(),
            ));
        }
        let valid = utf8.valid_up_to();
        let mut bytes = error.into_bytes();
        self.pending = bytes.split_off(valid);
        Ok(String::from_utf8(bytes).expect("validated UTF-8 prefix"))
    }
}

/// A fresh request-local decode state positioned after the prompt.
pub(crate) enum Session {
    Qwen35(Box<Qwen35Session>),
    Qwen4(Box<Qwen4Session>),
    MuseGlimmer(Box<MuseGlimmerSession>),
    Inkling2(Box<Inkling2Session>),
    Nemochonk(Box<NemochonkSession>),
}

impl Session {
    fn prefill(
        runtime: &Runtime,
        device: &Arc<VulkanDevice>,
        tokens: &[u32],
        cancel: &RequestCancel,
        options: AshLlmOptions,
        cache: &Mutex<PrefixCache>,
    ) -> Result<Self, LlmError> {
        if tokens.is_empty() {
            return Err(LlmError::InvalidRequest(
                "prompt tokenized to zero tokens".to_owned(),
            ));
        }
        let identity = prefix_identity(runtime, options);
        let reuse = lock_prefix(cache).take(identity, tokens);
        let session = match &runtime.model {
            RuntimeModel::Qwen35(model) => {
                let cached = reuse.as_ref().and_then(|reuse| match &reuse.state {
                    CachedState::Qwen35(state) => {
                        Some((state.clone(), reuse.prefix, reuse.logits.clone()))
                    }
                    CachedState::Qwen4(_) | CachedState::MuseGlimmer(_) => None,
                });
                Qwen35Session::prefill(model, device, tokens, cancel, options, cached)
                    .map(|session| Self::Qwen35(Box::new(session)))
            }
            RuntimeModel::Qwen4(model) => {
                let cached = reuse.as_ref().and_then(|reuse| match &reuse.state {
                    CachedState::Qwen4(state) => {
                        Some((state.clone(), reuse.prefix, reuse.logits.clone()))
                    }
                    CachedState::Qwen35(_) | CachedState::MuseGlimmer(_) => None,
                });
                Qwen4Session::prefill(model, device, tokens, cancel, options, cached)
                    .map(|session| Self::Qwen4(Box::new(session)))
            }
            RuntimeModel::MuseGlimmer(model) => {
                let cached = reuse.as_ref().and_then(|reuse| match &reuse.state {
                    CachedState::MuseGlimmer(state) => {
                        Some((state.clone(), reuse.prefix, reuse.logits.clone()))
                    }
                    CachedState::Qwen35(_) | CachedState::Qwen4(_) => None,
                });
                MuseGlimmerSession::prefill(model, device, tokens, cancel, cached)
                    .map(|session| Self::MuseGlimmer(Box::new(session)))
            }
            RuntimeModel::Inkling2(model) => Inkling2Session::prefill(model, tokens, cancel)
                .map(|session| Self::Inkling2(Box::new(session))),
            RuntimeModel::Nemochonk(model) => NemochonkSession::prefill(model, tokens, cancel)
                .map(|session| Self::Nemochonk(Box::new(session))),
        }?;
        {
            let mut cache = lock_prefix(cache);
            match &session {
                Self::Qwen35(session) => cache.put(
                    identity,
                    tokens,
                    CachedState::Qwen35(session.state.copy()),
                    session.logits.clone(),
                ),
                Self::Qwen4(session) => cache.put(
                    identity,
                    tokens,
                    CachedState::Qwen4(session.state.copy()),
                    session.logits.clone(),
                ),
                Self::MuseGlimmer(session) => cache.put(
                    identity,
                    tokens,
                    CachedState::MuseGlimmer(session.state.clone()),
                    session.logits.clone(),
                ),
                Self::Inkling2(_) | Self::Nemochonk(_) => {}
            }
        }
        Ok(session)
    }

    fn advance(
        &mut self,
        token: u32,
        runtime: &Runtime,
        cancel: &RequestCancel,
    ) -> Result<(), LlmError> {
        match (self, &runtime.model) {
            (Self::Qwen35(session), RuntimeModel::Qwen35(model)) => {
                session.advance(token, model, cancel)
            }
            (Self::Qwen4(session), RuntimeModel::Qwen4(model)) => {
                session.advance(token, model, cancel)
            }
            (Self::MuseGlimmer(session), RuntimeModel::MuseGlimmer(model)) => {
                session.advance(token, model, cancel)
            }
            (Self::Inkling2(session), RuntimeModel::Inkling2(_)) => session.advance(token, cancel),
            (Self::Nemochonk(session), RuntimeModel::Nemochonk(_)) => {
                session.advance(token, cancel)
            }
            _ => Err(LlmError::Decode(
                "session and model families disagree".to_owned(),
            )),
        }
    }

    fn logits(&self) -> &[f32] {
        match self {
            Self::Qwen35(session) => &session.logits,
            Self::Qwen4(session) => &session.logits,
            Self::MuseGlimmer(session) => &session.logits,
            Self::Inkling2(session) => &session.logits,
            Self::Nemochonk(session) => &session.logits,
        }
    }

    /// Speculative counters: drafted, accepted (`(0, 0)` without MTP).
    fn speculation(&self) -> (u32, u32) {
        match self {
            Self::Qwen35(_) | Self::MuseGlimmer(_) | Self::Inkling2(_) | Self::Nemochonk(_) => {
                (0, 0)
            }
            Self::Qwen4(session) => session.speculation(),
        }
    }
}

/// Qwen3.5 dense reference state with its device-bound decoder primitives.
pub(crate) struct Qwen35Session {
    state: Qwen35DenseState,
    rows: Vec<f32>,
    logits: Vec<f32>,
    matmul: MatMul,
    rms_norm: RmsNorm,
    rope: Rope,
    swiglu: SwiGlu,
    short_conv: ShortConv,
    attention: Option<MaskedAttention>,
    head: PreparedMatMul,
    prepared: ResidentWeights,
}

impl Qwen35Session {
    fn prefill(
        model: &Qwen35Model,
        device: &Arc<VulkanDevice>,
        tokens: &[u32],
        cancel: &RequestCancel,
        options: AshLlmOptions,
        cached: Option<(Qwen35DenseState, usize, Vec<f32>)>,
    ) -> Result<Self, LlmError> {
        let geometry = &model.geometry;
        let weights = &model.weights;
        let matmul = MatMul::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let rms_norm = RmsNorm::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let rope = Rope::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let swiglu = SwiGlu::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let short_conv =
            ShortConv::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let attention = if options.qwen35_gpu_attention {
            Some(MaskedAttention::new(Arc::clone(device)).map_err(|error| decode_error(&error))?)
        } else {
            None
        };
        let prepared = ResidentWeights::prepare(Arc::clone(device), geometry, weights)
            .map_err(|error| decode_error(&error))?;
        let mut ops =
            DecoderOps::device_prepared(&matmul, &rms_norm, &rope, &swiglu, &short_conv, &prepared);
        if let Some(attention) = &attention {
            ops = ops.with_attention(attention);
        }
        let (mut state, cached_logits) = match cached {
            Some((state, prefix, logits)) if state.len() == prefix && prefix <= tokens.len() => {
                (state, Some(logits))
            }
            _ => (
                Qwen35DenseState::new_with_kv_dtype(geometry, weights, options.qwen35_kv_dtype)
                    .map_err(|error| decode_error(&error))?,
                None,
            ),
        };
        let rows = if state.len() < tokens.len() {
            let remaining = &tokens[state.len()..];
            state
                .decode_chunk_device(
                    remaining,
                    &vec![true; remaining.len()],
                    geometry,
                    weights,
                    &ops,
                    cancel,
                )
                .map_err(|error| step_error(&error, cancel))?
        } else {
            Vec::new()
        };
        let head = prepare_logits(geometry, weights, Arc::clone(device))
            .map_err(|error| decode_error(&error))?;
        let logits = match cached_logits {
            Some(logits) if rows.is_empty() => logits,
            _ => project_logits_gpu_prepared(
                last_row(&rows, geometry.hidden),
                geometry,
                weights,
                &matmul,
                &head,
            )
            .map_err(|error| decode_error(&error))?,
        };
        Ok(Self {
            state,
            rows,
            logits,
            matmul,
            rms_norm,
            rope,
            swiglu,
            short_conv,
            attention,
            head,
            prepared,
        })
    }

    fn advance(
        &mut self,
        token: u32,
        model: &Qwen35Model,
        cancel: &RequestCancel,
    ) -> Result<(), LlmError> {
        let geometry = &model.geometry;
        let weights = &model.weights;
        let mut ops = DecoderOps::device_prepared(
            &self.matmul,
            &self.rms_norm,
            &self.rope,
            &self.swiglu,
            &self.short_conv,
            &self.prepared,
        );
        if let Some(attention) = &self.attention {
            ops = ops.with_attention(attention);
        }
        self.rows = self
            .state
            .decode_token_device(token, geometry, weights, &ops, cancel)
            .map_err(|error| step_error(&error, cancel))?;
        self.logits =
            project_logits_gpu_prepared(&self.rows, geometry, weights, &self.matmul, &self.head)
                .map_err(|error| decode_error(&error))?;
        Ok(())
    }
}

/// Qwen4 hybrid state; every dense projection dispatches on `matmul`.
pub(crate) struct Qwen4Session {
    state: Qwen4State,
    rows: Vec<f32>,
    logits: Vec<f32>,
    matmul: MatMul,
    /// MTP draft state; `None` when drafting is off or was abandoned.
    mtp: Option<MtpState>,
    /// Tokens the target holds but the draft block has not consumed yet.
    mtp_pending: Vec<u32>,
    /// Verified tokens already committed to `state`, each with the hidden row
    /// the target produced for it; rows are handed to the sampler in order.
    ahead: VecDeque<(u32, Vec<f32>)>,
    /// Target length before the committed `ahead` prefix (divergence rewind).
    ahead_base: usize,
    /// `ahead` entries already handed to the sampler.
    ahead_done: usize,
    /// Speculative tokens drafted during this request.
    drafted: u32,
    /// Speculative tokens accepted during this request.
    accepted: u32,
}

impl Qwen4Session {
    fn prefill(
        model: &Qwen4Model,
        device: &Arc<VulkanDevice>,
        tokens: &[u32],
        cancel: &RequestCancel,
        options: AshLlmOptions,
        cached: Option<(Qwen4State, usize, Vec<f32>)>,
    ) -> Result<Self, LlmError> {
        let geometry = &model.geometry;
        let weights = &model.weights;
        let matmul = MatMul::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let (mut state, cached_logits) = match cached {
            Some((state, prefix, logits)) if state.len() == prefix && prefix <= tokens.len() => {
                (state, Some(logits))
            }
            _ => (
                Qwen4State::new(geometry, weights).map_err(|error| decode_error(&error))?,
                None,
            ),
        };
        let rows = if state.len() < tokens.len() {
            let remaining = &tokens[state.len()..];
            state
                .decode_chunk_gpu(remaining, geometry, weights, &matmul, cancel)
                .map_err(|error| step_error(&error, cancel))?
        } else {
            Vec::new()
        };
        let logits = match cached_logits {
            Some(logits) if rows.is_empty() => logits,
            _ => qwen4::project_logits_gpu(
                last_row(&rows, geometry.hidden),
                geometry,
                weights,
                &matmul,
            )
            .map_err(|error| decode_error(&error))?,
        };
        let mtp = if options.qwen4_mtp {
            let policy = MtpPolicy {
                n_draft_max: DEFAULT_MTP_DRAFT_MAX,
            };
            match policy.admit(weights) {
                MtpAdmission::Accepted { .. } => {
                    let mut draft =
                        MtpState::new(geometry, weights).map_err(|error| decode_error(&error))?;
                    // The draft state trails the target by one token: it holds
                    // everything before the anchor, which the first draft step
                    // consumes itself.
                    let prefix = &tokens[..tokens.len().saturating_sub(1)];
                    draft
                        .advance_tokens(prefix, geometry, weights, cancel, Some(&matmul))
                        .map_err(|error| step_error(&error, cancel))?;
                    Some(draft)
                }
                MtpAdmission::Refused(reason) => {
                    return Err(LlmError::Unsupported(format!("qwen4 MTP: {reason}")));
                }
            }
        } else {
            None
        };
        Ok(Self {
            state,
            rows,
            logits,
            matmul,
            mtp,
            mtp_pending: Vec::new(),
            ahead: VecDeque::new(),
            ahead_base: 0,
            ahead_done: 0,
            drafted: 0,
            accepted: 0,
        })
    }

    fn advance(
        &mut self,
        token: u32,
        model: &Qwen4Model,
        cancel: &RequestCancel,
    ) -> Result<(), LlmError> {
        let geometry = &model.geometry;
        let weights = &model.weights;
        if self
            .ahead
            .front()
            .is_some_and(|(queued, _)| *queued == token)
        {
            let (_, hidden) = self.ahead.pop_front().expect("front checked above");
            self.ahead_done += 1;
            self.rows = hidden;
            self.logits = qwen4::project_logits_gpu(&self.rows, geometry, weights, &self.matmul)
                .map_err(|error| decode_error(&error))?;
            return Ok(());
        }
        if !self.ahead.is_empty() {
            // The sampler left the verified greedy path: keep the consumed
            // prefix, drop the lookahead and stop drafting for this request.
            self.state
                .rewind(self.ahead_base + self.ahead_done)
                .map_err(|error| decode_error(&error))?;
            self.ahead.clear();
            self.mtp = None;
            self.mtp_pending.clear();
        }
        self.rows = self
            .state
            .decode_token_gpu(token, geometry, weights, &self.matmul, cancel)
            .map_err(|error| step_error(&error, cancel))?;
        self.logits = qwen4::project_logits_gpu(&self.rows, geometry, weights, &self.matmul)
            .map_err(|error| decode_error(&error))?;
        if self.mtp.is_some() {
            self.draft(token, model, cancel)?;
        }
        Ok(())
    }

    /// Speculative counters: drafted, accepted.
    fn speculation(&self) -> (u32, u32) {
        (self.drafted, self.accepted)
    }

    /// Draft and verify an MTP continuation after `anchor` was decoded.
    ///
    /// Accepted tokens are already committed to `state`; their hidden rows
    /// are queued so the sampler sees exactly the rows plain greedy decode
    /// would have produced, one step at a time.
    fn draft(
        &mut self,
        anchor: u32,
        model: &Qwen4Model,
        cancel: &RequestCancel,
    ) -> Result<(), LlmError> {
        let geometry = &model.geometry;
        let weights = &model.weights;
        let policy = MtpPolicy {
            n_draft_max: DEFAULT_MTP_DRAFT_MAX,
        };
        // Verification may probe `n_draft_max` tokens past the anchor; stay
        // inside the context so the request ends through the stop rule, not
        // a decode error.
        if self.state.len().saturating_add(policy.n_draft_max) > geometry.max_tokens {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.mtp_pending);
        let Some(draft) = self.mtp.as_mut() else {
            self.mtp_pending = pending;
            return Ok(());
        };
        for token in pending {
            draft
                .advance_tokens(&[token], geometry, weights, cancel, Some(&self.matmul))
                .map_err(|error| step_error(&error, cancel))?;
        }
        let outcome = qwen4::mtp::draft_and_verify_gpu(
            &mut self.state,
            draft,
            policy,
            &self.rows,
            anchor,
            geometry,
            weights,
            cancel,
            &self.matmul,
        )
        .map_err(|error| step_error(&error, cancel))?;
        self.drafted = self
            .drafted
            .saturating_add(u32::try_from(outcome.drafted.len()).unwrap_or(u32::MAX));
        self.accepted = self
            .accepted
            .saturating_add(u32::try_from(outcome.accepted.len()).unwrap_or(u32::MAX));
        // The draft state now trails the last accepted token (or the anchor
        // when nothing was accepted); it catches up before the next draft.
        self.mtp_pending
            .push(outcome.accepted.last().copied().unwrap_or(anchor));
        if !outcome.accepted.is_empty() {
            self.ahead_base = self.state.len() - outcome.accepted.len();
            self.ahead_done = 0;
            self.ahead
                .extend(outcome.accepted.into_iter().zip(outcome.accepted_hidden));
        }
        Ok(())
    }
}

/// Muse Glimmer dense reference state with its device-bound decoder primitives.
pub(crate) struct MuseGlimmerSession {
    state: muse_glimmer::MuseGlimmerState,
    logits: Vec<f32>,
    matmul: MatMul,
    rms_norm: RmsNorm,
    swiglu: SwiGlu,
}

impl MuseGlimmerSession {
    fn prefill(
        model: &muse_glimmer::MuseGlimmerModel,
        device: &Arc<VulkanDevice>,
        tokens: &[u32],
        cancel: &RequestCancel,
        cached: Option<(muse_glimmer::MuseGlimmerState, usize, Vec<f32>)>,
    ) -> Result<Self, LlmError> {
        let matmul =
            MatMul::new(Arc::clone(device)).map_err(|error| LlmError::Decode(error.to_string()))?;
        let rms_norm = RmsNorm::new(Arc::clone(device))
            .map_err(|error| LlmError::Decode(error.to_string()))?;
        let swiglu =
            SwiGlu::new(Arc::clone(device)).map_err(|error| LlmError::Decode(error.to_string()))?;
        let ops = muse_glimmer::MuseGlimmerOps {
            matmul: &matmul,
            rms_norm: &rms_norm,
            swiglu: &swiglu,
        };
        let (mut state, start, logits) = cached.unwrap_or_else(|| {
            (
                muse_glimmer::MuseGlimmerState::new(&model.geometry),
                0,
                Vec::new(),
            )
        });
        let logits = if start < tokens.len() {
            muse_glimmer::decode_tokens(model, &ops, &mut state, &tokens[start..], cancel)?
        } else {
            logits
        };
        Ok(Self {
            state,
            logits,
            matmul,
            rms_norm,
            swiglu,
        })
    }

    fn advance(
        &mut self,
        token: u32,
        model: &muse_glimmer::MuseGlimmerModel,
        cancel: &RequestCancel,
    ) -> Result<(), LlmError> {
        let ops = muse_glimmer::MuseGlimmerOps {
            matmul: &self.matmul,
            rms_norm: &self.rms_norm,
            swiglu: &self.swiglu,
        };
        self.logits = muse_glimmer::decode_tokens(model, &ops, &mut self.state, &[token], cancel)?;
        Ok(())
    }
}

/// Request-local `inkling2_loop` decode state. Prefix reuse is intentionally
/// disabled: this reference forward has no COW state copy, so every session
/// replays its prompt from token zero.
pub(crate) struct Inkling2Session {
    inner: inkling2::Inkling2Session,
    logits: Vec<f32>,
}

impl Inkling2Session {
    fn prefill(
        model: &Arc<inkling2::Inkling2Model>,
        tokens: &[u32],
        cancel: &RequestCancel,
    ) -> Result<Self, LlmError> {
        let mut inner = inkling2::Inkling2Session::new(Arc::clone(model))?;
        let mut logits = Vec::new();
        for &token in tokens {
            if cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            logits = inner.advance(token)?;
        }
        Ok(Self { inner, logits })
    }

    fn advance(&mut self, token: u32, cancel: &RequestCancel) -> Result<(), LlmError> {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        self.logits = self.inner.advance(token)?;
        Ok(())
    }
}

/// Request-local `nemochonk` decode state. Prefix reuse is disabled: the
/// hyper-connection streams are per-token, and recurrent / KV state has no COW
/// copy, so every session replays its prompt from token zero.
pub(crate) struct NemochonkSession {
    inner: nemochonk::NemochonkSession,
    logits: Vec<f32>,
}

impl NemochonkSession {
    fn prefill(
        model: &Arc<nemochonk::NemochonkModel>,
        tokens: &[u32],
        cancel: &RequestCancel,
    ) -> Result<Self, LlmError> {
        let mut inner = nemochonk::NemochonkSession::new(Arc::clone(model))?;
        let mut logits = Vec::new();
        for &token in tokens {
            if cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            logits = inner.advance(token)?;
        }
        Ok(Self { inner, logits })
    }

    fn advance(&mut self, token: u32, cancel: &RequestCancel) -> Result<(), LlmError> {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        self.logits = self.inner.advance(token)?;
        Ok(())
    }
}
impl AshLlmPipeline {
    /// Load a `qwen35`, `qwen4exp`, `muse-glimmer`, `inkling2_loop` or `nemochonk` GGUF bundle and bind the
    /// execution device.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] for an unknown `general.architecture` or any loader
    /// rejection (see [`qwen35::loader::load`], [`qwen4::loader::load`],
    /// [`muse_glimmer::load`], [`inkling2::Inkling2Model::load`] and
    /// [`nemochonk::NemochonkModel::load`]).
    pub fn load(path: &Path, device: Arc<VulkanDevice>) -> Result<Self, LlmError> {
        let map = GgufMap::read(path)
            .map_err(|error| LlmError::Load(format!("ash-llm {}: {error}", path.display())))?;
        let architecture = map.architecture().to_owned();
        let (model, tokenizer) = match architecture.as_str() {
            loader::ARCHITECTURE => {
                let (model, tokenizer) = loader::load(path)?;
                (RuntimeModel::Qwen35(Box::new(model)), tokenizer)
            }
            qwen4::ARCHITECTURE => {
                let model = qwen4::loader::load(path)?;
                let tokenizer = qwen4::loader::read_tokenizer(&map, path)?;
                (RuntimeModel::Qwen4(Box::new(model)), tokenizer)
            }
            muse_glimmer::ARCHITECTURE | muse_glimmer::CANONICAL_ARCHITECTURE => {
                let (model, tokenizer) = muse_glimmer::load(path, &device)?;
                (RuntimeModel::MuseGlimmer(Box::new(model)), tokenizer)
            }
            inkling2::ARCHITECTURE => {
                let placement = inkling2::Placement::from_env()?;
                let model = Arc::new(inkling2::Inkling2Model::load(
                    path,
                    &map,
                    Arc::clone(&device),
                    placement,
                )?);
                let tokenizer = Qwen35Tokenizer {
                    tokenizer: model.tokenizer.tokenizer.clone(),
                    eos: model.tokenizer.eos.clone(),
                };
                (RuntimeModel::Inkling2(model), tokenizer)
            }
            nemochonk::ARCHITECTURE => {
                let placement = nemochonk::Placement::from_env()?;
                let model = Arc::new(nemochonk::NemochonkModel::load(
                    path,
                    &map,
                    Arc::clone(&device),
                    placement,
                )?);
                let tokenizer = Qwen35Tokenizer {
                    tokenizer: model.tokenizer.tokenizer.clone(),
                    eos: model.tokenizer.eos.clone(),
                };
                (RuntimeModel::Nemochonk(model), tokenizer)
            }
            other => {
                return Err(LlmError::Load(format!(
                    "ash-llm {}: architecture '{other}' is not '{}', '{}', '{}', '{}' or '{}'",
                    path.display(),
                    loader::ARCHITECTURE,
                    qwen4::ARCHITECTURE,
                    muse_glimmer::ARCHITECTURE,
                    inkling2::ARCHITECTURE,
                    nemochonk::ARCHITECTURE
                )));
            }
        };
        Ok(Self {
            device,
            runtime: Arc::new(Runtime { model, tokenizer }),
            abort: Arc::new(AtomicU64::new(0)),
            options: AshLlmOptions::default(),
            prefix: Mutex::new(PrefixCache::default()),
        })
    }

    /// Load a `qwen4exp` GGUF bundle with layer-at-a-time residency: only the
    /// tensor tables, the shared tensors and one block at a time are in memory.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] for a foreign architecture or any loader rejection
    /// (see [`qwen4::loader::load_lazy`]).
    pub fn load_lazy(path: &Path, device: Arc<VulkanDevice>) -> Result<Self, LlmError> {
        Self::load_lazy_with_options(path, device, qwen4::loader::Qwen4LoadOptions::default())
    }

    /// Load a `qwen4exp` GGUF bundle with layer-at-a-time residency and
    /// explicit Qwen4 load options (for example host-expert cache budget).
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] for a foreign architecture or any loader rejection
    /// (see [`qwen4::loader::load_lazy_with_options`]).
    pub fn load_lazy_with_options(
        path: &Path,
        device: Arc<VulkanDevice>,
        options: qwen4::loader::Qwen4LoadOptions,
    ) -> Result<Self, LlmError> {
        let map = GgufMap::read(path)
            .map_err(|error| LlmError::Load(format!("ash-llm {}: {error}", path.display())))?;
        if map.architecture() != qwen4::ARCHITECTURE {
            return Err(LlmError::Load(format!(
                "ash-llm {}: architecture '{}' is not '{}'",
                path.display(),
                map.architecture(),
                qwen4::ARCHITECTURE
            )));
        }
        let model = qwen4::loader::load_lazy_with_options(path, options)?;
        let tokenizer = qwen4::loader::read_tokenizer(&map, path)?;
        Ok(Self {
            device,
            runtime: Arc::new(Runtime {
                model: RuntimeModel::Qwen4(Box::new(model)),
                tokenizer,
            }),
            abort: Arc::new(AtomicU64::new(0)),
            // Asking the loader for the draft sidecar is asking to use it.
            options: AshLlmOptions {
                qwen4_mtp: options.mtp,
                ..AshLlmOptions::default()
            },
            prefix: Mutex::new(PrefixCache::default()),
        })
    }

    /// Build a Vulkan device using [`VulkanDevice::headless_from_env`], honoring
    /// `HONKBOX_ASH_DEVICE_POLICY` (default: `Auto`), and log a capability
    /// snapshot so CPU-ICD runs are provable.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] when Vulkan device initialization fails.
    pub fn device_from_env() -> Result<Arc<VulkanDevice>, LlmError> {
        let device = VulkanDevice::headless_from_env().map_err(|error| {
            LlmError::Load(format!("ash-llm: vulkan device init failed: {error}"))
        })?;
        let snap = device.snapshot();
        eprintln!(
            "ash-llm: selected vulkan device name={} type={:?} vendor_id={} device_id={} api_version={} vram_bytes={} compute_queue_family={:?} subgroup_size={} max_storage_buffer_range={} storage_8_bit={} storage_16_bit={} shader_float16={} shader_int8={}",
            snap.name,
            snap.device_type,
            snap.vendor_id,
            snap.device_id,
            snap.api_version,
            snap.vram_bytes,
            snap.compute_queue_family,
            snap.subgroup_size,
            snap.max_storage_buffer_range,
            snap.features.storage_8_bit,
            snap.features.storage_16_bit,
            snap.features.shader_float16,
            snap.features.shader_int8,
        );
        Ok(Arc::new(device))
    }

    /// Load a model, creating the Vulkan device from `HONKBOX_ASH_DEVICE_POLICY`.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] when device init or model loading fails.
    pub fn load_from_env(path: &Path) -> Result<Self, LlmError> {
        let device = Self::device_from_env()?;
        Self::load(path, device)
    }

    /// Load a `qwen4exp` model with layer-at-a-time residency, creating the
    /// Vulkan device from `HONKBOX_ASH_DEVICE_POLICY`.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] when device init or model loading fails.
    pub fn load_lazy_from_env(
        path: &Path,
        options: qwen4::loader::Qwen4LoadOptions,
    ) -> Result<Self, LlmError> {
        let device = Self::device_from_env()?;
        Self::load_lazy_with_options(path, device, options)
    }

    /// Override session-construction options (default: F32 Qwen3.5 KV cache).
    #[must_use]
    pub fn with_options(mut self, options: AshLlmOptions) -> Self {
        self.options = options;
        self
    }

    /// Bound the one cached prompt prefix by `budget_bytes` (the
    /// operator's `[models] vram_budget_bytes`). `0` keeps the cache off:
    /// every request prefills from scratch. Setting it drops any cached
    /// prefix.
    #[must_use]
    pub fn with_prefix_cache_budget(mut self, budget_bytes: u64) -> Self {
        let cache = self
            .prefix
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.budget_bytes = budget_bytes;
        cache.entry = None;
        cache.stats.bytes_resident = 0;
        self
    }

    /// Cumulative prefix-reuse counters since load or the last
    /// [`Self::clear_prefix_cache`].
    #[must_use]
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        lock_prefix(&self.prefix).stats
    }

    /// Drop the cached prefix and reset its counters.
    pub fn clear_prefix_cache(&self) {
        let mut cache = lock_prefix(&self.prefix);
        cache.entry = None;
        cache.stats = PrefixCacheStats::default();
    }

    /// The device this seam is bound to.
    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }

    /// Vocabulary size of the loaded model.
    pub fn vocab(&self) -> usize {
        self.runtime.vocab()
    }

    /// Test seam: prefill `tokens` and return the request-local session.
    #[cfg(test)]
    pub(crate) fn prefill_tokens(&self, tokens: &[u32]) -> Result<Session, LlmError> {
        Session::prefill(
            &self.runtime,
            &self.device,
            tokens,
            &RequestCancel::new(),
            self.options,
            &self.prefix,
        )
    }

    /// Test seam: one decode step on `session`.
    #[cfg(test)]
    pub(crate) fn advance_token(&self, session: &mut Session, token: u32) -> Result<(), LlmError> {
        session.advance(token, &self.runtime, &RequestCancel::new())
    }

    /// Test seam: logits after the last prefill/advance step.
    #[cfg(test)]
    pub(crate) fn session_logits(session: &Session) -> &[f32] {
        session.logits()
    }

    fn run(
        &self,
        req: &ChatRequest,
        sink: Option<&mut dyn FnMut(&str)>,
        cancel: &RequestCancel,
    ) -> Result<ChatResponse, LlmError> {
        let started = Instant::now();
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        validate_request(req)?;
        let runtime = &self.runtime;
        let max_tokens = runtime.max_tokens();
        let tokenizer = &runtime.tokenizer.tokenizer;
        let messages = chat_messages(&req.messages)?;
        let prompt = match &runtime.model {
            RuntimeModel::Inkling2(model) => {
                let text = model.tokenizer.render(&req.messages, max_tokens)?;
                tokenizer
                    .encode(&text, max_tokens)
                    .map_err(|error| LlmError::Tokenizer(error.to_string()))?
            }
            RuntimeModel::Nemochonk(model) => crate::tokenizer::Encoded {
                ids: model.tokenizer.encode_chat(&req.messages, max_tokens)?,
                spans: Vec::new(),
            },
            _ => tokenizer
                .apply_chat_template(&messages, max_tokens)
                .map_err(|error| LlmError::ChatTemplate(error.to_string()))?,
        };
        if prompt.ids.is_empty() {
            return Err(LlmError::InvalidRequest(
                "prompt tokenized to zero tokens".to_owned(),
            ));
        }
        if prompt.ids.len() >= max_tokens {
            return Err(LlmError::Context(format!(
                "prompt ({} tokens) fills the context ({})",
                prompt.ids.len(),
                max_tokens
            )));
        }
        let prompt_tokens = u32::try_from(prompt.ids.len())
            .map_err(|_| LlmError::Context("prompt token count exceeds u32".to_owned()))?;
        let mut sampler = TokenSampler::from_request(req)?;
        let run_cancel = RunCancel::new(&self.abort, cancel);
        // MTP verifies the target greedily: only greedy sampling can consume
        // its verified prefix, so it stays off for stochastic requests.
        let mut options = self.options;
        options.qwen4_mtp &= sampler.is_greedy();

        let prefill_start = Instant::now();
        let mut session = Session::prefill(
            runtime,
            &self.device,
            &prompt.ids,
            run_cancel.token(),
            options,
            &self.prefix,
        )?;
        let prefill_ms = elapsed_ms(&prefill_start);
        let pending = Cell::new(None);
        let mut next_logits = |_step: u32| -> Result<Vec<f32>, LlmError> {
            run_cancel.observe();
            if let Some(token) = pending.take() {
                session.advance(token, runtime, run_cancel.token())?;
            }
            Ok(session.logits().to_vec())
        };
        // The sampled token feeds the next step decode, not this step piece.
        let rules = StopRules {
            context_limit: context_limit(max_tokens)?,
            eos: &runtime.tokenizer.eos,
        };
        let mut pieces = PieceBuffer::new(tokenizer);
        let mut decode_then_hold = |token: u32| -> Result<String, LlmError> {
            pending.set(Some(token));
            pieces.push(token)
        };
        let decode_start = Instant::now();
        let generated = sampler.generate(
            prompt_tokens,
            rules,
            run_cancel.token(),
            &mut next_logits,
            &mut decode_then_hold,
            sink,
        )?;
        let decode_ms = elapsed_ms(&decode_start);
        let (drafted, accepted) = session.speculation();
        let millis = elapsed_ms(&started).max(prefill_ms.saturating_add(decode_ms));
        Ok(ChatResponse {
            backend_id: self.backend_id().to_owned(),
            text: generated.text,
            tokens: generated.tokens,
            prompt_tokens,
            tool_calls: Vec::new(),
            millis,
            prefill_ms,
            decode_ms,
            sampler_ms: 0,
            projector_ms: None,
            drafted,
            accepted,
        })
    }
}

impl LlmPipeline for AshLlmPipeline {
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, LlmError> {
        self.run(req, None, &RequestCancel::new())
    }

    fn complete_stream(
        &self,
        req: &ChatRequest,
        sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        self.run(req, Some(sink), &RequestCancel::new())
    }

    fn complete_stream_cancellable(
        &self,
        req: &ChatRequest,
        sink: &mut dyn FnMut(&str),
        cancel: &RequestCancel,
    ) -> Result<ChatResponse, LlmError> {
        self.run(req, Some(sink), cancel)
    }

    fn abort(&self) {
        self.abort.fetch_add(1, Ordering::Relaxed);
    }

    fn logits_topk(
        &self,
        prompt: &str,
        top_k: usize,
        max_tokens: u32,
    ) -> Result<LogitsDump, LlmError> {
        if top_k == 0 {
            return Err(LlmError::InvalidRequest(
                "top_k must be at least 1".to_owned(),
            ));
        }
        let runtime = &self.runtime;
        let context = runtime.max_tokens();
        let encoded = runtime
            .tokenizer
            .tokenizer
            .encode(prompt, context)
            .map_err(|error| LlmError::Tokenizer(error.to_string()))?;
        if encoded.ids.is_empty() {
            return Err(LlmError::InvalidRequest(
                "prompt tokenized to zero tokens".to_owned(),
            ));
        }
        let prompt_tokens = u32::try_from(encoded.ids.len())
            .map_err(|_| LlmError::Context("prompt token count exceeds u32".to_owned()))?;
        if encoded.ids.len() >= context {
            return Err(LlmError::Context(format!(
                "prompt ({} tokens) fills the context ({})",
                encoded.ids.len(),
                context
            )));
        }
        let run_cancel = RunCancel::new(&self.abort, &RequestCancel::new());
        let mut session = Session::prefill(
            runtime,
            &self.device,
            &encoded.ids,
            run_cancel.token(),
            self.options,
            &self.prefix,
        )?;
        let n_vocab = u32::try_from(self.vocab())
            .map_err(|_| LlmError::Decode("vocabulary exceeds u32".to_owned()))?;
        let mut steps = Vec::new();
        for _ in 0..max_tokens {
            run_cancel.observe();
            let mut ranked: Vec<(u32, f32)> = session
                .logits()
                .iter()
                .enumerate()
                .map(|(id, &logit)| (u32::try_from(id).unwrap_or(u32::MAX), logit))
                .collect();
            ranked.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
            ranked.truncate(top_k);
            let sampled = ranked[0].0;
            if runtime.tokenizer.eos.contains(&sampled) {
                break;
            }
            steps.push(LogitsStep {
                top_k: ranked,
                sampled,
            });
            session.advance(sampled, runtime, run_cancel.token())?;
        }
        Ok(LogitsDump {
            prompt_tokens,
            n_vocab,
            steps,
            backend_id: self.backend_id().to_owned(),
        })
    }

    fn backend_id(&self) -> &'static str {
        "ash-llm"
    }
}

// Pin the worker-seam thread-safety contract so it cannot regress as fields
// grow (same posture as the STT/TTS seams in `stubs.rs`).
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AshLlmPipeline>();
};

// Unit-level pipeline contracts live in `tests/ash_llm_pipeline.rs` over a
// generated synthetic GGUF bundle.

#[cfg(test)]
mod tests {
    use super::{
        ASH_LLM_ARCHES, AshLlmOptions, CachedState, PrefixCache, PrefixEntry, PrefixIdentity,
        Qwen4Session, muse_glimmer,
    };
    use crate::llm::qwen4::{self, Qwen4State, loader::Qwen4Model};
    use crate::llm::qwen35::Qwen35KvDtype;
    use honkbox_llm_worker::{LlmError, RequestCancel};

    #[test]
    fn ash_llm_arches_match_the_dispatch_loaders() {
        assert_eq!(
            ASH_LLM_ARCHES,
            &[
                crate::llm::qwen35::loader::ARCHITECTURE,
                qwen4::ARCHITECTURE,
                muse_glimmer::ARCHITECTURE,
                muse_glimmer::CANONICAL_ARCHITECTURE,
                crate::llm::inkling2::ARCHITECTURE,
                crate::llm::nemochonk::ARCHITECTURE,
            ]
        );
    }

    #[test]
    fn ash_llm_options_default_qwen35_kv_dtype_is_f32() {
        let options = AshLlmOptions::default();
        assert_eq!(options.qwen35_kv_dtype, Qwen35KvDtype::F32);
        assert!(!options.qwen35_gpu_attention);
        assert!(!options.qwen4_mtp);
    }

    #[test]
    fn ash_llm_options_accepts_non_default_qwen35_kv_dtype() {
        let options = AshLlmOptions {
            qwen35_kv_dtype: Qwen35KvDtype::Q8_0,
            ..AshLlmOptions::default()
        };
        assert_eq!(options.qwen35_kv_dtype, Qwen35KvDtype::Q8_0);
    }

    #[test]
    fn qwen4_mtp_session_draft_on_matches_draft_off() {
        let Some(device) = qwen4::tests::device() else {
            return;
        };
        let geometry = qwen4::tests::geometry();
        let model = Qwen4Model {
            geometry,
            weights: qwen4::mtp::tests::mtp_model(&geometry),
        };
        let cancel = RequestCancel::new();
        let prompt = [1_u32, 2];
        let run = |options: AshLlmOptions| -> (Vec<u32>, u32) {
            let mut session =
                Qwen4Session::prefill(&model, &device, &prompt, &cancel, options, None)
                    .expect("prefill");
            let mut tokens = Vec::new();
            for _ in 0..6 {
                let logits = &session.logits;
                let mut best = 0;
                for (index, &value) in logits.iter().enumerate() {
                    if value > logits[best] {
                        best = index;
                    }
                }
                let token = u32::try_from(best).expect("token id");
                tokens.push(token);
                session.advance(token, &model, &cancel).expect("advance");
            }
            (tokens, session.speculation().0)
        };
        let (plain, plain_drafted) = run(AshLlmOptions::default());
        let (drafted, drafted_count) = run(AshLlmOptions {
            qwen4_mtp: true,
            ..AshLlmOptions::default()
        });
        assert_eq!(plain_drafted, 0);
        assert!(drafted_count > 0, "MTP must actually draft on this prompt");
        assert_eq!(
            drafted, plain,
            "draft-on greedy decode must equal draft-off"
        );
    }

    #[test]
    fn qwen4_mtp_session_refuses_without_the_draft_sidecar() {
        let Some(device) = qwen4::tests::device() else {
            return;
        };
        let geometry = qwen4::tests::geometry();
        let model = Qwen4Model {
            geometry,
            weights: qwen4::tests::dense_weights(&geometry),
        };
        let options = AshLlmOptions {
            qwen4_mtp: true,
            ..AshLlmOptions::default()
        };
        let Err(error) = Qwen4Session::prefill(
            &model,
            &device,
            &[1, 2],
            &RequestCancel::new(),
            options,
            None,
        ) else {
            panic!("a sidecar-less checkpoint must be refused")
        };
        assert!(
            matches!(&error, LlmError::Unsupported(reason) if reason.contains("MTP draft sidecar missing")),
            "{error}"
        );
    }

    #[test]
    fn prefix_cache_matches_only_an_exact_prefix() {
        let geometry = qwen4::tests::geometry();
        let weights = qwen4::tests::dense_weights(&geometry);
        let cancel = RequestCancel::new();
        let mut state = Qwen4State::new(&geometry, &weights).expect("state");
        for token in [1_u32, 2, 3] {
            state
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode");
        }
        let identity = PrefixIdentity(7);
        let mut cache = PrefixCache {
            budget_bytes: 256 * 1024 * 1024,
            ..PrefixCache::default()
        };
        cache.put(
            identity,
            &[1, 2, 3],
            CachedState::Qwen4(state),
            vec![0.5, -0.5],
        );
        let exact = cache.take(identity, &[1, 2, 3]).expect("exact prefix");
        assert_eq!(exact.prefix, 3);
        assert_eq!(exact.logits, vec![0.5, -0.5]);
        let extended = cache
            .take(identity, &[1, 2, 3, 4])
            .expect("extended prefix");
        assert_eq!(extended.prefix, 3);
        assert!(
            cache.take(identity, &[1, 2, 9]).is_none(),
            "diverging prefix"
        );
        assert!(
            cache.take(PrefixIdentity(8), &[1, 2, 3]).is_none(),
            "another identity"
        );
        let cache_stats = cache.stats;
        assert_eq!(cache_stats.hits, 2);
        assert_eq!(cache_stats.misses, 2);
        assert_eq!(cache_stats.reused_tokens, 6);
        assert!(cache_stats.reused_bytes > 0);
    }

    #[test]
    fn prefix_cache_reuse_is_copy_on_write() {
        let geometry = qwen4::tests::geometry();
        let weights = qwen4::tests::dense_weights(&geometry);
        let cancel = RequestCancel::new();
        let mut state = Qwen4State::new(&geometry, &weights).expect("state");
        for token in [1_u32, 2] {
            state
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode");
        }
        let identity = PrefixIdentity(1);
        let mut cache = PrefixCache {
            budget_bytes: 256 * 1024 * 1024,
            ..PrefixCache::default()
        };
        cache.put(identity, &[1, 2], CachedState::Qwen4(state), vec![1.0]);
        let reuse = cache.take(identity, &[1, 2]).expect("hit");
        let CachedState::Qwen4(mut session) = reuse.state else {
            panic!("qwen4 entry");
        };
        session
            .decode_token(3, &geometry, &weights, &cancel)
            .expect("decode");
        assert_eq!(session.len(), 3);
        let again = cache.take(identity, &[1, 2]).expect("entry intact");
        let CachedState::Qwen4(cached) = again.state else {
            panic!("qwen4 entry");
        };
        assert_eq!(cached.len(), 2, "mutating a reuse leaves the entry intact");
        assert_eq!(again.logits, vec![1.0]);
    }

    #[test]
    fn prefix_reuse_matches_fresh_prefill() {
        let geometry = qwen4::tests::geometry();
        let weights = qwen4::tests::dense_weights(&geometry);
        let cancel = RequestCancel::new();
        let prompt = [1_u32, 2, 3, 4];
        let split = 2_usize;
        let mut fresh = Qwen4State::new(&geometry, &weights).expect("state");
        let mut expected = Vec::new();
        for &token in &prompt {
            expected = fresh
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode");
        }
        let mut prefix = Qwen4State::new(&geometry, &weights).expect("state");
        for &token in &prompt[..split] {
            prefix
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode");
        }
        let identity = PrefixIdentity(2);
        let mut cache = PrefixCache {
            budget_bytes: 256 * 1024 * 1024,
            ..PrefixCache::default()
        };
        cache.put(
            identity,
            &prompt[..split],
            CachedState::Qwen4(prefix),
            Vec::new(),
        );
        let reuse = cache.take(identity, &prompt).expect("prefix hit");
        assert_eq!(reuse.prefix, split);
        let CachedState::Qwen4(mut state) = reuse.state else {
            panic!("qwen4 entry");
        };
        let mut reused = Vec::new();
        for &token in &prompt[split..] {
            reused = state
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode");
        }
        assert_eq!(expected, reused, "reuse reproduces the fresh hidden row");
        let fresh_logits = qwen4::project_logits(&expected, &geometry, &weights).expect("logits");
        let reused_logits = qwen4::project_logits(&reused, &geometry, &weights).expect("logits");
        assert_eq!(fresh_logits, reused_logits);
    }

    #[test]
    fn prefix_cache_never_serves_a_state_that_does_not_cover_its_tokens() {
        let geometry = qwen4::tests::geometry();
        let weights = qwen4::tests::dense_weights(&geometry);
        let cancel = RequestCancel::new();
        let mut state = Qwen4State::new(&geometry, &weights).expect("state");
        state
            .decode_token(1, &geometry, &weights, &cancel)
            .expect("decode");
        let bytes = state.bytes().expect("bytes");
        let identity = PrefixIdentity(11);
        let mut cache = PrefixCache {
            budget_bytes: 256 * 1024 * 1024,
            ..PrefixCache::default()
        };
        cache.entry = Some(PrefixEntry {
            identity,
            tokens: vec![1, 2],
            state: CachedState::Qwen4(state),
            logits: vec![0.5],
            bytes,
        });
        assert!(
            cache.take(identity, &[1, 2]).is_none(),
            "a state shorter than its token list is a miss, never a wrong-state hit"
        );
        assert_eq!(cache.stats.hits, 0);
        assert_eq!(cache.stats.misses, 1);
    }

    #[test]
    fn prefix_cache_budget_evicts_and_counts() {
        let geometry = qwen4::tests::geometry();
        let weights = qwen4::tests::dense_weights(&geometry);
        let cancel = RequestCancel::new();
        let state = |tokens: &[u32]| {
            let mut state = Qwen4State::new(&geometry, &weights).expect("state");
            for &token in tokens {
                state
                    .decode_token(token, &geometry, &weights, &cancel)
                    .expect("decode");
            }
            state
        };
        let identity = PrefixIdentity(3);
        let small = state(&[1, 2]);
        let small_bytes = small.bytes().expect("bytes");
        let mut cache = PrefixCache {
            budget_bytes: small_bytes,
            ..PrefixCache::default()
        };
        cache.put(identity, &[1, 2], CachedState::Qwen4(small), vec![0.0]);
        assert_eq!(cache.stats.stores, 1);
        assert_eq!(cache.stats.evictions, 0);
        assert_eq!(cache.stats.bytes_resident, small_bytes);
        assert_eq!(cache.stats.bytes_high_water, small_bytes);
        assert_eq!(
            cache.take(identity, &[1, 2]).map(|reuse| reuse.prefix),
            Some(2)
        );

        // Shrink the budget, then store something that cannot fit: the held
        // entry is evicted, the gauges stay honest, the high-water mark holds.
        cache.budget_bytes = 1;
        cache.put(
            identity,
            &[1, 2, 3],
            CachedState::Qwen4(state(&[1, 2, 3])),
            Vec::new(),
        );
        assert!(cache.entry.is_none());
        assert_eq!(cache.stats.stores, 1);
        assert_eq!(cache.stats.evictions, 1);
        assert_eq!(cache.stats.bytes_resident, 0);
        assert_eq!(cache.stats.bytes_high_water, small_bytes);
        assert_eq!(cache.stats.hits, 1);
        assert_eq!(cache.stats.misses, 0);

        // A store that fits again raises the gauge and the high-water mark.
        cache.budget_bytes = u64::MAX;
        let large = state(&[1, 2, 3, 4]);
        let large_bytes = large.bytes().expect("bytes");
        assert!(large_bytes > small_bytes);
        cache.put(
            identity,
            &[1, 2, 3, 4],
            CachedState::Qwen4(large),
            vec![0.0],
        );
        assert_eq!(cache.stats.stores, 2);
        assert_eq!(cache.stats.evictions, 1);
        assert_eq!(cache.stats.bytes_resident, large_bytes);
        assert_eq!(cache.stats.bytes_high_water, large_bytes);

        // An over-budget store into an empty slot evicts nothing.
        let mut empty = PrefixCache {
            budget_bytes: 0,
            ..PrefixCache::default()
        };
        empty.put(identity, &[4], CachedState::Qwen4(state(&[4])), Vec::new());
        assert_eq!(empty.stats.stores, 0);
        assert_eq!(empty.stats.evictions, 0);
        assert_eq!(empty.stats.bytes_resident, 0);
        assert_eq!(empty.stats.bytes_high_water, 0);
    }

    #[test]
    fn prefix_reuse_then_rewind_matches_fresh_prefill() {
        let geometry = qwen4::tests::geometry();
        let weights = qwen4::tests::dense_weights(&geometry);
        let cancel = RequestCancel::new();
        let prompt = [1_u32, 2, 3, 4];
        let split = 2_usize;
        let target = 3_usize;

        let mut fresh = Qwen4State::new(&geometry, &weights).expect("state");
        for &token in &prompt {
            fresh
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode");
        }
        fresh.rewind(target).expect("fresh rewind");
        let fresh_row = fresh
            .decode_token(prompt[target], &geometry, &weights, &cancel)
            .expect("decode");

        let mut prefix = Qwen4State::new(&geometry, &weights).expect("state");
        for &token in &prompt[..split] {
            prefix
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode");
        }
        let identity = PrefixIdentity(4);
        let mut cache = PrefixCache {
            budget_bytes: 256 * 1024 * 1024,
            ..PrefixCache::default()
        };
        cache.put(
            identity,
            &prompt[..split],
            CachedState::Qwen4(prefix),
            Vec::new(),
        );
        let reuse = cache.take(identity, &prompt).expect("prefix hit");
        let CachedState::Qwen4(mut reused) = reuse.state else {
            panic!("qwen4 entry");
        };
        for &token in &prompt[split..] {
            reused
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("decode");
        }
        reused.rewind(target).expect("reused rewind");
        assert_eq!(reused.len(), target);
        let reused_row = reused
            .decode_token(prompt[target], &geometry, &weights, &cancel)
            .expect("decode");
        assert_eq!(
            fresh_row, reused_row,
            "rewind after prefix reuse is bit-exact with a fresh prefill"
        );
    }
}

pub mod inkling2;
