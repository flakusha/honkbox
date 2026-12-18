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
//! gating, residual math and sampling stay on the host. The GPU path fails
//! loudly instead of falling back to CPU when a dispatch errors.
//!
//! Cancellation: every request runs on its own [`RequestCancel`] checkpointed
//! before each prefill/decode step and around every sink call, so a cancelled
//! stream returns [`LlmError::Cancelled`] and never a partial reply as `Ok`.
//! [`LlmPipeline::abort`] bumps a generation counter that the next checkpoint
//! of every in-flight request on this pipeline observes.

use crate::checkpoint::GgufMap;
use crate::decoder_ops_gpu::{RmsNorm, Rope, ShortConv, SwiGlu};
use crate::device::VulkanDevice;
use crate::llm::qwen4::Qwen4State;
use crate::llm::qwen4::loader::Qwen4Model;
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
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub mod qwen35;
pub mod qwen4;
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
    Qwen35(Qwen35Model),
    Qwen4(Box<Qwen4Model>),
}

impl Runtime {
    fn max_tokens(&self) -> usize {
        match &self.model {
            RuntimeModel::Qwen35(model) => model.geometry.max_tokens,
            RuntimeModel::Qwen4(model) => model.geometry.max_tokens,
        }
    }

    fn vocab(&self) -> usize {
        match &self.model {
            RuntimeModel::Qwen35(model) => model.weights.embedding.len() / model.geometry.hidden,
            RuntimeModel::Qwen4(model) => model.weights.embedding.len() / model.geometry.hidden,
        }
    }
}

/// Direct-Vulkan chat pipeline (backend id `ash-llm`).
#[derive(Debug)]
pub struct AshLlmPipeline {
    device: Arc<VulkanDevice>,
    runtime: Arc<Runtime>,
    abort: Arc<AtomicU64>,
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
}

impl Session {
    fn prefill(
        runtime: &Runtime,
        device: &Arc<VulkanDevice>,
        tokens: &[u32],
        cancel: &RequestCancel,
    ) -> Result<Self, LlmError> {
        match &runtime.model {
            RuntimeModel::Qwen35(model) => Qwen35Session::prefill(model, device, tokens, cancel)
                .map(|session| Self::Qwen35(Box::new(session))),
            RuntimeModel::Qwen4(model) => Qwen4Session::prefill(model, device, tokens, cancel)
                .map(|session| Self::Qwen4(Box::new(session))),
        }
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
            _ => Err(LlmError::Decode(
                "session and model families disagree".to_owned(),
            )),
        }
    }

    fn logits(&self) -> &[f32] {
        match self {
            Self::Qwen35(session) => &session.logits,
            Self::Qwen4(session) => &session.logits,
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
    head: PreparedMatMul,
    prepared: ResidentWeights,
}

impl Qwen35Session {
    fn prefill(
        model: &Qwen35Model,
        device: &Arc<VulkanDevice>,
        tokens: &[u32],
        cancel: &RequestCancel,
    ) -> Result<Self, LlmError> {
        let geometry = &model.geometry;
        let weights = &model.weights;
        let mut state =
            Qwen35DenseState::new(geometry, weights).map_err(|error| decode_error(&error))?;
        let matmul = MatMul::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let rms_norm = RmsNorm::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let rope = Rope::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let swiglu = SwiGlu::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let short_conv =
            ShortConv::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let prepared = ResidentWeights::prepare(Arc::clone(device), geometry, weights)
            .map_err(|error| decode_error(&error))?;
        let ops =
            DecoderOps::device_prepared(&matmul, &rms_norm, &rope, &swiglu, &short_conv, &prepared);
        let rows = state
            .decode_chunk_device(
                tokens,
                &vec![true; tokens.len()],
                geometry,
                weights,
                &ops,
                cancel,
            )
            .map_err(|error| step_error(&error, cancel))?;
        let head = prepare_logits(geometry, weights, Arc::clone(device))
            .map_err(|error| decode_error(&error))?;
        let logits = project_logits_gpu_prepared(
            last_row(&rows, geometry.hidden),
            geometry,
            weights,
            &matmul,
            &head,
        )
        .map_err(|error| decode_error(&error))?;
        Ok(Self {
            state,
            rows,
            logits,
            matmul,
            rms_norm,
            rope,
            swiglu,
            short_conv,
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
        let ops = DecoderOps::device_prepared(
            &self.matmul,
            &self.rms_norm,
            &self.rope,
            &self.swiglu,
            &self.short_conv,
            &self.prepared,
        );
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
}

impl Qwen4Session {
    fn prefill(
        model: &Qwen4Model,
        device: &Arc<VulkanDevice>,
        tokens: &[u32],
        cancel: &RequestCancel,
    ) -> Result<Self, LlmError> {
        let geometry = &model.geometry;
        let weights = &model.weights;
        let mut state = Qwen4State::new(geometry, weights).map_err(|error| decode_error(&error))?;
        let matmul = MatMul::new(Arc::clone(device)).map_err(|error| decode_error(&error))?;
        let rows = state
            .decode_chunk_gpu(tokens, geometry, weights, &matmul, cancel)
            .map_err(|error| step_error(&error, cancel))?;
        let logits =
            qwen4::project_logits_gpu(last_row(&rows, geometry.hidden), geometry, weights, &matmul)
                .map_err(|error| decode_error(&error))?;
        Ok(Self {
            state,
            rows,
            logits,
            matmul,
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
        self.rows = self
            .state
            .decode_token_gpu(token, geometry, weights, &self.matmul, cancel)
            .map_err(|error| step_error(&error, cancel))?;
        self.logits = qwen4::project_logits_gpu(&self.rows, geometry, weights, &self.matmul)
            .map_err(|error| decode_error(&error))?;
        Ok(())
    }
}

impl AshLlmPipeline {
    /// Load a `qwen35` or `qwen4exp` GGUF bundle and bind the execution device.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] for an unknown `general.architecture` or any loader
    /// rejection (see [`qwen35::loader::load`] and [`qwen4::loader::load`]).
    pub fn load(path: &Path, device: Arc<VulkanDevice>) -> Result<Self, LlmError> {
        let map = GgufMap::read(path)
            .map_err(|error| LlmError::Load(format!("ash-llm {}: {error}", path.display())))?;
        let architecture = map.architecture().to_owned();
        let (model, tokenizer) = match architecture.as_str() {
            loader::ARCHITECTURE => {
                let (model, tokenizer) = loader::load(path)?;
                (RuntimeModel::Qwen35(model), tokenizer)
            }
            qwen4::ARCHITECTURE => {
                let model = qwen4::loader::load(path)?;
                let tokenizer = qwen4::loader::read_tokenizer(&map, path)?;
                (RuntimeModel::Qwen4(Box::new(model)), tokenizer)
            }
            other => {
                return Err(LlmError::Load(format!(
                    "ash-llm {}: architecture '{other}' is not '{}' or '{}'",
                    path.display(),
                    loader::ARCHITECTURE,
                    qwen4::ARCHITECTURE
                )));
            }
        };
        Ok(Self {
            device,
            runtime: Arc::new(Runtime { model, tokenizer }),
            abort: Arc::new(AtomicU64::new(0)),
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
        let model = qwen4::loader::load_lazy(path)?;
        let tokenizer = qwen4::loader::read_tokenizer(&map, path)?;
        Ok(Self {
            device,
            runtime: Arc::new(Runtime {
                model: RuntimeModel::Qwen4(Box::new(model)),
                tokenizer,
            }),
            abort: Arc::new(AtomicU64::new(0)),
        })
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
        Session::prefill(&self.runtime, &self.device, tokens, &RequestCancel::new())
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
        let prompt = tokenizer
            .apply_chat_template(&messages, max_tokens)
            .map_err(|error| LlmError::ChatTemplate(error.to_string()))?;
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

        let prefill_start = Instant::now();
        let mut session = Session::prefill(runtime, &self.device, &prompt.ids, run_cancel.token())?;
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
            drafted: 0,
            accepted: 0,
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
        let mut session =
            Session::prefill(runtime, &self.device, &encoded.ids, run_cancel.token())?;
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
