//! llama.cpp-backed [`LlmPipeline`](super::LlmPipeline) (GGUF via llama-cpp-4).

#[cfg(feature = "spec-decode")]
use super::spec_decode::{SpecDecodeRequest, SpecDecodeSettings};
use super::{
    AbortState, ChatRequest, ChatResponse, KvQuant, LlmError, LlmOptions, LlmPipeline, Role,
    TokenizeRequest, TokenizeResult, ToolCallOut, clamp_n_ctx, kv_cache_bytes_per_token, kv_spill,
    kv_spill::SpillFile,
    prefix_kv,
    speculative::{DraftOutcome, SpeculativeHook, Token as SpecToken},
    ToolCallOut, clamp_n_ctx, duration_ms, kv_cache_bytes_per_token, kv_spill,
};
use llama_cpp_4::chat::{
    ChatApplyParams, ChatParams, ChatTemplates, ToolChoice, json_schema_to_grammar,
    parse_messages_oaicompat,
};
use llama_cpp_4::context::LlamaContext;
#[cfg(feature = "spec-decode")]
use llama_cpp_4::context::params::LlamaContextType;
#[cfg(feature = "spec-decode")]
use llama_cpp_4::eagle::{Eagle3Session, Eagle3SessionConfig};
use llama_cpp_4::model::LlamaChatMessage;
#[cfg(feature = "vision")]
use llama_cpp_4::mtmd::{
    MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputChunks, MtmdInputText,
};
#[cfg(feature = "spec-decode")]
use llama_cpp_4::mtp::{MtpSession, MtpSessionConfig};
use llama_cpp_4::quantize::GgmlType;
use llama_cpp_4::{
    AddBos, LlamaBackend, LlamaBatch, LlamaContextParams, LlamaModel, LlamaModelParams,
    LlamaSampler, Special,
};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Arc, Mutex};


//! llama.cpp-backed [`LlmPipeline`](super::LlmPipeline) (GGUF via llama-cpp-4).
#[cfg(feature = "spec-decode")]
};
};
#[cfg(feature = "spec-decode")]
#[cfg(feature = "spec-decode")]
#[cfg(feature = "vision")]
};
#[cfg(feature = "spec-decode")]
};

/// Minimum candidate mass kept by `typical`/`min_p`/`xtc` filters.
const SAMPLER_MIN_KEEP: usize = 1;

/// `xtc` runner-up proximity threshold (llama.cpp default).
const XTC_THRESHOLD: f32 = 0.1;

/// DRY sequence breakers (llama.cpp defaults: newline, colon, quote, asterisk).
const DRY_BREAKERS: [&str; 4] = ["\n", ":", "\"", "*"];

/// Worker token id for a sampled llama token. Negative ids are a decode
/// error, never clamped into a valid-looking id.
fn speculative_token(tok: LlamaToken) -> Result<SpecToken, LlmError> {
    u32::try_from(tok.0).map_err(|_| LlmError::Decode(format!("negative token id {}", tok.0)))
}

/// Reporter bound into the opt-in hook: emits the accepted draft prefix and
/// the first named rejection, never the drafted tokens as output.
fn report_speculative(outcome: &DraftOutcome) {
    match &outcome.rejection {
        Some(rejection) => eprintln!(
            "speculative drafting: accepted {}/{} before rejection at {} (drafted {}, verified {})",
            outcome.accepted.len(),
            outcome.drafted.len(),
            rejection.index,
            rejection.drafted,
            rejection.verified
        ),
        None => eprintln!(
            "speculative drafting: accepted {}/{}",
            outcome.accepted.len(),
            outcome.drafted.len()
        ),
    }
}

/// The draft session a speculative request runs against: the wrapper's two
/// session families behind one protocol surface (both drive the same native
/// `mtp_session`, differing only in construction). The session exclusively
/// borrows the target context (and the draft context), so every target
/// access during a speculative run goes through [`Self::target`].
#[cfg(feature = "spec-decode")]
enum SpecSession<'ctx, 'target, 'draft> {
    /// Built-in MTP head: target and draft contexts over the same model.
    Mtp(MtpSession<'ctx, 'target>),
    /// EAGLE-3 or `DFlash`: a `Default` draft context over a separate GGUF.
    Eagle(Eagle3Session<'ctx, 'target, 'draft>),
}

#[cfg(feature = "spec-decode")]
impl<'target> SpecSession<'_, 'target, '_> {
    fn decode_target_and_process(&mut self, batch: &mut LlamaBatch) -> Result<(), LlmError> {
        match self {
            Self::Mtp(s) => s
                .decode_target_and_process(batch)
                .map_err(|e| LlmError::Decode(format!("speculative target decode failed: {e}"))),
            Self::Eagle(s) => s
                .decode_target_and_process(batch)
                .map_err(|e| LlmError::Decode(format!("speculative target decode failed: {e}"))),
        }
    }

    fn draft(&mut self, n_past: i32, last: LlamaToken) -> Result<Vec<LlamaToken>, LlmError> {
        match self {
            Self::Mtp(s) => s
                .draft(0, n_past, last)
                .map_err(|e| LlmError::Decode(format!("speculative draft failed: {e}"))),
            Self::Eagle(s) => s
                .draft(0, n_past, last)
                .map_err(|e| LlmError::Decode(format!("speculative draft failed: {e}"))),
        }
    }

    fn accept(&mut self, n_accepted: u16) -> Result<(), LlmError> {
        match self {
            Self::Mtp(s) => s
                .accept(0, n_accepted)
                .map_err(|e| LlmError::Decode(format!("speculative accept failed: {e}"))),
            Self::Eagle(s) => s
                .accept(0, n_accepted)
                .map_err(|e| LlmError::Decode(format!("speculative accept failed: {e}"))),
        }
    }

    fn begin(&mut self, prompt: &[LlamaToken]) -> Result<(), LlmError> {
        match self {
            Self::Mtp(s) => s
                .begin(0, prompt)
                .map_err(|e| LlmError::Decode(format!("speculative session init failed: {e}"))),
            Self::Eagle(s) => s
                .begin(0, prompt)
                .map_err(|e| LlmError::Decode(format!("speculative session init failed: {e}"))),
        }
    }

    /// Roll the target KV cache back to `keep` tokens (drop the rejected
    /// draft decodes at and after the first mismatch).
    fn truncate_target_from(&mut self, keep: u32) -> Result<(), LlmError> {
        match self {
            Self::Mtp(s) => s.clear_target_kv_cache_seq(Some(0), Some(keep), None),
            Self::Eagle(s) => s.clear_target_kv_cache_seq(Some(0), Some(keep), None),
        }
        .map(|_| ())
        .map_err(|e| LlmError::Decode(format!("speculative KV rollback failed: {e}")))
    }

    fn target(&self) -> &LlamaContext<'target> {
        match self {
            Self::Mtp(s) => s.target_context(),
            Self::Eagle(s) => s.target_context(),
        }
    }
}

#[cfg(feature = "spec-decode")]
type SpecPlan = (SpecDecodeSettings, SpecDecodeRequest);

#[cfg(feature = "spec-decode")]
impl LlamaCppLlm {
    /// Resolve the per-request speculative knob against compiled truth and
    /// the `[llm] spec_decode` default, with the documented fallback:
    /// EAGLE-3/DFlash without a draft GGUF fall back to MTP when the model
    /// has a built-in head, else run without speculation. `Mtp` explicitly
    /// chosen on a head-less model was already refused at load.
    fn resolve_spec(
        &self,
        req: &ChatRequest,
        n_images: usize,
    ) -> Result<Option<SpecPlan>, LlmError> {
        let Some(request) = req.spec_decoding else {
            return Ok(None);
        };
        let Some(mut settings) = self.opts.spec_decode.clone() else {
            // The capability gate keeps this away; a misdirected request is
            // a named error, never a silent plain run.
            return Err(LlmError::InvalidRequest(
                "features.spec_decoding requested but [llm] spec_decode is not configured; \
                 see GET /v1/capabilities"
                    .to_owned(),
            ));
        };
        if n_images > 0 {
            return Err(LlmError::InvalidRequest(
                "features.spec_decoding does not support image prefill (mtmd); drop the \
                 image attachments or the features.spec_decoding knob"
                    .to_owned(),
            ));
        }
        let mtp_head = self.model.n_layer_nextn() > 0;
        match settings.spec_type {
            super::spec_decode::SpecType::Eagle3 | super::spec_decode::SpecType::Dflash
                if self.spec_draft_model.is_none() =>
            {
                if mtp_head {
                    // Documented fallback: no separate draft GGUF -> MTP.
                    settings.spec_type = super::spec_decode::SpecType::Mtp;
                } else {
                    // No draft available at all: run without speculation.
                    return Ok(None);
                }
            }
            _ => {}
        }
        Ok(Some((settings, request)))
    }

    /// Build the draft session for the (fallback-resolved) settings.
    ///
    /// # Errors
    /// Context or session construction failures surface as
    /// [`LlmError::Context`] - a request that asked for speculative
    /// decoding never silently degrades to the plain loop.
    fn build_draft_context(
        &self,
        settings: &SpecDecodeSettings,
    ) -> Result<LlamaContext<'_>, LlmError> {
        match settings.spec_type {
            super::spec_decode::SpecType::Mtp => {
                // Draft context = the same GGUF with the MTP context type;
                // `n_rs_seq` at least the draft depth (wrapper guidance).
                let params = self
                    .context_params()
                    .with_ctx_type(LlamaContextType::Mtp)
                    .with_n_rs_seq(settings.n_draft_max.max(4));
                self.model
                    .new_context(&self.backend, params)
                    .map_err(|e| LlmError::Context(format!("MTP draft context failed: {e:?}")))
            }
            super::spec_decode::SpecType::Eagle3 | super::spec_decode::SpecType::Dflash => {
                let draft_model = self.spec_draft_model.as_ref().ok_or_else(|| {
                    LlmError::Context(
                        "EAGLE-3/DFlash speculative decoding needs [llm.spec_decode] \
                         draft_model configured"
                            .to_owned(),
                    )
                })?;
                draft_model
                    .new_context(&self.backend, self.context_params())
                    .map_err(|e| LlmError::Context(format!("draft model context failed: {e:?}")))
            }
        }
    }

    fn build_session<'ctx, 'm>(
        ctx: &'ctx mut LlamaContext<'m>,
        draft_ctx: &'ctx mut LlamaContext<'m>,
        settings: &SpecDecodeSettings,
    ) -> Result<SpecSession<'ctx, 'm, 'm>, LlmError> {
        let n_draft_max = i32::try_from(settings.n_draft_max).unwrap_or(i32::MAX);
        let n_min = i32::try_from(settings.n_min).unwrap_or(i32::MAX);
        match settings.spec_type {
            super::spec_decode::SpecType::Mtp => {
                let config = MtpSessionConfig::new(1, n_draft_max)
                    .with_n_min(n_min)
                    .with_p_min(settings.p_min);
                let session = MtpSession::new_with_config(ctx, draft_ctx, config)
                    .map_err(|e| LlmError::Context(format!("MTP session init failed: {e}")))?;
                Ok(SpecSession::Mtp(session))
            }
            super::spec_decode::SpecType::Eagle3 | super::spec_decode::SpecType::Dflash => {
                let config = Eagle3SessionConfig::new(1, n_draft_max)
                    .with_n_min(n_min)
                    .with_p_min(settings.p_min);
                let session = match settings.spec_type {
                    super::spec_decode::SpecType::Eagle3 => {
                        Eagle3Session::new_with_config(ctx, draft_ctx, config)
                    }
                    _ => Eagle3Session::new_dflash_with_config(ctx, draft_ctx, config),
                };
                let session = session
                    .map_err(|e| LlmError::Context(format!("draft session init failed: {e}")))?;
                Ok(SpecSession::Eagle(session))
            }
        }
    }

    /// Model-based speculative chat generation: the plain prefill, then a
    /// draft-verify loop (the wrapper session drafts up to the adaptive
    /// controller's depth; the target's greedy argmax verifies; accepted
    /// tokens stream exactly like the plain path). Separate from `run` so
    /// the plain loop stays byte-for-byte unchanged when spec is off.
    #[allow(
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::needless_pass_by_value
    )]
    fn run_speculative(
        &self,
        req: &ChatRequest,
        mut sink: Option<&mut dyn FnMut(&str)>,
        plan: PromptPlan,
        settings: SpecDecodeSettings,
        request: SpecDecodeRequest,
    ) -> Result<ChatResponse, LlmError> {
        let max_tokens = req.max_tokens.unwrap_or(512);
        let temperature = req.temperature.unwrap_or(0.7);
        let start = Instant::now();
        let generation = self.abort.begin();
        let chat_params = plan.chat_params;
        let grammar_head = plan.grammar_head;
        let prompt_tokens = plan.tokens;
        if u64::try_from(prompt_tokens.len()).unwrap_or(u64::MAX) >= u64::from(self.opts.n_ctx) {
            return Err(LlmError::Context(format!(
                "prompt ({} tokens) fills n_ctx ({})",
                prompt_tokens.len(),
                self.opts.n_ctx
            )));
        }

        let mut ctx = self
            .model
            .new_context(&self.backend, self.context_params())
            .map_err(|e| LlmError::Context(format!("{e:?}")))?;

        // Prefill: the plain single decode. The session is created after
        // the prefill and pointed at the prompt (`begin`), so the draft
        // side starts from the same conversation state.
        let prefill_start = Instant::now();
        let prompt_len = prompt_tokens.len();
        let mut batch = LlamaBatch::new(prompt_len.max(1), 1);
        for (i, &tok) in prompt_tokens.iter().enumerate() {
            batch
                .add(
                    tok,
                    i32::try_from(i).unwrap_or(i32::MAX),
                    &[0],
                    i + 1 == prompt_len,
                )
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
        let prefill_ms = duration_ms(prefill_start.elapsed());
        let mut pos = i32::try_from(prompt_len).unwrap_or(i32::MAX);

        let mut draft_ctx = self.build_draft_context(&settings)?;
        let mut session = Self::build_session(&mut ctx, &mut draft_ctx, &settings)?;
        session.begin(&prompt_tokens)?;

        let seed = req.seed.map_or_else(wallclock_seed, |seed| {
            u32::try_from(seed).unwrap_or(u32::MAX)
        });
        let sampler = self.sampler_chain(req, grammar_head, temperature, seed);

        let n_ctx = i32::try_from(self.opts.n_ctx).unwrap_or(i32::MAX);
        let mut text = String::new();
        let mut generated = 0u32;
        let mut stats = super::spec_decode::SpecStats::default();
        let mut depth = super::spec_decode::DraftDepth::new(settings.n_draft_max);
        let mut step = LlamaBatch::new(1, 1);
        // The logits slot of the last decoded batch the next sample reads
        // (0 on the prefill; the last accepted slot after a verify batch).
        let mut sample_idx = 0i32;
        let decode_start = Instant::now();
        let mut sampler_elapsed = Duration::ZERO;
        while generated < max_tokens {
            // Abort checkpoint: per-token decode returns to this loop.
            if self.abort.aborted_since(generation) {
                break;
            }
            if pos >= n_ctx {
                break;
            }
            let sample_start = Instant::now();
            let tok = sampler.sample(session.target(), sample_idx);
            sampler_elapsed = sampler_elapsed.saturating_add(sample_start.elapsed());
            if self.model.is_eog_token(tok) {
                break;
            }
            let bytes = self
                .model
                .token_to_bytes(tok, Special::Plaintext)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
            let piece = String::from_utf8_lossy(&bytes);
            text.push_str(&piece);
            if let Some(s) = sink.as_deref_mut() {
                s(&piece);
            }
            generated += 1;

            // Draft: up to the controller depth (the per-request cap
            // narrows it), never past the context window.
            let proposed = session.draft(pos, tok)?;
            let mut drafted = proposed;
            let fit = usize::try_from(n_ctx.saturating_sub(pos.saturating_add(1))).unwrap_or(0);
            drafted.truncate(fit.min(usize::try_from(depth.depth(request.max_draft)).unwrap_or(0)));
            if drafted.is_empty() {
                // No proposal this step: the plain single-token decode,
                // still routed through the session so the draft state syncs.
                step.clear();
                step.add(tok, pos, &[0], true)
                    .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
                session.decode_target_and_process(&mut step)?;
                pos += 1;
                sample_idx = 0;
                continue;
            }
            stats.drafted = stats
                .drafted
                .saturating_add(u32::try_from(drafted.len()).unwrap_or(u32::MAX));

            // Verify: the sampled token plus the draft continuation decode
            // together, each with logits, and the target's greedy argmax
            // accepts the matching prefix (standard greedy draft-verify;
            // the sampler chain governs the *next* token, not acceptance).
            let n_drafts = drafted.len();
            let mut verify = LlamaBatch::new(n_drafts + 1, 1);
            verify
                .add(tok, pos, &[0], true)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
            for (i, &d) in drafted.iter().enumerate() {
                verify
                    .add(
                        d,
                        pos + 1 + i32::try_from(i).unwrap_or(i32::MAX),
                        &[0],
                        true,
                    )
                    .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
            }
            session.decode_target_and_process(&mut verify)?;

            let mut accepted = 0usize;
            for (i, &d) in drafted.iter().enumerate() {
                let logits = session
                    .target()
                    .get_logits_ith(i32::try_from(i).unwrap_or(i32::MAX));
                let best = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(id, _)| id);
                if i32::try_from(best).unwrap_or(i32::MAX) == d.0 {
                    accepted += 1;
                } else {
                    break;
                }
            }
            stats.accepted = stats
                .accepted
                .saturating_add(u32::try_from(accepted).unwrap_or(u32::MAX));
            depth.update(
                f32::from(u16::try_from(accepted).unwrap_or(u16::MAX))
                    / f32::from(u16::try_from(n_drafts).unwrap_or(u16::MAX)),
            );

            session.accept(u16::try_from(accepted).unwrap_or(u16::MAX))?;
            if accepted < n_drafts {
                // Roll the target KV back past the rejected draft decodes.
                let keep = pos + 1 + i32::try_from(accepted).unwrap_or(i32::MAX);
                session.truncate_target_from(u32::try_from(keep).unwrap_or(u32::MAX))?;
            }
            pos += 1 + i32::try_from(accepted).unwrap_or(i32::MAX);
            sample_idx = i32::try_from(accepted).unwrap_or(i32::MAX);

            // Stream the accepted continuation exactly like the plain path.
            let mut stop = false;
            for &d in drafted.iter().take(accepted) {
                if self.model.is_eog_token(d) {
                    stop = true;
                    break;
                }
                let bytes = self
                    .model
                    .token_to_bytes(d, Special::Plaintext)
                    .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
                let piece = String::from_utf8_lossy(&bytes);
                text.push_str(&piece);
                if let Some(s) = sink.as_deref_mut() {
                    s(&piece);
                }
                generated += 1;
                if generated >= max_tokens {
                    break;
                }
            }
            if stop {
                break;
            }
        }

        let decode_ms = duration_ms(decode_start.elapsed());
        let sampler_ms = duration_ms(sampler_elapsed).min(decode_ms);

        // Counters on the response path (mirrors the ngram hook's report):
        // acceptance rate, drafted and accepted totals - no silent
        // fallback to unverified text.
        eprintln!(
            "speculative decoding: drafted {} accepted {} (acceptance {:.2}), final depth {}",
            stats.drafted,
            stats.accepted,
            stats.acceptance(),
            depth.current()
        );

        let (tool_calls, text) = match chat_params.as_ref().filter(|_| !req.tool_choice_none) {
            Some(params) => parse_tool_output(params, &text),
            None => (Vec::new(), text),
        };

        let millis = duration_ms(start.elapsed()).max(prefill_ms.saturating_add(decode_ms));
        Ok(ChatResponse {
            backend_id: self.backend_id().to_string(),
            text,
            tokens: generated,
            prompt_tokens: u32::try_from(prompt_len).unwrap_or(u32::MAX),
            tool_calls,
            millis,
            prefill_ms,
            decode_ms,
            sampler_ms,
            projector_ms: None,
            drafted: stats.drafted,
            accepted: stats.accepted,
        })
    }
}
/// Build the opt-in hook and seed it with the real prompt token ids.
fn prepare_hook(
    opts: &LlmOptions,
    prompt_tokens: &[LlamaToken],
) -> Result<Option<SpeculativeHook>, LlmError> {
    let Some(mut hook) = opts
        .speculative
        .map(|config| SpeculativeHook::new(config, report_speculative))
        .transpose()?
    else {
        return Ok(None);
    };
    for &tok in prompt_tokens {
        hook.observe(speculative_token(tok)?);
    }
    Ok(Some(hook))
}

/// Verify a full window before observing the emitted token id, returning the
/// `(drafted, accepted)` counts observed on this step.
fn observe_speculative(
    hook: Option<&mut SpeculativeHook>,
    pending: &mut Vec<SpecToken>,
    tok: LlamaToken,
) -> Result<(u32, u32), LlmError> {
    let Some(hook) = hook else {
        return Ok((0, 0));
    };
    let id = speculative_token(tok)?;
    pending.push(id);
    let mut counts = (0u32, 0u32);
    if pending.len() == hook.k() {
        let outcome = hook.verify(pending)?;
        counts = (
            u32::try_from(outcome.drafted.len()).unwrap_or(u32::MAX),
            u32::try_from(outcome.accepted.len()).unwrap_or(u32::MAX),
        );
        pending.clear();
    }
    hook.observe(id);
    Ok(counts)
}

/// The ggml element type a KV cache quantization maps to.
fn ggml_type(quant: KvQuant) -> GgmlType {
    match quant {
        KvQuant::F16 => GgmlType::F16,
        KvQuant::Q8_0 => GgmlType::Q8_0,
        KvQuant::Q4_0 => GgmlType::Q4_0,
        KvQuant::Bf16 => GgmlType::BF16,
        KvQuant::Iq4Nl => GgmlType::IQ4NL,
    }
}

/// Generic any-JSON GBNF grammar, enforcing `response_format:
/// {"type":"json_object"}`. Copied verbatim from llama-cpp-4's bundled
/// `src/grammar/json.gbnf` (upstream llama.cpp `grammars/json.gbnf`).
const JSON_GBNF: &str = r#"root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null")

object ::=
  "{" (
            string ":" value
    ("," string ":" value)*
  )? "}"

array  ::=
  "[" (
            value
    ("," value)*
  )? "]"

string ::=
  "\"" (
    [^"\\] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]) # escapes
  )* "\""

number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
"#;

use llama_cpp_4::token::LlamaToken;

/// Everything [`LlamaCppLlm::run`] needs to start sampling one request: the
/// rendered prompt (with media markers in place, vision chat), its token
/// form (unused on the mtmd path — the projector re-tokenizes), the
/// tool-template context (for output parsing) and the grammar sampler
/// head, if any.
struct PromptPlan {
    prompt: String,
    tokens: Vec<LlamaToken>,
    chat_params: Option<ChatParams>,
    grammar_head: Option<LlamaSampler>,
}

/// The plain prefill's outcome for the response-path report: spill events
/// (counted, never silent) and prefix-reuse hit/miss + latency delta
/// (mirrors the spec stats reporting).
#[derive(Debug, Default, Clone)]
struct PrefillReport {
    prefix_hit: bool,
    hits: u64,
    misses: u64,
    prefill_micros: u64,
    restore_micros: u64,
    spill: Option<kv_spill::SpillStats>,
    spill_path: Option<String>,
}
/// GGUF model session. Owns the llama backend guard, so it is `Send + Sync`.
/// A fresh context is built per request (cheap next to decode; avoids
/// self-referential struct). Sync only, tokio-free.
pub struct LlamaCppLlm {
    backend: LlamaBackend,
    model: LlamaModel,
    opts: LlmOptions,
    /// Multimodal projector when one was configured ([`LlmOptions::
    /// mmproj_path`]); behind a `Mutex` because `eval_chunks` mutates the
    /// projector's internal encode state (`tokenize` alone would only need
    /// a shared handle). Compiled only with the `vision` feature (see the
    /// feature docs in `Cargo.toml` for the vendor link caveat).
    #[cfg(feature = "vision")]
    mtmd: Option<Mutex<MtmdContext>>,
    /// Cancel signal: shared with `abort`; checked at each token step.
    abort: Arc<AbortState>,
    /// Separate draft model for EAGLE-3/DFlash speculative decoding,
    /// loaded at startup when `[llm] spec_decode.draft_model` names one
    /// (`spec-decode` feature only; `None` = MTP fallback rules apply).
    #[cfg(feature = "spec-decode")]
    spec_draft_model: Option<LlamaModel>,
    /// Opt-in prefix/KV reuse store (TASK-llm-prefix-kv-reuse). Inert
    /// unless `[llm] prefix_kv_reuse` is on AND the request carries a
    /// verified identity key; snapshots live and die with this pipeline
    /// (a lease release drops the pipeline, and the store with it).
    prefix_kv: Mutex<prefix_kv::PrefixKvStore>,
}

impl std::fmt::Debug for LlamaCppLlm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlamaCppLlm").finish_non_exhaustive()
    }
}

impl LlamaCppLlm {
    /// Load a GGUF file. Checks the path first so a missing file never
    /// initializes the process-global backend.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::Load`] when the file is missing or llama.cpp
    /// refuses it.
    #[allow(clippy::too_many_lines)]
    pub fn load(model_path: &Path, opts: &LlmOptions) -> Result<Self, LlmError> {
        if !model_path.is_file() {
            return Err(LlmError::Load(format!(
                "model file not found: {}",
                model_path.display()
            )));
        }
        // Fail fast on a misconfigured projector before any backend/model
        // work: the existence half of the check is cheap and the error
        // names the mmproj, not the model.
        if let Some(mmproj_path) = &opts.mmproj_path
            && !mmproj_path.is_file()
        {
            return Err(LlmError::Load(format!(
                "mmproj file not found: {}",
                mmproj_path.display()
            )));
        }
        let mut backend = LlamaBackend::init()
            .map_err(|e| LlmError::Load(format!("backend init failed: {e:?}")))?;
        backend.void_logs();
        let params = LlamaModelParams::default().with_n_gpu_layers(opts.n_gpu_layers);
        // Speculative decoding (TASK-llm-speculative-model-draft): load the
        // model's built-in MTP head whenever a spec session could use it
        // (MTP chosen, or EAGLE-3/DFlash without a draft GGUF = the
        // documented MTP fallback).
        #[cfg(feature = "spec-decode")]
        let params = params.with_load_mtp(opts.spec_decode.is_some());
        let model = LlamaModel::load_from_file(&backend, model_path, &params)
            .map_err(|e| LlmError::Load(format!("load {} failed: {e:?}", model_path.display())))?;
        // A model chosen for MTP must actually carry the head; refuse at
        // load, never per request (honest refusal, not silent ignoring).
        #[cfg(feature = "spec-decode")]
        if let Some(spec) = opts.spec_decode.as_ref()
            && spec.spec_type == super::spec_decode::SpecType::Mtp
            && model.n_layer_nextn() == 0
        {
            return Err(LlmError::Load(format!(
                "[llm] spec_decode.type = mtp but model {} carries no built-in MTP head \
                 (n_layer_nextn == 0)",
                model_path.display()
            )));
        }
        // The separate draft GGUF for EAGLE-3/DFlash, loaded against the
        // same GPU-layer setting. A configured-but-missing file is a loud
        // load error - never a silently degraded session.
        #[cfg(feature = "spec-decode")]
        let spec_draft_model = match opts
            .spec_decode
            .as_ref()
            .and_then(|s| s.draft_model.as_deref())
        {
            Some(draft_path) => {
                if !draft_path.is_file() {
                    return Err(LlmError::Load(format!(
                        "speculative draft model file not found: {}",
                        draft_path.display()
                    )));
                }
                let draft_params = LlamaModelParams::default().with_n_gpu_layers(opts.n_gpu_layers);
                Some(
                    LlamaModel::load_from_file(&backend, draft_path, &draft_params).map_err(
                        |e| {
                            LlmError::Load(format!(
                                "speculative draft model load {} failed: {e:?}",
                                draft_path.display()
                            ))
                        },
                    )?,
                )
            }
            None => None,
        };
        // The KV cache IS the context: clamp it against the declared VRAM
        // ceiling before any request runs, so the cache can never outgrow the
        // budget the operator set. The model is loaded already, so its real
        // dimensions are known - the clamp is exact, not a guess.
        let mut opts = opts.clone();
        if let Some(budget) = opts.vram_budget_bytes {
            let n_embd = u32::try_from(model.n_embd()).unwrap_or(0);
            let n_layer = u32::try_from(model.n_layer()).unwrap_or(0);
            opts.n_ctx = clamp_n_ctx(opts.n_ctx, Some(budget), n_embd, n_layer, opts.kv_quant);
        }
        // Vision chat: load the configured mmproj projector against the text
        // model. A configured-but-failed projector is a loud load error —
        // never a silent text-only start (the request gate would answer 400
        // for image parts on a model the operator believes is multimodal).
        #[cfg(feature = "vision")]
        let mtmd = match opts.mmproj_path.as_deref() {
            Some(mmproj_path) => {
                MtmdContext::void_logs();
                let mtmd =
                    MtmdContext::init_from_file(mmproj_path, &model, MtmdContextParams::default())
                        .map_err(|e| {
                            LlmError::Load(format!(
                                "mmproj load {} failed: {e:?}",
                                mmproj_path.display()
                            ))
                        })?;
                if !mtmd.supports_vision() {
                    return Err(LlmError::Load(format!(
                        "mmproj {} carries no vision encoder",
                        mmproj_path.display()
                    )));
                }
                Some(Mutex::new(mtmd))
            }
            None => None,
        };
        // Honest refusal, not silent ignoring: the operator configured the
        // MoE expert cache but this build compiled the wiring out — the
        // knobs would otherwise be dropped on the floor.
        #[cfg(not(feature = "moe-cache"))]
        if opts.moe_cache.is_configured() {
            return Err(LlmError::Load(
                "[llm] moe_cache configured but this build lacks the llm-worker `moe-cache` feature (rebuild with --features llm-moe-cache)".to_owned(),
            ));
        }
        // Honest refusal, not silent ignoring: the operator configured the
        // spec-decode block but this build compiled the wiring out - the
        // knobs would otherwise be dropped on the floor.
        #[cfg(not(feature = "spec-decode"))]
        if opts.spec_decode.is_some() {
            return Err(LlmError::Load(
                "[llm] spec_decode configured but this build lacks the llm-worker `spec-decode` feature (rebuild with --features llm-spec-decode)".to_owned(),
            ));
        }
        #[cfg(not(feature = "vision"))]
        if opts.mmproj_path.is_some() {
            // Honest refusal, not silent ignoring: the operator asked for a
            // multimodal pipeline and this build cannot serve one.
            return Err(LlmError::Load(
                "mmproj configured but this build lacks the llm-worker `vision` feature (vendor link caveat; rebuild with --features llm-vision)".to_owned(),
            ));
        }
        Ok(Self {
            backend,
            model,
            #[cfg(feature = "vision")]
            mtmd,
            #[cfg(feature = "spec-decode")]
            spec_draft_model,
            prefix_kv: Mutex::new(prefix_kv::PrefixKvStore::new(opts.prefix_kv)),
            opts,
            abort: Arc::default(),
        })
    }

    fn render(&self, req: &ChatRequest) -> Result<String, LlmError> {
        let msgs = req
            .messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::System => "system",
                    Role::Tool => "tool",
                };
                LlamaChatMessage::new(role.to_string(), m.content.clone())
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| LlmError::InvalidRequest(format!("bad chat message: {e:?}")))?;
        self.model
            .apply_chat_template(None, &msgs, true)
            .map_err(|e| LlmError::ChatTemplate(format!("{e:?}")))
    }

    /// The one llama.cpp tokenizer call behind the `n_ctx` guard, prompt
    /// planner, logits probe, and `/v1/tokenize` seam. BOS is always added,
    /// matching the existing chat prefill path exactly.
    fn tokenize_text(&self, text: &str) -> Result<Vec<LlamaToken>, LlmError> {
        self.model
            .str_to_token(text, AddBos::Always)
            .map_err(|e| LlmError::Tokenizer(format!("{e:?}")))
    }

    /// Worker messages as the OpenAI-shaped JSON array the chat-tools
    /// template layer consumes (`REQ-3`): tool roles, assistant `tool_calls`
    /// and `tool_call_id` round-trip here; empty content on an
    /// assistant-with-tool_calls serializes as `null`.
    fn openai_messages(req: &ChatRequest) -> String {
        let messages = req
            .messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::System => "system",
                    Role::Tool => "tool",
                };
                let mut obj = serde_json::json!({ "role": role });
                if m.content.is_empty() && !m.tool_calls.is_empty() {
                    obj["content"] = serde_json::Value::Null;
                } else {
                    obj["content"] = m.content.clone().into();
                }
                if let Some(id) = &m.tool_call_id {
                    obj["tool_call_id"] = id.clone().into();
                }
                if !m.tool_calls.is_empty() {
                    obj["tool_calls"] = serde_json::Value::Array(
                        m.tool_calls
                            .iter()
                            .map(|tc| {
                                serde_json::json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments,
                                    },
                                })
                            })
                            .collect(),
                    );
                }
                obj
            })
            .collect::<Vec<_>>();
        serde_json::to_string(&messages).unwrap_or_else(|_| "[]".to_owned())
    }

    fn plan_prompt(&self, req: &ChatRequest) -> Result<PromptPlan, LlmError> {
        if let Some(tools_json) = req.tools_json.as_deref() {
            let messages_json = parse_messages_oaicompat(&Self::openai_messages(req))
                .map_err(|e| LlmError::InvalidRequest(format!("bad tool messages: {e:?}")))?;
            let templates = ChatTemplates::from_model(&self.model, None)
                .map_err(|e| LlmError::ChatTemplate(format!("{e:?}")))?;
            let mut apply = ChatApplyParams::new(messages_json).with_tools(tools_json);
            apply = if req.tool_choice_none {
                apply.with_tool_choice(ToolChoice::None)
            } else {
                apply.with_tool_choice(ToolChoice::Auto)
            };
            let params = templates
                .apply(&apply)
                .map_err(|e| LlmError::ChatTemplate(format!("{e:?}")))?;
            let tokens = params
                .tokenize_prompt(&self.model, AddBos::Always)
                .map_err(|e| LlmError::Tokenizer(format!("{e:?}")))?;
            let grammar_head = params.grammar_sampler(&self.model);
            return Ok(PromptPlan {
                prompt: params.prompt.clone(),
                tokens,
                chat_params: Some(params),
                grammar_head,
            });
        }
        // Grammar-only constraint: raw GBNF wins, then `json_schema`
        // (converted here so a non-convertible schema surfaces as an
        // `InvalidRequest` the route maps to an honest 400), then the
        // generic any-JSON grammar for `json_object`.
        let grammar = if let Some(grammar) = req.grammar.as_deref() {
            Some(grammar.to_owned())
        } else if let Some(schema) = req.json_schema.as_deref() {
            Some(json_schema_to_grammar(schema, false).map_err(|e| {
                LlmError::InvalidRequest(format!("json_schema is not convertible: {e:?}"))
            })?)
        } else if req.json_object {
            Some(JSON_GBNF.to_owned())
        } else {
            None
        };
        let grammar_head = grammar
            .map(|grammar| {
                LlamaSampler::try_grammar(&self.model, &grammar, "root")
                    .map_err(|e| LlmError::InvalidRequest(format!("invalid grammar: {e:?}")))
            })
            .transpose()?;
        let prompt = self.render(req)?;
        let tokens = self.tokenize_text(&prompt)?;
        Ok(PromptPlan {
            prompt,
            tokens,
            chat_params: None,
            grammar_head,
        })
    }

    /// Vision prefill (mtmd): decode the request's image attachments into
    /// bitmaps, tokenize the marker-bearing prompt into text+image chunks,
    /// and evaluate them into `ctx` (logits left on the final token, so
    /// sampling starts immediately). Returns the KV position after the
    /// prompt. Requires an mmproj projector; image content on a text-only
    /// model is the explicit [`LlmError::Vision`] refusal — never a
    /// flattened or silently dropped image (`REQ-8`).
    #[cfg(feature = "vision")]
    fn eval_images(
        &self,
        ctx: &mut LlamaContext<'_>,
        prompt: &str,
        req: &ChatRequest,
    ) -> Result<(i32, usize, u64), LlmError> {
        let Some(mtmd) = self.mtmd.as_ref() else {
            return Err(LlmError::Vision(
                "image content requires an mmproj projector; this model is text-only".to_owned(),
            ));
        };
        let mut mtmd = mtmd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut bitmaps = Vec::new();
        for message in &req.messages {
            for image in &message.images {
                if image.is_empty() {
                    return Err(LlmError::InvalidRequest(
                        "empty image attachment".to_owned(),
                    ));
                }
                // `from_buf` sniffs the container format (stb_image);
                // a client-sent payload the projector cannot decode is a
                // request problem, not a server one.
                bitmaps.push(MtmdBitmap::from_buf(&mtmd, &image.bytes).map_err(|e| {
                    LlmError::InvalidRequest(format!("image attachment not decodable: {e}"))
                })?);
            }
        }
        let refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();
        // `add_special = true` matches the text path's `AddBos::Always`;
        // `parse_special = true` so chat-template specials in the rendered
        // prompt tokenize as specials, exactly as `str_to_token` did.
        let text = MtmdInputText::new(prompt, true, true);
        let mut chunks = MtmdInputChunks::new();
        mtmd.tokenize(&text, &refs, &mut chunks)
            .map_err(|e| LlmError::Tokenizer(format!("vision tokenize failed: {e:?}")))?;
        let mut n_past = 0i32;
        let n_batch = i32::try_from(ctx.n_batch()).unwrap_or(i32::MAX);
        let projector_start = Instant::now();
        mtmd.eval_chunks(ctx, &chunks, 0, 0, n_batch, true, &mut n_past)
            .map_err(|e| LlmError::Context(format!("vision eval failed: {e:?}")))?;
        let projector_ms = duration_ms(projector_start.elapsed()).max(1);
        Ok((
            n_past,
            usize::try_from(n_past).unwrap_or(usize::MAX),
            projector_ms,
        ))
    }

    /// Non-`vision` build: every image request is the explicit refusal
    /// (feature documented in `Cargo.toml`; no image is ever flattened or
    /// dropped silently).
    #[cfg(not(feature = "vision"))]
    fn eval_images(
        &self,
        _ctx: &mut LlamaContext<'_>,
        _prompt: &str,
        _req: &ChatRequest,
    ) -> Result<(i32, usize, u64), LlmError> {
        // Signature parity with the `vision` variant keeps the call site
        // cfg-free; `self` is deliberately unused here.
        let _ = self;
        Err(LlmError::Vision(
            "this build has no vision support (llm-worker `vision` feature off; vendor link caveat, see Cargo.toml)"
                .to_owned(),
        ))
    }

    /// The llama.cpp context params: the (clamped) context size, the
    /// threads, and the KV cache's element type + placement. The `MoE`
    /// expert-cache knobs ride along when this build compiles `moe-cache`.
    fn context_params(&self) -> LlamaContextParams {
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.opts.n_ctx))
            .with_n_threads(i32::try_from(self.opts.threads).unwrap_or(i32::MAX))
            .with_n_threads_batch(i32::try_from(self.opts.threads).unwrap_or(i32::MAX))
            .with_cache_type_k(ggml_type(self.opts.kv_quant))
            .with_cache_type_v(ggml_type(self.opts.kv_quant))
            .with_offload_kqv(self.opts.offload_kqv);
        #[cfg(feature = "moe-cache")]
        let params = self.apply_moe_cache(params);
        params
    }

    /// The Moe expert-cache knobs: safe wrapper builders only (never a raw
    /// struct write; `unsafe_code = "forbid"`). `bytes` via the crate's own
    /// `with_moe_cache_size`, the CPU share via the vendored `1100` patch's
    /// `with_moe_cache_cpu_share`.
    #[cfg(feature = "moe-cache")]
    fn apply_moe_cache(&self, params: LlamaContextParams) -> LlamaContextParams {
        let moe = self.opts.moe_cache;
        let bytes = moe
            .bytes
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(0);
        let params = params.with_moe_cache_size(bytes);
        match moe.cpu_share {
            Some(share) => params.with_moe_cache_cpu_share(share),
            None => params,
        }
    }

    /// Plain-text prefill with the two opt-in KV policies
    /// (TASK-llm-kv-spill-policy, TASK-llm-prefix-kv-reuse):
    ///
    /// - Over-budget prompt policy at the `clamp_n_ctx` seam: `Refuse`
    ///   (default) is the historical named failure — byte-identical;
    ///   `DropOldest` (lossy) permanently drops the oldest prompt tokens:
    ///   a diagnostic KV snapshot is written, the resident cache is cleared,
    ///   and only the newest window is decoded. Generation does NOT attend
    ///   to the dropped prefix; the loss is reported on the response path.
    /// - Prefix/KV reuse: a verified identity key + matching hashed token
    ///   prefix restores the captured sequence state and skips the prefill
    ///   entirely; a miss decodes normally and captures the state.
    ///
    /// Speculative runs never reach here (their own prefill in
    /// `run_speculative` opts out: draft state and a restored snapshot are
    /// not proven compatible), and image prefill bypasses both policies.
    fn prefill_text(
        &self,
        ctx: &mut LlamaContext<'_>,
        req: &ChatRequest,
        prompt_tokens: &[LlamaToken],
    ) -> Result<(i32, usize, PrefillReport), LlmError> {
        let per_token = kv_cache_bytes_per_token(
            u32::try_from(self.model.n_embd()).unwrap_or(0),
            u32::try_from(self.model.n_layer()).unwrap_or(0),
            self.opts.kv_quant,
        );
        // A spilled prompt keeps this many context slots for decode; a
        // resident window that fills n_ctx generates zero tokens.
        let generation_reserve = req.max_tokens.unwrap_or(512);
        let spill = kv_spill::plan_prompt_kv(
            self.opts.kv_spill,
            prompt_tokens.len(),
            self.opts.n_ctx,
            per_token,
            generation_reserve,
        )
        .map_err(LlmError::Context)?;
        if let Some(plan) = spill {
            let mut report = PrefillReport::default();
            let pos = self.drop_oldest_prefix(ctx, prompt_tokens, &plan, &mut report)?;
            return Ok((pos, prompt_tokens.len(), report));
        }

        // Prefix/KV reuse lookup: only with a verified identity key and an
        // active store; a hit restores the sequence state and skips the
        // whole prefill decode.
        if let Some(identity) = req.prefix_kv_identity.as_deref() {
            let mut store = self
                .prefix_kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if store.active() {
                let prefix_hash = prefix_kv::hash_tokens(prompt_tokens);
                let count = u32::try_from(prompt_tokens.len()).unwrap_or(u32::MAX);
                let hit = store.get(identity, prefix_hash, count);
                if let Some(state) = hit {
                    let restore_start = Instant::now();
                    let copied = ctx.state_seq_set_data_ext(state, 0, 0);
                    let restore_micros =
                        u64::try_from(restore_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                    if copied == state.len() {
                        let (hits, misses) = (store.hits(), store.misses());
                        return Ok((
                            i32::try_from(prompt_tokens.len()).unwrap_or(i32::MAX),
                            prompt_tokens.len(),
                            PrefillReport {
                                prefix_hit: true,
                                hits,
                                misses,
                                restore_micros,
                                ..PrefillReport::default()
                            },
                        ));
                    }
                    // A partial restore is a silent corruption risk: fall
                    // back to the full decode (and report it as a miss).
                }
                let decode_start = Instant::now();
                Self::decode_span(ctx, prompt_tokens, 0)?;
                let prefill_micros =
                    u64::try_from(decode_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                // Capture the fresh sequence state into the store (bounded
                // LRU; oversized snapshots are dropped by the store).
                let size = ctx.state_seq_get_size_ext(0, 0);
                let mut buf = vec![0_u8; size];
                let captured = ctx.state_seq_get_data_ext(&mut buf, 0, 0);
                buf.truncate(captured);
                store.put(identity, prefix_hash, count, buf);
                let (hits, misses) = (store.hits(), store.misses());
                return Ok((
                    i32::try_from(prompt_tokens.len()).unwrap_or(i32::MAX),
                    prompt_tokens.len(),
                    PrefillReport {
                        prefix_hit: false,
                        hits,
                        misses,
                        prefill_micros,
                        ..PrefillReport::default()
                    },
                ));
            }
        }

        // The historical path, byte-for-byte: one decode over the prompt.
        Self::decode_span(ctx, prompt_tokens, 0)?;
        Ok((
            i32::try_from(prompt_tokens.len()).unwrap_or(i32::MAX),
            prompt_tokens.len(),
            PrefillReport::default(),
        ))
    }

    /// Decode `tokens` into `ctx` at positions `start_pos..`, logits on the
    /// last token. The plain prefill's exact batching (one batch, seq 0).
    fn decode_span(
        ctx: &mut LlamaContext<'_>,
        tokens: &[LlamaToken],
        start_pos: usize,
    ) -> Result<(), LlmError> {
        let mut batch = LlamaBatch::new(tokens.len().max(1), 1);
        for (i, &tok) in tokens.iter().enumerate() {
            batch
                .add(
                    tok,
                    i32::try_from(start_pos + i).unwrap_or(i32::MAX),
                    &[0],
                    i + 1 == tokens.len(),
                )
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
        Ok(())
    }

    /// The lossy `DropOldest` arm: process the oldest dropped prefix in
    /// `n_ctx`-sized pages, write a diagnostic KV snapshot to a temp file,
    /// clear the resident KV, and process the newest resident window fresh.
    /// The snapshot is never restored: those prompt tokens are permanently
    /// out of attention. Generation-only mode, explicitly warned on the
    /// response path (never advertised as full-prompt correctness).
    fn drop_oldest_prefix(
        &self,
        ctx: &mut LlamaContext<'_>,
        prompt_tokens: &[LlamaToken],
        plan: &kv_spill::SpillPlan,
        report: &mut PrefillReport,
    ) -> Result<i32, LlmError> {
        let label = self.backend_id();
        let spill_file = SpillFile::create(label)?;
        let n_ctx = self.opts.n_ctx as usize;
        let spilled = usize::try_from(plan.tokens_spilled).unwrap_or(0);
        // The oldest prefix, in processing pages.
        let mut processed = 0_usize;
        while processed < spilled {
            let end = (processed + n_ctx).min(spilled);
            Self::decode_span(ctx, &prompt_tokens[processed..end], processed)?;
            processed = end;
        }
        // Write a diagnostic snapshot of the dropped prefix (never read
        // back), then clear the resident cache.
        let size = ctx.state_seq_get_size_ext(0, 0);
        let mut buf = vec![0_u8; size];
        let copied = ctx.state_seq_get_data_ext(&mut buf, 0, 0);
        buf.truncate(copied);
        spill_file.write(&buf)?;
        let _ = ctx.clear_kv_cache_seq(Some(0), None, None);
        // The newest resident window, fresh at relative positions 0..
        let resident = &prompt_tokens[spilled..];
        Self::decode_span(ctx, resident, 0)?;
        report.spill = Some(kv_spill::SpillStats {
            events: 1,
            bytes: plan.spill_bytes,
            pages: plan.pages,
            tokens_spilled: plan.tokens_spilled,
        });
        report.spill_path = Some(spill_file.path().display().to_string());
        Ok(i32::try_from(resident.len()).unwrap_or(i32::MAX))
    }

    #[allow(clippy::too_many_lines)]
    fn run(
        &self,
        req: &ChatRequest,
        mut sink: Option<&mut dyn FnMut(&str)>,
    ) -> Result<ChatResponse, LlmError> {
        if req.messages.is_empty() {
            return Err(LlmError::InvalidRequest("no messages".to_string()));
        }
        let max_tokens = req.max_tokens.unwrap_or(512);
        let temperature = req.temperature.unwrap_or(0.7);
        let start = Instant::now();
        let generation = self.abort.begin();

        // `REQ-3`: constrained generation — tools take the model's
        // tool-capable chat template (grammar + per-family output parser);
        // grammar-only constraints (raw grammar, json_schema, json_object)
        // ride the simple render plus a GBNF grammar sampler as chain head.
        let plan = self.plan_prompt(req)?;

        let n_images: usize = req.messages.iter().map(|m| m.images.len()).sum();
        // Model-based speculative decoding (TASK-llm-speculative-model-draft):
        // resolved against compiled truth + config + the request knob before
        // any hook/context work; the plain path below stays byte-for-byte
        // unchanged when this resolves to `None`.
        #[cfg(feature = "spec-decode")]
        if let Some((settings, request)) = self.resolve_spec(req, n_images)? {
            return self.run_speculative(req, sink, plan, settings, request);
        }

        let mut hook = prepare_hook(&self.opts, &plan.tokens)?;
        let mut pending: Vec<SpecToken> = Vec::new();
        let chat_params = plan.chat_params;
        let grammar_head = plan.grammar_head;

        let mut ctx = self
            .model
            .new_context(&self.backend, self.context_params())
            .map_err(|e| LlmError::Context(format!("{e:?}")))?;

        // Prefill: plain text decodes the tokenized prompt through the two
        // opt-in KV policies (prefix reuse, spill); image content goes
        // through the projector (tokenize + eval chunks in one call).
        // `pos` continues from wherever the prefill left the KV cache.
        let prefill_start = Instant::now();
        let (mut pos, prompt_len, prefill, projector_ms) = if n_images == 0 {
            let (pos, len, report) = self.prefill_text(&mut ctx, req, &plan.tokens)?;
            (pos, len, report, None)
        } else {
            let (pos, len, projector_ms) = self.eval_images(&mut ctx, &plan.prompt, req)?;
            (pos, len, PrefillReport::default(), Some(projector_ms))
        };
        let prefill_ms = duration_ms(prefill_start.elapsed()).max(projector_ms.unwrap_or(0));
        // Response-path reporting (mirrors the spec stats): spill events
        // are counted, never silent; prefix reuse reports hit/miss and the
        // prefill-latency delta.
        if let Some(spill) = prefill.spill {
            eprintln!(
                "{} to {}",
                spill.loss_warning(),
                prefill.spill_path.as_deref().unwrap_or("<unknown>")
            );
        }
        if prefill.prefix_hit || prefill.prefill_micros > 0 {
            eprintln!(
                "prefix kv reuse: hit {} ({} hit(s), {} miss(es) cumulative), \
                 prefill_us {} restore_us {}",
                prefill.prefix_hit,
                prefill.hits,
                prefill.misses,
                prefill.prefill_micros,
                prefill.restore_micros
            );
        }

        let seed = req.seed.map_or_else(wallclock_seed, |seed| {
            u32::try_from(seed).unwrap_or(u32::MAX)
        });
        let sampler = self.sampler_chain(req, grammar_head, temperature, seed);

        let mut text = String::new();
        let mut generated = 0u32;
        let mut drafted = 0u32;
        let mut accepted = 0u32;
        let mut step = LlamaBatch::new(1, 1);
        let decode_start = Instant::now();
        let mut sampler_elapsed = Duration::ZERO;
        while generated < max_tokens {
            // Abort checkpoint: the per-token decode returns to this loop, so
            // checking here stops generation one token after `abort` fires —
            // no FFI-level abort needed.
            if self.abort.aborted_since(generation) {
                break;
            }
            if pos >= i32::try_from(self.opts.n_ctx).unwrap_or(i32::MAX) {
                break;
            }
            let sample_start = Instant::now();
            let tok = sampler.sample(&ctx, 0);
            sampler_elapsed = sampler_elapsed.saturating_add(sample_start.elapsed());
            if self.model.is_eog_token(tok) {
                break;
            }
            let (step_drafted, step_accepted) =
                observe_speculative(hook.as_mut(), &mut pending, tok)?;
            drafted = drafted.saturating_add(step_drafted);
            accepted = accepted.saturating_add(step_accepted);
            let bytes = self
                .model
                .token_to_bytes(tok, Special::Plaintext)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
            let piece = String::from_utf8_lossy(&bytes);
            text.push_str(&piece);
            if let Some(s) = sink.as_deref_mut() {
                s(&piece);
            }
            generated += 1;
            step.clear();
            step.add(tok, pos, &[0], true)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
            pos += 1;
            ctx.decode(&mut step)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
        }
        let decode_ms = duration_ms(decode_start.elapsed());
        let sampler_ms = duration_ms(sampler_elapsed).min(decode_ms);

        // `REQ-3`: parse tool calls out of a tool-constrained reply with
        // the template's own per-family parser; the parsed content also
        // replaces the raw text (reasoning wrappers stripped).
        let (tool_calls, text) = match chat_params.as_ref().filter(|_| !req.tool_choice_none) {
            Some(params) => parse_tool_output(params, &text),
            None => (Vec::new(), text),
        };

        let millis = duration_ms(start.elapsed()).max(prefill_ms.saturating_add(decode_ms));
        Ok(ChatResponse {
            backend_id: self.backend_id().to_string(),
            text,
            tokens: generated,
            prompt_tokens: u32::try_from(prompt_len).unwrap_or(u32::MAX),
            tool_calls,
            millis,
            prefill_ms,
            decode_ms,
            sampler_ms,
            projector_ms,
            drafted,
            accepted,
        })
    }

    /// Sampler chain for one request: the optional grammar head first
    /// (already trigger/prefill-correct when it came from a tool template;
    /// a raw-grammar head constrains generated output only), then the
    /// wired `REQ-3` knobs in llama.cpp `common` order (dry → penalties →
    /// `top_k` → `top_p` → typical → `min_p` → xtc → temperature → dist).
    fn sampler_chain(
        &self,
        req: &ChatRequest,
        grammar_head: Option<LlamaSampler>,
        temperature: f32,
        seed: u32,
    ) -> LlamaSampler {
        let knobs = &req.sampler;
        let mut chain: Vec<LlamaSampler> = Vec::new();
        if let Some(head) = grammar_head {
            chain.push(head);
        }
        if knobs
            .dry_multiplier
            .is_some_and(|multiplier| multiplier > 0.0)
        {
            // The breakers are compile-time literals: `dry`'s interior-NUL
            // panic path is unreachable here.
            chain.push(LlamaSampler::default().dry(
                &self.model,
                knobs.dry_multiplier.unwrap_or(0.0),
                knobs.dry_base.unwrap_or(1.75),
                i32::try_from(knobs.dry_allowed_length.unwrap_or(2)).unwrap_or(i32::MAX),
                -1,
                DRY_BREAKERS,
            ));
        }
        if let Some(penalty) = knobs.repeat_penalty {
            chain.push(LlamaSampler::penalties_simple(
                self.model.n_vocab(),
                -1,
                penalty,
            ));
        }
        if let Some(k) = knobs.top_k {
            chain.push(LlamaSampler::top_k(k));
        }
        if let Some(p) = knobs.top_p {
            chain.push(LlamaSampler::top_p(p, SAMPLER_MIN_KEEP));
        }
        if let Some(p) = knobs.typical_p {
            chain.push(LlamaSampler::typical(p, SAMPLER_MIN_KEEP));
        }
        if let Some(p) = knobs.min_p {
            chain.push(LlamaSampler::min_p(p, SAMPLER_MIN_KEEP));
        }
        if let Some(probability) = knobs
            .xtc_probability
            .filter(|probability| *probability > 0.0)
        {
            chain.push(LlamaSampler::xtc(
                probability,
                XTC_THRESHOLD,
                SAMPLER_MIN_KEEP,
                seed,
            ));
        }
        match knobs.dynatemp_range.filter(|range| *range > 0.0) {
            Some(range) => chain.push(LlamaSampler::temp_ext(
                temperature,
                range,
                knobs.dynatemp_exponent.unwrap_or(1.0),
            )),
            None => chain.push(LlamaSampler::temp(temperature)),
        }
        chain.push(LlamaSampler::dist(seed));
        LlamaSampler::chain_simple(chain)
    }
}
impl LlamaCppLlm {
    /// Load a GGUF file. Checks the path first so a missing file never
    /// initializes the process-global backend.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::Load`] when the file is missing or llama.cpp
    /// refuses it.
    #[allow(clippy::too_many_lines)]
    pub fn load(model_path: &Path, opts: &LlmOptions) -> Result<Self, LlmError> {
        if !model_path.is_file() {
            return Err(LlmError::Load(format!(
                "model file not found: {}",
                model_path.display()
            )));
        }
        // Fail fast on a misconfigured projector before any backend/model
        // work: the existence half of the check is cheap and the error
        // names the mmproj, not the model.
        if let Some(mmproj_path) = &opts.mmproj_path
            && !mmproj_path.is_file()
        {
            return Err(LlmError::Load(format!(
                "mmproj file not found: {}",
                mmproj_path.display()
            )));
        }
        let mut backend = LlamaBackend::init()
            .map_err(|e| LlmError::Load(format!("backend init failed: {e:?}")))?;
        backend.void_logs();
        let params = LlamaModelParams::default().with_n_gpu_layers(opts.n_gpu_layers);
        // Speculative decoding (TASK-llm-speculative-model-draft): load the
        // model's built-in MTP head whenever a spec session could use it
        // (MTP chosen, or EAGLE-3/DFlash without a draft GGUF = the
        // documented MTP fallback).
        #[cfg(feature = "spec-decode")]
        let params = params.with_load_mtp(opts.spec_decode.is_some());
        let model = LlamaModel::load_from_file(&backend, model_path, &params)
            .map_err(|e| LlmError::Load(format!("load {} failed: {e:?}", model_path.display())))?;
        // A model chosen for MTP must actually carry the head; refuse at
        // load, never per request (honest refusal, not silent ignoring).
        #[cfg(feature = "spec-decode")]
        if let Some(spec) = opts.spec_decode.as_ref()
            && spec.spec_type == super::spec_decode::SpecType::Mtp
            && model.n_layer_nextn() == 0
        {
            return Err(LlmError::Load(format!(
                "[llm] spec_decode.type = mtp but model {} carries no built-in MTP head \
                 (n_layer_nextn == 0)",
                model_path.display()
            )));
        }
        // The separate draft GGUF for EAGLE-3/DFlash, loaded against the
        // same GPU-layer setting. A configured-but-missing file is a loud
        // load error - never a silently degraded session.
        #[cfg(feature = "spec-decode")]
        let spec_draft_model = match opts
            .spec_decode
            .as_ref()
            .and_then(|s| s.draft_model.as_deref())
        {
            Some(draft_path) => {
                if !draft_path.is_file() {
                    return Err(LlmError::Load(format!(
                        "speculative draft model file not found: {}",
                        draft_path.display()
                    )));
                }
                let draft_params = LlamaModelParams::default().with_n_gpu_layers(opts.n_gpu_layers);
                Some(
                    LlamaModel::load_from_file(&backend, draft_path, &draft_params).map_err(
                        |e| {
                            LlmError::Load(format!(
                                "speculative draft model load {} failed: {e:?}",
                                draft_path.display()
                            ))
                        },
                    )?,
                )
            }
            None => None,
        };
        // The KV cache IS the context: clamp it against the declared VRAM
        // ceiling before any request runs, so the cache can never outgrow the
        // budget the operator set. The model is loaded already, so its real
        // dimensions are known - the clamp is exact, not a guess.
        let mut opts = opts.clone();
        if let Some(budget) = opts.vram_budget_bytes {
            let n_embd = u32::try_from(model.n_embd()).unwrap_or(0);
            let n_layer = u32::try_from(model.n_layer()).unwrap_or(0);
            opts.n_ctx = clamp_n_ctx(opts.n_ctx, Some(budget), n_embd, n_layer, opts.kv_quant);
        }
        // Vision chat: load the configured mmproj projector against the text
        // model. A configured-but-failed projector is a loud load error —
        // never a silent text-only start (the request gate would answer 400
        // for image parts on a model the operator believes is multimodal).
        #[cfg(feature = "vision")]
        let mtmd = match opts.mmproj_path.as_deref() {
            Some(mmproj_path) => {
                MtmdContext::void_logs();
                let mtmd =
                    MtmdContext::init_from_file(mmproj_path, &model, MtmdContextParams::default())
                        .map_err(|e| {
                            LlmError::Load(format!(
                                "mmproj load {} failed: {e:?}",
                                mmproj_path.display()
                            ))
                        })?;
                if !mtmd.supports_vision() {
                    return Err(LlmError::Load(format!(
                        "mmproj {} carries no vision encoder",
                        mmproj_path.display()
                    )));
                }
                Some(Mutex::new(mtmd))
            }
            None => None,
        };
        // Honest refusal, not silent ignoring: the operator configured the
        // MoE expert cache but this build compiled the wiring out — the
        // knobs would otherwise be dropped on the floor.
        #[cfg(not(feature = "moe-cache"))]
        if opts.moe_cache.is_configured() {
            return Err(LlmError::Load(
                "[llm] moe_cache configured but this build lacks the llm-worker `moe-cache` feature (rebuild with --features llm-moe-cache)".to_owned(),
            ));
        }
        // Honest refusal, not silent ignoring: the operator configured the
        // spec-decode block but this build compiled the wiring out - the
        // knobs would otherwise be dropped on the floor.
        #[cfg(not(feature = "spec-decode"))]
        if opts.spec_decode.is_some() {
            return Err(LlmError::Load(
                "[llm] spec_decode configured but this build lacks the llm-worker `spec-decode` feature (rebuild with --features llm-spec-decode)".to_owned(),
            ));
        }
        #[cfg(not(feature = "vision"))]
        if opts.mmproj_path.is_some() {
            // Honest refusal, not silent ignoring: the operator asked for a
            // multimodal pipeline and this build cannot serve one.
            return Err(LlmError::Load(
                "mmproj configured but this build lacks the llm-worker `vision` feature (vendor link caveat; rebuild with --features llm-vision)".to_owned(),
            ));
        }
        Ok(Self {
            backend,
            model,
            #[cfg(feature = "vision")]
            mtmd,
            #[cfg(feature = "spec-decode")]
            spec_draft_model,
            prefix_kv: Mutex::new(prefix_kv::PrefixKvStore::new(opts.prefix_kv)),
            opts,
            abort: Arc::default(),
        })
    }

    fn render(&self, req: &ChatRequest) -> Result<String, LlmError> {
        let msgs = req
            .messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::System => "system",
                    Role::Tool => "tool",
                };
                LlamaChatMessage::new(role.to_string(), m.content.clone())
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| LlmError::InvalidRequest(format!("bad chat message: {e:?}")))?;
        self.model
            .apply_chat_template(None, &msgs, true)
            .map_err(|e| LlmError::ChatTemplate(format!("{e:?}")))
    }

    /// The one llama.cpp tokenizer call behind the `n_ctx` guard, prompt
    /// planner, logits probe, and `/v1/tokenize` seam. BOS is always added,
    /// matching the existing chat prefill path exactly.
    fn tokenize_text(&self, text: &str) -> Result<Vec<LlamaToken>, LlmError> {
        self.model
            .str_to_token(text, AddBos::Always)
            .map_err(|e| LlmError::Tokenizer(format!("{e:?}")))
    }

    /// Worker messages as the OpenAI-shaped JSON array the chat-tools
    /// template layer consumes (`REQ-3`): tool roles, assistant `tool_calls`
    /// and `tool_call_id` round-trip here; empty content on an
    /// assistant-with-tool_calls serializes as `null`.
    fn openai_messages(req: &ChatRequest) -> String {
        let messages = req
            .messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::System => "system",
                    Role::Tool => "tool",
                };
                let mut obj = serde_json::json!({ "role": role });
                if m.content.is_empty() && !m.tool_calls.is_empty() {
                    obj["content"] = serde_json::Value::Null;
                } else {
                    obj["content"] = m.content.clone().into();
                }
                if let Some(id) = &m.tool_call_id {
                    obj["tool_call_id"] = id.clone().into();
                }
                if !m.tool_calls.is_empty() {
                    obj["tool_calls"] = serde_json::Value::Array(
                        m.tool_calls
                            .iter()
                            .map(|tc| {
                                serde_json::json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments,
                                    },
                                })
                            })
                            .collect(),
                    );
                }
                obj
            })
            .collect::<Vec<_>>();
        serde_json::to_string(&messages).unwrap_or_else(|_| "[]".to_owned())
    }

    fn plan_prompt(&self, req: &ChatRequest) -> Result<PromptPlan, LlmError> {
        if let Some(tools_json) = req.tools_json.as_deref() {
            let messages_json = parse_messages_oaicompat(&Self::openai_messages(req))
                .map_err(|e| LlmError::InvalidRequest(format!("bad tool messages: {e:?}")))?;
            let templates = ChatTemplates::from_model(&self.model, None)
                .map_err(|e| LlmError::ChatTemplate(format!("{e:?}")))?;
            let mut apply = ChatApplyParams::new(messages_json).with_tools(tools_json);
            apply = if req.tool_choice_none {
                apply.with_tool_choice(ToolChoice::None)
            } else {
                apply.with_tool_choice(ToolChoice::Auto)
            };
            let params = templates
                .apply(&apply)
                .map_err(|e| LlmError::ChatTemplate(format!("{e:?}")))?;
            let tokens = params
                .tokenize_prompt(&self.model, AddBos::Always)
                .map_err(|e| LlmError::Tokenizer(format!("{e:?}")))?;
            let grammar_head = params.grammar_sampler(&self.model);
            return Ok(PromptPlan {
                prompt: params.prompt.clone(),
                tokens,
                chat_params: Some(params),
                grammar_head,
            });
        }
        // Grammar-only constraint: raw GBNF wins, then `json_schema`
        // (converted here so a non-convertible schema surfaces as an
        // `InvalidRequest` the route maps to an honest 400), then the
        // generic any-JSON grammar for `json_object`.
        let grammar = if let Some(grammar) = req.grammar.as_deref() {
            Some(grammar.to_owned())
        } else if let Some(schema) = req.json_schema.as_deref() {
            Some(json_schema_to_grammar(schema, false).map_err(|e| {
                LlmError::InvalidRequest(format!("json_schema is not convertible: {e:?}"))
            })?)
        } else if req.json_object {
            Some(JSON_GBNF.to_owned())
        } else {
            None
        };
        let grammar_head = grammar
            .map(|grammar| {
                LlamaSampler::try_grammar(&self.model, &grammar, "root")
                    .map_err(|e| LlmError::InvalidRequest(format!("invalid grammar: {e:?}")))
            })
            .transpose()?;
        let prompt = self.render(req)?;
        let tokens = self.tokenize_text(&prompt)?;
        Ok(PromptPlan {
            prompt,
            tokens,
            chat_params: None,
            grammar_head,
        })
    }

    /// Vision prefill (mtmd): decode the request's image attachments into
    /// bitmaps, tokenize the marker-bearing prompt into text+image chunks,
    /// and evaluate them into `ctx` (logits left on the final token, so
    /// sampling starts immediately). Returns the KV position after the
    /// prompt. Requires an mmproj projector; image content on a text-only
    /// model is the explicit [`LlmError::Vision`] refusal — never a
    /// flattened or silently dropped image (`REQ-8`).
    #[cfg(feature = "vision")]
    fn eval_images(
        &self,
        ctx: &mut LlamaContext<'_>,
        prompt: &str,
        req: &ChatRequest,
    ) -> Result<(i32, usize, u64), LlmError> {
        let Some(mtmd) = self.mtmd.as_ref() else {
            return Err(LlmError::Vision(
                "image content requires an mmproj projector; this model is text-only".to_owned(),
            ));
        };
        let mut mtmd = mtmd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut bitmaps = Vec::new();
        for message in &req.messages {
            for image in &message.images {
                if image.is_empty() {
                    return Err(LlmError::InvalidRequest(
                        "empty image attachment".to_owned(),
                    ));
                }
                // `from_buf` sniffs the container format (stb_image);
                // a client-sent payload the projector cannot decode is a
                // request problem, not a server one.
                bitmaps.push(MtmdBitmap::from_buf(&mtmd, &image.bytes).map_err(|e| {
                    LlmError::InvalidRequest(format!("image attachment not decodable: {e}"))
                })?);
            }
        }
        let refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();
        // `add_special = true` matches the text path's `AddBos::Always`;
        // `parse_special = true` so chat-template specials in the rendered
        // prompt tokenize as specials, exactly as `str_to_token` did.
        let text = MtmdInputText::new(prompt, true, true);
        let mut chunks = MtmdInputChunks::new();
        mtmd.tokenize(&text, &refs, &mut chunks)
            .map_err(|e| LlmError::Tokenizer(format!("vision tokenize failed: {e:?}")))?;
        let mut n_past = 0i32;
        let n_batch = i32::try_from(ctx.n_batch()).unwrap_or(i32::MAX);
        let projector_start = Instant::now();
        mtmd.eval_chunks(ctx, &chunks, 0, 0, n_batch, true, &mut n_past)
            .map_err(|e| LlmError::Context(format!("vision eval failed: {e:?}")))?;
        let projector_ms = duration_ms(projector_start.elapsed()).max(1);
        Ok((
            n_past,
            usize::try_from(n_past).unwrap_or(usize::MAX),
            projector_ms,
        ))
    }

    /// Non-`vision` build: every image request is the explicit refusal
    /// (feature documented in `Cargo.toml`; no image is ever flattened or
    /// dropped silently).
    #[cfg(not(feature = "vision"))]
    fn eval_images(
        &self,
        _ctx: &mut LlamaContext<'_>,
        _prompt: &str,
        _req: &ChatRequest,
    ) -> Result<(i32, usize, u64), LlmError> {
        // Signature parity with the `vision` variant keeps the call site
        // cfg-free; `self` is deliberately unused here.
        let _ = self;
        Err(LlmError::Vision(
            "this build has no vision support (llm-worker `vision` feature off; vendor link caveat, see Cargo.toml)"
                .to_owned(),
        ))
    }

    /// The llama.cpp context params: the (clamped) context size, the
    /// threads, and the KV cache's element type + placement. The `MoE`
    /// expert-cache knobs ride along when this build compiles `moe-cache`.
    fn context_params(&self) -> LlamaContextParams {
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.opts.n_ctx))
            .with_n_threads(i32::try_from(self.opts.threads).unwrap_or(i32::MAX))
            .with_n_threads_batch(i32::try_from(self.opts.threads).unwrap_or(i32::MAX))
            .with_cache_type_k(ggml_type(self.opts.kv_quant))
            .with_cache_type_v(ggml_type(self.opts.kv_quant))
            .with_offload_kqv(self.opts.offload_kqv);
        #[cfg(feature = "moe-cache")]
        let params = self.apply_moe_cache(params);
        params
    }

    /// The Moe expert-cache knobs: safe wrapper builders only (never a raw
    /// struct write; `unsafe_code = "forbid"`). `bytes` via the crate's own
    /// `with_moe_cache_size`, the CPU share via the vendored `1100` patch's
    /// `with_moe_cache_cpu_share`.
    #[cfg(feature = "moe-cache")]
    fn apply_moe_cache(&self, params: LlamaContextParams) -> LlamaContextParams {
        let moe = self.opts.moe_cache;
        let bytes = moe
            .bytes
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(0);
        let params = params.with_moe_cache_size(bytes);
        match moe.cpu_share {
            Some(share) => params.with_moe_cache_cpu_share(share),
            None => params,
        }
    }

    /// Plain-text prefill with the two opt-in KV policies
    /// (TASK-llm-kv-spill-policy, TASK-llm-prefix-kv-reuse):
    ///
    /// - Over-budget prompt policy at the `clamp_n_ctx` seam: `Refuse`
    ///   (default) is the historical named failure — byte-identical;
    ///   `DropOldest` (lossy) permanently drops the oldest prompt tokens:
    ///   a diagnostic KV snapshot is written, the resident cache is cleared,
    ///   and only the newest window is decoded. Generation does NOT attend
    ///   to the dropped prefix; the loss is reported on the response path.
    /// - Prefix/KV reuse: a verified identity key + matching hashed token
    ///   prefix restores the captured sequence state and skips the prefill
    ///   entirely; a miss decodes normally and captures the state.
    ///
    /// Speculative runs never reach here (their own prefill in
    /// `run_speculative` opts out: draft state and a restored snapshot are
    /// not proven compatible), and image prefill bypasses both policies.
    fn prefill_text(
        &self,
        ctx: &mut LlamaContext<'_>,
        req: &ChatRequest,
        prompt_tokens: &[LlamaToken],
    ) -> Result<(i32, usize, PrefillReport), LlmError> {
        let per_token = kv_cache_bytes_per_token(
            u32::try_from(self.model.n_embd()).unwrap_or(0),
            u32::try_from(self.model.n_layer()).unwrap_or(0),
            self.opts.kv_quant,
        );
        // A spilled prompt keeps this many context slots for decode; a
        // resident window that fills n_ctx generates zero tokens.
        let generation_reserve = req.max_tokens.unwrap_or(512);
        let spill = kv_spill::plan_prompt_kv(
            self.opts.kv_spill,
            prompt_tokens.len(),
            self.opts.n_ctx,
            per_token,
            generation_reserve,
        )
        .map_err(LlmError::Context)?;
        if let Some(plan) = spill {
            let mut report = PrefillReport::default();
            let pos = self.drop_oldest_prefix(ctx, prompt_tokens, &plan, &mut report)?;
            return Ok((pos, prompt_tokens.len(), report));
        }

        // Prefix/KV reuse lookup: only with a verified identity key and an
        // active store; a hit restores the sequence state and skips the
        // whole prefill decode.
        if let Some(identity) = req.prefix_kv_identity.as_deref() {
            let mut store = self
                .prefix_kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if store.active() {
                let prefix_hash = prefix_kv::hash_tokens(prompt_tokens);
                let count = u32::try_from(prompt_tokens.len()).unwrap_or(u32::MAX);
                let hit = store.get(identity, prefix_hash, count);
                if let Some(state) = hit {
                    let restore_start = Instant::now();
                    let copied = ctx.state_seq_set_data_ext(state, 0, 0);
                    let restore_micros =
                        u64::try_from(restore_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                    if copied == state.len() {
                        let (hits, misses) = (store.hits(), store.misses());
                        return Ok((
                            i32::try_from(prompt_tokens.len()).unwrap_or(i32::MAX),
                            prompt_tokens.len(),
                            PrefillReport {
                                prefix_hit: true,
                                hits,
                                misses,
                                restore_micros,
                                ..PrefillReport::default()
                            },
                        ));
                    }
                    // A partial restore is a silent corruption risk: fall
                    // back to the full decode (and report it as a miss).
                }
                let decode_start = Instant::now();
                Self::decode_span(ctx, prompt_tokens, 0)?;
                let prefill_micros =
                    u64::try_from(decode_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                // Capture the fresh sequence state into the store (bounded
                // LRU; oversized snapshots are dropped by the store).
                let size = ctx.state_seq_get_size_ext(0, 0);
                let mut buf = vec![0_u8; size];
                let captured = ctx.state_seq_get_data_ext(&mut buf, 0, 0);
                buf.truncate(captured);
                store.put(identity, prefix_hash, count, buf);
                let (hits, misses) = (store.hits(), store.misses());
                return Ok((
                    i32::try_from(prompt_tokens.len()).unwrap_or(i32::MAX),
                    prompt_tokens.len(),
                    PrefillReport {
                        prefix_hit: false,
                        hits,
                        misses,
                        prefill_micros,
                        ..PrefillReport::default()
                    },
                ));
            }
        }

        // The historical path, byte-for-byte: one decode over the prompt.
        Self::decode_span(ctx, prompt_tokens, 0)?;
        Ok((
            i32::try_from(prompt_tokens.len()).unwrap_or(i32::MAX),
            prompt_tokens.len(),
            PrefillReport::default(),
        ))
    }

    /// Decode `tokens` into `ctx` at positions `start_pos..`, logits on the
    /// last token. The plain prefill's exact batching (one batch, seq 0).
    fn decode_span(
        ctx: &mut LlamaContext<'_>,
        tokens: &[LlamaToken],
        start_pos: usize,
    ) -> Result<(), LlmError> {
        let mut batch = LlamaBatch::new(tokens.len().max(1), 1);
        for (i, &tok) in tokens.iter().enumerate() {
            batch
                .add(
                    tok,
                    i32::try_from(start_pos + i).unwrap_or(i32::MAX),
                    &[0],
                    i + 1 == tokens.len(),
                )
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
        Ok(())
    }

    /// The lossy `DropOldest` arm: process the oldest dropped prefix in
    /// `n_ctx`-sized pages, write a diagnostic KV snapshot to a temp file,
    /// clear the resident KV, and process the newest resident window fresh.
    /// The snapshot is never restored: those prompt tokens are permanently
    /// out of attention. Generation-only mode, explicitly warned on the
    /// response path (never advertised as full-prompt correctness).
    fn drop_oldest_prefix(
        &self,
        ctx: &mut LlamaContext<'_>,
        prompt_tokens: &[LlamaToken],
        plan: &kv_spill::SpillPlan,
        report: &mut PrefillReport,
    ) -> Result<i32, LlmError> {
        let label = self.backend_id();
        let spill_file = SpillFile::create(label)?;
        let n_ctx = self.opts.n_ctx as usize;
        let spilled = usize::try_from(plan.tokens_spilled).unwrap_or(0);
        // The oldest prefix, in processing pages.
        let mut processed = 0_usize;
        while processed < spilled {
            let end = (processed + n_ctx).min(spilled);
            Self::decode_span(ctx, &prompt_tokens[processed..end], processed)?;
            processed = end;
        }
        // Write a diagnostic snapshot of the dropped prefix (never read
        // back), then clear the resident cache.
        let size = ctx.state_seq_get_size_ext(0, 0);
        let mut buf = vec![0_u8; size];
        let copied = ctx.state_seq_get_data_ext(&mut buf, 0, 0);
        buf.truncate(copied);
        spill_file.write(&buf)?;
        let _ = ctx.clear_kv_cache_seq(Some(0), None, None);
        // The newest resident window, fresh at relative positions 0..
        let resident = &prompt_tokens[spilled..];
        Self::decode_span(ctx, resident, 0)?;
        report.spill = Some(kv_spill::SpillStats {
            events: 1,
            bytes: plan.spill_bytes,
            pages: plan.pages,
            tokens_spilled: plan.tokens_spilled,
        });
        report.spill_path = Some(spill_file.path().display().to_string());
        Ok(i32::try_from(resident.len()).unwrap_or(i32::MAX))
    }

    #[allow(clippy::too_many_lines)]
    fn run(
        &self,
        req: &ChatRequest,
        mut sink: Option<&mut dyn FnMut(&str)>,
    ) -> Result<ChatResponse, LlmError> {
        if req.messages.is_empty() {
            return Err(LlmError::InvalidRequest("no messages".to_string()));
        }
        let max_tokens = req.max_tokens.unwrap_or(512);
        let temperature = req.temperature.unwrap_or(0.7);
        let start = Instant::now();
        let generation = self.abort.begin();

        // `REQ-3`: constrained generation — tools take the model's
        // tool-capable chat template (grammar + per-family output parser);
        // grammar-only constraints (raw grammar, json_schema, json_object)
        // ride the simple render plus a GBNF grammar sampler as chain head.
        let plan = self.plan_prompt(req)?;

        let n_images: usize = req.messages.iter().map(|m| m.images.len()).sum();
        // Model-based speculative decoding (TASK-llm-speculative-model-draft):
        // resolved against compiled truth + config + the request knob before
        // any hook/context work; the plain path below stays byte-for-byte
        // unchanged when this resolves to `None`.
        #[cfg(feature = "spec-decode")]
        if let Some((settings, request)) = self.resolve_spec(req, n_images)? {
            return self.run_speculative(req, sink, plan, settings, request);
        }

        let mut hook = prepare_hook(&self.opts, &plan.tokens)?;
        let mut pending: Vec<SpecToken> = Vec::new();
        let chat_params = plan.chat_params;
        let grammar_head = plan.grammar_head;

        let mut ctx = self
            .model
            .new_context(&self.backend, self.context_params())
            .map_err(|e| LlmError::Context(format!("{e:?}")))?;

        // Prefill: plain text decodes the tokenized prompt through the two
        // opt-in KV policies (prefix reuse, spill); image content goes
        // through the projector (tokenize + eval chunks in one call).
        // `pos` continues from wherever the prefill left the KV cache.
        let prefill_start = Instant::now();
        let (mut pos, prompt_len, prefill, projector_ms) = if n_images == 0 {
            let (pos, len, report) = self.prefill_text(&mut ctx, req, &plan.tokens)?;
            (pos, len, report, None)
        } else {
            let (pos, len, projector_ms) = self.eval_images(&mut ctx, &plan.prompt, req)?;
            (pos, len, PrefillReport::default(), Some(projector_ms))
        };
        let prefill_ms = duration_ms(prefill_start.elapsed()).max(projector_ms.unwrap_or(0));
        // Response-path reporting (mirrors the spec stats): spill events
        // are counted, never silent; prefix reuse reports hit/miss and the
        // prefill-latency delta.
        if let Some(spill) = prefill.spill {
            eprintln!(
                "{} to {}",
                spill.loss_warning(),
                prefill.spill_path.as_deref().unwrap_or("<unknown>")
            );
        }
        if prefill.prefix_hit || prefill.prefill_micros > 0 {
            eprintln!(
                "prefix kv reuse: hit {} ({} hit(s), {} miss(es) cumulative), \
                 prefill_us {} restore_us {}",
                prefill.prefix_hit,
                prefill.hits,
                prefill.misses,
                prefill.prefill_micros,
                prefill.restore_micros
            );
        }

        let seed = req.seed.map_or_else(wallclock_seed, |seed| {
            u32::try_from(seed).unwrap_or(u32::MAX)
        });
        let sampler = self.sampler_chain(req, grammar_head, temperature, seed);

        let mut text = String::new();
        let mut generated = 0u32;
        let mut drafted = 0u32;
        let mut accepted = 0u32;
        let mut step = LlamaBatch::new(1, 1);
        let decode_start = Instant::now();
        let mut sampler_elapsed = Duration::ZERO;
        while generated < max_tokens {
            // Abort checkpoint: the per-token decode returns to this loop, so
            // checking here stops generation one token after `abort` fires —
            // no FFI-level abort needed.
            if self.abort.aborted_since(generation) {
                break;
            }
            if pos >= i32::try_from(self.opts.n_ctx).unwrap_or(i32::MAX) {
                break;
            }
            let sample_start = Instant::now();
            let tok = sampler.sample(&ctx, 0);
            sampler_elapsed = sampler_elapsed.saturating_add(sample_start.elapsed());
            if self.model.is_eog_token(tok) {
                break;
            }
            let (step_drafted, step_accepted) =
                observe_speculative(hook.as_mut(), &mut pending, tok)?;
            drafted = drafted.saturating_add(step_drafted);
            accepted = accepted.saturating_add(step_accepted);
            let bytes = self
                .model
                .token_to_bytes(tok, Special::Plaintext)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
            let piece = String::from_utf8_lossy(&bytes);
            text.push_str(&piece);
            if let Some(s) = sink.as_deref_mut() {
                s(&piece);
            }
            generated += 1;
            step.clear();
            step.add(tok, pos, &[0], true)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
            pos += 1;
            ctx.decode(&mut step)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
        }
        let decode_ms = duration_ms(decode_start.elapsed());
        let sampler_ms = duration_ms(sampler_elapsed).min(decode_ms);

        // `REQ-3`: parse tool calls out of a tool-constrained reply with
        // the template's own per-family parser; the parsed content also
        // replaces the raw text (reasoning wrappers stripped).
        let (tool_calls, text) = match chat_params.as_ref().filter(|_| !req.tool_choice_none) {
            Some(params) => parse_tool_output(params, &text),
            None => (Vec::new(), text),
        };

        let millis = duration_ms(start.elapsed()).max(prefill_ms.saturating_add(decode_ms));
        Ok(ChatResponse {
            backend_id: self.backend_id().to_string(),
            text,
            tokens: generated,
            prompt_tokens: u32::try_from(prompt_len).unwrap_or(u32::MAX),
            tool_calls,
            millis,
            prefill_ms,
            decode_ms,
            sampler_ms,
            projector_ms,
            drafted,
            accepted,
        })
    }

    /// Sampler chain for one request: the optional grammar head first
    /// (already trigger/prefill-correct when it came from a tool template;
    /// a raw-grammar head constrains generated output only), then the
    /// wired `REQ-3` knobs in llama.cpp `common` order (dry → penalties →
    /// `top_k` → `top_p` → typical → `min_p` → xtc → temperature → dist).
    fn sampler_chain(
        &self,
        req: &ChatRequest,
        grammar_head: Option<LlamaSampler>,
        temperature: f32,
        seed: u32,
    ) -> LlamaSampler {
        let knobs = &req.sampler;
        let mut chain: Vec<LlamaSampler> = Vec::new();
        if let Some(head) = grammar_head {
            chain.push(head);
        }
        if knobs
            .dry_multiplier
            .is_some_and(|multiplier| multiplier > 0.0)
        {
            // The breakers are compile-time literals: `dry`'s interior-NUL
            // panic path is unreachable here.
            chain.push(LlamaSampler::default().dry(
                &self.model,
                knobs.dry_multiplier.unwrap_or(0.0),
                knobs.dry_base.unwrap_or(1.75),
                i32::try_from(knobs.dry_allowed_length.unwrap_or(2)).unwrap_or(i32::MAX),
                -1,
                DRY_BREAKERS,
            ));
        }
        if let Some(penalty) = knobs.repeat_penalty {
            chain.push(LlamaSampler::penalties_simple(
                self.model.n_vocab(),
                -1,
                penalty,
            ));
        }
        if let Some(k) = knobs.top_k {
            chain.push(LlamaSampler::top_k(k));
        }
        if let Some(p) = knobs.top_p {
            chain.push(LlamaSampler::top_p(p, SAMPLER_MIN_KEEP));
        }
        if let Some(p) = knobs.typical_p {
            chain.push(LlamaSampler::typical(p, SAMPLER_MIN_KEEP));
        }
        if let Some(p) = knobs.min_p {
            chain.push(LlamaSampler::min_p(p, SAMPLER_MIN_KEEP));
        }
        if let Some(probability) = knobs
            .xtc_probability
            .filter(|probability| *probability > 0.0)
        {
            chain.push(LlamaSampler::xtc(
                probability,
                XTC_THRESHOLD,
                SAMPLER_MIN_KEEP,
                seed,
            ));
        }
        match knobs.dynatemp_range.filter(|range| *range > 0.0) {
            Some(range) => chain.push(LlamaSampler::temp_ext(
                temperature,
                range,
                knobs.dynatemp_exponent.unwrap_or(1.0),
            )),
            None => chain.push(LlamaSampler::temp(temperature)),
        }
        chain.push(LlamaSampler::dist(seed));
        LlamaSampler::chain_simple(chain)
    }
}
/// One greedy decode step of a [`LlmPipeline::logits_topk`] dump.
#[derive(Debug, Clone)]
pub struct LogitsStep {
    /// Top-k `(token id, logit)` pairs, logit-descending; ties break to the
    /// lower token id, so a fixed prompt/model/seed produces a byte-identical
    /// dump (the input of the per-patch prefill-logit KLD gate).
    pub top_k: Vec<(u32, f32)>,
    /// Greedy token selected at this step (argmax of the full vocabulary).
    pub sampled: u32,
}

/// Deterministic greedy logit dump for a fixed prompt.
#[derive(Debug, Clone)]
pub struct LogitsDump {
    /// Prompt length after tokenization (includes the BOS token).
    pub prompt_tokens: u32,
    /// Vocabulary size (`n_vocab`): the logit space the top-k came from.
    pub n_vocab: u32,
    /// One entry per generated token (`max_tokens`, fewer on early EOG).
    pub steps: Vec<LogitsStep>,
    /// Backend identity string (same vocabulary as `LlmPipeline::backend_id`).
    pub backend_id: String,
}

/// Fallback seed for unseeded requests: wall-clock seconds xor nanoseconds
/// (same derivation as before request-controlled seeds existed).
fn wallclock_seed() -> u32 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| {
        u32::try_from(d.as_secs()).unwrap_or(u32::MAX) ^ d.subsec_nanos()
    })
}

/// Parse a tool-constrained reply with the template's per-family parser
/// (`REQ-3`). Returns the parsed calls plus the reply's plain content
/// (reasoning-stripped). A parse failure is not an error: the model simply
/// did not produce a recognizable tool-call envelope, so the raw text
/// stands and no calls are reported.
fn parse_tool_output(params: &ChatParams, text: &str) -> (Vec<ToolCallOut>, String) {
    let Ok(message_json) = params.parse(text, false) else {
        return (Vec::new(), text.to_owned());
    };
    let Ok(message) = serde_json::from_str::<serde_json::Value>(&message_json) else {
        return (Vec::new(), text.to_owned());
    };
    let tool_calls = message
        .get("tool_calls")
        .and_then(serde_json::Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .filter_map(|call| {
                    let name = call
                        .pointer("/function/name")
                        .and_then(serde_json::Value::as_str)?;
                    Some(ToolCallOut {
                        name: name.to_owned(),
                        arguments: call
                            .pointer("/function/arguments")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("{}")
                            .to_owned(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let content = message
        .get("content")
        .and_then(serde_json::Value::as_str)
        .map_or_else(|| text.to_owned(), str::to_owned);
    (tool_calls, content)
}

impl LlmPipeline for LlamaCppLlm {
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, LlmError> {
        self.run(req, None)
    }

    fn complete_stream(
        &self,
        req: &ChatRequest,
        sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        self.run(req, Some(sink))
    }

    fn abort(&self) {
        self.abort.abort();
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
        let tokens = self.tokenize_text(prompt)?;
        if tokens.is_empty() {
            return Err(LlmError::InvalidRequest(
                "prompt tokenized to zero tokens".to_owned(),
            ));
        }
        if u64::try_from(tokens.len()).unwrap_or(u64::MAX) >= u64::from(self.opts.n_ctx) {
            return Err(LlmError::Context(format!(
                "prompt ({} tokens) fills n_ctx ({})",
                tokens.len(),
                self.opts.n_ctx
            )));
        }
        let mut ctx = self
            .model
            .new_context(&self.backend, self.context_params())
            .map_err(|e| LlmError::Context(format!("{e:?}")))?;
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        for (i, &tok) in tokens.iter().enumerate() {
            batch
                .add(
                    tok,
                    i32::try_from(i).unwrap_or(i32::MAX),
                    &[0],
                    i + 1 == tokens.len(),
                )
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| LlmError::Decode(format!("{e:?}")))?;

        // The prefill batch marked only its last entry `logits = true`, so
        // that is the row `get_logits_ith` may read; after the next single-
        // token decode it is row 0 again.
        let mut logits_row = i32::try_from(tokens.len() - 1).unwrap_or(i32::MAX);
        let pos_start = i32::try_from(tokens.len()).unwrap_or(i32::MAX);
        let pos_end = pos_start.saturating_add(i32::try_from(max_tokens).unwrap_or(i32::MAX));
        let mut steps = Vec::new();
        let mut step = LlamaBatch::new(1, 1);
        for pos in pos_start..pos_end {
            let logits = ctx.get_logits_ith(logits_row);
            let mut ranked: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .map(|(id, &logit)| (u32::try_from(id).unwrap_or(u32::MAX), logit))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            ranked.truncate(top_k);
            let sampled = ranked[0].0;
            let sampled_token = LlamaToken::new(i32::try_from(sampled).unwrap_or(i32::MAX));
            if self.model.is_eog_token(sampled_token) {
                break;
            }
            steps.push(LogitsStep {
                top_k: ranked,
                sampled,
            });
            step.clear();
            step.add(sampled_token, pos, &[0], true)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
            ctx.decode(&mut step)
                .map_err(|e| LlmError::Decode(format!("{e:?}")))?;
            logits_row = 0;
        }
        Ok(LogitsDump {
            prompt_tokens: u32::try_from(tokens.len()).unwrap_or(u32::MAX),
            n_vocab: u32::try_from(self.model.n_vocab()).unwrap_or(u32::MAX),
            steps,
            backend_id: self.backend_id().to_owned(),
        })
    }

    fn tokenize(&self, request: &TokenizeRequest) -> Result<TokenizeResult, LlmError> {
        let text = match (&request.prompt, request.messages.is_empty()) {
            (Some(prompt), true) => prompt.clone(),
            (None, false) => self.render(&ChatRequest {
                model: request.model.clone(),
                messages: request.messages.clone(),
                ..ChatRequest::default()
            })?,
            _ => {
                return Err(LlmError::InvalidRequest(
                    "provide exactly one of `prompt` or `messages`".to_owned(),
                ));
            }
        };
        let tokens = self.tokenize_text(&text)?;
        if tokens.is_empty() {
            return Err(LlmError::InvalidRequest(
                "prompt tokenized to zero tokens".to_owned(),
            ));
        }
        if u64::try_from(tokens.len()).unwrap_or(u64::MAX) >= u64::from(self.opts.n_ctx) {
            return Err(LlmError::Context(format!(
                "prompt ({} tokens) fills n_ctx ({})",
                tokens.len(),
                self.opts.n_ctx
            )));
        }
        let ids = tokens
            .iter()
            .map(|&token| {
                u32::try_from(token.0)
                    .map_err(|_| LlmError::Decode(format!("negative token id {}", token.0)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let count = u32::try_from(ids.len()).unwrap_or(u32::MAX);
        Ok(TokenizeResult { tokens: ids, count })
    }
    fn backend_id(&self) -> &'static str {
        if cfg!(feature = "llm-cuda") {
            "llama-cpp-cuda"
        } else {
            "llama-cpp-vulkan"
        }
    }
}
