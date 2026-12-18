//! Deterministic Ash token sampling and the shared generation-stop loop.
//!
//! Callers supply committed logits and UTF-8-safe token pieces. This module
//! owns parameter validation, top-k/top-p selection, seeded categorical
//! sampling, EOS/max/context stops and cancellation checkpoints. It does not
//! load a model or fabricate logits.

// size-allow: 480
// Sampler, generation loop and synthetic contract fixtures share one file.

use honkbox_llm_worker::{ChatMessage, ChatRequest, LlmError, RequestCancel, Role};
use std::time::{SystemTime, UNIX_EPOCH};

use super::state::check_cancel;

const DEFAULT_TEMPERATURE: f32 = 0.7;
const DEFAULT_MAX_TOKENS: u32 = 512;

/// Why a completed generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopCause {
    /// An EOS token was selected; it is not emitted or counted.
    Eos,
    /// The requested generated-token cap was reached.
    MaxTokens,
}

/// Completed synthetic generation accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generated {
    /// Concatenated UTF-8-safe token pieces.
    pub text: String,
    /// Number of emitted non-EOS tokens.
    pub tokens: u32,
    /// Terminal stop reason.
    pub stop: StopCause,
}

/// Request-independent stop bounds supplied by the model runtime.
#[derive(Debug, Clone, Copy)]
pub struct StopRules<'a> {
    /// Total prompt plus generated context capacity.
    pub context_limit: u32,
    /// Tokenizer EOS IDs.
    pub eos: &'a [u32],
}

/// Reject request fields Ash cannot honor yet.
///
/// Validation happens before prefill or device work. Every unsupported
/// field (sampler knobs, constraints, tool/image message payloads and
/// zero-token requests) is named in the returned
/// [`LlmError::InvalidRequest`].
pub fn validate_request(req: &ChatRequest) -> Result<(), LlmError> {
    if req.messages.is_empty() {
        return Err(LlmError::InvalidRequest("messages is required".to_owned()));
    }
    validate_messages(&req.messages)?;
    if req.max_tokens == Some(0) {
        return Err(LlmError::InvalidRequest(
            "max_tokens must be positive".to_owned(),
        ));
    }
    for (field, present) in [
        ("min_p", req.sampler.min_p.is_some()),
        ("typical_p", req.sampler.typical_p.is_some()),
        ("repeat_penalty", req.sampler.repeat_penalty.is_some()),
        ("xtc_probability", req.sampler.xtc_probability.is_some()),
        ("dry_multiplier", req.sampler.dry_multiplier.is_some()),
        ("dry_base", req.sampler.dry_base.is_some()),
        (
            "dry_allowed_length",
            req.sampler.dry_allowed_length.is_some(),
        ),
        ("dynatemp_range", req.sampler.dynatemp_range.is_some()),
        ("dynatemp_exponent", req.sampler.dynatemp_exponent.is_some()),
        ("grammar", req.grammar.is_some()),
        ("json_schema", req.json_schema.is_some()),
        ("json_object", req.json_object),
        ("tools_json", req.tools_json.is_some()),
        ("tool_choice_none", req.tool_choice_none),
    ] {
        if present {
            return Err(unsupported(field));
        }
    }
    let temperature = req.temperature.unwrap_or(DEFAULT_TEMPERATURE);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(LlmError::InvalidRequest(
            "temperature must be finite and non-negative".to_owned(),
        ));
    }
    if let Some(top_p) = req.sampler.top_p
        && (!top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p == 0.0)
    {
        return Err(LlmError::InvalidRequest(
            "top_p must be finite and in (0, 1]".to_owned(),
        ));
    }
    Ok(())
}

/// Reject message payloads Ash cannot render: tools and image attachments.
fn validate_messages(messages: &[ChatMessage]) -> Result<(), LlmError> {
    for (index, message) in messages.iter().enumerate() {
        for (field, present) in [
            ("role=tool", message.role == Role::Tool),
            ("tool_calls", !message.tool_calls.is_empty()),
            ("tool_call_id", message.tool_call_id.is_some()),
            ("images", !message.images.is_empty()),
        ] {
            if present {
                return Err(unsupported(&format!("messages[{index}].{field}")));
            }
        }
    }
    Ok(())
}

fn unsupported(field: &str) -> LlmError {
    LlmError::InvalidRequest(format!("ash-llm does not support {field} yet"))
}

/// One request's reusable sampler and deterministic random stream.
#[derive(Debug)]
pub struct TokenSampler {
    temperature: f32,
    top_k: Option<i32>,
    top_p: f32,
    max_tokens: u32,
    rng: SplitMix64,
    order: Vec<usize>,
    weights: Vec<f32>,
}

impl TokenSampler {
    /// Validate a request and construct its sampler.
    pub fn from_request(req: &ChatRequest) -> Result<Self, LlmError> {
        validate_request(req)?;
        let seed = req.seed.unwrap_or_else(entropy_seed);
        Ok(Self {
            temperature: req.temperature.unwrap_or(DEFAULT_TEMPERATURE),
            top_k: req.sampler.top_k,
            top_p: req.sampler.top_p.unwrap_or(1.0),
            max_tokens: req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            rng: SplitMix64::new(seed),
            order: Vec::new(),
            weights: Vec::new(),
        })
    }

    /// Whether this sampler always takes the highest-scoring token.
    #[must_use]
    #[allow(clippy::float_cmp)] // Exact equality matches `sample`'s greedy branch.
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    /// Select one token from committed logits.
    ///
    /// `-infinity` masks are preserved; NaN, positive infinity and an
    /// all-masked row are invalid. Temperature zero is greedy and ignores the
    /// random stream. Stochastic sampling applies top-k, then the smallest
    /// pre-temperature nucleus reaching `top_p`, then temperature.
    #[allow(clippy::float_cmp)] // Exact equality is required for lowest-id tie-breaking.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, LlmError> {
        if logits.is_empty() {
            return Err(LlmError::Decode("logits must be non-empty".to_owned()));
        }
        let mut finite = false;
        for logit in logits {
            if logit.is_nan() || *logit == f32::INFINITY {
                return Err(LlmError::Decode(
                    "logits must not contain NaN or positive infinity".to_owned(),
                ));
            }
            finite |= logit.is_finite();
        }
        if !finite {
            return Err(LlmError::Decode(
                "logits must contain at least one finite value".to_owned(),
            ));
        }
        if self.temperature == 0.0 {
            let mut best = 0;
            for token in 1..logits.len() {
                if logits[token] > logits[best] || (logits[token] == logits[best] && token < best) {
                    best = token;
                }
            }
            return token_id(best);
        }

        self.order.clear();
        self.order.extend(0..logits.len());
        self.order.sort_by(|left, right| {
            logits[*right]
                .total_cmp(&logits[*left])
                .then_with(|| left.cmp(right))
        });
        if let Some(top_k) = self.top_k.filter(|value| *value > 0) {
            let keep = usize::try_from(top_k)
                .unwrap_or(usize::MAX)
                .min(self.order.len());
            self.order.truncate(keep);
        }

        let maximum = logits[self.order[0]];
        self.weights.clear();
        self.weights.extend(
            self.order
                .iter()
                .map(|token| (logits[*token] - maximum).exp()),
        );
        let pre_total = sum_f32(&self.weights);
        let target = self.top_p * pre_total;
        let mut cumulative = 0.0;
        let mut keep = self.weights.len();
        for (index, weight) in self.weights.iter().enumerate() {
            cumulative += weight;
            if cumulative >= target {
                keep = index + 1;
                break;
            }
        }
        self.order.truncate(keep);
        self.weights.truncate(keep);

        for (index, token) in self.order.iter().enumerate() {
            self.weights[index] = ((logits[*token] - maximum) / self.temperature).exp();
        }
        let total = sum_f32(&self.weights);
        let draw = self.rng.next_unit();
        cumulative = 0.0;
        for (token, weight) in self.order.iter().zip(&self.weights) {
            cumulative += weight;
            if draw < f64::from(cumulative / total) {
                return token_id(*token);
            }
        }
        token_id(*self.order.last().expect("non-empty nucleus"))
    }

    /// Run the shared stop/cancellation loop over caller-produced logits.
    ///
    /// `next_logits(step)` returns the committed row for that generated-token
    /// step. `decode(token)` returns one UTF-8-safe piece; tokenizers that
    /// produce partial UTF-8 bytes must buffer them before calling this loop.
    pub fn generate<L, D>(
        &mut self,
        prompt_tokens: u32,
        rules: StopRules<'_>,
        cancel: &RequestCancel,
        mut next_logits: L,
        mut decode: D,
        mut sink: Option<&mut dyn FnMut(&str)>,
    ) -> Result<Generated, LlmError>
    where
        L: FnMut(u32) -> Result<Vec<f32>, LlmError>,
        D: FnMut(u32) -> Result<String, LlmError>,
    {
        check_cancel(cancel)?;
        if prompt_tokens >= rules.context_limit
            || self.max_tokens > rules.context_limit - prompt_tokens
        {
            return Err(LlmError::Context(format!(
                "prompt ({prompt_tokens}) plus max_tokens ({}) exceeds context ({})",
                self.max_tokens, rules.context_limit
            )));
        }
        let mut text = String::new();
        let mut generated = 0;
        while generated < self.max_tokens {
            check_cancel(cancel)?;
            let logits = next_logits(generated)?;
            check_cancel(cancel)?;
            let token = self.sample(&logits)?;
            check_cancel(cancel)?;
            if rules.eos.contains(&token) {
                check_cancel(cancel)?;
                return Ok(Generated {
                    text,
                    tokens: generated,
                    stop: StopCause::Eos,
                });
            }
            let piece = decode(token)?;
            check_cancel(cancel)?;
            text.push_str(&piece);
            if !piece.is_empty()
                && let Some(emit) = sink.as_deref_mut()
            {
                emit(&piece);
                check_cancel(cancel)?;
            }
            generated += 1;
        }
        check_cancel(cancel)?;
        Ok(Generated {
            text,
            tokens: generated,
            stop: StopCause::MaxTokens,
        })
    }
}

fn token_id(token: usize) -> Result<u32, LlmError> {
    u32::try_from(token).map_err(|_| LlmError::Decode("token id exceeds u32".to_owned()))
}

fn sum_f32(values: &[f32]) -> f32 {
    values.iter().sum()
}

fn entropy_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            duration.as_secs() ^ u64::from(duration.subsec_nanos())
        })
}

/// Original dependency-free `SplitMix64` stream.
#[derive(Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_unit(&mut self) -> f64 {
        // The shifted value has at most 53 bits, so this cast is exact.
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

#[cfg(test)]
#[path = "sampling/tests.rs"]
mod tests;
