// size-allow: 360
//! MOSS conditioning binding — Qwen35 template, caller states and shared prefill.
//!
//! This module owns the MOSS conditioning seam: render the prompt through the
//! shared Qwen35 chat template, bind final-normed `[T,4096]` hidden rows, and
//! expose the causal/padding mask. `condition` binds caller-supplied rows;
//! `condition_with_qwen_prefill` uses the shared Qwen prefill producer. No fake
//! values, LM head or request state. JSON layout prompts stay raw text.

use crate::VkError;
use crate::dit::block::matmul_rows;
#[cfg(feature = "ash-llm")]
use crate::llm::qwen35::{Qwen35DenseWeights, Qwen35Geometry, prefill};
use crate::moss_manifest::MossManifest;
use crate::tokenizer::{ChatMessage, ChatRole, Tokenizer, TokenizerError};
use std::borrow::Cow;
use std::fmt;

/// Researched Qwen3.5 hidden width consumed by MOSS.
pub const MOSS_TEXT_WIDTH: usize = 4096;
/// Researched MOSS template-token ceiling; over-limit input is refused.
pub const MOSS_MAX_TOKENS: usize = 4096;

/// Named failures from the MOSS conditioning contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MossConditioningError {
    /// Caller-supplied geometry cannot be evaluated.
    InvalidSpec(String),
    /// Empty prompt would produce conditioning with no user content.
    EmptyPrompt,
    /// Shared tokenizer/template refused the prompt.
    Tokenizer(TokenizerError),
    /// Shared Qwen prefill refused the template tokens or caller weights.
    Prefill(String),
    /// Hidden-state buffer is empty.
    ZeroRows,
    /// Buffer length is not a whole number of text-width rows.
    WidthMismatch {
        /// Declared width.
        width: usize,
        /// Remainder after splitting into rows.
        remainder: usize,
    },
    /// Template produced more tokens than the supplied hidden rows.
    RowMismatch {
        /// Template token count.
        tokens: usize,
        /// Hidden-state row count.
        rows: usize,
    },
    /// Hidden rows exceed the declared token ceiling.
    TooManyRows {
        /// Declared ceiling.
        limit: usize,
        /// Hidden-state row count.
        actual: usize,
    },
    /// Hidden state is not finite; no silent replacement is made.
    NonFinite {
        /// Flat index of the offending f32.
        index: usize,
    },
}

impl fmt::Display for MossConditioningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(message) => write!(f, "invalid MOSS conditioning spec: {message}"),
            Self::EmptyPrompt => f.write_str("MOSS prompt is empty"),
            Self::Tokenizer(error) => write!(f, "MOSS tokenizer: {error}"),
            Self::Prefill(message) => write!(f, "MOSS Qwen prefill: {message}"),
            Self::ZeroRows => f.write_str("MOSS hidden states have no rows"),
            Self::WidthMismatch { width, remainder } => {
                write!(
                    f,
                    "MOSS hidden states are not {width}-wide rows ({remainder} trailing values)"
                )
            }
            Self::RowMismatch { tokens, rows } => {
                write!(
                    f,
                    "MOSS template produced {tokens} tokens but only {rows} hidden rows"
                )
            }
            Self::TooManyRows { limit, actual } => {
                write!(f, "MOSS hidden rows {actual} exceed limit {limit}")
            }
            Self::NonFinite { index } => {
                write!(f, "MOSS hidden state at flat index {index} is not finite")
            }
        }
    }
}

impl std::error::Error for MossConditioningError {}

/// Geometry of one MOSS conditioning binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MossConditioningSpec {
    /// Width of each caller-supplied hidden-state row.
    pub text_width: usize,
    /// Maximum number of template tokens and hidden rows.
    pub max_tokens: usize,
}

impl Default for MossConditioningSpec {
    fn default() -> Self {
        Self {
            text_width: MOSS_TEXT_WIDTH,
            max_tokens: MOSS_MAX_TOKENS,
        }
    }
}

impl MossConditioningSpec {
    /// Bind the real MOSS text width inferred by an admitted manifest.
    ///
    /// The 4096-token ceiling stays fixed; a manifest that infers any other
    /// text width is refused instead of silently conditioning at a guessed
    /// width. Headers alone never imply a runnable model.
    pub fn from_manifest(manifest: &MossManifest) -> Result<Self, MossConditioningError> {
        if manifest.geometry.text_width != MOSS_TEXT_WIDTH {
            return Err(MossConditioningError::InvalidSpec(format!(
                "manifest text_width {} does not match MOSS width {MOSS_TEXT_WIDTH}",
                manifest.geometry.text_width
            )));
        }
        Ok(Self {
            text_width: MOSS_TEXT_WIDTH,
            max_tokens: MOSS_MAX_TOKENS,
        })
    }

    fn validate(self) -> Result<(), MossConditioningError> {
        if self.text_width == 0 {
            return Err(MossConditioningError::InvalidSpec(
                "text_width must be nonzero".to_owned(),
            ));
        }
        if self.max_tokens == 0 {
            return Err(MossConditioningError::InvalidSpec(
                "max_tokens must be nonzero".to_owned(),
            ));
        }
        Ok(())
    }
}

/// One bound MOSS prompt. Hidden values remain borrowed from the caller.
#[derive(Debug, Clone)]
pub struct MossConditioning<'a> {
    /// Template token IDs, including control tokens.
    pub token_ids: Vec<u32>,
    /// Final-normed rows, borrowed from the caller or owned by the prefill path.
    pub hidden: Cow<'a, [f32]>,
    /// Row-major `rows × rows` mask: `true` means visible.
    pub mask: Vec<bool>,
    /// Total hidden rows, including padding.
    pub rows: usize,
    /// Width of each hidden row.
    pub width: usize,
}

impl MossConditioning<'_> {
    /// Number of real (non-padding) template tokens.
    pub fn valid_tokens(&self) -> usize {
        self.token_ids.len()
    }

    /// Whether `key` is visible from `query` under causal + padding masking.
    pub fn visible(&self, query: usize, key: usize) -> bool {
        query < self.valid_tokens()
            && key <= query
            && key < self.valid_tokens()
            && query < self.rows
            && key < self.rows
            && self.mask[query * self.rows + key]
    }

    /// Project final-normed text rows into the flow's model width.
    ///
    /// `projection` is `[self.width, width]` and comes from the operator's
    /// component set; no projection is synthesized. Padding rows are projected
    /// too so flow and mask keep the same row count.
    pub fn project_hidden(&self, width: usize, projection: &[f32]) -> Result<Vec<f32>, VkError> {
        if width == 0 {
            return Err(VkError::Device(
                "moss projection: width must be nonzero".into(),
            ));
        }
        let expected = self
            .width
            .checked_mul(width)
            .ok_or_else(|| VkError::Device("moss projection: shape overflow".into()))?;
        if projection.len() != expected {
            return Err(VkError::Device(format!(
                "moss projection: expected {expected} weights, got {}",
                projection.len()
            )));
        }
        let output_len = self
            .rows
            .checked_mul(width)
            .ok_or_else(|| VkError::Device("moss projection: output overflow".into()))?;
        let mut out = vec![0.0; output_len];
        matmul_rows(
            self.hidden.as_ref(),
            projection,
            &mut out,
            self.rows,
            self.width,
            width,
        )?;
        if out.iter().any(|value| !value.is_finite()) {
            return Err(VkError::Device(
                "moss projection: non-finite projected rows".into(),
            ));
        }
        Ok(out)
    }
}

fn encode_prompt(
    tokenizer: &Tokenizer,
    prompt: &str,
    spec: MossConditioningSpec,
) -> Result<Vec<u32>, MossConditioningError> {
    spec.validate()?;
    if prompt.is_empty() {
        return Err(MossConditioningError::EmptyPrompt);
    }
    tokenizer
        .apply_chat_template(
            &[ChatMessage {
                role: ChatRole::User,
                content: prompt.to_owned(),
            }],
            spec.max_tokens,
        )
        .map(|encoded| encoded.ids)
        .map_err(MossConditioningError::Tokenizer)
}

fn validate_hidden(
    hidden: &[f32],
    spec: MossConditioningSpec,
) -> Result<usize, MossConditioningError> {
    if hidden.is_empty() {
        return Err(MossConditioningError::ZeroRows);
    }
    let remainder = hidden.len() % spec.text_width;
    if remainder != 0 {
        return Err(MossConditioningError::WidthMismatch {
            width: spec.text_width,
            remainder,
        });
    }
    let rows = hidden.len() / spec.text_width;
    if rows > spec.max_tokens {
        return Err(MossConditioningError::TooManyRows {
            limit: spec.max_tokens,
            actual: rows,
        });
    }
    if let Some(index) = hidden.iter().position(|value| !value.is_finite()) {
        return Err(MossConditioningError::NonFinite { index });
    }
    Ok(rows)
}

fn bind_encoded(
    token_ids: Vec<u32>,
    hidden: Cow<'_, [f32]>,
    spec: MossConditioningSpec,
) -> Result<MossConditioning<'_>, MossConditioningError> {
    let rows = validate_hidden(hidden.as_ref(), spec)?;
    let tokens = token_ids.len();
    if tokens == 0 || tokens > rows {
        return Err(MossConditioningError::RowMismatch { tokens, rows });
    }
    let mut mask = vec![false; rows * rows];
    for (query, row) in mask.chunks_exact_mut(rows).enumerate().take(tokens) {
        for (key, visible) in row.iter_mut().enumerate().take(query + 1) {
            *visible = key < tokens;
        }
    }
    Ok(MossConditioning {
        token_ids,
        hidden,
        mask,
        rows,
        width: spec.text_width,
    })
}

/// Bind a raw prompt and caller-supplied hidden states into MOSS conditioning.
///
/// The prompt is rendered as one user turn through the shared Qwen35 template;
/// raw JSON layout text is preserved verbatim. Hidden rows may include trailing
/// padding, which is masked out and never synthesized here.
pub fn condition<'a>(
    tokenizer: &Tokenizer,
    prompt: &str,
    hidden: &'a [f32],
    spec: MossConditioningSpec,
) -> Result<MossConditioning<'a>, MossConditioningError> {
    spec.validate()?;
    validate_hidden(hidden, spec)?;
    let token_ids = encode_prompt(tokenizer, prompt, spec)?;
    bind_encoded(token_ids, Cow::Borrowed(hidden), spec)
}

/// Render a prompt, run the shared Qwen prefill, and bind its hidden rows.
///
/// Uses the same tokenizer/template and `bind_encoded` seam as `condition`, so
/// MOSS consumes one hidden-state producer. The returned rows are owned by the
/// conditioning value; no second Qwen runtime, checkpoint or device is touched.
#[cfg(feature = "ash-llm")]
pub fn condition_with_qwen_prefill(
    tokenizer: &Tokenizer,
    prompt: &str,
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
    spec: MossConditioningSpec,
) -> Result<MossConditioning<'static>, MossConditioningError> {
    spec.validate()?;
    if geometry.hidden != spec.text_width {
        return Err(MossConditioningError::InvalidSpec(
            "geometry.hidden must match spec.text_width".to_owned(),
        ));
    }
    if geometry.max_tokens > spec.max_tokens {
        return Err(MossConditioningError::InvalidSpec(
            "geometry.max_tokens exceeds spec.max_tokens".to_owned(),
        ));
    }
    let token_ids = encode_prompt(tokenizer, prompt, spec)?;
    let valid = vec![true; token_ids.len()];
    let hidden = prefill(&token_ids, &valid, geometry, weights)
        .map_err(|error| MossConditioningError::Prefill(error.to_string()))?;
    bind_encoded(token_ids, Cow::Owned(hidden), spec)
}
