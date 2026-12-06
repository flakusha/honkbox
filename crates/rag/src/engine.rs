//! The query pipeline between retrieval and the answer: request validation,
//! rerank resolution against evidence, cited-context packing and the
//! labelled outcome.

use crate::error::RagError;
use crate::eval::EvalGate;
use crate::index::Index;
use crate::label;
use crate::prompts::{self, Answer, ContextBudget, EXCLUDED_CONTEXT_BUDGET, Passage, Prompt};
use crate::records::Retrieved;
use crate::seams::Reranker;

/// Citations returned when a request names none.
pub const TOP_K_DEFAULT: usize = 5;
/// Most citations one answer carries.
pub const TOP_K_MAX: usize = 20;
/// Longest question, in characters.
pub const MAX_QUERY_CHARS: usize = 2000;
/// Answer tokens generated when a request names none.
pub const DEFAULT_ANSWER_TOKENS: u32 = 512;
/// Most answer tokens a request may ask for.
pub const MAX_ANSWER_TOKENS: u32 = 2048;

/// One cited chunk: enough to open the exact span of the source document.
#[derive(Debug, Clone, PartialEq)]
pub struct Citation {
    /// Rank of the chunk for this question, starting at 1 (its `[n]`).
    pub rank: usize,
    /// Chunk id (`<document id>#<ordinal>`).
    pub chunk_id: String,
    /// Document the chunk belongs to.
    pub document_id: String,
    /// Source reference of the document, as ingested.
    pub source: String,
    /// Position of the chunk within its document.
    pub ordinal: u32,
    /// Start of the chunk in the document text, in characters.
    pub char_start: usize,
    /// End of the chunk (exclusive), in characters.
    pub char_end: usize,
    /// Fused retrieval score, or the reranker score when reranked.
    pub score: f32,
    /// Whether the chunk's text is inside the prompt.
    pub in_context: bool,
    /// Why the chunk was left out of the prompt (`None` when inside).
    pub excluded_reason: Option<&'static str>,
}

/// Everything the answerer needs, plus the citations the answer will carry.
#[derive(Debug, Clone, PartialEq)]
pub struct Context {
    /// Whether a reranker reordered the candidates.
    pub reranked: bool,
    /// The top chunks in final rank order.
    pub citations: Vec<Citation>,
    /// The bounded prompt.
    pub prompt: Prompt,
}

/// The complete result of one question.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryOutcome {
    /// Citations in final rank order.
    pub citations: Vec<Citation>,
    /// The generated answer, when a backend produced one.
    pub answer: Option<Answer>,
    /// Citation numbers the answer text actually uses.
    pub cited: Vec<u32>,
    /// Honesty label (`stub`, `unevaluated`, `evaluated:passed`, …).
    pub label: &'static str,
    /// Whether a reranker reordered the candidates.
    pub reranked: bool,
}

/// A question must hold at least one non-whitespace character and at most
/// [`MAX_QUERY_CHARS`] characters.
pub fn validate_query(query: &str) -> Result<(), RagError> {
    let chars = query.chars().count();
    if query.trim().is_empty() {
        Err(RagError::InvalidQuery(
            "query is required: at least one non-whitespace character".to_owned(),
        ))
    } else if chars > MAX_QUERY_CHARS {
        Err(RagError::InvalidQuery(format!(
            "query is {chars} characters; at most {MAX_QUERY_CHARS}"
        )))
    } else {
        Ok(())
    }
}

/// `top_k` must lie in `1..=TOP_K_MAX` and `max_tokens` in
/// `1..=MAX_ANSWER_TOKENS`.
pub fn validate_limits(top_k: usize, max_tokens: u32) -> Result<(), RagError> {
    if !(1..=TOP_K_MAX).contains(&top_k) {
        return Err(RagError::InvalidParameter(format!(
            "top_k must be 1..={TOP_K_MAX}, got {top_k}"
        )));
    }
    if !(1..=MAX_ANSWER_TOKENS).contains(&max_tokens) {
        return Err(RagError::InvalidParameter(format!(
            "max_tokens must be 1..={MAX_ANSWER_TOKENS}, got {max_tokens}"
        )));
    }
    Ok(())
}

/// Whether this question is reranked. An explicit `rerank: false` and a
/// request without a reranker never rerank; an explicit `rerank: true`
/// without a reranker is refused by name; otherwise the eval verdict that
/// matches the configured reranker decides (`true` only when it passed).
pub fn resolve_rerank(
    requested: Option<bool>,
    gate: Option<EvalGate>,
    reranker: Option<&dyn Reranker>,
) -> Result<bool, RagError> {
    match (reranker, requested) {
        (_, Some(false)) | (None, None) => Ok(false),
        (None, Some(true)) => Err(RagError::RerankUnavailable(
            "rerank was requested but no reranker is configured; see GET /v1/capabilities rerank"
                .to_owned(),
        )),
        (Some(_), requested) => Ok(requested.unwrap_or(gate == Some(EvalGate::Passed))),
    }
}

/// Apply `rerank_scores` (when the question was reranked), cut to `top_k`,
/// pack the prompt and build the citations. Chunks that do not fit the
/// budget stay cited with their identity and a named reason.
pub fn prepare(
    index: &Index,
    query: &str,
    mut hits: Vec<Retrieved>,
    rerank_scores: Option<&[f32]>,
    top_k: usize,
    max_tokens: u32,
    budget: ContextBudget,
) -> Result<Context, RagError> {
    let reranked = rerank_scores.is_some();
    if let Some(scores) = rerank_scores {
        index.rerank(&mut hits, scores)?;
    }
    hits.truncate(top_k);
    let nonce = prompts::passage_nonce(
        index.id(),
        query,
        hits.first().map_or("", |hit| hit.chunk_id.as_str()),
    );
    let chunks = index.chunks();
    let passages: Vec<Passage<'_>> = hits
        .iter()
        .enumerate()
        .map(|(rank, hit)| {
            let chunk = &chunks[hit.chunk].chunk;
            Passage {
                number: u32::try_from(rank + 1).unwrap_or(u32::MAX),
                chunk_id: &chunk.id,
                text: &chunk.text,
            }
        })
        .collect();
    let (prompt, included) = prompts::pack(query, &passages, &nonce, max_tokens, budget)?;
    let citations = hits
        .iter()
        .zip(&included)
        .enumerate()
        .map(|(rank, (hit, inside))| {
            let chunk = &chunks[hit.chunk].chunk;
            Citation {
                rank: rank + 1,
                chunk_id: chunk.id.clone(),
                document_id: chunk.document_id.clone(),
                source: chunk.source.clone(),
                ordinal: chunk.ordinal,
                char_start: chunk.char_start,
                char_end: chunk.char_end,
                score: hit.score,
                in_context: *inside,
                excluded_reason: (!*inside).then_some(EXCLUDED_CONTEXT_BUDGET),
            }
        })
        .collect();
    Ok(Context {
        reranked,
        citations,
        prompt,
    })
}

/// Complete a question: the citations the answer really uses, and the label
/// (`stub` for a stub backend, otherwise the matching eval `gate`).
pub fn finalize(context: Context, gate: Option<EvalGate>, answer: Option<Answer>) -> QueryOutcome {
    let stub = answer
        .as_ref()
        .is_some_and(|answer| label::is_stub(&answer.backend));
    let cited = answer.as_ref().map_or_else(Vec::new, |answer| {
        prompts::cited_numbers(&answer.text, context.prompt.passages)
    });
    QueryOutcome {
        label: label::evidence_label(stub, gate),
        reranked: context.reranked,
        citations: context.citations,
        answer,
        cited,
    }
}

#[cfg(test)]
mod tests;
