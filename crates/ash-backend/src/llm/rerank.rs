//! Synthetic scalar rerank head over A1 pooled vectors.
//!
//! ponytail: host-f32 dot product over caller-owned vectors. No GGUF reader,
//! device, route/DTO, ranker process or cross-request state; a ranker artifact
//! stays opt-in and unknown. Ordering mirrors the server's `scored_result`:
//! score descending, original index breaks ties, `top_n` cuts the tail.

use crate::VkError;
use crate::llm::encoder::{ADMITTED_WIDTH, DTYPE_F32};

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(message.into())
}

/// One candidate after scalar scoring, still identified by input position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankedCandidate {
    /// Position in the caller's input order.
    pub index: usize,
    /// Deterministic f32 head score.
    pub score: f32,
}

/// Score A1 pooled vectors with one caller-owned f32 scalar head.
///
/// Every input is borrowed and every refusal names its cause; a missing
/// vector is refused, never scored as zero. Nothing is stored between calls.
pub fn rank(
    vectors: &[Option<&[f32]>],
    head: &[f32],
    bias: f32,
    dtype: u32,
    top_n: Option<usize>,
) -> Result<Vec<RankedCandidate>, VkError> {
    if dtype != DTYPE_F32 {
        return Err(invalid(format!(
            "rerank: pooled dtype {dtype} not admitted, expected F32 ({DTYPE_F32})"
        )));
    }
    if !bias.is_finite() {
        return Err(invalid("rerank: bias must be finite"));
    }
    if head.len() != ADMITTED_WIDTH {
        return Err(invalid(format!(
            "rerank: head dimension {} not admitted, expected {ADMITTED_WIDTH}",
            head.len()
        )));
    }
    for (position, value) in head.iter().enumerate() {
        if !value.is_finite() {
            return Err(invalid(format!("rerank: head[{position}] is not finite")));
        }
    }

    let mut ranked = Vec::with_capacity(vectors.len());
    for (index, vector) in vectors.iter().enumerate() {
        let vector = vector
            .ok_or_else(|| invalid(format!("rerank: candidate {index} has no pooled vector")))?;
        if vector.len() != ADMITTED_WIDTH {
            return Err(invalid(format!(
                "rerank: candidate {index} dimension {} not admitted, expected {ADMITTED_WIDTH}",
                vector.len()
            )));
        }
        for (position, value) in vector.iter().enumerate() {
            if !value.is_finite() {
                return Err(invalid(format!(
                    "rerank: candidate {index} vector[{position}] is not finite"
                )));
            }
        }
        let mut score = bias;
        for (&value, &weight) in vector.iter().zip(head) {
            score += value * weight;
        }
        if !score.is_finite() {
            return Err(invalid(format!(
                "rerank: candidate {index} score is not finite"
            )));
        }
        ranked.push(RankedCandidate { index, score });
    }

    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.index.cmp(&b.index))
    });
    ranked.truncate(top_n.unwrap_or(ranked.len()).min(ranked.len()));
    Ok(ranked)
}
