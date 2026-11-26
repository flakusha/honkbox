//! Test-facing seam for the shared Qwen3.5 `tokens -> [T, D]` producer.
//!
//! The landed `llm::qwen35::prefill` remains the only implementation; this
//! `produce` delegate only pins the conditioner-facing call shape, final-RMSNorm
//! output, causal/padding behaviour, attention/KV parity and named errors.
//! `lib.rs` declares the module under `ash-llm`, but production calls `prefill`
//! directly, so `produce` has no production consumer.

use crate::VkError;
use crate::llm::qwen35::{Qwen35DenseWeights, Qwen35Geometry, prefill};

/// Produce final-RMSNorm hidden rows with the shared Qwen3.5 prefill backend.
///
/// Rows are `[tokens.len(), geometry.hidden]` in row-major order. The caller
/// owns tokens, validity, geometry and weights; no LM head or request cache is
/// created. Validation and [`VkError`] values are delegated unchanged.
pub fn produce(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Result<Vec<f32>, VkError> {
    prefill(tokens, valid, geometry, weights)
}

#[cfg(test)]
#[path = "qwen35_prefill_stub/tests.rs"]
mod tests;
