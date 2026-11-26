//! Caller-owned Qwen3.5 output-head projection.

use super::{Qwen35DenseWeights, Qwen35Geometry, area, require_finite, require_len};
use crate::VkError;
use crate::dit::block::matmul_rows;

/// Project final normalized hidden rows into vocabulary logits.
///
/// `output_head = None` ties the projection to the embedding table. The result is
/// `[tokens.len(), vocab]` row-major; no sampler or runtime state is involved.
pub fn logits(
    tokens: &[u32],
    valid: &[bool],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Result<Vec<f32>, VkError> {
    let hidden_rows = super::prefill(tokens, valid, geometry, weights)?;
    project_logits(&hidden_rows, geometry, weights)
}

/// Project final normalized hidden rows into vocabulary logits.
///
/// This shared projection serves both full prefill and token/chunk decode. No
/// sampler or runtime state is involved.
pub fn project_logits(
    hidden_rows: &[f32],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Result<Vec<f32>, VkError> {
    geometry.validate()?;
    let hidden = geometry.hidden;
    let vocab = weights.embedding.len().checked_div(hidden).unwrap_or(0);
    if vocab == 0 || weights.embedding.len() != vocab.checked_mul(hidden).unwrap_or(0) {
        return Err(super::invalid(
            "embedding",
            "must be a non-empty [vocab, hidden] table",
        ));
    }
    let rows = hidden_rows.len().checked_div(hidden).unwrap_or(0);
    if rows == 0 || hidden_rows.len() != rows.checked_mul(hidden).unwrap_or(0) {
        return Err(super::invalid(
            "hidden_rows",
            "must be non-empty [rows, hidden]",
        ));
    }
    require_finite(hidden_rows, "hidden_rows")?;
    let head = weights.output_head.as_deref().unwrap_or(&weights.embedding);
    require_len(
        head.len(),
        area(vocab, hidden, "output_head")?,
        "output_head",
    )?;
    require_finite(head, "output_head")?;

    let mut out = vec![0.0; area(rows, vocab, "logits")?];
    matmul_rows(hidden_rows, head, &mut out, rows, hidden, vocab)?;
    require_finite(&out, "logits")?;
    Ok(out)
}
