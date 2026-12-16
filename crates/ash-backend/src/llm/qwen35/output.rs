//! Caller-owned Qwen3.5 output-head projection.

use super::{Qwen35DenseWeights, Qwen35Geometry, area, require_finite, require_len};
use crate::VkError;
use crate::dit::block::matmul_rows;
use crate::matmul::MatMul;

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

/// Shared shape validation for both projection twins: returns
/// `(rows, vocab, hidden)` or the first rejection `project_logits`
/// has always produced.
fn projection_dims(
    hidden_rows: &[f32],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Result<(usize, usize, usize), VkError> {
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
    Ok((rows, vocab, hidden))
}

/// Project final normalized hidden rows into vocabulary logits.
///
/// `output_head` is row-major `[hidden, vocab]`; `None` ties the projection to
/// the `[vocab, hidden]` embedding table.
///
/// This shared projection serves both full prefill and token/chunk decode. No
/// sampler or runtime state is involved.
pub fn project_logits(
    hidden_rows: &[f32],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Result<Vec<f32>, VkError> {
    let (rows, vocab, hidden) = projection_dims(hidden_rows, geometry, weights)?;
    let mut out = vec![0.0; area(rows, vocab, "logits")?];
    match weights.output_head.as_deref() {
        Some(head) => {
            require_len(
                head.len(),
                area(hidden, vocab, "output_head")?,
                "output_head",
            )?;
            require_finite(head, "output_head")?;
            matmul_rows(hidden_rows, head, &mut out, rows, hidden, vocab)?;
        }
        // Tied head: the embedding table is `[vocab, hidden]`, one row per
        // token, so each logit is a dot product rather than a `[hidden, vocab]`
        // matrix product.
        None => {
            for (row, hidden_row) in hidden_rows.chunks_exact(hidden).enumerate() {
                for (token, embedding_row) in weights.embedding.chunks_exact(hidden).enumerate() {
                    out[row * vocab + token] = hidden_row
                        .iter()
                        .zip(embedding_row)
                        .map(|(value, weight)| value * weight)
                        .sum();
                }
            }
        }
    }
    require_finite(&out, "logits")?;
    Ok(out)
}

/// GPU twin of [`project_logits`]: identical validation and result shape,
/// with the projection dispatched on the caller's device-bound [`MatMul`]
/// instead of host loops. GPU errors propagate — there is no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`project_logits`], plus any dispatch or
/// device-admission failure from [`MatMul::run`].
pub fn project_logits_gpu(
    hidden_rows: &[f32],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    let (rows, vocab, hidden) = projection_dims(hidden_rows, geometry, weights)?;
    // ponytail: the tied head is transposed per call; MatMul::run uploads
    // the rhs per call anyway. Cache the transposed head in the caller
    // when per-token upload shows up as a measured bottleneck.
    let storage: Vec<f32>;
    let head: &[f32] = if let Some(head) = weights.output_head.as_deref() {
        require_len(
            head.len(),
            area(hidden, vocab, "output_head")?,
            "output_head",
        )?;
        require_finite(head, "output_head")?;
        head
    } else {
        storage = {
            let mut transposed = vec![0.0; area(hidden, vocab, "output_head")?];
            for (token, embedding_row) in weights.embedding.chunks_exact(hidden).enumerate() {
                for (k, value) in embedding_row.iter().enumerate() {
                    transposed[k * vocab + token] = *value;
                }
            }
            transposed
        };
        &storage
    };
    let out = matmul.run(hidden_rows, head, rows, hidden, vocab)?;
    require_finite(&out, "logits")?;
    Ok(out)
}
