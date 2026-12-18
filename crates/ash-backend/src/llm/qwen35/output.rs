//! Caller-owned Qwen3.5 output-head projection.
//!
//! The CPU reference and the device-bound GPU twin share validation.
//! [`prepare_logits`] caches the `[hidden, vocab]` head bytes for repeated
//! [`project_logits_gpu_prepared`] calls.

use super::{Qwen35DenseWeights, Qwen35Geometry, area, require_finite, require_len};
use crate::VkError;
use crate::device::VulkanDevice;
use crate::dit::block::matmul_rows;
use crate::matmul::{MatMul, PreparedMatMul};
use std::borrow::Cow;
use std::sync::Arc;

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
/// Validate the geometry/embedding pair: returns `(vocab, hidden)`.
fn geometry_dims(
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Result<(usize, usize), VkError> {
    geometry.validate()?;
    let hidden = geometry.hidden;
    let vocab = weights.embedding.len().checked_div(hidden).unwrap_or(0);
    if vocab == 0 || weights.embedding.len() != vocab.checked_mul(hidden).unwrap_or(0) {
        return Err(super::invalid(
            "embedding",
            "must be a non-empty [vocab, hidden] table",
        ));
    }
    Ok((vocab, hidden))
}

fn projection_dims(
    hidden_rows: &[f32],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
) -> Result<(usize, usize, usize), VkError> {
    let (vocab, hidden) = geometry_dims(geometry, weights)?;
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

/// Resolve the lm-head rhs as `[hidden, vocab]` in f32 reference layout,
/// transposing the tied embedding table when `output_head` is absent.
fn head_rhs(
    hidden: usize,
    vocab: usize,
    weights: &Qwen35DenseWeights,
) -> Result<Cow<'_, [f32]>, VkError> {
    if let Some(head) = &weights.output_head {
        require_len(
            head.len(),
            area(hidden, vocab, "output_head")?,
            "output_head",
        )?;
        head.require_finite("output_head")?;
        return Ok(head.as_f32_reference());
    }
    let mut transposed = vec![0.0; area(hidden, vocab, "output_head")?];
    for (token, embedding_row) in weights.embedding.chunks_exact(hidden).enumerate() {
        for (k, value) in embedding_row.iter().enumerate() {
            transposed[k * vocab + token] = *value;
        }
    }
    Ok(Cow::Owned(transposed))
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
    match &weights.output_head {
        Some(head) => {
            require_len(
                head.len(),
                area(hidden, vocab, "output_head")?,
                "output_head",
            )?;
            head.require_finite("output_head")?;
            let head = head.as_f32_reference();
            matmul_rows(hidden_rows, &head, &mut out, rows, hidden, vocab)?;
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
    let out = match &weights.output_head {
        Some(super::ProjectionWeight::Q8_0 { bytes, .. }) => {
            matmul.run_q8_0(hidden_rows, bytes, rows, hidden, vocab)?
        }
        Some(super::ProjectionWeight::F32(head_w)) => {
            require_len(
                head_w.len(),
                area(hidden, vocab, "output_head")?,
                "output_head",
            )?;
            require_finite(head_w, "output_head")?;
            matmul.run(hidden_rows, head_w, rows, hidden, vocab)?
        }
        None => {
            let head = head_rhs(hidden, vocab, weights)?;
            matmul.run(hidden_rows, &head, rows, hidden, vocab)?
        }
    };
    require_finite(&out, "logits")?;
    Ok(out)
}

/// Prepare the lm-head rhs once for repeated [`project_logits_gpu_prepared`]
/// calls: the `[hidden, vocab]` bytes (and the tied-table transpose) are done
/// a single time and uploaded once to a resident device buffer instead of per
/// prefill/decode step.
pub fn prepare_logits(
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
    device: Arc<VulkanDevice>,
) -> Result<PreparedMatMul, VkError> {
    let (vocab, hidden) = geometry_dims(geometry, weights)?;
    match &weights.output_head {
        Some(super::ProjectionWeight::Q8_0 { bytes, .. }) => {
            PreparedMatMul::resident_q8_0(device, bytes, hidden, vocab)
        }
        Some(super::ProjectionWeight::F32(head_w)) => {
            require_len(
                head_w.len(),
                area(hidden, vocab, "output_head")?,
                "output_head",
            )?;
            require_finite(head_w, "output_head")?;
            PreparedMatMul::resident(device, head_w, hidden, vocab)
        }
        None => {
            let head = head_rhs(hidden, vocab, weights)?;
            PreparedMatMul::resident(device, &head, hidden, vocab)
        }
    }
}

/// [`project_logits_gpu`] with a head prepared by [`prepare_logits`].
///
/// # Errors
///
/// The same [`VkError`]s as [`project_logits_gpu`], plus any dispatch or
/// device-admission failure from [`MatMul::run_prepared`].
pub fn project_logits_gpu_prepared(
    hidden_rows: &[f32],
    geometry: &Qwen35Geometry,
    weights: &Qwen35DenseWeights,
    matmul: &MatMul,
    head: &PreparedMatMul,
) -> Result<Vec<f32>, VkError> {
    let (rows, _, _) = projection_dims(hidden_rows, geometry, weights)?;
    let out = matmul.run_prepared(head, hidden_rows, rows)?;
    require_finite(&out, "logits")?;
    Ok(out)
}
