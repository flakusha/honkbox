//! Device-free pooling and normalisation for encoder-only embeddings.
//!
//! ponytail: host f32 only; no second model graph, route, cache or DTO here.

use crate::VkError;

/// Which rows of a `tokens × dim` matrix form the embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolMode {
    /// Average all valid token rows.
    Mean,
    /// Use the first valid token row.
    Cls,
    /// Use the last valid token row.
    Last,
}

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(message.into())
}

/// Pool caller-supplied rows with an explicit valid-token mask.
pub fn pool_rows(
    rows: &[f32],
    tokens: usize,
    dim: usize,
    valid: &[bool],
    mode: PoolMode,
) -> Result<Vec<f32>, VkError> {
    if tokens == 0 || dim == 0 {
        return Err(invalid("pool: tokens and dim must be non-zero"));
    }
    let expected = tokens
        .checked_mul(dim)
        .ok_or_else(|| invalid("pool: row length overflow"))?;
    if rows.len() != expected {
        return Err(invalid("pool: rows length must equal tokens*dim"));
    }
    if valid.len() != tokens {
        return Err(invalid("pool: valid mask length must equal tokens"));
    }
    let selected: Vec<usize> = match mode {
        PoolMode::Mean => (0..tokens).filter(|&index| valid[index]).collect(),
        PoolMode::Cls => valid.iter().position(|&flag| flag).into_iter().collect(),
        PoolMode::Last => valid.iter().rposition(|&flag| flag).into_iter().collect(),
    };
    if selected.is_empty() {
        return Err(invalid("pool: no valid tokens"));
    }

    let mut out = vec![0.0_f32; dim];
    for &token in &selected {
        let start = token * dim;
        for (index, value) in out.iter_mut().enumerate() {
            *value += rows[start + index];
        }
    }
    if mode == PoolMode::Mean {
        let count = u16::try_from(selected.len())
            .map_err(|_| invalid("pool: token count exceeds 65535"))?;
        let divisor = f32::from(count);
        for value in &mut out {
            *value /= divisor;
        }
    }
    Ok(out)
}

/// L2-normalise one embedding; zero vectors follow the existing first-basis policy.
pub fn l2_normalize(vector: &mut [f32]) -> Result<(), VkError> {
    if vector.is_empty() {
        return Err(invalid("pool: empty vector"));
    }
    let squared = vector.iter().try_fold(0.0_f32, |sum, &value| {
        let square = value * value;
        if square.is_finite() {
            Ok(sum + square)
        } else {
            Err(invalid("pool: non-finite input"))
        }
    })?;
    if !squared.is_finite() {
        return Err(invalid("pool: norm overflow"));
    }
    if squared == 0.0 {
        vector[0] = 1.0;
        for value in &mut vector[1..] {
            *value = 0.0;
        }
        return Ok(());
    }
    let norm = squared.sqrt();
    for value in vector.iter_mut() {
        *value /= norm;
    }
    Ok(())
}

#[cfg(test)]
#[path = "embedding_pool/tests.rs"]
mod tests;
