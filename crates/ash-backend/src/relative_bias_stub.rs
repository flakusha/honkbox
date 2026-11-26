//! Disconnected CPU relative-position bias / ALiBi contract.
//!
//! This is a host-only primitive for the next Ash wave (Inkling-2 DSpark,
//! Krea 2 MMDiT). It is not wired into the crate module tree, a route, a
//! shader or a checkpoint loader. Every function is stateless and works over
//! caller-owned plain `f32` slices; no device, pipeline or cross-call state is
//! touched.
//!
//! Two additive-bias builders are provided:
//!
//! - [`alibi_bias`] for causal self-attention, from [`alibi_slopes`];
//! - [`bucketed_bias`] for symmetric clipped-distance tables.
//!
//! [`compose_additive_mask`] is the single explicit place where a bias matrix
//! and an attention mask combine, so consumers never guess the addition
//! order. All refusals are named variants in [`RelativeBiasError`] and convert
//! to the crate's `VkError::Device` convention.

// Shapes and slopes come from callers; f32 casts are intentional here.
#![allow(clippy::cast_precision_loss)]

use crate::VkError;

/// Largest head count accepted by [`alibi_slopes`].
///
/// The constructed slopes are exact powers of two down to `2^-128`, still
/// representable as a non-zero (subnormal) `f32`.
pub const MAX_HEADS: usize = 128;

/// Named refusals raised by the relative-bias primitives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelativeBiasError {
    /// A slope list cannot be built from zero heads.
    ZeroHeads,
    /// The requested head count exceeds [`MAX_HEADS`].
    TooManyHeads {
        /// Rejected head count.
        heads: usize,
    },
    /// A caller-supplied slope or bias value was not finite.
    NonFinite {
        /// Name of the offending input field.
        field: &'static str,
    },
    /// Causal attention needs equal query and key lengths.
    QueryKeyLengthMismatch {
        /// Query rows supplied.
        seq_q: usize,
        /// Key rows supplied.
        seq_k: usize,
    },
    /// Two flat matrices supplied to composition had different lengths.
    LengthMismatch {
        /// Length of the mask input.
        actual: usize,
        /// Length required by the bias input.
        expected: usize,
    },
    /// A bucket table needs at least one bias value.
    InvalidBuckets {
        /// Rejected bucket count (the bias-table length).
        buckets: usize,
    },
}

impl std::fmt::Display for RelativeBiasError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroHeads => write!(f, "relative_bias: heads must be non-zero"),
            Self::TooManyHeads { heads } => {
                write!(f, "relative_bias: heads {heads} exceeds {MAX_HEADS}")
            }
            Self::NonFinite { field } => write!(f, "relative_bias: {field} must be finite"),
            Self::QueryKeyLengthMismatch { seq_q, seq_k } => {
                write!(f, "relative_bias: seq_q {seq_q} must equal seq_k {seq_k}")
            }
            Self::LengthMismatch { actual, expected } => {
                write!(f, "relative_bias: length {actual} must be {expected}")
            }
            Self::InvalidBuckets { buckets } => {
                write!(f, "relative_bias: bucket count {buckets} must be positive")
            }
        }
    }
}

impl std::error::Error for RelativeBiasError {}

impl From<RelativeBiasError> for VkError {
    fn from(error: RelativeBiasError) -> Self {
        VkError::Device(error.to_string())
    }
}

/// Geometric ALiBi slopes, one per head in head-major order.
///
/// Head `h` gets the exact power of two `2^-(h+1)`. For the power-of-two head
/// counts used by the ALiBi paper this is the classic `1/2, 1/4, 1/8, ...`
/// sequence; other counts extend it deterministically.
pub fn alibi_slopes(heads: usize) -> Result<Vec<f32>, RelativeBiasError> {
    if heads == 0 {
        return Err(RelativeBiasError::ZeroHeads);
    }
    if heads > MAX_HEADS {
        return Err(RelativeBiasError::TooManyHeads { heads });
    }
    let mut slopes = Vec::with_capacity(heads);
    let mut slope = 0.5f32;
    for _ in 0..heads {
        slopes.push(slope);
        slope *= 0.5;
    }
    Ok(slopes)
}

/// Additive causal ALiBi bias laid out `[head, seq_q, seq_k]`.
///
/// For head `h`, query row `i` and key column `j`:
///
/// - `j <= i` receives `-slopes[h] * (i - j)`;
/// - `j > i` receives `f32::NEG_INFINITY` (the causal exclusion).
///
/// `seq_q` must equal `seq_k` and every slope must be finite.
pub fn alibi_bias(
    slopes: &[f32],
    seq_q: usize,
    seq_k: usize,
) -> Result<Vec<f32>, RelativeBiasError> {
    if !slopes.iter().all(|slope| slope.is_finite()) {
        return Err(RelativeBiasError::NonFinite { field: "slopes" });
    }
    if seq_q != seq_k {
        return Err(RelativeBiasError::QueryKeyLengthMismatch { seq_q, seq_k });
    }
    let mut out = Vec::new();
    for &slope in slopes {
        for i in 0..seq_q {
            for j in 0..seq_k {
                out.push(if j <= i {
                    -slope * (i - j) as f32
                } else {
                    f32::NEG_INFINITY
                });
            }
        }
    }
    Ok(out)
}

/// Symmetric bucketed relative bias laid out `[seq_q, seq_k]`.
///
/// The distance `|i - j|` is clipped to `buckets - 1`, which indexes
/// `bias_values`. Distances at or beyond the last bucket share its value, so
/// the table needs no separate `max_distance` parameter. Query and key
/// lengths may differ (cross-attention).
pub fn bucketed_bias(
    seq_q: usize,
    seq_k: usize,
    bias_values: &[f32],
) -> Result<Vec<f32>, RelativeBiasError> {
    let buckets = bias_values.len();
    if buckets == 0 {
        return Err(RelativeBiasError::InvalidBuckets { buckets });
    }
    if !bias_values.iter().all(|value| value.is_finite()) {
        return Err(RelativeBiasError::NonFinite {
            field: "bias_values",
        });
    }
    let last = buckets - 1;
    let mut out = Vec::new();
    for i in 0..seq_q {
        for j in 0..seq_k {
            out.push(bias_values[i.abs_diff(j).min(last)]);
        }
    }
    Ok(out)
}

/// Elementwise additive composition of a bias matrix and an attention mask.
///
/// Both inputs are flat `[rows, cols]` matrices in the same order. A mask
/// entry of `f32::NEG_INFINITY` excludes that position; finite mask entries
/// shift scores alongside the bias. No implicit mask is applied.
pub fn compose_additive_mask(bias: &[f32], mask: &[f32]) -> Result<Vec<f32>, RelativeBiasError> {
    if bias.len() != mask.len() {
        return Err(RelativeBiasError::LengthMismatch {
            actual: mask.len(),
            expected: bias.len(),
        });
    }
    Ok(bias.iter().zip(mask).map(|(&b, &m)| b + m).collect())
}

#[cfg(test)]
#[path = "relative_bias_stub/tests.rs"]
mod tests;
