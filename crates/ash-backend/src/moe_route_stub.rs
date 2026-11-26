//! Disconnected host-f32 top-k `MoE` router contracts.
//!
//! Qwen3-Next selects ten of 512 experts and softmaxes the selected logits.
//! Inkling-2-Mini selects eight of 128 experts, sigmoid-gates them, then
//! normalizes the selected weights and applies the route scale. This module
//! deliberately performs no expert computation or checkpoint loading.

use crate::VkError;

/// One selected expert, in descending router-score order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertRoute {
    /// Zero-based expert index.
    pub expert: usize,
    /// Normalized (and, for Inkling-2, scaled) gate weight.
    pub weight: f32,
}

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(message.into())
}

fn route(
    logits: &[f32],
    top_k: usize,
    sigmoid: bool,
    route_scale: f32,
) -> Result<Vec<ExpertRoute>, VkError> {
    if logits.is_empty() {
        return Err(invalid("moe route: logits must not be empty"));
    }
    if top_k == 0 || top_k > logits.len() {
        return Err(invalid("moe route: top_k must be in 1..=expert_count"));
    }
    if logits.iter().any(|logit| !logit.is_finite()) {
        return Err(invalid("moe route: logits must be finite"));
    }
    if sigmoid && (!route_scale.is_finite() || route_scale <= 0.0) {
        return Err(invalid(
            "moe route: route_scale must be finite and positive",
        ));
    }

    let mut order: Vec<usize> = (0..logits.len()).collect();
    // Total ordering makes NaNs irrelevant after validation; ties use lower ids.
    order.sort_by(|&left, &right| {
        logits[right]
            .total_cmp(&logits[left])
            .then_with(|| left.cmp(&right))
    });
    order.truncate(top_k);

    let scores: Vec<f32> = order
        .iter()
        .map(|&expert| {
            if sigmoid {
                1.0 / (1.0 + (-logits[expert]).exp())
            } else {
                logits[expert]
            }
        })
        .collect();
    let weights: Vec<f32> = if sigmoid {
        let total: f32 = scores.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(invalid("moe route: gate normalization failed"));
        }
        scores.iter().map(|score| score / total).collect()
    } else {
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|score| (score - maximum).exp()).collect();
        let total: f32 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(invalid("moe route: gate normalization failed"));
        }
        weights.into_iter().map(|weight| weight / total).collect()
    };

    Ok(order
        .into_iter()
        .zip(weights)
        .map(|(expert, weight)| ExpertRoute {
            expert,
            weight: weight * route_scale,
        })
        .collect())
}

/// Qwen3-Next contract: top-k selected logits, softmax, no route scale.
///
/// Ties are resolved by lower expert index, and results are returned in
/// descending original-logit order (therefore expert-id order for ties).
pub fn route_qwen3_next(logits: &[f32], top_k: usize) -> Result<Vec<ExpertRoute>, VkError> {
    route(logits, top_k, false, 1.0)
}

/// Inkling-2-Mini contract: sigmoid scores, top-k, selected-weight
/// normalization, then multiplication by `route_scale`.
///
/// Selection uses the same descending-score/lower-id tie policy as Qwen3-Next.
/// Returned weights sum to `route_scale`, not one.
pub fn route_inkling2(
    logits: &[f32],
    top_k: usize,
    route_scale: f32,
) -> Result<Vec<ExpertRoute>, VkError> {
    route(logits, top_k, true, route_scale)
}

#[cfg(test)]
#[path = "moe_route_stub/tests.rs"]
mod tests;
