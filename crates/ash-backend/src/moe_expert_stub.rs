//! Disconnected host-f32 proof of a two-expert top-1 `MoE` expert FFN.
//!
//! Complements the landed `moe_route_stub.rs` without importing or editing it:
//! callers pass one [`GateRoute`] per token, mirroring the router's
//! `(expert, weight)` output. Weights are row-major f32 and all buffers stay
//! caller-owned, so no router, device, checkpoint or cross-call state is used.

// ponytail: synthetic fixture; long FFN and integer checks are intentional.
#![allow(clippy::too_many_lines, clippy::manual_is_multiple_of)]

use crate::VkError;

const OP: &str = "moe expert ffn";

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(message.into())
}

fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(format!(
            "{OP}: {field} length {actual} must be {expected}"
        )))
    }
}

fn require_finite(values: &[f32], field: &str) -> Result<(), VkError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid(format!("{OP}: {field} must be finite")))
    }
}

/// One top-1 gate selected by the caller's router.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateRoute {
    /// Zero-based expert index.
    pub expert: usize,
    /// Router-assigned combine weight.
    pub weight: f32,
}

/// Row-major `SwiGLU` weights for one expert.
#[derive(Debug, Clone, Copy)]
pub struct ExpertWeights<'a> {
    /// `[hidden, intermediate]`.
    pub gate: &'a [f32],
    /// `[hidden, intermediate]`.
    pub up: &'a [f32],
    /// `[intermediate, hidden]`.
    pub down: &'a [f32],
}

/// Immutable plan: exactly two routed experts plus an optional shared channel.
#[derive(Debug, Clone, Copy)]
pub struct ExpertPlan<'a> {
    /// Width of one token and of the combine output.
    pub hidden: usize,
    /// Intermediate width of every expert FFN.
    pub intermediate: usize,
    /// The two routed experts, indexed by [`GateRoute::expert`].
    pub experts: &'a [ExpertWeights<'a>],
    /// Shared-expert weights and their fixed combine scale.
    pub shared: Option<(ExpertWeights<'a>, f32)>,
}

/// Per-request accounting; `expert_counts` is indexed by expert id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FfnStats {
    /// Tokens that ran through their selected expert.
    pub computed: usize,
    /// Tokens whose selected expert was at capacity.
    pub dropped: usize,
    /// Successful dispatches per expert.
    pub expert_counts: [usize; 2],
}

/// `down(silu(x * gate) * (x * up))` with `decoder_ops'` `SwiGLU` arithmetic.
fn expert_forward(
    x: &[f32],
    weights: &ExpertWeights<'_>,
    hidden: usize,
    intermediate: usize,
    activation: &mut [f32],
    out: &mut [f32],
) {
    for (index, slot) in activation.iter_mut().enumerate() {
        let mut gate = 0.0_f32;
        let mut up = 0.0_f32;
        for (input, &value) in x.iter().enumerate() {
            gate += value * weights.gate[input * intermediate + index];
            up += value * weights.up[input * intermediate + index];
        }
        *slot = (gate / (1.0 + (-gate).exp())) * up;
    }
    for (column, target) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for (row, &value) in activation.iter().enumerate() {
            sum += value * weights.down[row * hidden + column];
        }
        *target = sum;
    }
}

/// Combine one top-1 expert per token with an optional shared expert.
///
/// `scratch` needs `intermediate + hidden` slots and is overwritten per token.
/// An expert that has served `capacity` tokens is skipped: its token keeps only
/// the shared-expert contribution (or zeros when no shared expert is present)
/// and increments [`FfnStats::dropped`]. All validation completes before any
/// output is written.
pub fn expert_ffn_top1(
    tokens: &[f32],
    routes: &[GateRoute],
    plan: &ExpertPlan<'_>,
    capacity: usize,
    scratch: &mut [f32],
    out: &mut [f32],
) -> Result<FfnStats, VkError> {
    if plan.hidden == 0 {
        return Err(invalid(format!("{OP}: hidden must be non-zero")));
    }
    if plan.intermediate == 0 {
        return Err(invalid(format!("{OP}: intermediate must be non-zero")));
    }
    if tokens.is_empty() {
        return Err(invalid(format!("{OP}: tokens must not be empty")));
    }
    if tokens.len() % plan.hidden != 0 {
        return Err(invalid(format!(
            "{OP}: tokens length must be a multiple of hidden"
        )));
    }
    let token_count = tokens.len() / plan.hidden;
    require_len(routes.len(), token_count, "routes")?;
    require_len(out.len(), tokens.len(), "output")?;
    require_finite(tokens, "tokens")?;
    if plan.experts.len() != 2 {
        return Err(invalid(format!(
            "{OP}: experts must contain exactly two entries"
        )));
    }

    let cells = plan
        .hidden
        .checked_mul(plan.intermediate)
        .ok_or_else(|| invalid(format!("{OP}: expert weight shape overflow")))?;
    for (index, expert) in plan.experts.iter().enumerate() {
        let label = format!("expert {index}");
        require_len(expert.gate.len(), cells, &format!("{label} gate"))?;
        require_len(expert.up.len(), cells, &format!("{label} up"))?;
        require_len(expert.down.len(), cells, &format!("{label} down"))?;
        require_finite(expert.gate, &format!("{label} gate"))?;
        require_finite(expert.up, &format!("{label} up"))?;
        require_finite(expert.down, &format!("{label} down"))?;
    }
    if let Some((shared, scale)) = plan.shared {
        require_len(shared.gate.len(), cells, "shared gate")?;
        require_len(shared.up.len(), cells, "shared up")?;
        require_len(shared.down.len(), cells, "shared down")?;
        require_finite(shared.gate, "shared gate")?;
        require_finite(shared.up, "shared up")?;
        require_finite(shared.down, "shared down")?;
        if !scale.is_finite() {
            return Err(invalid(format!("{OP}: shared scale must be finite")));
        }
    }
    for route in routes {
        if !route.weight.is_finite() {
            return Err(invalid(format!("{OP}: gate scores must be finite")));
        }
        if route.expert >= plan.experts.len() {
            return Err(invalid(format!("{OP}: expert index out of range")));
        }
    }
    let needed = plan
        .intermediate
        .checked_add(plan.hidden)
        .ok_or_else(|| invalid(format!("{OP}: scratch shape overflow")))?;
    if scratch.len() < needed {
        return Err(invalid(format!(
            "{OP}: scratch length {} must be at least {needed}",
            scratch.len()
        )));
    }

    let (activation, tail) = scratch.split_at_mut(plan.intermediate);
    let hidden_scratch = &mut tail[..plan.hidden];
    let mut stats = FfnStats {
        computed: 0,
        dropped: 0,
        expert_counts: [0, 0],
    };
    for (index, (token, route)) in tokens
        .chunks_exact(plan.hidden)
        .zip(routes.iter())
        .enumerate()
    {
        let target = &mut out[index * plan.hidden..(index + 1) * plan.hidden];
        target.fill(0.0);
        if stats.expert_counts[route.expert] < capacity {
            let expert = &plan.experts[route.expert];
            expert_forward(
                token,
                expert,
                plan.hidden,
                plan.intermediate,
                activation,
                hidden_scratch,
            );
            for (destination, &value) in target.iter_mut().zip(hidden_scratch.iter()) {
                *destination = route.weight * value;
            }
            stats.expert_counts[route.expert] += 1;
            stats.computed += 1;
        } else {
            stats.dropped += 1;
        }
        if let Some((shared, scale)) = plan.shared {
            expert_forward(
                token,
                &shared,
                plan.hidden,
                plan.intermediate,
                activation,
                hidden_scratch,
            );
            for (destination, &value) in target.iter_mut().zip(hidden_scratch.iter()) {
                *destination += scale * value;
            }
        }
    }
    Ok(stats)
}

#[cfg(test)]
#[path = "moe_expert_stub/tests.rs"]
mod tests;
