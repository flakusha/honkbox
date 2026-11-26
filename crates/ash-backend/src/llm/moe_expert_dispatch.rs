//! Stateless top-k `MoE` dispatch composed from landed router and expert FFN.
//!
//! ponytail: host-f32 reference. The landed top-k router selects experts per
//! token, the landed top-1 expert FFN computes each selected expert's
//! contribution, and this module only gathers, combines and accounts. Every
//! buffer is caller-owned; no device, checkpoint, cache or cross-call state.

// ponytail: synthetic fixture; long dispatch and integer checks are intentional.
#![allow(
    clippy::too_many_lines,
    clippy::manual_is_multiple_of,
    clippy::collapsible_if
)]

use crate::VkError;
use crate::moe_expert_stub::{ExpertPlan, ExpertWeights, GateRoute, expert_ffn_top1};
use crate::moe_route_stub::{route_inkling2, route_qwen3_next};

const OP: &str = "moe dispatch";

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

/// Router contract applied independently to every token row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Routing {
    /// Softmax over the selected logits; weights sum to one.
    Qwen3Next {
        /// Number of selected experts.
        top_k: usize,
    },
    /// Sigmoid scores normalized over the selection, then scaled.
    Inkling2 {
        /// Number of selected experts.
        top_k: usize,
        /// Fixed multiplier applied after normalization.
        route_scale: f32,
    },
}

impl Routing {
    fn top_k(self) -> usize {
        match self {
            Self::Qwen3Next { top_k } | Self::Inkling2 { top_k, .. } => top_k,
        }
    }
}

/// Immutable per-request plan. No field is retained between calls.
#[derive(Debug, Clone, Copy)]
pub struct DispatchPlan<'a> {
    /// Token width and combine width.
    pub hidden: usize,
    /// `SwiGLU` intermediate width of every expert.
    pub intermediate: usize,
    /// Row-major `SwiGLU` weights indexed by router expert id.
    pub experts: &'a [ExpertWeights<'a>],
    /// Optional always-computed channel with a fixed combine scale.
    pub shared: Option<(ExpertWeights<'a>, f32)>,
    /// Router contract and selection width.
    pub routing: Routing,
    /// Maximum routed computations per expert; surplus selections are dropped.
    pub capacity: usize,
}

/// Per-call accounting. Shared-expert work is not included in `per_expert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchStats {
    /// Routed (token, expert) contributions actually computed.
    pub computed: usize,
    /// Routed selections refused by capacity.
    pub dropped: usize,
    /// All routed selections, computed plus dropped.
    pub selected: usize,
    /// Computed contributions indexed by expert id.
    pub per_expert: Vec<usize>,
}

fn cells(plan: &DispatchPlan<'_>) -> Result<usize, VkError> {
    plan.hidden
        .checked_mul(plan.intermediate)
        .ok_or_else(|| invalid(format!("{OP}: expert weight shape overflow")))
}

fn check_weights(weights: ExpertWeights<'_>, cells: usize, field: &str) -> Result<(), VkError> {
    require_len(weights.gate.len(), cells, &format!("{field} gate"))?;
    require_len(weights.up.len(), cells, &format!("{field} up"))?;
    require_len(weights.down.len(), cells, &format!("{field} down"))?;
    require_finite(weights.gate, &format!("{field} gate"))?;
    require_finite(weights.up, &format!("{field} up"))?;
    require_finite(weights.down, &format!("{field} down"))?;
    Ok(())
}

/// Scratch slots needed for `token_count` tokens.
///
/// Layout: `intermediate + hidden` for the landed FFN scratch, then two
/// `token_count * hidden` blocks for gathered tokens and gathered outputs.
pub fn scratch_len(plan: &DispatchPlan<'_>, token_count: usize) -> Result<usize, VkError> {
    cells(plan)?;
    let ffn = plan
        .intermediate
        .checked_add(plan.hidden)
        .ok_or_else(|| invalid(format!("{OP}: scratch shape overflow")))?;
    let gather = token_count
        .checked_mul(plan.hidden)
        .and_then(|per_block| per_block.checked_mul(2))
        .ok_or_else(|| invalid(format!("{OP}: scratch shape overflow")))?;
    ffn.checked_add(gather)
        .ok_or_else(|| invalid(format!("{OP}: scratch shape overflow")))
}

/// Route every token, compute each selected expert and combine the results.
///
/// `tokens` is row-major `[token_count, hidden]` and `logits` is row-major
/// `[token_count, expert_count]`. Capacity is applied per expert in token
/// order: a dropped selection contributes nothing (the shared channel, if
/// present, still does). `out` is overwritten. All validation completes
/// before any output is written.
pub fn dispatch(
    tokens: &[f32],
    logits: &[f32],
    plan: &DispatchPlan<'_>,
    scratch: &mut [f32],
    out: &mut [f32],
) -> Result<DispatchStats, VkError> {
    if plan.hidden == 0 {
        return Err(invalid(format!("{OP}: hidden must be non-zero")));
    }
    if plan.intermediate == 0 {
        return Err(invalid(format!("{OP}: intermediate must be non-zero")));
    }
    if plan.experts.is_empty() {
        return Err(invalid(format!("{OP}: experts must not be empty")));
    }
    if tokens.is_empty() {
        return Err(invalid(format!("{OP}: tokens must not be empty")));
    }
    if tokens.len() % plan.hidden != 0 {
        return Err(invalid(format!(
            "{OP}: token count mismatch: tokens length {} must be a multiple of hidden {}",
            tokens.len(),
            plan.hidden
        )));
    }
    let token_count = tokens.len() / plan.hidden;
    require_len(out.len(), tokens.len(), "output count mismatch: output")?;
    if logits.is_empty() || logits.len() % token_count != 0 {
        return Err(invalid(format!(
            "{OP}: route count mismatch: logits length {} must be a positive multiple of token count {token_count}",
            logits.len()
        )));
    }
    let expert_count = logits.len() / token_count;
    if expert_count > plan.experts.len() {
        return Err(invalid(format!(
            "{OP}: expert index {} out of range for {} experts",
            expert_count - 1,
            plan.experts.len()
        )));
    }
    let top_k = plan.routing.top_k();
    if top_k == 0 || top_k > expert_count {
        return Err(invalid(format!(
            "{OP}: top_k must be in 1..={expert_count} expert count"
        )));
    }
    if let Routing::Inkling2 { route_scale, .. } = plan.routing {
        if !route_scale.is_finite() || route_scale <= 0.0 {
            return Err(invalid(format!(
                "{OP}: route scale must be finite and positive"
            )));
        }
    }
    let needed = scratch_len(plan, token_count)?;
    if scratch.len() < needed {
        return Err(invalid(format!(
            "{OP}: scratch length {} must be at least {needed}",
            scratch.len()
        )));
    }
    require_finite(tokens, "tokens")?;
    require_finite(logits, "scores")?;
    let width = cells(plan)?;
    for (index, expert) in plan.experts.iter().enumerate() {
        check_weights(*expert, width, &format!("expert {index}"))?;
    }
    if let Some((shared, scale)) = plan.shared {
        check_weights(shared, width, "shared expert")?;
        if !scale.is_finite() {
            return Err(invalid(format!("{OP}: shared scale must be finite")));
        }
    }

    // Router output is request-local: one row of selected experts per token.
    let mut route_rows = Vec::with_capacity(token_count);
    for row in logits.chunks_exact(expert_count) {
        let routes = match plan.routing {
            Routing::Qwen3Next { top_k } => route_qwen3_next(row, top_k),
            Routing::Inkling2 { top_k, route_scale } => route_inkling2(row, top_k, route_scale),
        }?;
        require_len(routes.len(), top_k, "router route count mismatch: routes")?;
        for route in &routes {
            if !route.weight.is_finite() {
                return Err(invalid(format!("{OP}: gate weight must be finite")));
            }
            if route.expert >= expert_count {
                return Err(invalid(format!(
                    "{OP}: expert index {} out of range for {expert_count} experts",
                    route.expert
                )));
            }
        }
        route_rows.push(routes);
    }

    let (ffn_scratch, rest) = scratch.split_at_mut(plan.intermediate + plan.hidden);
    let (gather_tokens, rest) = rest.split_at_mut(token_count * plan.hidden);
    let (gather_out, _) = rest.split_at_mut(token_count * plan.hidden);
    out.fill(0.0);

    let mut stats = DispatchStats {
        computed: 0,
        dropped: 0,
        selected: 0,
        per_expert: vec![0; expert_count],
    };
    for expert_id in 0..expert_count {
        let mut selected_tokens = Vec::with_capacity(token_count);
        let mut gates = Vec::with_capacity(token_count);
        for (token_index, routes) in route_rows.iter().enumerate() {
            let Some(route) = routes.iter().find(|route| route.expert == expert_id) else {
                continue;
            };
            if stats.per_expert[expert_id] >= plan.capacity {
                stats.dropped += 1;
                continue;
            }
            let base = token_index * plan.hidden;
            gather_tokens
                [selected_tokens.len() * plan.hidden..(selected_tokens.len() + 1) * plan.hidden]
                .copy_from_slice(&tokens[base..base + plan.hidden]);
            selected_tokens.push(token_index);
            gates.push(GateRoute {
                expert: 0,
                weight: route.weight,
            });
            stats.per_expert[expert_id] += 1;
        }
        if gates.is_empty() {
            continue;
        }
        // N8 requires a two-entry plan; only slot 0 is ever routed, so the
        // duplicate slot is inert and needs no caller-supplied weights.
        let pair = [plan.experts[expert_id], plan.experts[expert_id]];
        let call_plan = ExpertPlan {
            hidden: plan.hidden,
            intermediate: plan.intermediate,
            experts: &pair,
            shared: None,
        };
        expert_ffn_top1(
            &gather_tokens[..gates.len() * plan.hidden],
            &gates,
            &call_plan,
            usize::MAX,
            ffn_scratch,
            &mut gather_out[..gates.len() * plan.hidden],
        )?;
        for (compact, &token_index) in selected_tokens.iter().enumerate() {
            let token_base = token_index * plan.hidden;
            let gathered = compact * plan.hidden;
            for column in 0..plan.hidden {
                out[token_base + column] += gather_out[gathered + column];
            }
        }
        stats.computed += gates.len();
    }

    // ponytail: the shared channel is one more always-on top-1 FFN pass; it
    // has no capacity accounting and survives routed drops by design.
    if let Some((shared, scale)) = plan.shared {
        let pair = [shared, shared];
        let call_plan = ExpertPlan {
            hidden: plan.hidden,
            intermediate: plan.intermediate,
            experts: &pair,
            shared: None,
        };
        let gates: Vec<GateRoute> = (0..token_count)
            .map(|_| GateRoute {
                expert: 0,
                weight: scale,
            })
            .collect();
        expert_ffn_top1(
            tokens,
            &gates,
            &call_plan,
            usize::MAX,
            ffn_scratch,
            gather_out,
        )?;
        for (destination, &value) in out.iter_mut().zip(gather_out.iter()) {
            *destination += value;
        }
    }

    stats.selected = stats.computed + stats.dropped;
    Ok(stats)
}
