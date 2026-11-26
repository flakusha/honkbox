//! Isolated parity harness for stateless top-k MoE dispatch.
//!
//! The harness shim supplies only `VkError`; the real router, expert FFN and
//! dispatch sources are included by `#[path]`. An independent f64 CPU
//! reference computes every expected result. No workspace build or device.

// Isolated numeric fixture: exact float/index assertions and shim APIs are intentional.
#![allow(dead_code)]
#![allow(missing_docs)]
#![allow(
    clippy::collapsible_if,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::manual_is_multiple_of,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkError {
    Device(String),
}

impl std::fmt::Display for VkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Device(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for VkError {}

#[path = "../src/llm/moe_expert_dispatch.rs"]
pub mod moe_expert_dispatch;
#[path = "../src/moe_expert_stub.rs"]
pub mod moe_expert_stub;
#[path = "../src/moe_route_stub.rs"]
pub mod moe_route_stub;

use moe_expert_dispatch::{DispatchPlan, DispatchStats, Routing, dispatch, scratch_len};
use moe_expert_stub::ExpertWeights;

fn experts() -> Vec<ExpertWeights<'static>> {
    vec![
        ExpertWeights {
            gate: &[1.0, 0.0, 0.0, 1.0],
            up: &[1.0, 0.0, 0.0, 1.0],
            down: &[1.0, 0.0, 0.0, 1.0],
        },
        ExpertWeights {
            gate: &[0.0, 1.0, 1.0, 0.0],
            up: &[0.0, 1.0, 1.0, 0.0],
            down: &[2.0, 0.0, 0.0, -1.0],
        },
        ExpertWeights {
            gate: &[1.0, 1.0, 1.0, 1.0],
            up: &[1.0, 0.0, 0.0, 1.0],
            down: &[1.0, 0.0, 0.0, 1.0],
        },
    ]
}

fn shared() -> ExpertWeights<'static> {
    ExpertWeights {
        gate: &[0.5, 0.5, 0.5, 0.5],
        up: &[1.0, 0.0, 0.0, 1.0],
        down: &[1.0, 0.0, 0.0, 1.0],
    }
}

fn tokens() -> Vec<f32> {
    vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5]
}

fn logits() -> Vec<f32> {
    vec![3.0, 0.0, -2.0, 0.0, 4.0, 1.0, 2.0, 1.0, 3.0]
}

fn plan<'a>(
    experts: &'a [ExpertWeights<'a>],
    shared: Option<(ExpertWeights<'a>, f32)>,
    routing: Routing,
    capacity: usize,
) -> DispatchPlan<'a> {
    DispatchPlan {
        hidden: 2,
        intermediate: 2,
        experts,
        shared,
        routing,
        capacity,
    }
}

fn run(tokens: &[f32], logits: &[f32], spec: &DispatchPlan<'_>) -> (Vec<f32>, DispatchStats) {
    let token_count = tokens.len() / spec.hidden;
    let mut scratch = vec![0.0_f32; scratch_len(spec, token_count).expect("scratch len")];
    let mut out = vec![0.0_f32; tokens.len()];
    let stats = dispatch(tokens, logits, spec, &mut scratch, &mut out).expect("dispatch");
    (out, stats)
}

#[derive(Debug, PartialEq, Eq)]
struct RefStats {
    computed: usize,
    dropped: usize,
    selected: usize,
    per_expert: Vec<usize>,
}

fn module_stats(stats: &DispatchStats) -> RefStats {
    RefStats {
        computed: stats.computed,
        dropped: stats.dropped,
        selected: stats.selected,
        per_expert: stats.per_expert.clone(),
    }
}

// Independent f64 reference: no dispatch, router or FFN helper is called.
fn ref_routes(row: &[f32], routing: Routing) -> Vec<(usize, f64)> {
    let top_k = match routing {
        Routing::Qwen3Next { top_k } | Routing::Inkling2 { top_k, .. } => top_k,
    };
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&left, &right| row[right].total_cmp(&row[left]).then(left.cmp(&right)));
    order.truncate(top_k);
    let scores: Vec<f64> = order
        .iter()
        .map(|&expert| match routing {
            Routing::Qwen3Next { .. } => f64::from(row[expert]),
            Routing::Inkling2 { .. } => 1.0 / (1.0 + (-f64::from(row[expert])).exp()),
        })
        .collect();
    let weights: Vec<f64> = match routing {
        Routing::Qwen3Next { .. } => {
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let scaled: Vec<f64> = scores.iter().map(|score| (score - max).exp()).collect();
            let total: f64 = scaled.iter().sum();
            scaled.iter().map(|weight| weight / total).collect()
        }
        Routing::Inkling2 { route_scale, .. } => {
            let total: f64 = scores.iter().sum();
            scores
                .iter()
                .map(|score| score / total * f64::from(route_scale))
                .collect()
        }
    };
    order.into_iter().zip(weights).collect()
}

fn ref_ffn(x: &[f64], weights: &ExpertWeights<'_>, hidden: usize, intermediate: usize) -> Vec<f64> {
    let mut activation = vec![0.0_f64; intermediate];
    for h in 0..intermediate {
        let mut gate = 0.0_f64;
        let mut up = 0.0_f64;
        for (input, &value) in x.iter().enumerate() {
            gate += value * f64::from(weights.gate[input * intermediate + h]);
            up += value * f64::from(weights.up[input * intermediate + h]);
        }
        activation[h] = gate / (1.0 + (-gate).exp()) * up;
    }
    let mut out = vec![0.0_f64; hidden];
    for column in 0..hidden {
        let mut sum = 0.0_f64;
        for (h, &value) in activation.iter().enumerate() {
            sum += value * f64::from(weights.down[h * hidden + column]);
        }
        out[column] = sum;
    }
    out
}

fn reference(tokens: &[f32], logits: &[f32], spec: &DispatchPlan<'_>) -> (Vec<f64>, RefStats) {
    let token_count = tokens.len() / spec.hidden;
    let expert_count = logits.len() / token_count;
    let mut out = vec![0.0_f64; tokens.len()];
    let mut per_expert = vec![0_usize; expert_count];
    let mut dropped = 0;
    for token_index in 0..token_count {
        let x: Vec<f64> = tokens[token_index * spec.hidden..(token_index + 1) * spec.hidden]
            .iter()
            .map(|&value| f64::from(value))
            .collect();
        let row = &logits[token_index * expert_count..(token_index + 1) * expert_count];
        for (expert, weight) in ref_routes(row, spec.routing) {
            if per_expert[expert] >= spec.capacity {
                dropped += 1;
                continue;
            }
            let value = ref_ffn(&x, &spec.experts[expert], spec.hidden, spec.intermediate);
            for column in 0..spec.hidden {
                out[token_index * spec.hidden + column] += weight * value[column];
            }
            per_expert[expert] += 1;
        }
        if let Some((shared, scale)) = spec.shared {
            let value = ref_ffn(&x, &shared, spec.hidden, spec.intermediate);
            for column in 0..spec.hidden {
                out[token_index * spec.hidden + column] += f64::from(scale) * value[column];
            }
        }
    }
    let computed = per_expert.iter().sum();
    (
        out,
        RefStats {
            computed,
            dropped,
            selected: computed + dropped,
            per_expert,
        },
    )
}

fn assert_close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 1e-4 * (1.0 + want.abs());
        assert!(
            (f64::from(got) - want).abs() <= tolerance,
            "slot {index}: expected {want}, got {got}"
        );
    }
}

fn refusal(error: VkError, needle: &str) {
    let text = error.to_string();
    assert!(text.contains(needle), "expected '{needle}' in '{text}'");
}

#[test]
fn qwen3_top_two_matches_independent_f64_reference() {
    let tokens = tokens();
    let logits = logits();
    let experts = experts();
    let spec = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    let (out, stats) = run(&tokens, &logits, &spec);
    let (expected, expected_stats) = reference(&tokens, &logits, &spec);
    assert_close(&out, &expected);
    assert_eq!(module_stats(&stats), expected_stats);
    assert_eq!((stats.computed, stats.dropped, stats.selected), (6, 0, 6));
}

#[test]
fn inkling2_top_two_with_shared_channel_matches_reference() {
    let tokens = tokens();
    let logits = logits();
    let experts = experts();
    let spec = plan(
        &experts,
        Some((shared(), 0.5)),
        Routing::Inkling2 {
            top_k: 2,
            route_scale: 1.7,
        },
        8,
    );
    let (out, stats) = run(&tokens, &logits, &spec);
    let (expected, expected_stats) = reference(&tokens, &logits, &spec);
    assert_close(&out, &expected);
    assert_eq!(module_stats(&stats), expected_stats);
    assert_eq!((stats.computed, stats.dropped), (6, 0));
}

#[test]
fn capacity_drops_surplus_selection_but_shared_survives() {
    let tokens = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let logits = vec![5.0, 0.0, 5.0, 0.0, 5.0, 0.0, 5.0, 0.0];
    let experts = experts();
    let spec = plan(
        &experts,
        Some((shared(), 0.25)),
        Routing::Qwen3Next { top_k: 1 },
        1,
    );
    let (out, stats) = run(&tokens, &logits, &spec);
    let (expected, expected_stats) = reference(&tokens, &logits, &spec);
    assert_close(&out, &expected);
    assert_eq!(module_stats(&stats), expected_stats);
    assert_eq!((stats.computed, stats.dropped, stats.selected), (1, 3, 4));
    assert_eq!(stats.per_expert, [1, 0]);
    assert_ne!(out[2], 0.0);
}

#[test]
fn zero_capacity_drops_every_routed_contribution() {
    let tokens = tokens();
    let logits = logits();
    let experts = experts();
    let spec = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 0);
    let (out, stats) = run(&tokens, &logits, &spec);
    assert!(out.iter().all(|value| *value == 0.0));
    assert_eq!((stats.computed, stats.dropped, stats.selected), (0, 6, 6));
    assert_eq!(stats.per_expert, [0, 0, 0]);
}

#[test]
fn ties_choose_lower_expert_ids_and_equal_weights() {
    let tokens = vec![1.0, 2.0];
    let logits = vec![2.0, 2.0, 1.0];
    let experts = experts();
    let spec = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 4);
    let selected = ref_routes(&logits, spec.routing);
    assert_eq!(
        selected
            .iter()
            .map(|(expert, _)| *expert)
            .collect::<Vec<_>>(),
        [0, 1]
    );
    assert!((selected[0].1 - selected[1].1).abs() < 1e-12);
    let (out, stats) = run(&tokens, &logits, &spec);
    let (expected, expected_stats) = reference(&tokens, &logits, &spec);
    assert_close(&out, &expected);
    assert_eq!(module_stats(&stats), expected_stats);
}

#[test]
fn repeated_calls_are_stateless_and_inputs_are_unchanged() {
    let original_tokens = tokens();
    let original_logits = logits();
    let tokens = original_tokens.clone();
    let logits = original_logits.clone();
    let experts = experts();
    let first = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    let other = plan(
        &experts,
        Some((shared(), 0.5)),
        Routing::Inkling2 {
            top_k: 2,
            route_scale: 1.7,
        },
        8,
    );
    let (out_a, stats_a) = run(&tokens, &logits, &first);
    let _ = run(&tokens, &logits, &other);
    let (out_b, stats_b) = run(&tokens, &logits, &first);
    assert_eq!(out_a, out_b);
    assert_eq!(module_stats(&stats_a), module_stats(&stats_b));
    assert_eq!(tokens, original_tokens);
    assert_eq!(logits, original_logits);
}

#[test]
fn refuses_route_count_mismatch() {
    let tokens = tokens();
    let logits = vec![0.0; 5];
    let experts = experts();
    let spec = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    let mut scratch = vec![0.0; scratch_len(&spec, 3).unwrap()];
    let mut out = vec![0.0; tokens.len()];
    let error = dispatch(&tokens, &logits, &spec, &mut scratch, &mut out).unwrap_err();
    refusal(error, "route count mismatch");
}

#[test]
fn refuses_output_count_mismatch() {
    let tokens = tokens();
    let logits = logits();
    let experts = experts();
    let spec = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    let mut scratch = vec![0.0; scratch_len(&spec, 3).unwrap()];
    let mut out = vec![0.0; tokens.len() - 1];
    let error = dispatch(&tokens, &logits, &spec, &mut scratch, &mut out).unwrap_err();
    refusal(error, "output count mismatch");
}

#[test]
fn refuses_token_count_mismatch() {
    let tokens = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let logits = vec![0.0; 6];
    let experts = experts();
    let spec = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    let mut scratch = vec![0.0; 64];
    let mut out = vec![0.0; tokens.len()];
    let error = dispatch(&tokens, &logits, &spec, &mut scratch, &mut out).unwrap_err();
    refusal(error, "token count mismatch");
}

#[test]
fn refuses_bad_expert_index() {
    let tokens = vec![1.0, 2.0];
    let logits = vec![1.0, 2.0, 3.0, 4.0];
    let experts = experts();
    let spec = plan(&experts[..2], None, Routing::Qwen3Next { top_k: 2 }, 8);
    let mut scratch = vec![0.0; scratch_len(&spec, 1).unwrap()];
    let mut out = vec![0.0; tokens.len()];
    let error = dispatch(&tokens, &logits, &spec, &mut scratch, &mut out).unwrap_err();
    refusal(error, "expert index 3 out of range for 2 experts");
}

#[test]
fn refuses_non_finite_scores_and_tokens() {
    let tokens = tokens();
    let logits = logits();
    let experts = experts();
    let spec = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    let mut scratch = vec![0.0; scratch_len(&spec, 3).unwrap()];
    let mut out = vec![0.0; tokens.len()];
    let mut bad_logits = logits.clone();
    bad_logits[1] = f32::NAN;
    refusal(
        dispatch(&tokens, &bad_logits, &spec, &mut scratch, &mut out).unwrap_err(),
        "scores must be finite",
    );
    let mut bad_tokens = tokens.clone();
    bad_tokens[2] = f32::INFINITY;
    refusal(
        dispatch(&bad_tokens, &logits, &spec, &mut scratch, &mut out).unwrap_err(),
        "tokens must be finite",
    );
}

#[test]
fn refuses_non_finite_weights_and_shared_scale() {
    let tokens = tokens();
    let logits = logits();
    let clean = experts();
    let mut experts = clean.clone();
    experts[0].gate = &[f32::NAN, 0.0, 0.0, 1.0];
    let spec = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    let mut scratch = vec![0.0; scratch_len(&spec, 3).unwrap()];
    let mut out = vec![0.0; tokens.len()];
    refusal(
        dispatch(&tokens, &logits, &spec, &mut scratch, &mut out).unwrap_err(),
        "expert 0 gate must be finite",
    );
    let spec = plan(
        &clean,
        Some((shared(), f32::NAN)),
        Routing::Qwen3Next { top_k: 2 },
        8,
    );
    refusal(
        dispatch(&tokens, &logits, &spec, &mut scratch, &mut out).unwrap_err(),
        "shared scale must be finite",
    );
}

#[test]
fn refuses_bad_top_k_and_route_scale() {
    let tokens = tokens();
    let logits = logits();
    let experts = experts();
    let mut scratch = vec![0.0; 256];
    let mut out = vec![0.0; tokens.len()];
    for top_k in [0, 4] {
        let spec = plan(&experts, None, Routing::Qwen3Next { top_k }, 8);
        refusal(
            dispatch(&tokens, &logits, &spec, &mut scratch, &mut out).unwrap_err(),
            "top_k must be in 1..=3",
        );
    }
    let spec = plan(
        &experts,
        None,
        Routing::Inkling2 {
            top_k: 2,
            route_scale: f32::NAN,
        },
        8,
    );
    refusal(
        dispatch(&tokens, &logits, &spec, &mut scratch, &mut out).unwrap_err(),
        "route scale must be finite and positive",
    );
}

#[test]
fn refuses_short_scratch_and_zero_geometry() {
    let tokens = tokens();
    let logits = logits();
    let experts = experts();
    let spec = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    let mut out = vec![0.0; tokens.len()];
    let mut short = vec![0.0; scratch_len(&spec, 3).unwrap() - 1];
    refusal(
        dispatch(&tokens, &logits, &spec, &mut short, &mut out).unwrap_err(),
        "scratch length",
    );
    let mut scratch = vec![0.0; 256];
    let mut zero_hidden = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    zero_hidden.hidden = 0;
    refusal(
        dispatch(&tokens, &logits, &zero_hidden, &mut scratch, &mut out).unwrap_err(),
        "hidden must be non-zero",
    );
    let mut zero_intermediate = plan(&experts, None, Routing::Qwen3Next { top_k: 2 }, 8);
    zero_intermediate.intermediate = 0;
    refusal(
        dispatch(&tokens, &logits, &zero_intermediate, &mut scratch, &mut out).unwrap_err(),
        "intermediate must be non-zero",
    );
}
