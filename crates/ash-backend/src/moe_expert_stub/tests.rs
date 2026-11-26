// ponytail: synthetic fixture with exact numeric literals and float comparisons.
#![allow(
    clippy::unreadable_literal,
    clippy::needless_range_loop,
    clippy::float_cmp
)]

use super::{ExpertPlan, ExpertWeights, FfnStats, GateRoute, expert_ffn_top1};

static E0_GATE: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
static E0_UP: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
static E0_DOWN: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
static E1_GATE: [f32; 4] = [0.0, 1.0, 1.0, 0.0];
static E1_UP: [f32; 4] = [0.0, 1.0, 1.0, 0.0];
static E1_DOWN: [f32; 4] = [2.0, 0.0, 0.0, -1.0];
static SHARED_GATE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
static SHARED_UP: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
static SHARED_DOWN: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
static E0: ExpertWeights<'static> = ExpertWeights {
    gate: &E0_GATE,
    up: &E0_UP,
    down: &E0_DOWN,
};
static E1: ExpertWeights<'static> = ExpertWeights {
    gate: &E1_GATE,
    up: &E1_UP,
    down: &E1_DOWN,
};
static SHARED_EXPERT: ExpertWeights<'static> = ExpertWeights {
    gate: &SHARED_GATE,
    up: &SHARED_UP,
    down: &SHARED_DOWN,
};
static EXPERTS: [ExpertWeights<'static>; 2] = [E0, E1];
static BAD_GATE: [f32; 3] = [1.0, 0.0, 0.0];

fn plan(shared_scale: Option<f32>) -> ExpertPlan<'static> {
    ExpertPlan {
        hidden: 2,
        intermediate: 2,
        experts: &EXPERTS,
        shared: shared_scale.map(|scale| (SHARED_EXPERT, scale)),
    }
}

/// Independent f64 CPU reference; no module helper is called.
fn reference(
    tokens: &[f32],
    routes: &[GateRoute],
    spec: &ExpertPlan<'_>,
    capacity: usize,
) -> Vec<f64> {
    let mut result = vec![0.0_f64; tokens.len()];
    let mut used = [0_usize; 2];
    for (token_index, route) in routes.iter().enumerate() {
        let base = token_index * spec.hidden;
        let x: Vec<f64> = tokens[base..base + spec.hidden]
            .iter()
            .map(|&value| f64::from(value))
            .collect();
        if used[route.expert] < capacity {
            let expert = spec.experts[route.expert];
            let mut activation = vec![0.0_f64; spec.intermediate];
            for h in 0..spec.intermediate {
                let mut gate = 0.0_f64;
                let mut up = 0.0_f64;
                for (i, value) in x.iter().enumerate() {
                    gate += value * f64::from(expert.gate[i * spec.intermediate + h]);
                    up += value * f64::from(expert.up[i * spec.intermediate + h]);
                }
                let sigmoid = 1.0 / (1.0 + (-gate).exp());
                activation[h] = gate * sigmoid * up;
            }
            for j in 0..spec.hidden {
                let mut sum = 0.0_f64;
                for (h, value) in activation.iter().enumerate() {
                    sum += value * f64::from(expert.down[h * spec.hidden + j]);
                }
                result[base + j] += f64::from(route.weight) * sum;
            }
            used[route.expert] += 1;
        }
        if let Some((shared, scale)) = spec.shared {
            let mut activation = vec![0.0_f64; spec.intermediate];
            for h in 0..spec.intermediate {
                let mut gate = 0.0_f64;
                let mut up = 0.0_f64;
                for (i, value) in x.iter().enumerate() {
                    gate += value * f64::from(shared.gate[i * spec.intermediate + h]);
                    up += value * f64::from(shared.up[i * spec.intermediate + h]);
                }
                activation[h] = gate / (1.0 + (-gate).exp()) * up;
            }
            for j in 0..spec.hidden {
                let mut sum = 0.0_f64;
                for (h, value) in activation.iter().enumerate() {
                    sum += value * f64::from(shared.down[h * spec.hidden + j]);
                }
                result[base + j] += f64::from(scale) * sum;
            }
        }
    }
    result
}

fn assert_close(actual: f32, expected: f64) {
    assert!(
        (f64::from(actual) - expected).abs() < 1e-5,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn hand_computed_two_expert_fixture_matches_independent_reference() {
    let tokens = [1.0_f32, 2.0, 3.0, 4.0];
    let routes = [
        GateRoute {
            expert: 0,
            weight: 0.75,
        },
        GateRoute {
            expert: 1,
            weight: 0.25,
        },
    ];
    let spec = plan(None);
    let mut scratch = [0.0_f32; 4];
    let mut out = [0.0_f32; 4];
    let stats = expert_ffn_top1(&tokens, &routes, &spec, 2, &mut scratch, &mut out)
        .expect("two-expert fixture");
    assert_eq!(
        stats,
        FfnStats {
            computed: 2,
            dropped: 0,
            expert_counts: [1, 1]
        }
    );
    let expected = reference(&tokens, &routes, &spec, 2);
    for (index, value) in out.iter().enumerate() {
        assert_close(*value, expected[index]);
    }
    // Hand-computed expert 0: silu(1)*1 = 0.7310586, silu(2)*2 = 3.5231883.
    assert_close(out[0], 0.75 * 0.7310585786300049);
    assert_close(out[1], 0.75 * 3.5231883119111567);
}

#[test]
fn shared_expert_channel_adds_scaled_output() {
    let tokens = [1.0_f32, 2.0];
    let routes = [GateRoute {
        expert: 0,
        weight: 0.5,
    }];
    let spec = plan(Some(0.5));
    let mut scratch = [0.0_f32; 4];
    let mut out = [0.0_f32; 2];
    let stats = expert_ffn_top1(&tokens, &routes, &spec, 1, &mut scratch, &mut out)
        .expect("shared fixture");
    assert_eq!(
        stats,
        FfnStats {
            computed: 1,
            dropped: 0,
            expert_counts: [1, 0]
        }
    );
    let expected = reference(&tokens, &routes, &spec, 1);
    assert_close(out[0], expected[0]);
    assert_close(out[1], expected[1]);
    // Shared expert alone: gate=3, up=[1, 2] => silu(3)*[1, 2].
    assert_close(out[0], 0.5 * 0.7310585786300049 + 0.5 * 2.8577221089122377);
    assert_close(out[1], 0.5 * 3.5231883119111567 + 0.5 * 5.7154442178244754);
}

#[test]
fn capacity_drop_accounts_and_preserves_shared_output() {
    let tokens = [1.0_f32, 2.0, 3.0, 4.0];
    let routes = [
        GateRoute {
            expert: 0,
            weight: 0.75,
        },
        GateRoute {
            expert: 0,
            weight: 0.5,
        },
    ];
    let spec = plan(Some(0.5));
    let mut scratch = [0.0_f32; 4];
    let mut out = [0.0_f32; 4];
    let stats = expert_ffn_top1(&tokens, &routes, &spec, 1, &mut scratch, &mut out)
        .expect("capacity fixture");
    assert_eq!(
        stats,
        FfnStats {
            computed: 1,
            dropped: 1,
            expert_counts: [1, 0]
        }
    );
    let expected = reference(&tokens, &routes, &spec, 1);
    for (index, value) in out.iter().enumerate() {
        assert_close(*value, expected[index]);
    }
    // Second token was dropped; only its shared contribution remains.
    let bare = plan(None);
    let bare_expected = reference(&tokens, &routes, &bare, 1);
    assert_eq!(bare_expected[2], 0.0);
    assert_eq!(bare_expected[3], 0.0);
    assert_close(out[2], bare_expected[2] + expected[2]);
    assert_close(out[3], bare_expected[3] + expected[3]);

    let mut bare_out = [0.0_f32; 4];
    let bare_stats = expert_ffn_top1(&tokens, &routes, &bare, 1, &mut scratch, &mut bare_out)
        .expect("bare capacity fixture");
    assert_eq!(bare_stats.dropped, 1);
    assert_eq!(bare_out[2], 0.0);
    assert_eq!(bare_out[3], 0.0);
}

fn assert_error(result: Result<FfnStats, crate::VkError>, field: &str) {
    match result {
        Err(crate::VkError::Device(message)) => assert!(
            message.contains(field),
            "error {message:?} does not name {field:?}"
        ),
        other => panic!("expected named Device error, got {other:?}"),
    }
}

#[test]
fn named_refusals_for_empty_mismatch_and_non_finite_inputs() {
    let tokens = [1.0_f32, 2.0];
    let routes = [GateRoute {
        expert: 0,
        weight: 0.75,
    }];
    let spec = plan(None);
    let mut scratch = [0.0_f32; 4];
    let mut out = [0.0_f32; 2];

    assert_error(
        expert_ffn_top1(&[], &[], &spec, 1, &mut scratch, &mut []),
        "tokens",
    );
    assert_error(
        expert_ffn_top1(&tokens, &[], &spec, 1, &mut scratch, &mut out),
        "routes",
    );
    assert_error(
        expert_ffn_top1(&tokens, &routes, &spec, 1, &mut scratch, &mut [0.0; 3]),
        "output",
    );
    assert_error(
        expert_ffn_top1(&[f32::NAN, 2.0], &routes, &spec, 1, &mut scratch, &mut out),
        "tokens",
    );
    assert_error(
        expert_ffn_top1(
            &tokens,
            &[GateRoute {
                expert: 0,
                weight: f32::INFINITY,
            }],
            &spec,
            1,
            &mut scratch,
            &mut out,
        ),
        "gate scores",
    );
    assert_error(
        expert_ffn_top1(
            &tokens,
            &[GateRoute {
                expert: 2,
                weight: 1.0,
            }],
            &spec,
            1,
            &mut scratch,
            &mut out,
        ),
        "expert index",
    );
    assert_error(
        expert_ffn_top1(&tokens, &routes, &spec, 1, &mut [0.0; 3], &mut out),
        "scratch",
    );
    assert_error(
        expert_ffn_top1(
            &tokens,
            &routes,
            &plan(Some(f32::NAN)),
            1,
            &mut scratch,
            &mut out,
        ),
        "shared scale",
    );
    let bad_weights = ExpertWeights {
        gate: &BAD_GATE,
        up: &E0_UP,
        down: &E0_DOWN,
    };
    let bad_experts = [bad_weights, E1];
    let bad_plan = ExpertPlan {
        hidden: 2,
        intermediate: 2,
        experts: &bad_experts,
        shared: None,
    };
    assert_error(
        expert_ffn_top1(&tokens, &routes, &bad_plan, 1, &mut scratch, &mut out),
        "expert 0 gate",
    );
}

#[test]
fn repeated_requests_are_deterministic_without_state_leak() {
    let first_tokens = [1.0_f32, 2.0];
    let first_routes = [GateRoute {
        expert: 0,
        weight: 0.75,
    }];
    let second_tokens = [3.0_f32, 4.0, 5.0, 6.0];
    let second_routes = [
        GateRoute {
            expert: 0,
            weight: 1.0,
        },
        GateRoute {
            expert: 0,
            weight: 1.0,
        },
    ];
    let spec = plan(Some(0.5));
    let mut scratch = [0.0_f32; 4];

    let mut first_out = [0.0_f32; 2];
    let first_stats = expert_ffn_top1(
        &first_tokens,
        &first_routes,
        &spec,
        1,
        &mut scratch,
        &mut first_out,
    )
    .expect("first request");
    let mut second_out = [0.0_f32; 4];
    let second_stats = expert_ffn_top1(
        &second_tokens,
        &second_routes,
        &spec,
        1,
        &mut scratch,
        &mut second_out,
    )
    .expect("second request");
    assert_eq!(second_stats.dropped, 1);
    let mut repeat_out = [0.0_f32; 2];
    let repeat_stats = expert_ffn_top1(
        &first_tokens,
        &first_routes,
        &spec,
        1,
        &mut scratch,
        &mut repeat_out,
    )
    .expect("repeat request");
    assert_eq!(first_out, repeat_out);
    assert_eq!(first_stats, repeat_stats);
}
