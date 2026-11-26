// ponytail: synthetic fixture compares exact router weights.
#![allow(clippy::float_cmp)]

use super::{route_inkling2, route_qwen3_next};

fn assert_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn qwen3_next_top_ten_normalizes_only_selected_logits() {
    let mut logits = vec![0.0; 512];
    logits[0] = 4.0;
    logits[511] = 3.0;
    logits[200] = -2.0;
    let routes = route_qwen3_next(&logits, 10).expect("valid Qwen route");
    assert_eq!(routes.len(), 10);
    assert_eq!(routes[0].expert, 0);
    assert_eq!(routes[1].expert, 511);
    assert_eq!(routes[2].expert, 1);
    assert_eq!(routes[9].expert, 8);
    assert_close(routes.iter().map(|route| route.weight).sum(), 1.0);
    let expected = 1.0 / (1.0 + (-1.0_f32).exp() + 8.0 * (-4.0_f32).exp());
    assert_close(routes[0].weight, expected);
    // The omitted expert 10 cannot dilute selected weights.
    assert_close(routes[9].weight, expected * (-4.0_f32).exp());
}

#[test]
fn inkling2_top_eight_uses_sigmoid_normalization_and_route_scale() {
    let mut logits = vec![0.0; 128];
    logits[127] = 2.0;
    logits[42] = 0.0;
    let routes = route_inkling2(&logits, 8, 2.5).expect("valid Inkling route");
    assert_eq!(routes.len(), 8);
    assert_eq!(routes[0].expert, 127);
    assert_eq!(routes[1].expert, 0);
    assert_eq!(routes[2].expert, 1);
    let denominator = 1.0 / (1.0 + (-2.0_f32).exp()) + 7.0 * 0.5;
    assert_close(
        routes[0].weight,
        2.5 * (1.0 / (1.0 + (-2.0_f32).exp())) / denominator,
    );
    assert_close(routes[1].weight, 2.5 * 0.5 / denominator);
    assert_close(routes.iter().map(|route| route.weight).sum(), 2.5);
    assert!(
        routes
            .windows(2)
            .all(|pair| pair[0].weight >= pair[1].weight)
    );
}

#[test]
fn ties_choose_lower_expert_ids_and_return_rank_order() {
    let qwen = route_qwen3_next(&[2.0, 2.0, 1.0, 2.0], 2).expect("Qwen ties");
    assert_eq!(
        qwen.iter().map(|route| route.expert).collect::<Vec<_>>(),
        [0, 1]
    );
    assert_eq!(qwen[0].weight, qwen[1].weight);

    let inkling = route_inkling2(&[2.0, 2.0, 1.0, 2.0], 2, 1.0).expect("Inkling ties");
    assert_eq!(
        inkling.iter().map(|route| route.expert).collect::<Vec<_>>(),
        [0, 1]
    );
    assert_eq!(inkling[0].weight, inkling[1].weight);
}

#[test]
fn routing_rejects_invalid_shapes_and_non_finite_values() {
    assert!(route_qwen3_next(&[], 1).is_err());
    assert!(route_qwen3_next(&[0.0; 4], 0).is_err());
    assert!(route_qwen3_next(&[0.0; 4], 5).is_err());
    assert!(route_qwen3_next(&[0.0, f32::NAN], 1).is_err());
    assert!(route_qwen3_next(&[0.0, f32::INFINITY], 1).is_err());
    assert!(route_qwen3_next(&[0.0, f32::NEG_INFINITY], 1).is_err());
    assert!(route_inkling2(&[0.0; 4], 2, 0.0).is_err());
    assert!(route_inkling2(&[0.0; 4], 2, -1.0).is_err());
    assert!(route_inkling2(&[0.0; 4], 2, f32::NAN).is_err());
    assert!(route_inkling2(&[0.0; 4], 2, f32::INFINITY).is_err());
}
