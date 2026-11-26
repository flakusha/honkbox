#![allow(clippy::cast_precision_loss)] // fixture indices round exactly in f32
use super::*;
use crate::inkling2::spec::{GLOBAL_LAYERS, schedule};

fn weights() -> Vec<LayerWeights> {
    (0..LAYER_COUNT)
        .map(|_layer| LayerWeights {
            mat: (0..WIDTH * WIDTH)
                .map(|index| ((index * 7 + 3) % 11) as f32 / 20.0 - 0.25)
                .collect(),
            bias: (0..WIDTH)
                .map(|index| ((index + 1) as f32) / 50.0)
                .collect(),
            msg_query: (0..WIDTH)
                .map(|index| ((index + 2) as f32) / 10.0)
                .collect(),
        })
        .collect()
}

fn control() -> ControlWeights {
    ControlWeights {
        query: (0..CONTROLS)
            .map(|signal| {
                (0..WIDTH)
                    .map(|index| ((signal + index + 1) as f32) / 8.0 - 0.3)
                    .collect()
            })
            .collect(),
        gain: [0.21, 0.17, 0.13, 0.09],
        forget: [0.05, 0.07, 0.03, 0.02],
    }
}

fn fixture() -> (Schedule, Vec<LayerWeights>, ControlWeights, Vec<f32>) {
    (
        schedule(LAYER_COUNT, &GLOBAL_LAYERS, CORE_PASSES).expect("Mini schedule"),
        weights(),
        control(),
        vec![0.5, -0.25, 0.75, 0.1],
    )
}

#[test]
fn looped_matches_unrolled_with_shared_weights() {
    let (derived, shared, control, input) = fixture();
    assert_eq!(derived.visits.len(), 48);
    assert_eq!(derived.global_visits, 8);
    assert!(shared.windows(2).all(|pair| pair[0] == pair[1]));
    let looped = execute_looped(&input, &shared, &control, &derived).expect("looped");
    let unrolled = execute_unrolled(&input, &shared, &control, &derived).expect("unrolled");
    assert_eq!(looped.output, unrolled.output);
    assert_eq!(looped.traces, unrolled.traces);
    assert_eq!(looped.bank, unrolled.bank);
    assert_eq!(looped.slots.len(), 48);
}

#[test]
fn per_pass_state_is_isolated_and_reset_is_exact() {
    let (derived, shared, control, input) = fixture();
    let baseline = execute_looped(&input, &shared, &control, &derived).expect("baseline");
    let target = derived
        .visits
        .iter()
        .position(|visit| visit.slot == 30)
        .expect("pass-one slot");
    let mut seeded = vec![VisitState::zero(WIDTH); 48];
    seeded[30].kv[0] = 4.0;
    seeded[30].conv[0] = -3.0;
    let changed =
        execute_looped_with(&input, &shared, &control, &derived, &seeded).expect("seeded");
    assert_ne!(changed.traces[target], baseline.traces[target]);
    for (index, (got, want)) in changed.traces[..target]
        .iter()
        .zip(&baseline.traces[..target])
        .enumerate()
    {
        assert_eq!(got, want, "earlier visit {index} must stay isolated");
    }
    seeded[30].reset();
    let reset = execute_looped_with(&input, &shared, &control, &derived, &seeded).expect("reset");
    assert_eq!(reset.traces, baseline.traces);
}

#[test]
fn seeded_pass_state_changes_only_later_passes() {
    let (derived, shared, control, input) = fixture();
    let baseline = execute_looped(&input, &shared, &control, &derived).expect("baseline");
    let mut seeded = vec![VisitState::zero(WIDTH); 48];
    seeded[24].kv = vec![1.0; WIDTH];
    let run = execute_looped_with(&input, &shared, &control, &derived, &seeded).expect("seeded");
    assert_eq!(run.traces[..18], baseline.traces[..18]);
    assert_ne!(run.traces[18], baseline.traces[18]);
    assert_ne!(run.output, baseline.output);
}

fn expect_named(result: Result<Execution, VkError>, field: &str) {
    match result {
        Err(VkError::Device(message)) => assert!(
            message.contains(field),
            "error {message:?} must name {field}"
        ),
        Ok(_) => panic!("expected named error for {field}"),
        other => panic!("unexpected VkError: {other:?}"),
    }
}

#[test]
fn malformed_shapes_are_refused_by_name() {
    let (derived, shared, control, input) = fixture();
    let mut bad_weights = shared.clone();
    bad_weights.pop();
    expect_named(
        execute_looped(&input, &bad_weights, &control, &derived),
        "weights length",
    );
    expect_named(
        execute_looped(&input[..3], &shared, &control, &derived),
        "input width",
    );
    let mut bad_control = control.clone();
    bad_control.query.pop();
    expect_named(
        execute_looped(&input, &shared, &bad_control, &derived),
        "control query count",
    );
    expect_named(
        execute_looped_with(&input, &shared, &control, &derived, &[]),
        "slot count",
    );
}
