use super::*;

fn expect_named(result: Result<(), VkError>, field: &str) {
    match result {
        Err(VkError::Device(message)) => assert!(
            message.contains(field),
            "error {message:?} must name {field}"
        ),
        other => panic!("expected named error for {field}, got {other:?}"),
    }
}

#[test]
fn schedule_derives_48_visits_eight_globals_and_distinct_slots() {
    let derived = schedule(LAYER_COUNT, &GLOBAL_LAYERS, CORE_PASSES).expect("Mini schedule");
    assert_eq!(derived.visits.len(), 48);
    assert_eq!(derived.global_visits, 8);
    assert_eq!(derived.visits[0].phase, Phase::Prelude);
    assert_eq!(
        derived.visits[5],
        Visit {
            layer: 5,
            pass: None,
            phase: Phase::Prelude,
            global: true,
            slot: 5,
        }
    );
    assert_eq!(derived.visits[6].slot, 6);
    assert_eq!(derived.visits[18].slot, 24);
    assert_eq!(derived.visits[41].layer, CORE_END - 1);
    assert_eq!(derived.visits[41].pass, Some(2));
    assert!(derived.visits[41].global);
    assert_eq!(derived.visits[41].slot, 47);
    assert_eq!(derived.visits[47].layer, 23);
    assert!(derived.visits[47].global);
    let mut slots: Vec<usize> = derived.visits.iter().map(|visit| visit.slot).collect();
    slots.sort_unstable();
    slots.dedup();
    assert_eq!(slots.len(), 48);
}

#[test]
fn wrong_counts_and_indices_are_refused_by_name() {
    expect_named(
        schedule(23, &GLOBAL_LAYERS, CORE_PASSES).map(|_| ()),
        "layer_count",
    );
    expect_named(
        schedule(LAYER_COUNT, &[5, 11, 16, 23], CORE_PASSES).map(|_| ()),
        "global_layers[2]",
    );
    expect_named(
        schedule(LAYER_COUNT, &GLOBAL_LAYERS[..3], CORE_PASSES).map(|_| ()),
        "global_layers",
    );
    expect_named(
        schedule(LAYER_COUNT, &GLOBAL_LAYERS, 2).map(|_| ()),
        "passes",
    );
}

#[test]
fn only_text_mini_is_admitted_by_name() {
    assert!(admit("text", "mini").is_ok());
    for variant in [
        "small",
        "large",
        "dspark",
        "uncensored",
        "image",
        "audio",
        "vision",
    ] {
        expect_named(admit("text", variant), variant);
    }
    expect_named(admit("image", "mini"), "image");
}
