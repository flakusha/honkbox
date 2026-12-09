// ponytail: synthetic fixtures compare exact values and cast reference f64 math.
#![allow(
    clippy::float_cmp,
    clippy::cast_lossless,
    clippy::cast_possible_truncation
)]

use super::*;
use std::cell::{Cell, RefCell};

/// Independent f64 transcription of the pinned schedule: `linspace(1, 1/8, 8)`
/// through the exponential dynamic shift, then the terminal zero.
fn reference_sigmas() -> [f64; STEPS + 1] {
    // Exact f64 pin: `DISTILLED_MU` itself is an f32 sample of 1.15, and the
    // anchors below were evaluated from the unrounded constant.
    let weight = f64::exp(1.15);
    let mut out = [0.0_f64; STEPS + 1];
    for (index, sigma) in out.iter_mut().enumerate().take(STEPS) {
        let t = 1.0 - index as f64 / STEPS as f64;
        *sigma = weight / (weight + (1.0 / t - 1.0));
    }
    out
}

#[test]
fn krea2_turbo_schedule_matches_independent_reference() {
    let config = TurboConfig::default();
    let got = turbo_sigmas(&config).unwrap();
    // Literal anchors evaluated outside the crate from `e^1.15 = 3.158192909690`.
    let anchors = [
        1.0_f64,
        0.956_723_727_122,
        0.904_530_766_739,
        0.840_348_802_092,
        0.759_510_916_949,
        0.654_566_803_388,
        0.512_844_101_509,
        0.310_901_056_691,
        0.0,
    ];
    assert_eq!(got.len(), STEPS + 1);
    assert_eq!(got[0], 1.0);
    assert_eq!(got[STEPS], 0.0);
    for (index, ((value, expected), anchor)) in
        got.iter().zip(reference_sigmas()).zip(anchors).enumerate()
    {
        assert!(
            (*value as f64 - expected).abs() < 1e-6,
            "step {index}: {value} vs {expected}"
        );
        assert!(
            (expected - anchor).abs() < 1e-11,
            "transcription {expected} vs anchor {anchor}"
        );
    }
    for pair in got.windows(2) {
        assert!(pair[0] > pair[1], "{pair:?}");
    }
}

#[test]
fn krea2_turbo_denoise_matches_hand_computed_cpu_loop() {
    let config = TurboConfig::default();
    let velocity = [0.25_f64, -0.5_f64];
    let seen = RefCell::new(Vec::new());
    let got = denoise(&[-1.0_f32, 2.0], &config, |current, sigma| {
        assert_eq!(current.len(), velocity.len());
        seen.borrow_mut().push(sigma);
        Ok(vec![velocity[0] as f32, velocity[1] as f32])
    })
    .unwrap();

    let sigmas = reference_sigmas();
    assert_eq!(seen.borrow().len(), STEPS);
    for (index, sigma) in seen.borrow().iter().enumerate() {
        assert!((*sigma as f64 - sigmas[index]).abs() < 1e-6);
    }
    let mut expected = [-1.0_f64, 2.0];
    for pair in sigmas.windows(2) {
        for (value, speed) in expected.iter_mut().zip(velocity) {
            *value += (pair[1] - pair[0]) * speed;
        }
    }
    // A constant velocity integrates to `x0 - v` over the unit sigma interval.
    for (index, value) in got.iter().enumerate() {
        let closed_form = [-1.0_f64, 2.0][index] - velocity[index];
        assert!(
            (*value as f64 - closed_form).abs() < 1e-5,
            "{value} vs {closed_form}"
        );
        assert!((expected[index] - closed_form).abs() < 1e-12);
    }
}

#[test]
fn krea2_turbo_zero_velocity_is_identity_and_recipes_are_refused() {
    let config = TurboConfig::default();
    let input = vec![0.5_f32, -1.5, 2.0];
    let got = denoise(&input, &config, |current, _| Ok(vec![0.0; current.len()])).unwrap();
    assert_eq!(got, input);

    // The Raw recipe and every other knob are refused before any prediction.
    let calls = Cell::new(0);
    let recipes = [
        (TurboConfig { cfg: 4.5, ..config }, "cfg"),
        (
            TurboConfig {
                steps: 28,
                ..config
            },
            "steps",
        ),
        (TurboConfig { steps: 7, ..config }, "steps"),
    ];
    for (recipe, field) in recipes {
        let error = denoise(&input, &recipe, |current, _| {
            calls.set(calls.get() + 1);
            Ok(vec![0.0; current.len()])
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains(field), "{error}");
    }
    assert_eq!(calls.get(), 0);
    let error = denoise(&[], &config, |_, _| Ok(vec![]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("latent"), "{error}");
}
