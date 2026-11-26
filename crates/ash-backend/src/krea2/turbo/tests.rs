// ponytail: synthetic fixtures compare exact values and cast reference f64 math.
#![allow(
    clippy::float_cmp,
    clippy::cast_lossless,
    clippy::cast_possible_truncation
)]

use super::*;
use std::cell::RefCell;

fn reference_sigmas(shift: f64) -> Vec<f64> {
    let denominator = (STEPS - 1) as f64;
    (0..STEPS)
        .map(|index| {
            let t = 1.0 - index as f64 / denominator;
            t / (t + shift * (1.0 - t))
        })
        .collect()
}

#[test]
fn krea2_turbo_schedule_matches_independent_reference() {
    let config = TurboConfig::default();
    let got = turbo_sigmas(&config).unwrap();
    let want = reference_sigmas(0.5);
    assert_eq!(got.len(), STEPS);
    assert_eq!(got[0], 1.0);
    assert_eq!(got[STEPS - 1], 0.0);
    for (index, (value, expected)) in got.iter().zip(want).enumerate() {
        assert!(
            (*value as f64 - expected).abs() < 1e-6,
            "step {index}: {value} vs {expected}"
        );
    }
    for pair in got.windows(2) {
        assert!(pair[0] > pair[1], "{pair:?}");
    }
}

#[test]
fn krea2_turbo_token_shift_is_clamped_and_refuses_bad_inputs() {
    assert_eq!(token_shift(1, 1.15).unwrap(), 0.5);
    assert_eq!(token_shift(256, 1.15).unwrap(), 0.5);
    assert!((token_shift(3328, 1.15).unwrap() - 0.825).abs() < 1e-6);
    assert_eq!(token_shift(6400, 1.15).unwrap(), 1.15);
    assert_eq!(token_shift(usize::MAX, 1.15).unwrap(), 1.15);
    for (tokens, mu, field) in [(0, 1.15, "tokens"), (256, 0.4, "mu"), (256, f32::NAN, "mu")] {
        let error = token_shift(tokens, mu).unwrap_err().to_string();
        assert!(error.contains(field), "{error}");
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

    let sigmas = reference_sigmas(0.5);
    assert_eq!(seen.borrow().len(), STEPS - 1);
    for (index, sigma) in seen.borrow().iter().enumerate() {
        assert!((*sigma as f64 - sigmas[index]).abs() < 1e-6);
    }
    let mut expected = [-1.0_f64, 2.0];
    for pair in sigmas.windows(2) {
        for (value, speed) in expected.iter_mut().zip(velocity) {
            *value += (pair[1] - pair[0]) * speed;
        }
    }
    for (value, want) in got.iter().zip(expected) {
        assert!((*value as f64 - want).abs() < 1e-4, "{value} vs {want}");
    }
}

#[test]
fn krea2_turbo_zero_velocity_is_identity_and_cfg_is_refused() {
    let config = TurboConfig::default();
    let input = vec![0.5_f32, -1.5, 2.0];
    let got = denoise(&input, &config, |current, _sigma| {
        Ok(vec![0.0; current.len()])
    })
    .unwrap();
    assert_eq!(got, input);

    let bad_cfg = TurboConfig { cfg: 1.0, ..config };
    let error = denoise(&input, &bad_cfg, |current, _| Ok(vec![0.0; current.len()]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("cfg"), "{error}");
    let bad_steps = TurboConfig { steps: 7, ..config };
    let error = turbo_sigmas(&bad_steps).unwrap_err().to_string();
    assert!(error.contains("steps"), "{error}");
    let error = denoise(&[], &config, |_, _| Ok(vec![]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("latent"), "{error}");
}
