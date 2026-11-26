use super::*;

const ROUNDTRIP_TOL: f32 = 1e-4;
const CONV_TOL: f32 = 1e-6;

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "output length differs");
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= tol,
            "sample {i}: got {got}, want {want}, tol {tol}"
        );
    }
}

#[test]
fn short_signal_and_impulse_round_trip() {
    let config = StftConfig { window: 8, hop: 2 };
    let cases: [&[f32]; 2] = [
        &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        &[0.25, -0.5, 0.75, -1.0, 0.5, 0.125, -0.25],
    ];
    assert_eq!(SYNTHESIS_NORMALIZATION, "window-power");
    for signal in cases {
        let frames = analyze(signal, config).expect("analysis");
        let rebuilt = synthesize(&frames, config, signal.len()).expect("synthesis");
        assert_close(&rebuilt, signal, ROUNDTRIP_TOL);
    }
}

#[test]
fn frame_count_and_bin_shapes_follow_window_and_hop() {
    let config = StftConfig { window: 8, hop: 2 };
    let signal: Vec<f32> = (0..9).map(|i| i as f32 / 16.0).collect();
    let frames = analyze(&signal, config).expect("analysis");
    assert_eq!(frames.len(), (signal.len() - 1) / config.hop + 1);
    assert_eq!(frames.len(), 5);
    for frame in &frames {
        assert_eq!(frame.magnitude.len(), config.window / 2 + 1);
        assert_eq!(frame.phase.len(), config.window / 2 + 1);
        assert!(frame.magnitude.iter().all(|m| *m >= 0.0));
        assert!(frame.phase.iter().all(|p| p.is_finite()));
    }
    let single = analyze(&[1.0], config).expect("short analysis");
    assert_eq!(single.len(), 1);
}

#[test]
#[allow(clippy::float_cmp)] // exact inequality: a changed future sample must change output o=2
fn causal_conv_matches_hand_computation_and_ignores_future() {
    let signal = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    let kernel = [0.5f32, -0.25, 0.125];
    // o=0: 0.5*1; o=1: 0.5*3 - 0.25*2 + 0.125*1;
    // o=2: 0.5*5 - 0.25*4 + 0.125*3.
    let expected = [0.5f32, 1.125, 1.875];
    let got = causal_conv1d(&signal, &kernel, 2).expect("conv");
    assert_close(&got, &expected, CONV_TOL);

    let mut extended = signal.to_vec();
    extended.extend_from_slice(&[100.0, -100.0]);
    let extended_out = causal_conv1d(&extended, &kernel, 2).expect("extended conv");
    assert_close(&extended_out[..got.len()], &expected, CONV_TOL);

    let mut altered = signal;
    altered[3] = 50.0; // future for outputs o=0 and o=1, not o=2
    let altered_out = causal_conv1d(&altered, &kernel, 2).expect("altered conv");
    assert_close(&altered_out[..2], &expected[..2], CONV_TOL);
    assert_ne!(altered_out[2], expected[2]);
}

#[test]
fn malformed_inputs_return_named_errors() {
    let signal = [1.0f32, 2.0, 3.0, 4.0];
    let kernel = [0.5f32, 0.25];

    assert!(matches!(
        analyze(&signal, StftConfig { window: 0, hop: 1 }),
        Err(StftError::Format(_))
    ));
    assert!(matches!(
        analyze(&signal, StftConfig { window: 6, hop: 1 }),
        Err(StftError::Format(_))
    ));
    assert!(matches!(
        analyze(&signal, StftConfig { window: 8, hop: 0 }),
        Err(StftError::Format(_))
    ));
    assert!(matches!(
        analyze(&[], StftConfig { window: 8, hop: 2 }),
        Err(StftError::Empty)
    ));

    let config = StftConfig { window: 8, hop: 2 };
    let frames = analyze(&signal, config).expect("analysis");
    let mut broken = frames.clone();
    broken[0].magnitude.pop();
    assert!(matches!(
        synthesize(&broken, config, signal.len()),
        Err(StftError::Length(_))
    ));
    assert!(matches!(
        synthesize(&[], config, signal.len()),
        Err(StftError::Empty)
    ));
    assert!(matches!(
        synthesize(&frames, config, 0),
        Err(StftError::Format(_))
    ));

    assert!(matches!(
        causal_conv1d(&[], &kernel, 1),
        Err(StftError::Empty)
    ));
    assert!(matches!(
        causal_conv1d(&signal, &[], 1),
        Err(StftError::Format(_))
    ));
    assert!(matches!(
        causal_conv1d(&signal, &kernel, 0),
        Err(StftError::Format(_))
    ));
    assert!(matches!(
        causal_conv1d(&[1.0], &kernel, 1),
        Err(StftError::Length(_))
    ));
}

#[test]
fn public_front_end_round_trip_and_named_errors() {
    use crate::{StftConfig, StftError, StftFrame, analyze, causal_conv1d, synthesize};

    let config = StftConfig { window: 16, hop: 4 };
    let pcm: Vec<f32> = (0..24).map(|n| (n as f32 / 24.0 - 0.5) * 0.5).collect();
    let frames: Vec<StftFrame> = analyze(&pcm, config).expect("public analyze");
    assert_eq!(frames.len(), 6);
    let rebuilt = synthesize(&frames, config, pcm.len()).expect("public synthesize");
    assert_close(&rebuilt, &pcm, ROUNDTRIP_TOL);

    assert!(matches!(analyze(&[], config), Err(StftError::Empty)));
    assert!(matches!(
        analyze(&pcm, StftConfig { window: 12, hop: 4 }),
        Err(StftError::Format(_))
    ));
    let mut broken = frames;
    broken[0].phase.pop();
    assert!(matches!(
        synthesize(&broken, config, pcm.len()),
        Err(StftError::Length(_))
    ));
    assert!(matches!(
        causal_conv1d(&pcm, &[1.0], 0),
        Err(StftError::Format(_))
    ));
}
