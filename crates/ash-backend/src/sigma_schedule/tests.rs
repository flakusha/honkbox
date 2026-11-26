use super::{SigmaError, SigmaScheduleKind, get_sigmas};

#[test]
fn exponential_grid_is_log_spaced_and_ends_at_zero() {
    let sigmas = get_sigmas(SigmaScheduleKind::Exponential, 3, 1.0, 100.0, |t| t).unwrap();
    assert_eq!(sigmas.len(), 4);
    assert_eq!(sigmas[0], 100.0);
    assert_eq!(sigmas[1], 10.0);
    assert_eq!(sigmas[2], 1.0);
    assert_eq!(sigmas[3], 0.0);
}

#[test]
fn discrete_grid_uses_upstream_timestep_mapping() {
    let sigmas = get_sigmas(SigmaScheduleKind::Discrete, 4, 1.0, 1000.0, |t| 1000.0 - t).unwrap();
    assert_eq!(sigmas, vec![1.0, 334.0, 667.0, 1000.0, 0.0]);
}

#[test]
fn karras_grid_is_pow7_spaced_and_ends_at_zero() {
    let sigmas = get_sigmas(SigmaScheduleKind::Karras, 4, 1e-6, 1.0, |t| t).unwrap();
    assert_eq!(sigmas.len(), 5);
    assert!((sigmas[0] - 1.0).abs() < 1e-6);
    assert!((sigmas[4] - 0.0).abs() < 1e-6);
    let inv = |v: f32| (f64::from(v)).powf(1.0 / 7.0);
    let first = inv(sigmas[0]);
    let last = inv(sigmas[3]);
    assert!(last < first);
    for (i, sigma) in sigmas[..4].iter().enumerate() {
        let expected = first + i as f64 / 3.0 * (last - first);
        assert!((inv(*sigma) - expected).abs() < 1e-5, "step {i}");
    }
}

#[test]
fn invalid_inputs_fail_closed() {
    assert_eq!(
        get_sigmas(SigmaScheduleKind::Karras, 1, 0.1, 1.0, |t| t),
        Err(SigmaError::InvalidStepCount)
    );
    assert_eq!(
        get_sigmas(SigmaScheduleKind::Exponential, 4, 0.0, 1.0, |t| t),
        Err(SigmaError::InvalidRange)
    );
    assert_eq!(
        get_sigmas(SigmaScheduleKind::Karras, 4, 1.0, f32::INFINITY, |t| t),
        Err(SigmaError::InvalidRange)
    );
}
