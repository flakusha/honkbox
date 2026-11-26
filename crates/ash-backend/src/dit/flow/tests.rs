use super::*;

#[test]
fn flow_dit_substrate_sigma_embedding_half_split_and_finiteness() {
    let values = sigma_embedding(0.5, 6, 1.0).unwrap();
    let expected = [0.5_f32.cos(); 3].into_iter().chain([0.5_f32.sin(); 3]);
    for (got, want) in values.iter().zip(expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    let swept = sigma_embedding(1.0, 8, 100.0).unwrap();
    assert_eq!(swept.len(), 8);
    assert!(swept.iter().all(|value| value.is_finite()));
}

#[test]
fn flow_dit_substrate_sigma_embedding_zero_sigma_shape() {
    let values = sigma_embedding(0.0, 6, 100.0).unwrap();
    assert_eq!(&values[..3], &[1.0, 1.0, 1.0]);
    assert_eq!(&values[3..], &[0.0, 0.0, 0.0]);
}

#[test]
fn flow_dit_substrate_sigma_embedding_rejects_bad_inputs_by_name() {
    let cases = [
        (f32::NAN, 4, 10.0, "sigma"),
        (0.5, 0, 10.0, "width"),
        (0.5, 3, 10.0, "width"),
        (0.5, 4, 0.0, "theta"),
        (0.5, 4, f32::INFINITY, "theta"),
    ];
    for (sigma, width, theta, field) in cases {
        let error = sigma_embedding(sigma, width, theta)
            .unwrap_err()
            .to_string();
        assert!(error.contains(field), "{error}");
    }
}

#[test]
fn flow_dit_substrate_shifted_schedule_endpoints_and_descent() {
    let sigmas = shifted_schedule(5, 1.0).unwrap();
    assert_eq!(sigmas[0], 1.0);
    assert_eq!(sigmas[4], 0.0);
    for pair in sigmas.windows(2) {
        assert!(pair[0] > pair[1], "{pair:?}");
    }
    let expected = [1.0, 0.75, 0.5, 0.25, 0.0];
    for (got, want) in sigmas.iter().zip(expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
}

#[test]
fn flow_dit_substrate_shifted_schedule_shift_effect_and_rejections() {
    let unit = shifted_schedule(3, 1.0).unwrap();
    let shifted = shifted_schedule(3, 3.0).unwrap();
    assert!(shifted[1] < unit[1]);
    assert_eq!(shifted[0], 1.0);
    assert_eq!(shifted[2], 0.0);
    for (steps, shift, field) in [(1, 1.0, "steps"), (4, 0.0, "shift"), (4, f32::NAN, "shift")] {
        let error = shifted_schedule(steps, shift).unwrap_err().to_string();
        assert!(error.contains(field), "{error}");
    }
}

#[test]
fn flow_dit_substrate_euler_step_numeric_result() {
    let next = euler_step(&[1.0, 2.0], &[0.5, -1.0], 0.2, 0.5).unwrap();
    for (got, want) in next.iter().zip([1.15_f32, 1.7]) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    let held = euler_step(&[1.0, 2.0], &[0.5, -1.0], 0.5, 0.5).unwrap();
    assert_eq!(held, vec![1.0, 2.0]);
}

#[test]
fn flow_dit_substrate_euler_step_rejects_bad_inputs_by_name() {
    let error = euler_step(&[], &[], 0.0, 1.0).unwrap_err().to_string();
    assert!(error.contains("latent"), "{error}");
    let error = euler_step(&[1.0], &[1.0, 2.0], 0.0, 1.0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("velocity"), "{error}");
    let error = euler_step(&[f32::NAN], &[1.0], 0.0, 1.0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("latent"), "{error}");
    let error = euler_step(&[1.0], &[f32::INFINITY], 0.0, 1.0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("velocity"), "{error}");
    let error = euler_step(&[1.0], &[1.0], f32::NAN, 1.0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("sigma"), "{error}");
    let error = euler_step(&[1.0], &[1.0], 0.0, f32::NAN)
        .unwrap_err()
        .to_string();
    assert!(error.contains("sigma_next"), "{error}");
}
