use super::*;

fn device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(device) => Some(Arc::new(device)),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            None
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    }
}

fn cpu_gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6_f32 * (x + 0.044_715_f32 * x * x * x)).tanh())
}

fn cpu_quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

#[test]
fn gelu_matches_cpu_reference() {
    let Some(device) = device() else { return };
    let gelu = Gelu::new(device).expect("pipeline");
    let values: Vec<f32> = (0..130)
        .map(|i| f32::from(u8::try_from(i % 13).expect("0..13")) * 0.5 - 3.0)
        .collect();
    let actual = gelu.run(&values).expect("gpu gelu");
    let expected: Vec<f32> = values.iter().copied().map(cpu_gelu).collect();
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
    assert!(gelu.run(&[]).is_err());
}

#[test]
fn quick_gelu_matches_cpu_reference_and_differs_from_tanh() {
    let Some(device) = device() else { return };
    let gelu = Gelu::new(device).expect("pipeline");
    let values: Vec<f32> = (0..130)
        .map(|i| f32::from(u8::try_from(i % 13).expect("0..13")) * 0.5 - 3.0)
        .collect();
    let actual = gelu
        .run_with_activation(&values, Activation::QuickGelu)
        .expect("gpu quick gelu");
    let expected: Vec<f32> = values.iter().copied().map(cpu_quick_gelu).collect();
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
    let tanh = gelu.run(&values).expect("gpu tanh gelu");
    let max_delta = tanh
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_delta > 0.01, "activations too close: {max_delta}");
    assert!(
        gelu.run_with_activation(&[], Activation::QuickGelu)
            .is_err()
    );
}

#[test]
fn feed_forward_matches_cpu_reference_for_both_activations() {
    let Some(device) = device() else { return };
    let block = FeedForward::new(device).expect("pipeline");
    let input = [0.2_f32, -0.4, 0.6, -0.8];
    let w1 = [0.1_f32, 0.2, -0.3, 0.4, 0.5, -0.6];
    let w2 = [0.7_f32, -0.2, 0.3, 0.1, -0.1, 0.4];
    let hidden = w1.len() / 2;
    let expanded: Vec<f32> = (0..2)
        .flat_map(|row| {
            (0..hidden)
                .map(move |col| input[2 * row] * w1[col] + input[2 * row + 1] * w1[hidden + col])
        })
        .collect();
    let expected = |activation: fn(f32) -> f32| -> Vec<f32> {
        expanded
            .chunks(hidden)
            .flat_map(|row| {
                (0..2).map(move |col| {
                    (0..hidden)
                        .map(|h| activation(row[h]) * w2[h * 2 + col])
                        .sum::<f32>()
                })
            })
            .collect()
    };
    for (activation, cpu) in [
        (Activation::TanhGelu, cpu_gelu as fn(f32) -> f32),
        (Activation::QuickGelu, cpu_quick_gelu as fn(f32) -> f32),
    ] {
        let actual = block
            .run_with_bias_activation(&input, &w1, &[], &w2, &[], 2, 2, hidden, activation)
            .expect("ffn");
        for (got, want) in actual.iter().zip(&expected(cpu)) {
            assert!((got - want).abs() < 1e-3, "got {got}, want {want}");
        }
    }
}
