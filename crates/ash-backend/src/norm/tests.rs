use super::*;

fn cpu_layer_norm(values: &[f32], cols: usize, gamma: &[f32], beta: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    let count = f32::from(u16::try_from(cols).expect("test cols"));
    for row in values.chunks(cols) {
        let mean: f32 = row.iter().sum::<f32>() / count;
        let variance: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / count;
        let inv_std = 1.0 / (variance + eps).sqrt();
        for (i, value) in row.iter().enumerate() {
            out.push((value - mean) * inv_std * gamma[i] + beta[i]);
        }
    }
    out
}

#[test]
fn layer_norm_rejects_bad_shapes() {
    let values = vec![1.0; 6];
    let gamma = vec![1.0; 3];
    let beta = vec![0.0; 3];
    assert!(validate(&values, 2, 3, &gamma, &beta).is_ok());
    assert!(validate(&values, 2, 3, &gamma, &beta[..2]).is_err());
    assert!(validate(&values, 2, 0, &gamma, &beta).is_err());
}

#[test]
fn layer_norm_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let cols = 4;
    let values = vec![
        1.0_f32, 2.0, 4.0, 8.0, -3.0, 0.5, 7.0, 2.5, 9.0, -1.0, 0.0, 3.0,
    ];
    let gamma = vec![0.8_f32, 1.2, -0.5, 2.0];
    let beta = vec![0.1_f32, -0.2, 0.3, -0.4];
    let kernel = LayerNorm::new(device).expect("pipeline creation");
    let actual = kernel
        .run(&values, 3, cols, &gamma, &beta, 1e-5)
        .expect("gpu dispatch");
    let expected = cpu_layer_norm(&values, cols, &gamma, &beta, 1e-5);
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}
