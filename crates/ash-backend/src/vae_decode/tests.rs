use super::*;

#[test]
fn vae_decode_slice_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let up_shape = ConvTransposeShape {
        batch: 1,
        in_c: 2,
        out_c: 4,
        in_h: 1,
        in_w: 1,
        out_h: 2,
        out_w: 2,
        kernel: 2,
        stride: 2,
        padding: 0,
    };
    let proj_shape = ConvShape {
        batch: 1,
        in_c: 4,
        out_c: 3,
        in_h: 2,
        in_w: 2,
        out_h: 2,
        out_w: 2,
        kernel: 1,
        stride: 1,
        padding: 0,
    };
    let latent: Vec<f32> = (0u8..2).map(|i| f32::from(i) * 0.5 - 0.25).collect();
    let up_weights: Vec<f32> = (0u8..(2 * 4 * 4))
        .map(|i| f32::from(i % 5) * 0.2 - 0.4)
        .collect();
    let up_bias: Vec<f32> = vec![0.1, -0.1, 0.2, -0.2];
    let norm_gamma: Vec<f32> = vec![0.5, 1.0, 1.5, 2.0];
    let norm_beta: Vec<f32> = vec![0.05, -0.05, 0.1, -0.1];
    let proj_weights: Vec<f32> = (0u8..12).map(|i| f32::from(i) * 0.05 - 0.3).collect();
    let proj_bias: Vec<f32> = vec![0.1, -0.1, 0.2];
    let weights = VaeWeights {
        up_weights: &up_weights,
        up_bias: &up_bias,
        norm_gamma: &norm_gamma,
        norm_beta: &norm_beta,
        proj_weights: &proj_weights,
        proj_bias: &proj_bias,
    };

    let decoder = VaeDecode::new(device).expect("pipeline creation");
    let actual = decoder
        .run(&latent, up_shape, 2, 1e-5, proj_shape, &weights)
        .expect("gpu dispatch");
    let expected = cpu_decode_reference(&latent, up_shape, 2, 1e-5, proj_shape, &weights);
    assert_eq!(actual.len(), 3 * 2 * 2);
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}
