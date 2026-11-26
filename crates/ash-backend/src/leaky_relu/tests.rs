use super::*;

#[test]
fn leaky_relu_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let values: Vec<f32> = (0..129)
        .map(|i| f32::from(u8::try_from(i % 11).expect("0..11")) * 0.5 - 2.5)
        .collect();
    let kernel = LeakyRelu::new(device).expect("pipeline creation");
    let actual = kernel.run(&values).expect("gpu dispatch");
    let expected: Vec<f32> = values
        .iter()
        .map(|x| if *x < 0.0 { 0.2 * x } else { *x })
        .collect();
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    assert!(matches!(kernel.run(&[]), Err(VkError::Device(_))));
}
