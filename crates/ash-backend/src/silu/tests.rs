use super::*;

#[test]
fn silu_dispatches_on_vulkan_device() {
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
    let kernel = Silu::new(device).expect("pipeline creation");
    let actual = kernel.run(&values).expect("gpu dispatch");
    let expected: Vec<f32> = values.iter().map(|x| x / (1.0 + (-x).exp())).collect();
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
    }
}
