use super::*;

#[test]
fn transpose_rejects_bad_shapes() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => return,
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let transpose = Transpose::new(device).expect("pipeline");
    assert!(transpose.run(&[1.0, 2.0, 3.0], 2, 2).is_err());
    assert!(transpose.run(&[], 0, 2).is_err());
}

#[test]
fn transpose_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let transpose = Transpose::new(device).expect("pipeline");
    let input: Vec<f32> = (0..15)
        .map(|i| f32::from(u8::try_from(i).expect("0..15")) * 0.5)
        .collect();
    let actual = transpose.run(&input, 3, 5).expect("gpu transpose");
    let expected: Vec<f32> = (0..15)
        .map(|index| input[(index % 3) * 5 + index / 3])
        .collect();
    assert_eq!(actual, expected);
}
