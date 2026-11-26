use super::*;

fn device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(device) => Some(Arc::new(device)),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => None,
        Err(e) => panic!("vulkan api failed: {e:?}"),
    }
}

#[test]
fn embedded_shaders_are_valid_spirv() {
    assert_eq!(spirv_words(ELEMENTWISE_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(MATMUL_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(SOFTMAX_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(LAYER_NORM_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(CONV2D_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(SILU_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(LEAKY_RELU_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(GROUP_NORM_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(
        spirv_words(CONV_TRANSPOSE_SPIRV).first(),
        Some(&SPIRV_MAGIC)
    );
    assert_eq!(spirv_words(RMS_NORM_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(ROPE_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(SWIGLU_SPIRV).first(), Some(&SPIRV_MAGIC));
    assert_eq!(spirv_words(SHORT_CONV_SPIRV).first(), Some(&SPIRV_MAGIC));
}

#[test]
fn elementwise_add_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = ElementwiseAdd::new(device).expect("pipeline creation");
    // 4097 is deliberately not a multiple of the 64-wide local size: it
    // exercises the shader's count guard and the workgroup ceil.
    let lhs = vec![1.5_f32; 4097];
    let rhs = vec![2.25_f32; 4097];
    assert_eq!(
        kernel.run(&lhs, &rhs).expect("gpu dispatch"),
        vec![3.75; 4097]
    );
    assert!(matches!(kernel.run(&[], &[]), Err(VkError::Device(_))));
}

#[test]
fn elementwise_add_broadcasts_row_bias() {
    let Some(device) = device() else { return };
    let kernel = ElementwiseAdd::new(device).expect("pipeline");
    let values = [1.0_f32, 2.0, 3.0, 4.0];
    let bias = [0.5_f32, -0.5];
    assert_eq!(
        kernel.run_broadcast(&values, &bias).expect("broadcast"),
        vec![1.5_f32, 1.5, 3.5, 3.5]
    );
    assert!(matches!(
        kernel.run_broadcast(&values, &[1.0, 2.0, 3.0]),
        Err(VkError::Device(_))
    ));
}
