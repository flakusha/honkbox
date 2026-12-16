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

/// The `coopmat_*` GLSL is compiled only under the test-only `coopmat`
/// feature, and its pipelines are otherwise built only on a live GPU, so
/// nothing headless validated the embedded bytes: a swapped or truncated
/// `.spv` would compile fine and dispatch the wrong kernel. Every base
/// shader is already magic-checked via `spirv_words` (above and in
/// `pipeline_cache::tests::every_embedded_kernel_is_named`).
#[cfg(feature = "coopmat")]
#[test]
fn coopmat_embedded_shaders_are_valid_spirv() {
    let coopmat = [
        COOPMAT_SPIRV,
        COOPMAT_ID_SPIRV,
        COOPMAT_GROUPED_SPIRV,
        COOPMAT_GROUPED_ID_SPIRV,
    ];
    for bytes in coopmat {
        assert_eq!(spirv_words(bytes).first(), Some(&SPIRV_MAGIC));
    }
    for (i, a) in coopmat.iter().enumerate() {
        for b in &coopmat[i + 1..] {
            assert_ne!(a, b, "coopmat embeddings must be distinct shaders");
        }
    }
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
