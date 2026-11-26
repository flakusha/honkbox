use super::*;

fn cpu_softmax(values: &[f32], cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    for row in values.chunks(cols) {
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = row.iter().map(|v| (v - maximum).exp()).collect();
        let total: f32 = weights.iter().sum();
        out.extend(weights.iter().map(|w| w / total));
    }
    out
}

#[test]
fn softmax_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = Softmax::new(device).expect("pipeline creation");
    // Three rows exercise the partial-workgroup guard; 1000.0 checks
    // numerical stability against overflow in exp().
    let cols = 5;
    let values = vec![
        1000.0, 1001.0, 999.0, -4.0, 0.0, //
        1.0, 2.0, 3.0, 4.0, 5.0, //
        -20.0, -10.0, 0.0, 10.0, 20.0,
    ];
    let actual = kernel.run(&values, 3, cols).expect("gpu dispatch");
    let expected = cpu_softmax(&values, cols);
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    for row in actual.chunks(cols) {
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row sum {sum}");
    }
}
