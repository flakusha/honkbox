use super::*;

// Test-only reference over tiny fixed shapes; signed index math is checked
// by the asserts, so the pedantic cast lints add no safety here.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::needless_range_loop
)]
fn cpu_transpose(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    shape: ConvTransposeShape,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(shape.batch * shape.out_c * shape.out_h * shape.out_w);
    let in_plane = shape.in_h * shape.in_w;
    for n in 0..shape.batch {
        for oc in 0..shape.out_c {
            for oh in 0..shape.out_h {
                for ow in 0..shape.out_w {
                    let mut sum = bias[oc];
                    for ic in 0..shape.in_c {
                        for kh in 0..shape.kernel {
                            let ih =
                                oh as isize + shape.padding as isize - (kh * shape.stride) as isize;
                            if ih < 0 || ih % shape.stride as isize != 0 {
                                continue;
                            }
                            let ih = ih / shape.stride as isize;
                            if ih >= shape.in_h as isize {
                                continue;
                            }
                            for kw in 0..shape.kernel {
                                let iw = ow as isize + shape.padding as isize
                                    - (kw * shape.stride) as isize;
                                if iw < 0 || iw % shape.stride as isize != 0 {
                                    continue;
                                }
                                let iw = iw / shape.stride as isize;
                                if iw >= shape.in_w as isize {
                                    continue;
                                }
                                let in_index = (n * shape.in_c + ic) * in_plane
                                    + ih as usize * shape.in_w
                                    + iw as usize;
                                let weight_index = ((ic * shape.out_c + oc) * shape.kernel + kh)
                                    * shape.kernel
                                    + kw;
                                sum += input[in_index] * weights[weight_index];
                            }
                        }
                    }
                    out.push(sum);
                }
            }
        }
    }
    out
}

#[test]
fn conv_transpose_rejects_bad_shapes() {
    let shape = ConvTransposeShape {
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
    let input = vec![1.0; 2];
    let weights = vec![0.5; 2 * 4 * 2 * 2];
    let bias = vec![0.0; 4];
    assert!(validate(&input, &weights, &bias, shape).is_ok());
    assert!(
        validate(
            &input,
            &weights,
            &bias,
            ConvTransposeShape { out_w: 3, ..shape }
        )
        .is_err()
    );
    assert!(validate(&input, &weights, &bias[..3], shape).is_err());
}

#[test]
fn conv_transpose_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let shape = ConvTransposeShape {
        batch: 1,
        in_c: 2,
        out_c: 4,
        in_h: 2,
        in_w: 2,
        out_h: 4,
        out_w: 4,
        kernel: 2,
        stride: 2,
        padding: 0,
    };
    let input: Vec<f32> = (0u8..8).map(|i| f32::from(i) * 0.25 - 0.5).collect();
    let weights: Vec<f32> = (0u8..(2 * 4 * 2 * 2))
        .map(|i| f32::from(i % 7) * 0.125 - 0.25)
        .collect();
    let bias: Vec<f32> = (0u8..4).map(|i| f32::from(i) * 0.05).collect();

    let kernel = ConvTranspose2d::new(device).expect("pipeline creation");
    let actual = kernel
        .run(&input, &weights, &bias, shape)
        .expect("gpu dispatch");
    let expected = cpu_transpose(&input, &weights, &bias, shape);
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}
