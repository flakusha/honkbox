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

fn cpu_block(
    input: &[f32],
    weights: &UnetInputWeights<'_>,
    shape: UnetInputShape,
    eps: f32,
) -> Vec<f32> {
    let out_h = UnetInputShape::out_side(shape.in_h, shape.kernel, shape.stride, shape.padding)
        .expect("test height");
    let out_w = UnetInputShape::out_side(shape.in_w, shape.kernel, shape.stride, shape.padding)
        .expect("test width");
    let spatial = shape.in_h * shape.in_w;
    let mut convolved = vec![0.0_f32; shape.batch * shape.out_c * out_h * out_w];
    for n in 0..shape.batch {
        for oc in 0..shape.out_c {
            for y in 0..out_h {
                for x in 0..out_w {
                    let mut sum = 0.0_f32;
                    for ic in 0..shape.in_c {
                        for ky in 0..shape.kernel {
                            for kx in 0..shape.kernel {
                                let iy = y * shape.stride + ky;
                                let ix = x * shape.stride + kx;
                                if iy < shape.padding
                                    || ix < shape.padding
                                    || iy >= shape.padding + shape.in_h
                                    || ix >= shape.padding + shape.in_w
                                {
                                    continue;
                                }
                                let pixel = n * shape.in_c * spatial
                                    + ic * spatial
                                    + (iy - shape.padding) * shape.in_w
                                    + ix
                                    - shape.padding;
                                let weight = ((oc * shape.in_c + ic) * shape.kernel + ky)
                                    * shape.kernel
                                    + kx;
                                sum += input[pixel] * weights.kernel[weight];
                            }
                        }
                    }
                    let index = ((n * shape.out_c + oc) * out_h + y) * out_w + x;
                    convolved[index] = sum + weights.bias[oc];
                }
            }
        }
    }

    let group_size = shape.out_c / shape.groups * out_h * out_w;
    let count = f32::from(u16::try_from(group_size).expect("test group"));
    let mut normalized = convolved.clone();
    for group in 0..shape.batch * shape.groups {
        let start = group * group_size;
        let slice = &convolved[start..start + group_size];
        let mean = slice.iter().sum::<f32>() / count;
        let variance = slice.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / count;
        for offset in 0..group_size {
            let channel = group % shape.groups + offset / (out_h * out_w);
            normalized[start + offset] = (slice[offset] - mean) / (variance + eps).sqrt()
                * weights.gamma[channel]
                + weights.beta[channel];
        }
    }
    normalized.iter().map(|x| x / (1.0 + (-x).exp())).collect()
}

#[test]
fn block_matches_cpu_reference() {
    let Some(device) = device() else { return };
    let block = UnetInputBlock::new(device).expect("pipeline");
    let shape = UnetInputShape {
        batch: 1,
        in_c: 2,
        out_c: 3,
        in_h: 3,
        in_w: 3,
        kernel: 3,
        stride: 1,
        padding: 1,
        groups: 1,
    };
    let input: Vec<f32> = (0..18)
        .map(|i| f32::from(u8::try_from(i).expect("0..18")) * 0.1 - 0.9)
        .collect();
    let kernel: Vec<f32> = (0..54)
        .map(|i| f32::from(u8::try_from(i % 7).expect("0..7")) * 0.1 - 0.3)
        .collect();
    let bias = [0.05_f32, -0.1, 0.02];
    let gamma = [1.0_f32, 0.9, 1.1];
    let beta = [0.0_f32, 0.1, -0.1];
    let weights = UnetInputWeights {
        kernel: &kernel,
        bias: &bias,
        gamma: &gamma,
        beta: &beta,
    };
    let expected = cpu_block(&input, &weights, shape, 1e-5);
    let actual = block.run(&input, &weights, shape, 1e-5).expect("gpu block");
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-3, "got {got}, want {want}");
    }
}

#[test]
fn block_rejects_bad_shapes() {
    let Some(device) = device() else { return };
    let block = UnetInputBlock::new(device).expect("pipeline");
    let shape = UnetInputShape {
        batch: 1,
        in_c: 2,
        out_c: 3,
        in_h: 3,
        in_w: 3,
        kernel: 3,
        stride: 1,
        padding: 0,
        groups: 1,
    };
    let kernel = vec![0.1_f32; 54];
    let bias = [0.0_f32; 3];
    let gamma = [1.0_f32; 3];
    let beta = [0.0_f32; 3];
    let weights = UnetInputWeights {
        kernel: &kernel,
        bias: &bias,
        gamma: &gamma,
        beta: &beta,
    };
    assert!(block.run(&[], &weights, shape, 1e-5).is_err());
    let bad_groups = UnetInputShape { groups: 2, ..shape };
    assert!(block.run(&[0.0; 18], &weights, bad_groups, 1e-5).is_err());
    let bad_kernel = UnetInputShape { kernel: 5, ..shape };
    assert!(block.run(&[0.0; 18], &weights, bad_kernel, 1e-5).is_err());
}
