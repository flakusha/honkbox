use super::*;

fn cpu_conv(input: &[f32], weights: &[f32], bias: &[f32], shape: ConvShape) -> Vec<f32> {
    let mut out = Vec::with_capacity(shape.batch * shape.out_c * shape.out_h * shape.out_w);
    let plane = shape.out_h * shape.out_w;
    for n in 0..shape.batch {
        for (oc, &bias_oc) in bias.iter().enumerate().take(shape.out_c) {
            for pos in 0..plane {
                let (oh, ow) = (pos / shape.out_w, pos % shape.out_w);
                let mut sum = bias_oc;
                for ic in 0..shape.in_c {
                    for kh in 0..shape.kernel {
                        let ih = oh * shape.stride + kh;
                        if ih < shape.padding || ih >= shape.padding + shape.in_h {
                            continue;
                        }
                        for kw in 0..shape.kernel {
                            let iw = ow * shape.stride + kw;
                            if iw < shape.padding || iw >= shape.padding + shape.in_w {
                                continue;
                            }
                            let in_offset = ((n * shape.in_c + ic) * shape.in_h + ih
                                - shape.padding)
                                * shape.in_w
                                + iw
                                - shape.padding;
                            let weight_offset =
                                ((oc * shape.in_c + ic) * shape.kernel + kh) * shape.kernel + kw;
                            sum += input[in_offset] * weights[weight_offset];
                        }
                    }
                }
                out.push(sum);
            }
        }
    }
    out
}

#[test]
fn conv2d_rejects_bad_shapes() {
    let shape = ConvShape {
        batch: 1,
        in_c: 1,
        out_c: 1,
        in_h: 3,
        in_w: 3,
        out_h: 2,
        out_w: 2,
        kernel: 2,
        stride: 1,
        padding: 0,
    };
    let input = vec![0.0; 9];
    let weights = vec![0.0; 4];
    let bias = vec![0.0];
    assert!(validate(&input, &weights, &bias, shape).is_ok());
    assert!(validate(&input, &weights, &bias, ConvShape { out_w: 3, ..shape }).is_err());
    assert!(validate(&input, &weights, &[], shape).is_err());
}

#[test]
fn conv2d_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let shape = ConvShape {
        batch: 1,
        in_c: 2,
        out_c: 2,
        in_h: 4,
        in_w: 4,
        out_h: 4,
        out_w: 4,
        kernel: 3,
        stride: 1,
        padding: 1,
    };
    let value = |i: usize| f32::from(u8::try_from(i % 9).expect("0..9")) * 0.125 - 0.5;
    let input: Vec<f32> = (0..32).map(value).collect();
    let weights: Vec<f32> = (0..36).map(|i| value(i + 3)).collect();
    let bias = vec![0.25_f32, -0.5];

    let kernel = Conv2d::new(device).expect("pipeline creation");
    let actual = kernel
        .run(&input, &weights, &bias, shape)
        .expect("gpu dispatch");
    let expected = cpu_conv(&input, &weights, &bias, shape);
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}
