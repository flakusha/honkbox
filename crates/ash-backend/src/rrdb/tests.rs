use super::*;

fn weights() -> RrdbWeights {
    let convs = std::array::from_fn(|index| {
        let in_c = CHANNELS + index * GROWTH;
        let out_c = conv_out_channels(index);
        ConvWeights {
            weights: (0..out_c * in_c * 9)
                .map(|i| f32::from(u8::try_from((i + index) % 13).expect("0..13")) * 0.002 - 0.012)
                .collect(),
            bias: (0..out_c)
                .map(|i| f32::from(u8::try_from((i + index) % 7).expect("0..7")) * 0.01 - 0.03)
                .collect(),
        }
    });
    RrdbWeights { convs }
}

fn cpu_conv(input: &[f32], tensors: &ConvWeights, in_c: usize, h: usize, w: usize) -> Vec<f32> {
    let out_c = tensors.bias.len();
    let mut out = vec![0.0; out_c * h * w];
    for oc in 0..out_c {
        for y in 0..h {
            for x in 0..w {
                let mut sum = tensors.bias[oc];
                for ic in 0..in_c {
                    for ky in 0..3 {
                        let iy = y + ky;
                        if iy < 1 || iy > h {
                            continue;
                        }
                        for kx in 0..3 {
                            let ix = x + kx;
                            if ix < 1 || ix > w {
                                continue;
                            }
                            let input_index = (ic * h + iy - 1) * w + ix - 1;
                            let weight_index = ((oc * in_c + ic) * 3 + ky) * 3 + kx;
                            sum += input[input_index] * tensors.weights[weight_index];
                        }
                    }
                }
                out[(oc * h + y) * w + x] = sum;
            }
        }
    }
    out
}

fn cpu_rrdb(input: &[f32], shape: RrdbShape, weights: &RrdbWeights) -> Vec<f32> {
    let mut dense = input.to_vec();
    let mut output = Vec::new();
    for (index, tensors) in weights.convs.iter().enumerate() {
        let mut current = cpu_conv(
            &dense,
            tensors,
            CHANNELS + index * GROWTH,
            shape.height,
            shape.width,
        );
        for value in &mut current {
            *value = if *value < 0.0 { 0.2 * *value } else { *value };
        }
        if index + 1 == CONVOLUTIONS {
            output = current;
        } else {
            dense.extend_from_slice(&current);
        }
    }
    input.iter().zip(output).map(|(x, d)| 0.2 * x + d).collect()
}

#[test]
fn rrdb_spike_cpu_vectors_prove_residual_and_dense_channels() {
    let shape = RrdbShape {
        batch: 1,
        height: 2,
        width: 2,
    };
    let input = (0..CHANNELS * 4)
        .map(|i| f32::from(u8::try_from(i % 9).expect("0..9")) - 4.0)
        .collect::<Vec<_>>();
    let mut zero = weights();
    for tensors in &mut zero.convs {
        tensors.weights.fill(0.0);
        tensors.bias.fill(0.0);
    }
    let output = cpu_rrdb(&input, shape, &zero);
    assert_eq!(output.len(), input.len());
    for (got, want) in output.iter().zip(&input) {
        assert_eq!(*got, 0.2 * want);
    }

    let mut one = weights();
    for tensors in &mut one.convs {
        tensors.weights.fill(0.0);
        tensors.bias.fill(0.0);
    }
    one.convs[0].bias.fill(1.0);
    for oc in 0..CHANNELS {
        let weight_index = ((oc * (CHANNELS + 4 * GROWTH) + CHANNELS) * 3 + 1) * 3 + 1;
        one.convs[4].weights[weight_index] = 1.0;
    }
    let output = cpu_rrdb(&input, shape, &one);
    for (got, want) in output.iter().zip(&input) {
        assert_eq!(*got, 0.2 * want + 1.0);
    }
}

#[test]
fn rrdb_spike_rejects_wrong_shapes_and_weights_before_dispatch() {
    let shape = RrdbShape {
        batch: 1,
        height: 2,
        width: 2,
    };
    let input = vec![0.0; CHANNELS * 4];
    let valid = weights();
    assert_eq!(validate(&input, shape, &valid), Ok(4));
    assert!(validate(&input[..1], shape, &valid).is_err());
    assert!(validate(&input, RrdbShape { batch: 2, ..shape }, &valid).is_err());
    let mut bad = weights();
    bad.convs[2].weights.pop();
    assert!(validate(&input, shape, &bad).is_err());
}

#[test]
fn rrdb_spike_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let shape = RrdbShape {
        batch: 1,
        height: 2,
        width: 2,
    };
    let input = (0..CHANNELS * 4)
        .map(|i| f32::from(u8::try_from(i % 9).expect("0..9")) * 0.125 - 0.5)
        .collect::<Vec<_>>();
    let weights = weights();
    let block = RrdbBlock::new(device).expect("rrdb pipelines");
    let actual = block.run(&input, shape, &weights).expect("rrdb dispatch");
    let expected = cpu_rrdb(&input, shape, &weights);
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 2e-4, "got {got}, want {want}");
    }
}

fn pixel_shuffle(
    input: &[f32],
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
    factor: usize,
) -> Result<Vec<f32>, VkError> {
    let scale = factor
        .checked_mul(factor)
        .ok_or_else(|| VkError::Device("pixel_shuffle: overflow".into()))?;
    if batch == 0 || height == 0 || width == 0 || scale == 0 || !channels.is_multiple_of(scale) {
        return Err(VkError::Device(
            "pixel_shuffle: channels must divide by factor²".into(),
        ));
    }
    let out_c = channels / scale;
    let out_h = height * factor;
    let out_w = width * factor;
    let expected = batch * channels * height * width;
    if input.len() != expected {
        return Err(VkError::Device(
            "pixel_shuffle: input length mismatch".into(),
        ));
    }
    let mut output = Vec::with_capacity(batch * out_c * out_h * out_w);
    for n in 0..batch {
        for c in 0..out_c {
            for y in 0..out_h {
                for x in 0..out_w {
                    let sub = (y % factor) * factor + x % factor;
                    let src_c = c * scale + sub;
                    let src = ((n * channels + src_c) * height + y / factor) * width + x / factor;
                    output.push(input[src]);
                }
            }
        }
    }
    Ok(output)
}

#[test]
fn pixel_shuffle_spike_factors_two_and_four_preserve_batch() {
    for factor in [2, 4] {
        let input = (0..2 * 16 * 2 * 3)
            .map(|i| f32::from(u16::try_from(i).expect("small index")))
            .collect::<Vec<_>>();
        let output = pixel_shuffle(&input, 2, 16, 2, 3, factor).expect("shuffle");
        assert_eq!(
            output.len(),
            2 * (16 / (factor * factor)) * 2 * factor * 3 * factor
        );
        for n in 0..2 {
            for c in 0..16 / (factor * factor) {
                for y in 0..2 * factor {
                    for x in 0..3 * factor {
                        let sub = (y % factor) * factor + x % factor;
                        let src_c = c * factor * factor + sub;
                        let src = ((n * 16 + src_c) * 2 + y / factor) * 3 + x / factor;
                        let dst =
                            ((n * (16 / (factor * factor)) + c) * 2 * factor + y) * 3 * factor + x;
                        assert_eq!(output[dst], input[src]);
                    }
                }
            }
        }
    }
    assert!(pixel_shuffle(&[0.0; 4], 1, 3, 1, 1, 2).is_err());
}
