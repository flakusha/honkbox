use super::*;

#[test]
fn transpose_2d_swaps_rows_and_columns() {
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_eq!(
        transpose_2d(&values, 2, 3),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
    assert_eq!(transpose_2d(&transpose_2d(&values, 2, 3), 3, 2), values);
}

#[test]
fn nearest_upsample_replicates_each_pixel() {
    let values = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        nearest_upsample(&values, 1, 2, 2, 2),
        vec![
            1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0
        ]
    );
}

#[test]
fn mid_cross_attention_heads_match_vendored_sd15_config() {
    // `stable-diffusion.cpp/src/model/diffusion/unet.hpp`: `num_heads = 8`,
    // `num_head_channels = -1` -> `head_dim` = 1280 / 8 = 160.
    assert_eq!(CROSS_HEADS, 8);
    assert_eq!(TIME_CHANNELS / CROSS_HEADS, 160);
}

#[test]
fn resblock_time_projection_matches_silu_then_linear() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let unet = UnetReal::new(device).expect("pipelines");
    let channels = GROUPS;
    let as_f32 = |value: usize| f32::from(u16::try_from(value).expect("value fits u16"));
    let time: Vec<f32> = (0..TIME_CHANNELS)
        .map(|i| as_f32(i % 17) * 0.25 - 2.0)
        .collect();
    let weight: Vec<f32> = (0..TIME_CHANNELS * channels)
        .map(|i| as_f32(i % 11) * 0.1 - 0.5)
        .collect();
    let bias: Vec<f32> = (0..channels).map(|c| as_f32(c) * 0.05 - 0.5).collect();
    let norm = || NormWeights {
        gamma: vec![1.0; channels],
        beta: vec![0.0; channels],
    };
    let conv = || ConvWeights {
        weight: vec![0.0; channels * channels * 9],
        bias: vec![0.0; channels],
    };
    let weights = ResnetWeights {
        norm1: norm(),
        conv1: conv(),
        time: LinearWeights {
            weight: weight.clone(),
            bias: bias.clone(),
        },
        norm2: norm(),
        conv2: conv(),
        shortcut: None,
    };
    let expected: Vec<f32> = (0..channels)
        .map(|c| {
            (0..TIME_CHANNELS)
                .map(|i| {
                    let x = time[i];
                    (x / (1.0 + (-x).exp())) * weight[i * channels + c]
                })
                .sum::<f32>()
                + bias[c]
        })
        .collect();
    let actual = unet
        .resnet(
            &vec![0.0; channels],
            &time,
            &weights,
            channels,
            channels,
            1,
            1,
        )
        .expect("resnet");
    assert_eq!(actual.len(), channels);
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-3, "got {got}, want {want}");
    }
}
