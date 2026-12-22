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

#[test]
fn load_cross_accepts_biasless_attn2_projections() {
    // Real SD 1.5 layout (DreamShaper8_LCM header dump, wave D): attn2
    // to_q/to_k/to_v are weight-only; to_out.0 keeps its bias. load_cross
    // must resolve the q/k/v biases to zeros instead of failing the load
    // with `checkpoint missing tensor '...attn2.to_q.bias'`.
    let key = |suffix: &str| format!("{ROOT}middle_block.1.transformer_blocks.0.attn2.{suffix}");
    let entries: Vec<(String, Vec<usize>)> = vec![
        (key("to_q.weight"), vec![TIME_CHANNELS, TIME_CHANNELS]),
        (key("to_k.weight"), vec![TIME_CHANNELS, CONTEXT_DIM]),
        (key("to_v.weight"), vec![TIME_CHANNELS, CONTEXT_DIM]),
        (key("to_out.0.weight"), vec![TIME_CHANNELS, TIME_CHANNELS]),
        (key("to_out.0.bias"), vec![TIME_CHANNELS]),
    ];
    let total: usize = entries
        .iter()
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum();
    let mut payload = vec![0u8; total * size_of::<f32>()];
    // Marker: to_out.0.bias (last entry) is all 1.0.
    let marker_at = (total - TIME_CHANNELS) * size_of::<f32>();
    for slot in payload[marker_at..]
        .as_chunks_mut::<{ size_of::<f32>() }>()
        .0
    {
        slot.copy_from_slice(&1.0f32.to_le_bytes());
    }
    let mut header = serde_json::Map::new();
    let mut cursor = 0usize;
    for (name, shape) in &entries {
        let end = cursor + shape.iter().product::<usize>() * size_of::<f32>();
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [cursor, end]}),
        );
        cursor = end;
    }
    let header_bytes = serde_json::to_vec(&header).expect("header");
    let mut bytes = u64::try_from(header_bytes.len())
        .expect("length")
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&payload);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "waved-load-cross-{stamp}-{}.safetensors",
            std::process::id()
        ));
    std::fs::write(&path, bytes).expect("write checkpoint");
    let map = CheckpointMap::read(&path).expect("map");
    let weights = load_cross(&map, &path).expect("bias-less attn2 load");
    std::fs::remove_file(&path).expect("cleanup");
    assert_eq!(weights.bq, vec![0.0; TIME_CHANNELS]);
    assert_eq!(weights.bkv, vec![0.0; 2 * TIME_CHANNELS]);
    assert_eq!(weights.bo, vec![1.0; TIME_CHANNELS]);
    assert_eq!(weights.wq.len(), TIME_CHANNELS * TIME_CHANNELS);
    assert_eq!(weights.wkv.len(), 2 * TIME_CHANNELS * CONTEXT_DIM);
}
