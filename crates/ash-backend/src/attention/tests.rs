use super::*;

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}

fn cpu_attention(
    q: &[f32],
    k_t: &[f32],
    v: &[f32],
    shape: AttentionShape,
    mask: Option<&[f32]>,
) -> Vec<f32> {
    let scale = 1.0 / f32::from(u16::try_from(shape.head_dim).expect("test head_dim")).sqrt();
    let mut out = vec![0.0; shape.seq_q * shape.heads * shape.value_dim];
    for head in 0..shape.heads {
        let k_base = head * shape.head_dim * shape.seq_k;
        for row in 0..shape.seq_q {
            // Token-major gather: [token, head, width].
            let q_base = row * shape.heads * shape.head_dim + head * shape.head_dim;
            let scores: Vec<f32> = (0..shape.seq_k)
                .map(|col| {
                    let dot: f32 = (0..shape.head_dim)
                        .map(|d| q[q_base + d] * k_t[k_base + d * shape.seq_k + col])
                        .sum();
                    dot * scale + mask.map_or(0.0, |m| m[row * shape.seq_k + col])
                })
                .collect();
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - maximum).exp()).collect();
            let total: f32 = weights.iter().sum();
            for d in 0..shape.value_dim {
                let value: f32 = (0..shape.seq_k)
                    .map(|col| {
                        weights[col] / total
                            * v[col * shape.heads * shape.value_dim + head * shape.value_dim + d]
                    })
                    .sum();
                // Token-major scatter: [token, head, value_dim].
                let dst = row * shape.heads * shape.value_dim + head * shape.value_dim + d;
                out[dst] = value;
            }
        }
    }
    out
}

#[test]
fn attention_rejects_mismatched_shapes() {
    let q = vec![1.0; 4];
    let k_t = vec![1.0; 6];
    let v = vec![1.0; 6];
    assert!(
        validate_shapes(
            &q,
            &k_t,
            &v,
            AttentionShape {
                seq_q: 2,
                seq_k: 3,
                head_dim: 2,
                value_dim: 2,
                heads: 1,
            }
        )
        .is_ok()
    );
    assert!(
        validate_shapes(
            &q,
            &k_t,
            &v,
            AttentionShape {
                seq_q: 2,
                seq_k: 3,
                head_dim: 2,
                value_dim: 3,
                heads: 1,
            }
        )
        .is_err()
    );
    assert!(
        validate_shapes(
            &q,
            &k_t,
            &v,
            AttentionShape {
                seq_q: 0,
                seq_k: 3,
                head_dim: 2,
                value_dim: 2,
                heads: 1,
            }
        )
        .is_err()
    );
}

#[test]
fn attention_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let (seq_q, seq_k, head_dim, value_dim) = (3usize, 4usize, 5usize, 2usize);
    let value = |i: usize| f32::from(u8::try_from(i % 7).expect("0..7")) * 0.25;
    let q: Vec<f32> = (0..seq_q * head_dim).map(value).collect();
    let k_t: Vec<f32> = (0..head_dim * seq_k).map(|i| value(i + 2)).collect();
    let v: Vec<f32> = (0..seq_k * value_dim).map(|i| value(i + 5)).collect();

    let attention = Attention::new(device).expect("pipeline creation");
    let shape = AttentionShape {
        seq_q,
        seq_k,
        head_dim,
        value_dim,
        heads: 1,
    };
    let actual = attention.run(&q, &k_t, &v, shape).expect("gpu dispatch");
    let expected = cpu_attention(&q, &k_t, &v, shape, None);
    assert_close(&actual, &expected);
}

#[test]
fn multi_head_attention_matches_split_cpu_reference() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let (heads, seq_q, seq_k, head_dim, value_dim) = (3usize, 2usize, 4usize, 3usize, 2usize);
    let value = |i: usize| f32::from(u8::try_from(i % 11).expect("0..11")) * 0.125;
    let q: Vec<f32> = (0..heads * seq_q * head_dim).map(value).collect();
    let k_t: Vec<f32> = (0..heads * head_dim * seq_k)
        .map(|i| value(i + 3))
        .collect();
    let v: Vec<f32> = (0..heads * seq_k * value_dim)
        .map(|i| value(i + 7))
        .collect();
    let shape = AttentionShape {
        seq_q,
        seq_k,
        head_dim,
        value_dim,
        heads,
    };
    let expected = cpu_attention(&q, &k_t, &v, shape, None);
    let attention = Attention::new(device).expect("pipeline creation");
    let actual = attention.run(&q, &k_t, &v, shape).expect("gpu dispatch");
    assert_close(&actual, &expected);
    assert!(attention.run(&q[..q.len() - 1], &k_t, &v, shape).is_err());
}

#[test]
fn causal_mask_blocks_future_keys() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let (heads, seq_q, seq_k, head_dim, value_dim) = (2usize, 3usize, 4usize, 2usize, 2usize);
    let value = |i: usize| f32::from(u8::try_from(i % 13).expect("0..13")) * 0.125;
    let q: Vec<f32> = (0..heads * seq_q * head_dim).map(value).collect();
    let k_t: Vec<f32> = (0..heads * head_dim * seq_k)
        .map(|i| value(i + 5))
        .collect();
    let v: Vec<f32> = (0..heads * seq_k * value_dim)
        .map(|i| value(i + 9))
        .collect();
    let mask: Vec<f32> = (0..seq_q)
        .flat_map(|row| (0..seq_k).map(move |col| if col > row { f32::NEG_INFINITY } else { 0.0 }))
        .collect();
    let shape = AttentionShape {
        seq_q,
        seq_k,
        head_dim,
        value_dim,
        heads,
    };
    let attention = Attention::new(device).expect("pipeline creation");
    let actual = attention
        .run_masked(&q, &k_t, &v, shape, Some(&mask))
        .expect("gpu dispatch");
    assert_close(&actual, &cpu_attention(&q, &k_t, &v, shape, Some(&mask)));
    assert!(
        attention
            .run_masked(&q, &k_t, &v, shape, Some(&mask[..mask.len() - 1]))
            .is_err()
    );

    // Future keys are masked: perturbing them cannot change earlier queries.
    let (mut changed_k, mut changed_v) = (k_t.clone(), v.clone());
    for col in 1..seq_k {
        for d in 0..heads * head_dim {
            changed_k[d * seq_k + col] += 1.0;
        }
        for d in 0..heads * value_dim {
            changed_v[col * heads * value_dim + d] += 1.0;
        }
    }
    let changed = attention
        .run_masked(&q, &changed_k, &changed_v, shape, Some(&mask))
        .expect("gpu dispatch");
    for head in 0..heads {
        for d in 0..value_dim {
            let idx = head * value_dim + d;
            assert!(
                (actual[idx] - changed[idx]).abs() < 1e-6,
                "query 0 changed: got {}, want {}",
                changed[idx],
                actual[idx]
            );
        }
    }
}

#[test]
fn resident_kv_matches_staged_attention_and_uploads_constant_bytes() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let attention = MaskedAttention::new(device).expect("attention pipeline");
    let (heads, kv_heads, head_dim) = (4usize, 2usize, 8usize);
    let kv_width = kv_heads * head_dim;
    let value = |i: usize| f32::from(u8::try_from(i % 11).expect("0..11")) * 0.125 - 0.5;
    let q: Vec<f32> = (0..heads * head_dim).map(value).collect();
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut resident = ResidentKv::empty();
    let mut uploads = Vec::new();
    for step in 1..=6 {
        keys.extend((0..kv_width).map(|i| value(i + step)));
        values.extend((0..kv_width).map(|i| value(i + 3 * step)));
        let mask = vec![0.0_f32; step];
        let shape = MaskedAttentionShape {
            query_rows: 1,
            key_rows: step,
            heads,
            kv_heads,
            head_dim,
        };
        let staged = attention
            .run(&q, &keys, &values, &mask, shape)
            .expect("staged attention");
        let before = resident.uploaded();
        let decoded = attention
            .run_resident(&mut resident, &q, &keys, &values, &mask, shape)
            .expect("resident attention");
        uploads.push(resident.uploaded() - before);
        assert_close(&decoded, &staged);
    }
    // The first step allocates the initial capacity; every later step uploads
    // exactly the query plus one K/V row, never the growing key prefix.
    assert!(resident.capacity() >= 6);
    let per_step =
        u64::try_from((heads * head_dim + 2 * kv_width) * size_of::<f32>()).expect("small");
    assert_eq!(&uploads[1..], &[per_step; 5][..]);
}
