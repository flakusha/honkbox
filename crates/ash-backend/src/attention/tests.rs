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

/// Coarse f32 -> f16 encoder for test data. The test values are multiples of
/// 0.125, exactly representable, so truncating the mantissa loses nothing.
fn half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = u16::try_from((bits >> 16) & 0x8000).expect("sign fits");
    let exponent = i32::try_from((bits >> 23) & 0xff).expect("exponent fits") - 127 + 15;
    if exponent <= 0 {
        return sign;
    }
    if exponent >= 0x1f {
        return sign | 0x7c00;
    }
    let mantissa = u16::try_from((bits >> 13) & 0x3ff).expect("mantissa fits");
    sign | (u16::try_from(exponent).expect("exponent fits") << 10) | mantissa
}

#[test]
fn resident_f16_kv_matches_staged_attention_and_uploads_constant_bytes() {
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
    let row_bytes = kv_width * size_of::<u16>();
    let value = |i: usize| f32::from(u8::try_from(i % 11).expect("0..11")) * 0.125 - 0.5;
    let q: Vec<f32> = (0..heads * head_dim).map(value).collect();
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut resident = ResidentKvBlocks::empty();
    let mut uploads = Vec::new();
    let mut capacities = Vec::new();
    // One step past the initial allocation forces a growth re-stage.
    for step in 1..=(MIN_RESIDENT_ROWS + 1) {
        keys.extend((0..kv_width).map(|i| half(value(i + step))));
        values.extend((0..kv_width).map(|i| half(value(i + 3 * step))));
        let mask = vec![0.0_f32; step];
        let shape = MaskedAttentionShape {
            query_rows: 1,
            key_rows: step,
            heads,
            kv_heads,
            head_dim,
        };
        let staged = attention
            .run_f16(&q, &keys, &values, &mask, shape)
            .expect("staged f16 attention");
        let before = resident.uploaded();
        let decoded = attention
            .run_f16_resident(&mut resident, &q, &keys, &values, &mask, shape)
            .expect("resident f16 attention");
        uploads.push(resident.uploaded() - before);
        capacities.push(resident.capacity());
        assert_close(&decoded, &staged);
    }
    // Between reallocations every step uploads exactly the query plus one K/V
    // row, never the growing key prefix.
    let per_step = u64::try_from(2 * row_bytes).expect("small");
    let growth = (1..uploads.len())
        .find(|&step| uploads[step] != per_step)
        .expect("growth must re-stage within MIN_RESIDENT_ROWS + 1 steps");
    assert!(uploads[1..growth].iter().all(|&upload| upload == per_step));
    // The growth step re-stages the whole allocation once (the retained prefix
    // is copied from the old buffer) and then appends the new row.
    assert!(capacities[growth] > capacities[growth - 1]);
    let allocation = u64::try_from(((capacities[growth] * row_bytes * 2) + 3) & !3).expect("small");
    assert_eq!(uploads[growth], allocation + per_step);
    // A rewind re-stages exactly the retained prefix instead of trusting the
    // stale rows still present on the device.
    resident.truncate(3);
    assert_eq!(resident.synced(), 3);
    keys.truncate(3 * kv_width);
    values.truncate(3 * kv_width);
    let mask = vec![0.0_f32; 3];
    let shape = MaskedAttentionShape {
        query_rows: 1,
        key_rows: 3,
        heads,
        kv_heads,
        head_dim,
    };
    let staged = attention
        .run_f16(&q, &keys, &values, &mask, shape)
        .expect("staged f16 attention");
    let before = resident.uploaded();
    let decoded = attention
        .run_f16_resident(&mut resident, &q, &keys, &values, &mask, shape)
        .expect("resident f16 attention");
    assert_close(&decoded, &staged);
    let restaged = u64::try_from(2 * 3 * row_bytes).expect("small");
    assert_eq!(resident.uploaded() - before, restaged);
}

#[test]
fn resident_q8_0_kv_matches_staged_attention_and_uploads_constant_bytes() {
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
    let block_bytes = q8_0_block_bytes(head_dim);
    let row_bytes = kv_heads * block_bytes;
    let value = |i: usize| f32::from(u8::try_from(i % 11).expect("0..11")) * 0.125 - 0.5;
    let q: Vec<f32> = (0..heads * head_dim).map(value).collect();
    let block = |seed: usize| -> Vec<u8> {
        let mut block = Vec::with_capacity(block_bytes);
        block.extend_from_slice(&half(0.25).to_le_bytes());
        for index in 0..32 {
            let quant = i8::try_from((index + seed) % 9).expect("0..9") - 4;
            block.push(u8::from_le_bytes(quant.to_le_bytes()));
        }
        block
    };
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut resident = ResidentKvBlocks::empty();
    let mut uploads = Vec::new();
    let mut capacities = Vec::new();
    // One step past the initial allocation forces a growth re-stage.
    for step in 1..=(MIN_RESIDENT_ROWS + 1) {
        for head in 0..kv_heads {
            keys.extend(block(step + head));
            values.extend(block(step + 3 * head));
        }
        let mask = vec![0.0_f32; step];
        let shape = MaskedAttentionShape {
            query_rows: 1,
            key_rows: step,
            heads,
            kv_heads,
            head_dim,
        };
        let staged = attention
            .run_q8_0(&q, &keys, &values, &mask, shape)
            .expect("staged q8_0 attention");
        let before = resident.uploaded();
        let decoded = attention
            .run_q8_0_resident(&mut resident, &q, &keys, &values, &mask, shape)
            .expect("resident q8_0 attention");
        uploads.push(resident.uploaded() - before);
        capacities.push(resident.capacity());
        assert_close(&decoded, &staged);
    }
    // Between reallocations every step uploads exactly one K/V row.
    let per_step = u64::try_from(2 * row_bytes).expect("small");
    let growth = (1..uploads.len())
        .find(|&step| uploads[step] != per_step)
        .expect("growth must re-stage within MIN_RESIDENT_ROWS + 1 steps");
    assert!(uploads[1..growth].iter().all(|&upload| upload == per_step));
    assert!(capacities[growth] > capacities[growth - 1]);
    let allocation = u64::try_from(((capacities[growth] * row_bytes * 2) + 3) & !3).expect("small");
    assert_eq!(uploads[growth], allocation + per_step);
    // A rewind re-stages exactly the retained prefix instead of trusting the
    // stale rows still present on the device.
    resident.truncate(3);
    assert_eq!(resident.synced(), 3);
    keys.truncate(3 * row_bytes);
    values.truncate(3 * row_bytes);
    let mask = vec![0.0_f32; 3];
    let shape = MaskedAttentionShape {
        query_rows: 1,
        key_rows: 3,
        heads,
        kv_heads,
        head_dim,
    };
    let staged = attention
        .run_q8_0(&q, &keys, &values, &mask, shape)
        .expect("staged q8_0 attention");
    let before = resident.uploaded();
    let decoded = attention
        .run_q8_0_resident(&mut resident, &q, &keys, &values, &mask, shape)
        .expect("resident q8_0 attention");
    assert_close(&decoded, &staged);
    let restaged = u64::try_from(2 * 3 * row_bytes).expect("small");
    assert_eq!(resident.uploaded() - before, restaged);
    // Clearing drops the buffer (the caller sets the resident to None): the
    // next dispatch allocates and re-stages the whole prefix.
    resident = ResidentKvBlocks::empty();
    let before = resident.uploaded();
    let decoded = attention
        .run_q8_0_resident(&mut resident, &q, &keys, &values, &mask, shape)
        .expect("resident q8_0 attention");
    assert_close(&decoded, &staged);
    let allocation =
        u64::try_from(((resident.capacity() * row_bytes * 2) + 3) & !3).expect("small");
    assert_eq!(resident.uploaded() - before, allocation + restaged);
}

#[test]
fn resident_capacity_failure_falls_back_to_staged_attention() {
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
    let key_rows = 3;
    let keys: Vec<u16> = (0..key_rows * kv_width)
        .map(|i| half(value(i + 1)))
        .collect();
    let values: Vec<u16> = (0..key_rows * kv_width)
        .map(|i| half(value(i + 4)))
        .collect();
    let mask = vec![0.0_f32; key_rows];
    let shape = MaskedAttentionShape {
        query_rows: 1,
        key_rows,
        heads,
        kv_heads,
        head_dim,
    };
    let expected = attention
        .run_f16_resident(
            &mut ResidentKvBlocks::empty(),
            &q,
            &keys,
            &values,
            &mask,
            shape,
        )
        .expect("resident f16 attention");
    let mut resident = ResidentKvBlocks::empty();
    resident.force_capacity_failure();
    let failed = attention.run_f16_resident(&mut resident, &q, &keys, &values, &mask, shape);
    assert!(
        matches!(&failed, Err(VkError::InsufficientCapacity { .. })),
        "expected a capacity failure, got {failed:?}"
    );
    // Caller contract (llm/qwen35/attention.rs): drop the resident buffer and
    // take the staged path on InsufficientCapacity.
    drop(resident);
    let staged = attention
        .run_f16(&q, &keys, &values, &mask, shape)
        .expect("staged fallback");
    assert_close(&staged, &expected);
}
