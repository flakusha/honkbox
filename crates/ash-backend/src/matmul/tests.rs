use super::*;

#[test]
fn matmul_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = MatMul::new(Arc::clone(&device)).expect("pipeline creation");
    // Non-multiples of the 8x8 tile exercise the shader's bounds guard.
    let (rows, inner, cols) = (5usize, 7usize, 3usize);
    let lhs: Vec<f32> = (0..rows * inner)
        .map(|i| f32::from(u8::try_from(i % 5).expect("0..5")) + 1.0)
        .collect();
    let rhs: Vec<f32> = (0..inner * cols)
        .map(|i| f32::from(u8::try_from(i % 3).expect("0..3")) + 0.5)
        .collect();
    let actual = kernel
        .run(&lhs, &rhs, rows, inner, cols)
        .expect("gpu dispatch");
    assert_eq!(actual.len(), rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let expected: f32 = (0..inner)
                .map(|k| lhs[row * inner + k] * rhs[k * cols + col])
                .sum();
            assert!(
                (actual[row * cols + col] - expected).abs() < 1e-3,
                "M[{row},{col}]: {} != {expected}",
                actual[row * cols + col]
            );
        }
    }
    let prepared = PreparedMatMul::new(&rhs, inner, cols).expect("prepared rhs");
    let via_prepared = kernel
        .run_prepared(&prepared, &lhs, rows)
        .expect("gpu dispatch");
    assert_eq!(via_prepared, actual);
    let resident =
        PreparedMatMul::resident(Arc::clone(&device), &rhs, inner, cols).expect("resident rhs");
    let via_resident = kernel
        .run_prepared(&resident, &lhs, rows)
        .expect("gpu dispatch");
    assert_eq!(via_resident, actual);
    assert!(matches!(
        kernel.run_prepared(&prepared, &lhs[1..], rows),
        Err(VkError::Device(_))
    ));
    assert!(matches!(
        kernel.run(&lhs, &rhs, rows, inner, cols + 1),
        Err(VkError::Device(_))
    ));
}

#[test]
#[ignore = "timing evidence for TASK-ash-device-tensor-residency; run with --ignored"]
fn resident_prepared_timing() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = MatMul::new(Arc::clone(&device)).expect("pipeline creation");
    // One decode token: a single hidden row against a body-sized weight.
    let (rows, inner, cols) = (1usize, 1024usize, 1024usize);
    let lhs: Vec<f32> = (0..rows * inner)
        .map(|i| f32::from(u8::try_from(i % 7).expect("0..7")) * 0.1)
        .collect();
    let rhs: Vec<f32> = (0..inner * cols)
        .map(|i| f32::from(u8::try_from(i % 5).expect("0..5")) * 0.2)
        .collect();
    let resident =
        PreparedMatMul::resident(Arc::clone(&device), &rhs, inner, cols).expect("resident rhs");
    // Warm both paths before timing.
    kernel
        .run(&lhs, &rhs, rows, inner, cols)
        .expect("gpu dispatch");
    kernel
        .run_prepared(&resident, &lhs, rows)
        .expect("gpu dispatch");
    let rounds = 20u32;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        kernel
            .run(&lhs, &rhs, rows, inner, cols)
            .expect("gpu dispatch");
    }
    let unprepared_us = start.elapsed().as_micros() / u128::from(rounds);
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        kernel
            .run_prepared(&resident, &lhs, rows)
            .expect("gpu dispatch");
    }
    let resident_us = start.elapsed().as_micros() / u128::from(rounds);
    eprintln!(
        "decode projection {rows}x{inner}x{cols}: unprepared {unprepared_us} us/token, resident {resident_us} us/token"
    );
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mantissa = b & 0x007f_ffff;
    let exp = i32::try_from((b >> 23) & 0xff).expect("8-bit exponent fits i32");
    let new_exp = exp - 127 + 15;
    if new_exp <= 0 {
        sign
    } else if new_exp >= 31 {
        sign | 0x7c00
    } else {
        sign | (u16::try_from(new_exp).expect("new_exp < 31 here") << 10)
            | u16::try_from(mantissa >> 13).expect("7-bit mantissa slice fits u16")
    }
}

// The clamp to [-128, 127] before the i32 cast makes it exact.
#[allow(clippy::cast_possible_truncation)]
fn encode_q8_0_block(values: &[f32; 32]) -> [u8; 34] {
    let amax = values.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = amax / 127.0;
    let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    let mut out = [0u8; 34];
    let sb = f32_to_f16_bits(scale).to_le_bytes();
    out[0] = sb[0];
    out[1] = sb[1];
    for (i, &v) in values.iter().enumerate() {
        let q = i8::try_from((v * inv).round().clamp(-128.0, 127.0) as i32)
            .expect("clamped to i8 range");
        out[2 + i] = q.cast_unsigned();
    }
    out
}

fn encode_q8_0_file_layout(reference_inner_cols: &[f32], inner: usize, cols: usize) -> Vec<u8> {
    // reference layout [inner, cols] -> file layout [cols, inner]
    assert_eq!(reference_inner_cols.len(), inner * cols);
    assert_eq!(inner % 32, 0);
    let mut bytes = Vec::with_capacity((cols * inner / 32) * 34);
    for col in 0..cols {
        for block in 0..(inner / 32) {
            let mut vals = [0.0f32; 32];
            for (j, val) in vals.iter_mut().enumerate() {
                let i = block * 32 + j;
                *val = reference_inner_cols[i * cols + col];
            }
            bytes.extend_from_slice(&encode_q8_0_block(&vals));
        }
    }
    bytes
}

fn dequant_q8_0_file_to_reference(bytes: &[u8], inner: usize, cols: usize) -> Vec<f32> {
    let elements = inner * cols;
    let file = crate::dequant_q8_0::dequant_q8_0_cpu(bytes, elements).expect("dequant");
    let mut reference = vec![0.0f32; elements];
    for row in 0..cols {
        for column in 0..inner {
            reference[column * cols + row] = file[row * inner + column];
        }
    }
    reference
}

// The relative error narrows f64 -> f32 for comparison against the f32
// tolerance parameters; that narrowing is the assertion's intent.
#[allow(clippy::cast_possible_truncation)]
fn assert_close(actual: &[f32], expected: &[f32], rel_l2_max: f32, scaled_max_abs_max: f32) {
    assert_eq!(actual.len(), expected.len());
    let mut l2 = 0.0f64;
    let mut ref_l2 = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut scale = 0.0f32;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let d = f64::from(a - e);
        l2 += d * d;
        ref_l2 += f64::from(e) * f64::from(e);
        max_abs = max_abs.max((a - e).abs());
        scale = scale.max(e.abs());
    }
    let rel_err = (l2.sqrt() / ref_l2.sqrt().max(1e-12)) as f32;
    let scaled_max_abs = max_abs / scale.max(1e-12);
    assert!(
        rel_err <= rel_l2_max,
        "rel_l2 {rel_err} > {rel_l2_max} (scaled_max_abs {scaled_max_abs})"
    );
    assert!(
        scaled_max_abs <= scaled_max_abs_max,
        "scaled_max_abs {scaled_max_abs} > {scaled_max_abs_max} (rel_l2 {rel_err})"
    );
}

fn cpu_matmul_ref(
    lhs: &[f32],
    rhs_ref: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0f32;
            for k in 0..inner {
                sum += lhs[row * inner + k] * rhs_ref[k * cols + col];
            }
            out[row * cols + col] = sum;
        }
    }
    out
}

// Fixture indices are bounded by small moduli, exact in f32.
#[allow(clippy::cast_precision_loss)]
#[test]
fn q8_0_layout_dequant_roundtrip_cpu() {
    // inner multiple of 32, tail-ish cols not multiple of 8
    let (inner, cols) = (64usize, 5usize);
    let reference: Vec<f32> = (0..inner * cols)
        .map(|i| ((i % 37) as f32) - 18.0)
        .collect();
    let bytes = encode_q8_0_file_layout(&reference, inner, cols);
    let back = dequant_q8_0_file_to_reference(&bytes, inner, cols);
    // Q8_0 quantizes; roundtrip through our own encode/dequant must be stable (layout check).
    let bytes2 = encode_q8_0_file_layout(&back, inner, cols);
    let back2 = dequant_q8_0_file_to_reference(&bytes2, inner, cols);
    assert_close(&back2, &back, 0.0, 0.0);
}

#[test]
fn q8_0_descriptor_range_covers_word_reads_for_odd_block_counts() {
    // 34-byte blocks: an odd count ends two bytes into the final word, so the
    // exact byte count would let `byte_at` read a word past the descriptor.
    for blocks in [1usize, 2, 3, 4, 5] {
        let bytes = blocks * crate::dequant_q8_0::Q8_0_BLOCK_BYTES;
        let range = q8_0_word_padded_bytes(bytes);
        assert_eq!(range % 4, 0, "descriptor range must be word sized");
        // The last word `byte_at` can touch holds the final data byte.
        let last_word_end = (bytes - 1) / 4 * 4 + 4;
        assert!(last_word_end <= range, "blocks={blocks}");
        if bytes.is_multiple_of(4) {
            assert_eq!(range, bytes, "aligned payload keeps the exact range");
        }
    }
}

// Fixture indices are bounded by small moduli, exact in f32.
#[allow(clippy::cast_precision_loss)]
#[test]
fn q8_0_matmul_matches_cpu_dequant_reference_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = MatMul::new(Arc::clone(&device)).expect("pipeline creation");

    let cases = [
        (1usize, 64usize, 5usize),  // decode-like rows=1, tail-ish cols
        (3usize, 64usize, 9usize),  // prefill-like rows>1, odd cols
        (2usize, 128usize, 1usize), // GEMV-ish tail output col
        (1usize, 32usize, 1usize),  // 1 block: odd count ends mid-word
        (2usize, 32usize, 3usize),  // 3 blocks
        (1usize, 32usize, 5usize),  // 5 blocks
    ];
    for (rows, inner, cols) in cases {
        let lhs: Vec<f32> = (0..rows * inner)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03125)
            .collect();
        let reference_rhs: Vec<f32> = (0..inner * cols)
            .map(|i| ((i % 41) as f32) - 20.0)
            .collect();
        let q8_bytes = encode_q8_0_file_layout(&reference_rhs, inner, cols);
        let dequant_ref = dequant_q8_0_file_to_reference(&q8_bytes, inner, cols);
        let expected = cpu_matmul_ref(&lhs, &dequant_ref, rows, inner, cols);

        let actual = kernel
            .run_q8_0(&lhs, &q8_bytes, rows, inner, cols)
            .expect("q8_0 gpu dispatch");
        assert_close(&actual, &expected, 1e-4, 1e-3);

        let resident = PreparedMatMul::resident_q8_0(Arc::clone(&device), &q8_bytes, inner, cols)
            .expect("resident q8_0 rhs");
        let via_resident = kernel
            .run_prepared(&resident, &lhs, rows)
            .expect("q8_0 resident dispatch");
        assert_close(&via_resident, &expected, 1e-4, 1e-3);
    }
}

// Fixture indices are bounded by small moduli, exact in f32.
#[allow(clippy::cast_precision_loss)]
#[test]
fn scratch_reuses_lhs_output_shape_buffers() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = MatMul::new(Arc::clone(&device)).expect("pipeline creation");
    let (rows, inner, cols) = (2usize, 64usize, 48usize);
    let lhs_a: Vec<f32> = (0..rows * inner).map(|i| (i % 7) as f32 * 0.1).collect();
    let lhs_b: Vec<f32> = (0..rows * inner).map(|i| (i % 5) as f32 * 0.2).collect();
    let rhs: Vec<f32> = (0..inner * cols).map(|i| (i % 3) as f32 - 0.5).collect();
    let resident =
        PreparedMatMul::resident(Arc::clone(&device), &rhs, inner, cols).expect("resident rhs");

    assert_eq!(kernel.scratch_alloc_count(), 0);
    let out_a = kernel
        .run_prepared(&resident, &lhs_a, rows)
        .expect("dispatch a");
    let allocs_after_first = kernel.scratch_alloc_count();
    let reused_after_first = kernel.scratch_reused_upload_bytes();
    assert_eq!(allocs_after_first, 3, "lhs+output+shape allocated once");
    assert_eq!(reused_after_first, 0);

    let out_b = kernel
        .run_prepared(&resident, &lhs_b, rows)
        .expect("dispatch b");
    assert_eq!(
        kernel.scratch_alloc_count(),
        allocs_after_first,
        "no new buffer allocs on reuse"
    );
    assert!(
        kernel.scratch_reused_upload_bytes() > reused_after_first,
        "reused uploads counted"
    );

    // Parity: reused-scratch path matches fresh run().
    let fresh_a = kernel
        .run(&lhs_a, &rhs, rows, inner, cols)
        .expect("fresh a");
    let fresh_b = kernel
        .run(&lhs_b, &rhs, rows, inner, cols)
        .expect("fresh b");
    assert_eq!(out_a, fresh_a);
    assert_eq!(out_b, fresh_b);

    // Q8_0 path reuses the same scratch buffers (same shape).
    let q8_rhs = encode_q8_0_file_layout(&rhs, inner, cols);
    let q8_resident = PreparedMatMul::resident_q8_0(Arc::clone(&device), &q8_rhs, inner, cols)
        .expect("resident q8 rhs");
    let q8_out = kernel
        .run_prepared(&q8_resident, &lhs_a, rows)
        .expect("q8 dispatch");
    assert_eq!(
        kernel.scratch_alloc_count(),
        allocs_after_first,
        "q8 path reuses same-shape scratch"
    );
    let dequant = dequant_q8_0_file_to_reference(&q8_rhs, inner, cols);
    let q8_expected = cpu_matmul_ref(&lhs_a, &dequant, rows, inner, cols);
    assert_close(&q8_out, &q8_expected, 1e-4, 1e-3);
}

#[cfg(feature = "shader-f16-storage")]
fn encode_f16_file_layout(reference_inner_cols: &[f32], inner: usize, cols: usize) -> Vec<u16> {
    // reference layout [inner, cols] -> file layout [cols, inner]
    assert_eq!(reference_inner_cols.len(), inner * cols);
    let mut halves = Vec::with_capacity(inner * cols);
    for col in 0..cols {
        for i in 0..inner {
            halves.push(f32_to_f16_bits(reference_inner_cols[i * cols + col]));
        }
    }
    halves
}

#[cfg(feature = "shader-f16-storage")]
fn dequant_f16_file_to_reference(halves: &[u16], inner: usize, cols: usize) -> Vec<f32> {
    let mut reference = vec![0.0f32; inner * cols];
    for row in 0..cols {
        for column in 0..inner {
            reference[column * cols + row] =
                crate::checkpoint::half_bits_to_f32(halves[row * inner + column]);
        }
    }
    reference
}

#[cfg(feature = "shader-f16-storage")]
#[test]
fn f16_storage_descriptor_range_covers_word_reads_for_odd_half_counts() {
    // F16 halves are 2 bytes: an odd count ends two bytes into the final word,
    // so the exact byte count would let `half_at` read a word past the
    // descriptor.
    for halves in [1usize, 2, 3, 4, 5] {
        let bytes = halves * std::mem::size_of::<u16>();
        let range = f16_word_padded_bytes(bytes);
        assert_eq!(range % 4, 0, "descriptor range must be word sized");
        assert!(range >= bytes, "halves={halves}");
        if bytes.is_multiple_of(4) {
            assert_eq!(range, bytes, "aligned payload keeps the exact range");
        }
    }
}

#[cfg(feature = "shader-f16-storage")]
#[test]
fn f16_storage_requires_storage_buffer_16_bit_access() {
    let supported = crate::device::DeviceFeatures {
        storage_8_bit: false,
        storage_16_bit: true,
        shader_float16: false,
        shader_int8: false,
        subgroup_size: 0,
    };
    assert!(require_storage_16(&supported).is_ok());
    let missing = crate::device::DeviceFeatures {
        storage_16_bit: false,
        ..supported
    };
    match require_storage_16(&missing) {
        Err(VkError::InsufficientCapacity { capability, .. }) => {
            assert_eq!(capability, "storageBuffer16BitAccess");
        }
        other => panic!("expected the named storage feature error, got {other:?}"),
    }
}

// Fixture indices are bounded by small moduli and their F16 encodings are
// exact, so the CPU reference and GPU F32 accumulation see the same values.
#[cfg(feature = "shader-f16-storage")]
#[allow(clippy::cast_precision_loss)]
#[test]
fn f16_storage_matmul_matches_cpu_dequant_reference_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    if !device.info.features.storage_16_bit {
        // The production path refuses with the same named capability.
        match require_storage_16(&device.info.features) {
            Err(VkError::InsufficientCapacity { capability, .. }) => {
                assert_eq!(capability, "storageBuffer16BitAccess");
            }
            other => panic!("expected the named storage feature error, got {other:?}"),
        }
        eprintln!("skipping: device lacks storageBuffer16BitAccess");
        return;
    }
    let kernel = MatMul::new(Arc::clone(&device)).expect("pipeline creation");

    let cases = [
        (1usize, 64usize, 5usize),  // decode-like rows=1, even inner, tail cols
        (3usize, 64usize, 9usize),  // prefill-like rows>1, odd cols
        (2usize, 128usize, 1usize), // GEMV-ish tail output col
        (1usize, 33usize, 1usize),  // odd inner: last word half-filled
        (2usize, 31usize, 3usize),  // odd inner and odd cols
        (1usize, 1usize, 1usize),   // smallest odd half count
    ];
    for (rows, inner, cols) in cases {
        let lhs: Vec<f32> = (0..rows * inner)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03125)
            .collect();
        let reference_rhs: Vec<f32> = (0..inner * cols)
            .map(|i| ((i % 41) as f32) - 20.0)
            .collect();
        let halves = encode_f16_file_layout(&reference_rhs, inner, cols);
        let dequant_ref = dequant_f16_file_to_reference(&halves, inner, cols);
        let expected = cpu_matmul_ref(&lhs, &dequant_ref, rows, inner, cols);

        let actual = kernel
            .run_f16_storage(&lhs, &halves, rows, inner, cols)
            .expect("f16 storage gpu dispatch");
        assert_close(&actual, &expected, 1e-4, 1e-3);

        let resident =
            PreparedMatMul::resident_f16_storage(Arc::clone(&device), &halves, inner, cols)
                .expect("resident f16 storage rhs");
        let via_resident = kernel
            .run_prepared(&resident, &lhs, rows)
            .expect("f16 storage resident dispatch");
        assert_close(&via_resident, &expected, 1e-4, 1e-3);
    }
    // Shape mismatch is rejected before any dispatch.
    assert!(matches!(
        kernel.run_f16_storage(&[1.0], &[0u16], 1, 2, 1),
        Err(VkError::Device(_))
    ));
}

#[cfg(feature = "shader-q4k")]
// The fixture truncates the LCG seed to a byte; the block layout is the point.
#[allow(clippy::cast_possible_truncation)]
fn q4k_test_bytes(inner: usize, cols: usize) -> Vec<u8> {
    assert_eq!(inner % Q4_K_BLOCK_VALUES, 0);
    let mut seed = 0x9e37_79b9u32;
    let mut bytes = Vec::with_capacity(cols * inner / Q4_K_BLOCK_VALUES * Q4_K_BLOCK_BYTES);
    for _ in 0..cols * inner / Q4_K_BLOCK_VALUES {
        let mut block = [0u8; Q4_K_BLOCK_BYTES];
        // d = 0.5 and dmin = 0.25, exact in f16: decoded values stay finite
        // and exercise every 6-bit scale/min branch and both nibbles.
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
        for byte in &mut block[4..] {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (seed >> 16) as u8;
        }
        bytes.extend_from_slice(&block);
    }
    bytes
}

#[cfg(feature = "shader-q4k")]
fn dequant_q4k_file_to_reference(bytes: &[u8], inner: usize, cols: usize) -> Vec<f32> {
    let elements = inner * cols;
    // Reuse the crate's existing disconnected Q4_K CPU decode (ggml type 12)
    // instead of adding a second copy under src/dequant_q4k.rs.
    let file = crate::q4k_stub::decode(bytes, 12).expect("q4k dequant");
    assert_eq!(file.len(), elements);
    let mut reference = vec![0.0f32; elements];
    for row in 0..cols {
        for column in 0..inner {
            reference[column * cols + row] = file[row * inner + column];
        }
    }
    reference
}

#[cfg(feature = "shader-q4k")]
#[test]
fn q4k_rejects_malformed_blocks() {
    let block = [0u8; Q4_K_BLOCK_BYTES];
    assert!(validated_q4k_bytes(&block, 256, 1).is_ok());
    assert!(
        validated_q4k_bytes(&block[..Q4_K_BLOCK_BYTES - 1], 256, 1).is_err(),
        "truncated payload"
    );
    let mut trailing = block.to_vec();
    trailing.push(0);
    assert!(
        validated_q4k_bytes(&trailing, 256, 1).is_err(),
        "trailing bytes"
    );
    assert!(
        validated_q4k_bytes(&block, 128, 2).is_err(),
        "inner must be a multiple of 256"
    );
    assert!(validated_q4k_bytes(&block, 0, 1).is_err(), "zero inner");
    assert!(validated_q4k_bytes(&block, 256, 0).is_err(), "zero cols");
    let mut non_finite = block;
    non_finite[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(
        validated_q4k_bytes(&non_finite, 256, 1).is_err(),
        "non-finite d"
    );
    non_finite[..2].copy_from_slice(&0u16.to_le_bytes());
    non_finite[2..4].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(
        validated_q4k_bytes(&non_finite, 256, 1).is_err(),
        "non-finite dmin"
    );
}

#[cfg(feature = "shader-q4k")]
#[test]
fn q4k_descriptor_range_is_word_aligned_for_every_block_count() {
    // A 144-byte block is 36 whole words: the last byte the shader can read
    // is word (len - 1) / 4 = len / 4 - 1, so the exact byte range is safe.
    for blocks in [1usize, 2, 3, 5, 7] {
        let bytes = blocks * Q4_K_BLOCK_BYTES;
        assert_eq!(bytes % 4, 0, "blocks={blocks}");
        let last_word_end = (bytes - 1) / 4 * 4 + 4;
        assert_eq!(last_word_end, bytes, "blocks={blocks}");
    }
}

// Fixture indices are bounded by small moduli, exact in f32.
#[cfg(feature = "shader-q4k")]
#[allow(clippy::cast_precision_loss)]
#[test]
fn q4k_matmul_matches_cpu_dequant_reference_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = MatMul::new(Arc::clone(&device)).expect("pipeline creation");

    let cases = [
        (1usize, 256usize, 1usize), // 1 block total: odd count, smallest word-read tail
        (1usize, 256usize, 5usize), // decode-like rows=1, tail-ish cols
        (3usize, 256usize, 9usize), // prefill-like rows>1, odd cols
        (2usize, 512usize, 1usize), // two blocks per row, tail output col (even total)
        (5usize, 256usize, 3usize), // rows and cols both off the 8x8 tile
    ];
    for (rows, inner, cols) in cases {
        let lhs: Vec<f32> = (0..rows * inner)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03125)
            .collect();
        let q4k_bytes = q4k_test_bytes(inner, cols);
        let dequant_ref = dequant_q4k_file_to_reference(&q4k_bytes, inner, cols);
        let expected = cpu_matmul_ref(&lhs, &dequant_ref, rows, inner, cols);

        let actual = kernel
            .run_q4k(&lhs, &q4k_bytes, rows, inner, cols)
            .expect("q4k gpu dispatch");
        assert_close(&actual, &expected, 1e-4, 1e-3);

        let resident = PreparedMatMul::resident_q4k(Arc::clone(&device), &q4k_bytes, inner, cols)
            .expect("resident q4k rhs");
        let via_resident = kernel
            .run_prepared(&resident, &lhs, rows)
            .expect("q4k resident dispatch");
        assert_close(&via_resident, &expected, 1e-4, 1e-3);
    }
}

#[cfg(feature = "shader-q6k")]
// The fixture truncates the LCG seed to a byte; the block layout is the point.
#[allow(clippy::cast_possible_truncation)]
fn q6k_test_bytes(inner: usize, cols: usize) -> Vec<u8> {
    assert_eq!(inner % Q6_K_BLOCK_VALUES, 0);
    let mut seed = 0x9e37_79b9u32;
    let mut bytes = Vec::with_capacity(cols * inner / Q6_K_BLOCK_VALUES * Q6_K_BLOCK_BYTES);
    for _ in 0..cols * inner / Q6_K_BLOCK_VALUES {
        let mut block = [0u8; Q6_K_BLOCK_BYTES];
        // d = 0.5, exact in f16: decoded values stay finite and exercise
        // signed scales and all four two-bit high fields.
        block[208..210].copy_from_slice(&0x3800u16.to_le_bytes());
        for byte in &mut block[..208] {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (seed >> 16) as u8;
        }
        bytes.extend_from_slice(&block);
    }
    bytes
}

#[cfg(feature = "shader-q6k")]
fn dequant_q6k_file_to_reference(bytes: &[u8], inner: usize, cols: usize) -> Vec<f32> {
    let elements = inner * cols;
    // Reuse the crate's GGUF Q6_K CPU row decode (dtype 14) instead of adding
    // a second copy under src/dequant_q6k.rs.
    let mut file = vec![0.0f32; elements];
    crate::checkpoint::decode_gguf_row(14, bytes, &mut file).expect("q6k dequant");
    let mut reference = vec![0.0f32; elements];
    for row in 0..cols {
        for column in 0..inner {
            reference[column * cols + row] = file[row * inner + column];
        }
    }
    reference
}

#[cfg(feature = "shader-q6k")]
#[test]
fn q6k_rejects_malformed_blocks() {
    let block = [0u8; Q6_K_BLOCK_BYTES];
    assert!(validated_q6k_bytes(&block, 256, 1).is_ok());
    assert!(
        validated_q6k_bytes(&block[..Q6_K_BLOCK_BYTES - 1], 256, 1).is_err(),
        "truncated payload"
    );
    let mut trailing = block.to_vec();
    trailing.push(0);
    assert!(
        validated_q6k_bytes(&trailing, 256, 1).is_err(),
        "trailing bytes"
    );
    assert!(
        validated_q6k_bytes(&block, 128, 2).is_err(),
        "inner must be a multiple of 256"
    );
    assert!(validated_q6k_bytes(&block, 0, 1).is_err(), "zero inner");
    assert!(validated_q6k_bytes(&block, 256, 0).is_err(), "zero cols");
    let mut non_finite = block;
    non_finite[208..210].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(
        validated_q6k_bytes(&non_finite, 256, 1).is_err(),
        "non-finite d"
    );
}

#[cfg(feature = "shader-q6k")]
#[test]
fn q6k_descriptor_range_covers_word_reads_for_every_block_count() {
    // A 210-byte block is 52.5 words: an odd block count ends two bytes into
    // the final word, so the exact byte count would let `byte_at` read a word
    // past the descriptor.
    for blocks in [1usize, 2, 3, 5, 7] {
        let bytes = blocks * Q6_K_BLOCK_BYTES;
        let range = q6k_word_padded_bytes(bytes);
        assert_eq!(range % 4, 0, "descriptor range must be word sized");
        // The last word `byte_at` can touch holds the final data byte.
        let last_word_end = (bytes - 1) / 4 * 4 + 4;
        assert!(last_word_end <= range, "blocks={blocks}");
        assert!(range - bytes < 4, "padding is at most one partial word");
        if bytes.is_multiple_of(4) {
            assert_eq!(range, bytes, "aligned payload keeps the exact range");
        }
    }
}

// Fixture indices are bounded by small moduli, exact in f32.
#[cfg(feature = "shader-q6k")]
#[allow(clippy::cast_precision_loss)]
#[test]
fn q6k_matmul_matches_cpu_dequant_reference_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = MatMul::new(Arc::clone(&device)).expect("pipeline creation");

    let cases = [
        (1usize, 256usize, 1usize), // 1 block total: odd count, smallest word-read tail
        (1usize, 256usize, 5usize), // decode-like rows=1, tail-ish cols
        (3usize, 256usize, 9usize), // prefill-like rows>1, odd cols
        (2usize, 512usize, 1usize), // two blocks per row, tail output col (even total)
        (5usize, 256usize, 3usize), // rows and cols both off the 8x8 tile
    ];
    for (rows, inner, cols) in cases {
        let lhs: Vec<f32> = (0..rows * inner)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03125)
            .collect();
        let q6k_bytes = q6k_test_bytes(inner, cols);
        let dequant_ref = dequant_q6k_file_to_reference(&q6k_bytes, inner, cols);
        let expected = cpu_matmul_ref(&lhs, &dequant_ref, rows, inner, cols);

        let actual = kernel
            .run_q6k(&lhs, &q6k_bytes, rows, inner, cols)
            .expect("q6k gpu dispatch");
        assert_close(&actual, &expected, 1e-4, 1e-3);

        let resident = PreparedMatMul::resident_q6k(Arc::clone(&device), &q6k_bytes, inner, cols)
            .expect("resident q6k rhs");
        let via_resident = kernel
            .run_prepared(&resident, &lhs, rows)
            .expect("q6k resident dispatch");
        assert_close(&via_resident, &expected, 1e-4, 1e-3);
    }
}

#[cfg(feature = "shader-q5k")]
// The fixture truncates the LCG seed to a byte; the block layout is the point.
#[allow(clippy::cast_possible_truncation)]
fn q5k_test_bytes(inner: usize, cols: usize) -> Vec<u8> {
    assert_eq!(inner % Q5_K_BLOCK_VALUES, 0);
    let mut seed = 0x9e37_79b9u32;
    let mut bytes = Vec::with_capacity(cols * inner / Q5_K_BLOCK_VALUES * Q5_K_BLOCK_BYTES);
    for _ in 0..cols * inner / Q5_K_BLOCK_VALUES {
        let mut block = [0u8; Q5_K_BLOCK_BYTES];
        // d = 0.5 and dmin = 0.25, exact in f16: decoded values stay finite
        // and exercise every 6-bit scale/min branch and both nibbles.
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
        for byte in &mut block[4..] {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (seed >> 16) as u8;
        }
        bytes.extend_from_slice(&block);
    }
    bytes
}

#[cfg(feature = "shader-q5k")]
fn dequant_q5k_file_to_reference(bytes: &[u8], inner: usize, cols: usize) -> Vec<f32> {
    let elements = inner * cols;
    // Reuse the crate's GGUF Q5_K CPU row decode (dtype 13) instead of adding
    // a second copy under src/dequant_q5k.rs.
    let mut file = vec![0.0f32; elements];
    crate::checkpoint::decode_gguf_row(13, bytes, &mut file).expect("q5k dequant");
    let mut reference = vec![0.0f32; elements];
    for row in 0..cols {
        for column in 0..inner {
            reference[column * cols + row] = file[row * inner + column];
        }
    }
    reference
}

#[cfg(feature = "shader-q5k")]
#[test]
fn q5k_rejects_malformed_blocks() {
    let block = [0u8; Q5_K_BLOCK_BYTES];
    assert!(validated_q5k_bytes(&block, 256, 1).is_ok());
    assert!(
        validated_q5k_bytes(&block[..Q5_K_BLOCK_BYTES - 1], 256, 1).is_err(),
        "truncated payload"
    );
    let mut trailing = block.to_vec();
    trailing.push(0);
    assert!(
        validated_q5k_bytes(&trailing, 256, 1).is_err(),
        "trailing bytes"
    );
    assert!(
        validated_q5k_bytes(&block, 128, 2).is_err(),
        "inner must be a multiple of 256"
    );
    assert!(validated_q5k_bytes(&block, 0, 1).is_err(), "zero inner");
    assert!(validated_q5k_bytes(&block, 256, 0).is_err(), "zero cols");
    let mut non_finite = block;
    non_finite[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(
        validated_q5k_bytes(&non_finite, 256, 1).is_err(),
        "non-finite d"
    );
    non_finite[..2].copy_from_slice(&0u16.to_le_bytes());
    non_finite[2..4].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(
        validated_q5k_bytes(&non_finite, 256, 1).is_err(),
        "non-finite dmin"
    );
}

#[cfg(feature = "shader-q5k")]
#[test]
fn q5k_descriptor_range_is_word_aligned_for_every_block_count() {
    // A 176-byte block is 44 whole words: the last byte the shader can read
    // is word (len - 1) / 4 = len / 4 - 1, so the exact byte range is safe.
    for blocks in [1usize, 2, 3, 5, 7] {
        let bytes = blocks * Q5_K_BLOCK_BYTES;
        assert_eq!(bytes % 4, 0, "blocks={blocks}");
        let last_word_end = (bytes - 1) / 4 * 4 + 4;
        assert_eq!(last_word_end, bytes, "blocks={blocks}");
    }
}

// Fixture indices are bounded by small moduli, exact in f32.
#[cfg(feature = "shader-q5k")]
#[allow(clippy::cast_precision_loss)]
#[test]
fn q5k_matmul_matches_cpu_dequant_reference_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = MatMul::new(Arc::clone(&device)).expect("pipeline creation");

    let cases = [
        (1usize, 256usize, 1usize), // 1 block total: odd count, smallest word-read tail
        (1usize, 256usize, 5usize), // decode-like rows=1, tail-ish cols
        (3usize, 256usize, 9usize), // prefill-like rows>1, odd cols
        (2usize, 512usize, 1usize), // two blocks per row, tail output col (even total)
        (5usize, 256usize, 3usize), // rows and cols both off the 8x8 tile
    ];
    for (rows, inner, cols) in cases {
        let lhs: Vec<f32> = (0..rows * inner)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03125)
            .collect();
        let q5k_bytes = q5k_test_bytes(inner, cols);
        let dequant_ref = dequant_q5k_file_to_reference(&q5k_bytes, inner, cols);
        let expected = cpu_matmul_ref(&lhs, &dequant_ref, rows, inner, cols);

        let actual = kernel
            .run_q5k(&lhs, &q5k_bytes, rows, inner, cols)
            .expect("q5k gpu dispatch");
        assert_close(&actual, &expected, 1e-4, 1e-3);

        let resident = PreparedMatMul::resident_q5k(Arc::clone(&device), &q5k_bytes, inner, cols)
            .expect("resident q5k rhs");
        let via_resident = kernel
            .run_prepared(&resident, &lhs, rows)
            .expect("q5k resident dispatch");
        assert_close(&via_resident, &expected, 1e-4, 1e-3);
    }
}

#[allow(clippy::cast_possible_truncation)]
fn iq4_xs_test_bytes(inner: usize, cols: usize) -> Vec<u8> {
    assert_eq!(inner % IQ4_XS_BLOCK_VALUES, 0);
    let mut seed = 0x1234_5678u32;
    let mut bytes = Vec::with_capacity(cols * inner / IQ4_XS_BLOCK_VALUES * IQ4_XS_BLOCK_BYTES);
    for _ in 0..cols * inner / IQ4_XS_BLOCK_VALUES {
        let mut block = [0u8; IQ4_XS_BLOCK_BYTES];
        // d = 0.5 exact in f16; scales_h/scales_l/quants vary per block.
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for byte in &mut block[2..] {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (seed >> 16) as u8;
        }
        bytes.extend_from_slice(&block);
    }
    bytes
}

#[test]
fn iq4_xs_rejects_malformed_blocks() {
    let block = [0u8; IQ4_XS_BLOCK_BYTES];
    assert!(validated_iq4_xs_bytes(&block, 256, 1).is_ok());
    assert!(
        validated_iq4_xs_bytes(&block[..IQ4_XS_BLOCK_BYTES - 1], 256, 1).is_err(),
        "truncated payload"
    );
    let mut trailing = block.to_vec();
    trailing.push(0);
    assert!(
        validated_iq4_xs_bytes(&trailing, 256, 1).is_err(),
        "trailing bytes"
    );
    assert!(
        validated_iq4_xs_bytes(&block, 128, 2).is_err(),
        "inner must be a multiple of 256"
    );
    assert!(validated_iq4_xs_bytes(&block, 0, 1).is_err(), "zero inner");
    assert!(validated_iq4_xs_bytes(&block, 256, 0).is_err(), "zero cols");
}

#[allow(clippy::cast_precision_loss)]
#[test]
fn iq4_xs_matmul_matches_cpu_dequant_reference_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let kernel = MatMul::new(Arc::clone(&device)).expect("pipeline creation");
    for (rows, inner, cols) in [
        (1usize, 256usize, 1usize),
        (1usize, 256usize, 5usize),
        (3usize, 512usize, 9usize),
    ] {
        let lhs: Vec<f32> = (0..rows * inner)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03125)
            .collect();
        let packed = iq4_xs_test_bytes(inner, cols);
        let mut file = vec![0.0f32; inner * cols];
        crate::checkpoint::decode_gguf_row(23, &packed, &mut file).expect("iq4_xs dequant");
        let mut dequant_ref = vec![0.0f32; inner * cols];
        for row in 0..cols {
            for column in 0..inner {
                dequant_ref[column * cols + row] = file[row * inner + column];
            }
        }
        let expected = cpu_matmul_ref(&lhs, &dequant_ref, rows, inner, cols);
        let resident = PreparedMatMul::resident_iq4_xs(Arc::clone(&device), &packed, inner, cols)
            .expect("resident iq4_xs rhs");
        let actual = kernel
            .run_prepared(&resident, &lhs, rows)
            .expect("iq4_xs gpu dispatch");
        assert_close(&actual, &expected, 1e-4, 1e-3);
    }
}
