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
