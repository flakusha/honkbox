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
