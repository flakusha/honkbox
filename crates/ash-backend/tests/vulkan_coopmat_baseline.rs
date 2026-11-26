// Provenance: original (test-only same-window Vulkan coopmat baseline harness).
// License: AGPL-3.0-or-later via REUSE.toml (repo has no per-file SPDX headers).
// Compile only with `--features coopmat`; run only with `--ignored` on a device
// that advertises VK_KHR_cooperative_matrix + SINT8/SINT32 16x16x16.
//! Test-only Vulkan cooperative-matrix baseline harness.
#![cfg(feature = "coopmat")]

use honkbox_ash_backend::{VkError, coopmat::bench_device, matmul::MatMul};
use std::{sync::Arc, time::Instant};

fn sample(rows: usize, inner: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let lhs = (0..rows * inner)
        .map(|i| f32::from(u8::try_from(i % 7).expect("0..7")) + 0.5)
        .collect();
    let rhs = (0..inner * cols)
        .map(|i| f32::from(u8::try_from(i % 5).expect("0..5")) + 0.25)
        .collect();
    (lhs, rhs)
}

#[test]
#[ignore = "needs a Vulkan device with VK_KHR_cooperative_matrix; run with --ignored"]
fn coopmat_matches_scalar_and_reports_same_window_timings() {
    let device = match bench_device() {
        Ok(device) => device,
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(error) => panic!("vulkan init failed: {error}"),
    };
    let scalar = MatMul::new(Arc::clone(&device)).expect("scalar pipeline");
    let baseline = match honkbox_ash_backend::coopmat::CoopMatMul::new(Arc::clone(&device)) {
        Ok(kernel) => kernel,
        Err(error) => {
            eprintln!("skipping: coopmat shape unsupported: {error}");
            return;
        }
    };
    let (rows, inner, cols) = (16usize, 32usize, 16usize);
    let (lhs, rhs) = sample(rows, inner, cols);
    let expected = scalar
        .run(&lhs, &rhs, rows, inner, cols)
        .expect("scalar dispatch");
    let actual = baseline
        .run(&lhs, &rhs, rows, inner, cols)
        .expect("coopmat dispatch");
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        let tolerance = 5e-2 * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "C[{index}]: {got} != {want}"
        );
    }

    // Same-window A/B: no assertion on the ratio, only report it. The
    // harness is opt-in because throughput needs a real, quiet GPU.
    let start = Instant::now();
    for _ in 0..10 {
        scalar
            .run(&lhs, &rhs, rows, inner, cols)
            .expect("scalar dispatch");
    }
    let scalar_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    for _ in 0..10 {
        baseline
            .run(&lhs, &rhs, rows, inner, cols)
            .expect("coopmat dispatch");
    }
    let coopmat_ns = start.elapsed().as_nanos();
    eprintln!(
        "device={} scalar={scalar_ns} ns coopmat={coopmat_ns} ns",
        device.info.name
    );
}

fn reference_mul_mat_id(
    lhs: &[f32],
    rhs_stack: &[f32],
    ids: &[usize],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<f32> {
    (0..rows)
        .flat_map(|row| {
            let base = ids[row] * inner * cols;
            (0..cols).map(move |col| {
                (0..inner)
                    .map(|k| lhs[row * inner + k] * rhs_stack[base + k * cols + col])
                    .sum::<f32>()
            })
        })
        .collect()
}

#[test]
#[ignore = "needs a Vulkan device with VK_KHR_cooperative_matrix; run with --ignored"]
fn mul_mat_id_matches_reference_and_reports_same_window_timings() {
    let device = match bench_device() {
        Ok(device) => device,
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(error) => panic!("vulkan init failed: {error}"),
    };
    let baseline = match honkbox_ash_backend::coopmat::CoopMatMulId::new(Arc::clone(&device)) {
        Ok(kernel) => kernel,
        Err(error) => {
            eprintln!("skipping: coopmat shape unsupported: {error}");
            return;
        }
    };
    let (rows, inner, cols, experts) = (32usize, 32usize, 16usize, 2usize);
    let (lhs, _) = sample(rows, inner, cols);
    let mut rhs_stack = Vec::new();
    for expert in 0..experts {
        let (weights, _) = sample(inner, cols, 1);
        let offset = f32::from(u8::try_from(expert).expect("two experts"));
        rhs_stack.extend(weights.into_iter().map(|value| value + offset));
    }
    // One expert per 16-row tile: the shader's documented contract.
    let ids: Vec<usize> = (0..rows).map(|row| row / 16).collect();
    let expected = reference_mul_mat_id(&lhs, &rhs_stack, &ids, rows, inner, cols);
    let actual = baseline
        .run(&lhs, &rhs_stack, &ids, rows, inner, cols, experts)
        .expect("coopmat MUL_MAT_ID dispatch");
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        let tolerance = 5e-2 * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "C[{index}]: {got} != {want}"
        );
    }

    let start = Instant::now();
    for _ in 0..10 {
        reference_mul_mat_id(&lhs, &rhs_stack, &ids, rows, inner, cols);
    }
    let scalar_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    for _ in 0..10 {
        baseline
            .run(&lhs, &rhs_stack, &ids, rows, inner, cols, experts)
            .expect("coopmat MUL_MAT_ID dispatch");
    }
    let coopmat_ns = start.elapsed().as_nanos();
    eprintln!(
        "device={} scalar={scalar_ns} ns mul_mat_id={coopmat_ns} ns",
        device.info.name
    );
}

#[test]
#[ignore = "needs a Vulkan device with VK_KHR_cooperative_matrix; run with --ignored"]
fn grouped_coopmat_matches_scalar_and_reports_same_window_timings() {
    let device = match bench_device() {
        Ok(device) => device,
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(error) => panic!("vulkan init failed: {error}"),
    };
    let scalar = MatMul::new(Arc::clone(&device)).expect("scalar pipeline");
    let baseline = match honkbox_ash_backend::coopmat::CoopMatMul::new(Arc::clone(&device)) {
        Ok(kernel) => kernel,
        Err(error) => {
            eprintln!("skipping: coopmat shape unsupported: {error}");
            return;
        }
    };
    let (rows, inner, cols) = (16usize, 32usize, 16usize);
    let (lhs, rhs) = sample(rows, inner, cols);
    let expected = scalar
        .run(&lhs, &rhs, rows, inner, cols)
        .expect("scalar dispatch");
    let actual = baseline
        .run_grouped(&lhs, &rhs, rows, inner, cols)
        .expect("grouped coopmat dispatch");
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        let tolerance = 5e-2 * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "C[{index}]: {got} != {want}"
        );
    }

    let start = Instant::now();
    for _ in 0..10 {
        scalar
            .run(&lhs, &rhs, rows, inner, cols)
            .expect("scalar dispatch");
    }
    let scalar_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    for _ in 0..10 {
        baseline
            .run_grouped(&lhs, &rhs, rows, inner, cols)
            .expect("grouped coopmat dispatch");
    }
    let grouped_ns = start.elapsed().as_nanos();
    eprintln!(
        "device={} scalar={scalar_ns} ns grouped={grouped_ns} ns",
        device.info.name
    );
}

#[test]
#[ignore = "needs a Vulkan device with VK_KHR_cooperative_matrix; run with --ignored"]
fn grouped_mul_mat_id_matches_reference() {
    let device = match bench_device() {
        Ok(device) => device,
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(error) => panic!("vulkan init failed: {error}"),
    };
    let baseline = match honkbox_ash_backend::coopmat::CoopMatMulId::new(Arc::clone(&device)) {
        Ok(kernel) => kernel,
        Err(error) => {
            eprintln!("skipping: coopmat shape unsupported: {error}");
            return;
        }
    };
    let (rows, inner, cols, experts) = (32usize, 32usize, 16usize, 2usize);
    let (lhs, _) = sample(rows, inner, cols);
    let mut rhs_stack = Vec::new();
    for expert in 0..experts {
        let (weights, _) = sample(inner, cols, 1);
        let offset = f32::from(u8::try_from(expert).expect("two experts"));
        rhs_stack.extend(weights.into_iter().map(|value| value + offset));
    }
    let ids: Vec<usize> = (0..rows).map(|row| row / 16).collect();
    let expected = reference_mul_mat_id(&lhs, &rhs_stack, &ids, rows, inner, cols);
    let actual = baseline
        .run_grouped(&lhs, &rhs_stack, &ids, rows, inner, cols, experts)
        .expect("grouped coopmat MUL_MAT_ID dispatch");
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        let tolerance = 5e-2 * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "C[{index}]: {got} != {want}"
        );
    }
}
