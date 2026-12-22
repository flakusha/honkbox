use super::super::gated_attention;
use super::*;
use crate::device::VulkanDevice;
use crate::matmul::MatMul;
use std::sync::Arc;

fn geometry(max_tokens: usize) -> Qwen35Geometry {
    Qwen35Geometry {
        hidden: 8,
        heads: 4,
        kv_heads: 2,
        head_dim: 2,
        rotary_dim: 2,
        theta: 10_000.0,
        eps: 1e-5,
        gdn_kernel: 3,
        gdn_key_heads: 0,
        gdn_value_heads: 0,
        gdn_head_dim: 0,
        ffn_width: 16,
        max_tokens,
    }
}

fn weights() -> Qwen35AttentionWeights {
    Qwen35AttentionWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::from(values(8 * 16, 1)),
        gate: crate::llm::qwen35::ProjectionWeight::from(values(8 * 8, 2)),
        q_norm: values(2, 3),
        k_norm: values(2, 4),
        out: crate::llm::qwen35::ProjectionWeight::from(values(8 * 8, 5)),
    }
}

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let phase = ((index + seed * 7) % 17) as f32 / 17.0;
            (phase - 0.5) * 0.2
        })
        .collect()
}

#[test]
fn qwen35_attention_decode_matches_prefill() {
    for len in [1, 2, 17] {
        let geometry = geometry(len);
        let weights = weights();
        let x = values(len * geometry.hidden, 11 + len);
        let valid = vec![true; len];
        let full = gated_attention(&x, &valid, &geometry, &weights).expect("prefill");
        let mut state = Qwen35AttentionState::new(&geometry).expect("state");
        let cancel = RequestCancel::new();
        for token in 0..len {
            let start = token * geometry.hidden;
            let row = state
                .append(
                    &x[start..start + geometry.hidden],
                    &geometry,
                    &weights,
                    &cancel,
                )
                .expect("decode");
            assert_eq!(
                row,
                full[start..start + geometry.hidden],
                "length {len}, token {token}"
            );
        }
        assert_eq!(state.len(), len);
    }
}

#[test]
fn qwen35_attention_decode_matches_valid_prefill_prefix() {
    let geometry = geometry(4);
    let weights = weights();
    let x = values(4 * geometry.hidden, 23);
    let valid = [true, true, false, false];
    let full = gated_attention(&x, &valid, &geometry, &weights).expect("prefill");
    let mut state = Qwen35AttentionState::new(&geometry).expect("state");
    let cancel = RequestCancel::new();
    for token in 0..2 {
        let start = token * geometry.hidden;
        let row = state
            .append(
                &x[start..start + geometry.hidden],
                &geometry,
                &weights,
                &cancel,
            )
            .expect("decode");
        assert_eq!(row, full[start..start + geometry.hidden]);
    }
}

#[test]
fn qwen35_attention_state_copy_rewind_clear_and_isolation() {
    let geometry = geometry(4);
    let weights = weights();
    let x = values(4 * geometry.hidden, 29);
    let cancel = RequestCancel::new();
    let mut state = Qwen35AttentionState::new(&geometry).expect("state");
    let first = state
        .append(&x[..geometry.hidden], &geometry, &weights, &cancel)
        .expect("first");
    let sibling = state.copy();
    state
        .append(
            &x[geometry.hidden..2 * geometry.hidden],
            &geometry,
            &weights,
            &cancel,
        )
        .expect("second");
    assert_eq!(sibling.len(), 1);
    state.rewind(1).expect("rewind");
    let third = state
        .append(
            &x[2 * geometry.hidden..3 * geometry.hidden],
            &geometry,
            &weights,
            &cancel,
        )
        .expect("third");
    let mut reference = Qwen35AttentionState::new(&geometry).expect("reference");
    reference
        .append(&x[..geometry.hidden], &geometry, &weights, &cancel)
        .expect("reference first");
    let expected = reference
        .append(
            &x[2 * geometry.hidden..3 * geometry.hidden],
            &geometry,
            &weights,
            &cancel,
        )
        .expect("reference third");
    assert_eq!(third, expected);
    assert_eq!(sibling.len(), 1);
    state.clear();
    assert_eq!(state.len(), 0);
    assert_eq!(
        state
            .append(&x[..geometry.hidden], &geometry, &weights, &cancel)
            .expect("cleared first"),
        first
    );
}

#[test]
fn qwen35_attention_cancel_and_context_are_atomic() {
    let geometry = geometry(2);
    let weights = weights();
    let x = values(3 * geometry.hidden, 31);
    let mut state = Qwen35AttentionState::new(&geometry).expect("state");
    let cancelled = RequestCancel::new();
    cancelled.cancel();
    assert!(
        state
            .append(&x[..geometry.hidden], &geometry, &weights, &cancelled)
            .is_err()
    );
    assert_eq!(state.len(), 0);
    let cancel = RequestCancel::new();
    state
        .append(&x[..geometry.hidden], &geometry, &weights, &cancel)
        .expect("first");
    state
        .append(
            &x[geometry.hidden..2 * geometry.hidden],
            &geometry,
            &weights,
            &cancel,
        )
        .expect("second");
    assert!(
        state
            .append(
                &x[2 * geometry.hidden..3 * geometry.hidden],
                &geometry,
                &weights,
                &cancel,
            )
            .is_err()
    );
    assert_eq!(state.len(), geometry.max_tokens);
}

#[test]
fn qwen35_attention_rejects_bad_shapes_without_mutation() {
    let geometry = geometry(2);
    let weight_values = weights();
    let mut state = Qwen35AttentionState::new(&geometry).expect("state");
    let cancel = RequestCancel::new();
    assert!(
        state
            .append(&[0.0; 7], &geometry, &weight_values, &cancel)
            .is_err()
    );
    let mut bad = weight_values;
    bad.q_norm.pop();
    assert!(
        state
            .append(&vec![0.0; geometry.hidden], &geometry, &bad, &cancel)
            .is_err()
    );
    assert_eq!(state.len(), 0);
}

fn gpu_matmul() -> Option<MatMul> {
    match VulkanDevice::headless() {
        Ok(device) => Some(MatMul::new(Arc::new(device)).expect("matmul pipeline")),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => None,
        Err(error) => panic!("vulkan api failed: {error:?}"),
    }
}

fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 1e-4 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "{what}[{index}]: {actual} vs {expected}"
        );
    }
}

#[test]
fn qwen35_gpu_attention_append_matches_cpu_reference() {
    let Some(matmul) = gpu_matmul() else { return };
    let geometry = geometry(4);
    let weights = weights();
    let x = values(3 * geometry.hidden, 31);
    let mut cpu = Qwen35AttentionState::new(&geometry).expect("state");
    let mut gpu = Qwen35AttentionState::new(&geometry).expect("state");
    let cancel = RequestCancel::new();
    for token in 0..3 {
        let start = token * geometry.hidden;
        let row = &x[start..start + geometry.hidden];
        let expected = cpu.append(row, &geometry, &weights, &cancel).expect("cpu");
        let actual = gpu
            .append_masked_gpu(row, &geometry, &weights, None, &matmul, &cancel)
            .expect("gpu");
        assert_close(&actual, &expected, "attention append");
    }
    assert_eq!(gpu.len(), cpu.len());
}

#[test]
fn qwen35_attention_f16_matches_f32_reference_within_tolerance() {
    for len in [1, 2, 17] {
        let geometry = geometry(len);
        let weights = weights();
        let x = values(len * geometry.hidden, 11 + len);
        let valid = vec![true; len];
        let full = gated_attention(&x, &valid, &geometry, &weights).expect("prefill reference");
        let cancel = RequestCancel::new();

        let mut f16 = Qwen35AttentionState::new_f16(&geometry).expect("f16 state");
        let mut f32s = Qwen35AttentionState::new(&geometry).expect("f32 state");
        for token in 0..len {
            let start = token * geometry.hidden;
            let row = &x[start..start + geometry.hidden];
            let out_f16 = f16.append(row, &geometry, &weights, &cancel).expect("f16");
            let out_f32 = f32s.append(row, &geometry, &weights, &cancel).expect("f32");
            let reference = &full[start..start + geometry.hidden];

            // F16 decode parity vs stateless f32 reference.
            for (i, (a, b)) in out_f16.iter().zip(reference).enumerate() {
                let tol = 0.01 * b.abs().max(1.0);
                assert!(
                    (a - b).abs() <= tol,
                    "f16 vs ref len={len} token={token} i={i}: {a} vs {b}"
                );
            }
            // F16 decode parity vs f32-state decode.
            for (i, (a, b)) in out_f16.iter().zip(&out_f32).enumerate() {
                let tol = 0.01 * b.abs().max(1.0);
                assert!(
                    (a - b).abs() <= tol,
                    "f16 vs f32 len={len} token={token} i={i}: {a} vs {b}"
                );
            }
        }
        assert_eq!(f16.len(), len);
    }
}

#[test]
fn qwen35_attention_kv_dtype_selects_storage_width() {
    let geometry = geometry(4);
    for (dtype, element_bytes) in [
        (Qwen35KvDtype::F32, 4),
        (Qwen35KvDtype::F16, 2),
        (Qwen35KvDtype::Q8_0, 0),
    ] {
        let state = Qwen35AttentionState::new_with_kv_dtype(&geometry, dtype).expect("state");
        let plan = state.sequence.plan().kv(LAYER).expect("plan");
        assert_eq!(plan.element_bytes, element_bytes, "{dtype:?}");
    }
}

#[test]
fn qwen35_attention_q8_0_matches_f32_reference_within_tolerance() {
    for len in [1, 2, 17] {
        let geometry = geometry(len);
        let weights = weights();
        let x = values(len * geometry.hidden, 11 + len);
        let valid = vec![true; len];
        let full = gated_attention(&x, &valid, &geometry, &weights).expect("prefill reference");
        let cancel = RequestCancel::new();

        let mut q8 = Qwen35AttentionState::new_q8_0(&geometry).expect("q8_0 state");
        let mut f32s = Qwen35AttentionState::new(&geometry).expect("f32 state");
        for token in 0..len {
            let start = token * geometry.hidden;
            let row = &x[start..start + geometry.hidden];
            let out_q8 = q8.append(row, &geometry, &weights, &cancel).expect("q8_0");
            let out_f32 = f32s.append(row, &geometry, &weights, &cancel).expect("f32");
            let reference = &full[start..start + geometry.hidden];

            for (i, (a, b)) in out_q8.iter().zip(reference).enumerate() {
                let tol = 0.05 * b.abs().max(1.0);
                assert!(
                    (a - b).abs() <= tol,
                    "q8_0 vs ref len={len} token={token} i={i}: {a} vs {b}"
                );
            }
            for (i, (a, b)) in out_q8.iter().zip(&out_f32).enumerate() {
                let tol = 0.05 * b.abs().max(1.0);
                assert!(
                    (a - b).abs() <= tol,
                    "q8_0 vs f32 len={len} token={token} i={i}: {a} vs {b}"
                );
            }
        }
        assert_eq!(q8.len(), len);
    }
}
