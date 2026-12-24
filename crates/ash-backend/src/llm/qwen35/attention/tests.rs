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

fn synthetic_kv(
    key_rows: usize,
    kv_heads: usize,
    head_dim: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let keys = (0..kv_heads)
        .map(|head| values(key_rows * head_dim, 2 + head))
        .collect();
    let values_kv = (0..kv_heads)
        .map(|head| values(key_rows * head_dim, 5 + head))
        .collect();
    (keys, values_kv)
}

fn reference_attention(
    keys: &[Vec<f32>],
    values_kv: &[Vec<f32>],
    q: &[f32],
    mask: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, crate::VkError> {
    let key_rows = mask.len();
    let kv_dim = kv_heads * head_dim;
    let mut flat_keys = vec![0.0; key_rows * kv_dim];
    let mut flat_values = vec![0.0; key_rows * kv_dim];
    for (head, (key_head, value_head)) in keys.iter().zip(values_kv).enumerate() {
        for token in 0..key_rows {
            let source = token * head_dim;
            let target = token * kv_dim + head * head_dim;
            flat_keys[target..target + head_dim]
                .copy_from_slice(&key_head[source..source + head_dim]);
            flat_values[target..target + head_dim]
                .copy_from_slice(&value_head[source..source + head_dim]);
        }
    }
    let (keys, values) = super::super::expand_attention_kv(
        &flat_keys,
        &flat_values,
        key_rows,
        heads,
        kv_heads,
        head_dim,
    )?;
    let mut out = vec![0.0; heads * head_dim];
    super::super::masked_attention_rows(
        q, &keys, &values, mask, &mut out, 1, key_rows, heads, head_dim, "test",
    )?;
    Ok(out)
}

fn tiled_attention(
    keys: &[Vec<f32>],
    values_kv: &[Vec<f32>],
    q: &[f32],
    mask: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    key_block: usize,
) -> Result<Vec<f32>, crate::VkError> {
    let kv_dim = kv_heads * head_dim;
    let mut out = vec![0.0; heads * head_dim];
    tiled_attention_row(
        q,
        &MaskRow::Dense(std::borrow::Cow::Borrowed(mask)),
        &mut out,
        mask.len(),
        heads,
        kv_heads,
        head_dim,
        key_block,
        |start, keys_tile, values_tile| {
            let len = keys_tile.len() / kv_dim;
            for (head, (key_head, value_head)) in keys.iter().zip(values_kv).enumerate() {
                let target = head * head_dim;
                for token in 0..len {
                    let source = (start + token) * head_dim;
                    let offset = token * kv_dim + target;
                    keys_tile[offset..offset + head_dim]
                        .copy_from_slice(&key_head[source..source + head_dim]);
                    values_tile[offset..offset + head_dim]
                        .copy_from_slice(&value_head[source..source + head_dim]);
                }
            }
            Ok(())
        },
    )?;
    Ok(out)
}

#[test]
fn tiled_attention_matches_reference_across_tile_boundaries() {
    let heads = 4;
    let kv_heads = 2;
    let head_dim = 8;
    let q = values(heads * head_dim, 1);
    for key_rows in [0, 1, 2, 63, 64, 65, 129] {
        let (keys, values_kv) = synthetic_kv(key_rows, kv_heads, head_dim);
        let mut mask = vec![0.0; key_rows];
        for (index, value) in mask.iter_mut().enumerate() {
            *value = ((index % 5) as f32 - 2.0) * 0.1;
        }
        if key_rows > 3 {
            for value in &mut mask[key_rows - 3..] {
                *value = f32::NEG_INFINITY;
            }
        }
        let reference =
            reference_attention(&keys, &values_kv, &q, &mask, heads, kv_heads, head_dim);
        for key_block in [1, 3, 7, 63, 64, 65, 128] {
            let tiled = tiled_attention(
                &keys, &values_kv, &q, &mask, heads, kv_heads, head_dim, key_block,
            );
            match (&reference, &tiled) {
                (Ok(expected), Ok(actual)) => {
                    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        if key_block == DEFAULT_KEY_BLOCK {
                            assert_eq!(
                                actual.to_bits(),
                                expected.to_bits(),
                                "bit-exact tile={key_block} rows={key_rows} index={index}"
                            );
                        }
                        let tolerance = 1e-5 * expected.abs().max(1.0);
                        assert!(
                            (actual - expected).abs() <= tolerance,
                            "tile={key_block} rows={key_rows} index={index}: {actual} vs {expected}"
                        );
                    }
                }
                (Err(_), Err(_)) => {}
                _ => panic!(
                    "tile={key_block} rows={key_rows}: reference {reference:?} vs tiled {tiled:?}"
                ),
            }
        }
    }
}

#[test]
fn qwen35_attention_f16_stored_kv_accumulates_f32_across_tiles() {
    let len = 17;
    let geometry = geometry(len);
    let weights = weights();
    let x = values(len * geometry.hidden, 23);
    let cancel = RequestCancel::new();
    let mut f32_state = Qwen35AttentionState::new(&geometry).expect("f32 state");
    let mut f32_rows = Vec::new();
    for token in 0..len {
        let start = token * geometry.hidden;
        f32_rows.push(
            f32_state
                .append(
                    &x[start..start + geometry.hidden],
                    &geometry,
                    &weights,
                    &cancel,
                )
                .expect("f32"),
        );
    }
    for key_block in [1, 3, 7, 16, 64] {
        let mut f16_state = Qwen35AttentionState::new_f16(&geometry).expect("f16 state");
        f16_state.set_key_block(key_block).expect("key block");
        for token in 0..len {
            let start = token * geometry.hidden;
            let actual = f16_state
                .append(
                    &x[start..start + geometry.hidden],
                    &geometry,
                    &weights,
                    &cancel,
                )
                .expect("f16");
            for (index, (actual, expected)) in actual.iter().zip(&f32_rows[token]).enumerate() {
                let tolerance = 0.01 * expected.abs().max(1.0);
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "f16 tile={key_block} token={token} index={index}: {actual} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn qwen35_attention_key_block_is_configurable_and_validated() {
    let geometry = geometry(4);
    let mut state = Qwen35AttentionState::new(&geometry).expect("state");
    assert_eq!(state.key_block(), DEFAULT_KEY_BLOCK);
    state.set_key_block(7).expect("set key block");
    assert_eq!(state.key_block(), 7);
    assert_eq!(state.copy().key_block(), 7);
    assert!(state.set_key_block(0).is_err());
    assert_eq!(state.key_block(), 7, "rejected value must not apply");
}

#[test]
fn host_spill_budget_defaults_disabled_and_round_trips() {
    let geometry = geometry(8);
    let mut state = Qwen35AttentionState::new(&geometry).expect("state");
    assert_eq!(state.host_spill_budget(), 0);
    assert_eq!(
        state.sequence.host_spill_stats(),
        crate::llm::state::HostSpillStats::default()
    );
    let disabled = crate::llm::state::HostKvSpill::new(0);
    assert!(!disabled.is_enabled());
    state.set_host_spill_budget(64).expect("budget");
    assert_eq!(state.host_spill_budget(), 64);
    assert_eq!(state.copy().host_spill_budget(), 64);
    state.set_host_spill_budget(0).expect("disable");
    assert_eq!(state.host_spill_budget(), 0);
}

#[test]
fn host_spill_budget_below_one_token_block_is_refused() {
    let geometry = geometry(4);
    let mut state = Qwen35AttentionState::new(&geometry).expect("state");
    // f32, 2 KV heads, head_dim = value_dim = 2 -> 32 payload bytes per token.
    let failure = state.set_host_spill_budget(31).expect_err("31 < 32");
    assert!(
        failure.to_string().contains("cannot hold one token block"),
        "{failure}"
    );
    assert_eq!(
        state.host_spill_budget(),
        0,
        "rejected budget must not apply"
    );
    state
        .set_host_spill_budget(32)
        .expect("exactly one block fits");
    assert_eq!(state.host_spill_budget(), 32);
}

#[test]
fn host_spill_budget_caps_resident_kv() {
    let geometry = geometry(8);
    let weights = weights();
    let cancel = RequestCancel::new();
    let mut state = Qwen35AttentionState::new(&geometry).expect("state");
    // 32 payload bytes per token; a 64-byte budget keeps two resident.
    state.set_host_spill_budget(64).expect("budget");
    let x = values(geometry.hidden, 5);
    for _ in 0..6 {
        state
            .append(&x, &geometry, &weights, &cancel)
            .expect("append");
    }
    let resident = state
        .sequence
        .attention_views(LAYER)
        .expect("views")
        .positions
        .len();
    assert_eq!(resident, 2, "resident KV is capped, not the position count");
    assert_eq!(state.len(), 6);
    let spill_stats = state.sequence.host_spill_stats();
    assert!(spill_stats.bytes_resident <= 64);
    assert!(spill_stats.bytes_high_water <= 64);
    assert_eq!(spill_stats.spills, 4);
    assert_eq!(spill_stats.evictions, 2, "spill cap holds two blocks");
}

#[test]
fn tiled_attention_scratch_is_bounded_by_key_block_not_context() {
    let heads = 4;
    let kv_heads = 2;
    let head_dim = 2;
    let kv_dim = kv_heads * head_dim;
    let key_rows = 131_072;
    let key_block = DEFAULT_KEY_BLOCK;
    let q = values(heads * head_dim, 1);
    let mask = vec![0.0; key_rows];
    let mut out = vec![0.0; heads * head_dim];
    let mut max_tile_rows = 0;
    tiled_attention_row(
        &q,
        &MaskRow::Dense(std::borrow::Cow::Borrowed(&mask)),
        &mut out,
        key_rows,
        heads,
        kv_heads,
        head_dim,
        key_block,
        |start, keys, values_tile| {
            max_tile_rows = max_tile_rows.max(keys.len() / kv_dim);
            for (index, slot) in keys.iter_mut().enumerate() {
                *slot = ((start + index) % 17) as f32 * 0.01;
            }
            for (index, slot) in values_tile.iter_mut().enumerate() {
                *slot = ((start + index) % 13) as f32 * 0.01;
            }
            Ok(())
        },
    )
    .expect("tiled attention over long context");
    assert_eq!(
        max_tile_rows, key_block,
        "tile observed at {key_rows} keys must stay at the key block"
    );
    let scratch = TiledAttentionScratch::bytes(key_block, kv_dim, heads, head_dim);
    let context_staging = 2 * key_rows * kv_dim * std::mem::size_of::<f32>();
    assert!(
        scratch * 1000 < context_staging,
        "scratch {scratch} must stay far below context staging {context_staging}"
    );
    assert!(
        TiledAttentionScratch::bytes(2 * key_block, kv_dim, heads, head_dim) < 3 * scratch,
        "scratch must grow with the tile, not the context"
    );
    assert!(out.iter().all(|value| value.is_finite()));
}

#[test]
fn mask_row_ranges_match_dense_values_and_reject_malformed() {
    let key_rows = 10;
    let ranges = [(0u32, 3u32), (5, 6), (9, 10)];
    let mut dense = vec![f32::NEG_INFINITY; key_rows];
    for &(start, stop) in &ranges {
        dense[start as usize..stop as usize].fill(0.0);
    }
    let dense_row = MaskRow::Dense(std::borrow::Cow::Borrowed(&dense));
    let range_row = MaskRow::Ranges(&ranges);
    dense_row.validate(key_rows).expect("dense");
    range_row.validate(key_rows).expect("ranges");
    let mut dense_value = [0.0_f32; 1];
    let mut range_value = [0.0_f32; 1];
    for start in 0..key_rows {
        dense_row.fill(start, &mut dense_value);
        range_row.fill(start, &mut range_value);
        assert_eq!(
            dense_value[0].to_bits(),
            range_value[0].to_bits(),
            "key {start}"
        );
    }
    for bad in [
        vec![(1, 3), (2, 4)],
        vec![(2, 2)],
        vec![(0, 11)],
        vec![(3, 5), (0, 2)],
    ] {
        assert!(MaskRow::Ranges(&bad).validate(key_rows).is_err(), "{bad:?}");
    }
}

#[test]
fn sparse_mask_scratch_is_bounded_by_selection_and_key_block() {
    let heads = 4;
    let kv_heads = 2;
    let head_dim = 2;
    let kv_dim = kv_heads * head_dim;
    let key_rows = 131_072;
    let key_block = DEFAULT_KEY_BLOCK;
    let q = values(heads * head_dim, 1);
    let ranges: Vec<(u32, u32)> = (0..513)
        .map(|index| {
            let start = index * 255;
            (start as u32, start as u32 + 2)
        })
        .collect();
    assert_eq!(ranges[512], (130_560, 130_562));
    let mask = MaskRow::Ranges(&ranges);
    let mut out = vec![0.0; heads * head_dim];
    let mut max_tile_rows = 0;
    tiled_attention_row(
        &q,
        &mask,
        &mut out,
        key_rows,
        heads,
        kv_heads,
        head_dim,
        key_block,
        |start, keys, values_tile| {
            max_tile_rows = max_tile_rows.max(keys.len() / kv_dim);
            for (index, slot) in keys.iter_mut().enumerate() {
                *slot = ((start + index) % 17) as f32 * 0.01;
            }
            for (index, slot) in values_tile.iter_mut().enumerate() {
                *slot = ((start + index) % 13) as f32 * 0.01;
            }
            Ok(())
        },
    )
    .expect("tiled attention over a long sparse row");
    assert_eq!(max_tile_rows, key_block);
    assert!(out.iter().all(|value| value.is_finite()));
    let scratch = TiledAttentionScratch::bytes(key_block, kv_dim, heads, head_dim);
    let range_bytes = ranges.len() * std::mem::size_of::<(u32, u32)>();
    let dense_mask = key_rows * std::mem::size_of::<f32>();
    assert_eq!(scratch, 2624, "tile-bounded attention scratch");
    assert_eq!(range_bytes, 4104, "one 8-byte range per kept block");
    assert_eq!(scratch + range_bytes, 6728);
    assert!(
        (scratch + range_bytes) * 64 < dense_mask,
        "sparse scratch must stay far below the dense row: {} vs {dense_mask}",
        scratch + range_bytes
    );
}
