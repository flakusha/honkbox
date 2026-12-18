//! Synthetic CPU proofs for the QSA indexer and sparse-attention pack:
//! hand-computed compress/score/top-k/gather fixtures, the mask/causality
//! contract, the 512-group boundary, indexer rewind, and equivalence with the
//! dense Qwen3.5 attention when every key is selected.

use super::*;
use crate::llm::qwen35::Qwen35AttentionState;

fn geometry() -> Qwen4Geometry {
    Qwen4Geometry {
        hidden: 4,
        heads: 1,
        kv_heads: 1,
        head_dim: 4,
        q_width: 4,
        k_width: 4,
        v_width: 4,
        gdn_inner: 4,
        rotary_dim: 2,
        theta: 10_000.0,
        eps: 1.0e-6,
        gdn_kernel: 2,
        ffn_width: 4,
        max_tokens: 16,
        layers: 1,
        full_attention_interval: 1,
        hc_count: 2,
        hc_lowrank: 2,
        mrope_sections: super::super::MropeSections {
            time: 1,
            height: 0,
            width: 0,
        },
        qsa: QsaGeometry {
            group: 2,
            top_k: 2,
            heads: 1,
            head_dim: 2,
        },
    }
}

fn indexer(geometry: &Qwen4Geometry, seed: f32) -> QsaIndexerWeights {
    let hidden = geometry.hidden;
    let qsa = &geometry.qsa;
    QsaIndexerWeights {
        q_proj: vec![seed; hidden * qsa.query_width()],
        k_proj: vec![seed; hidden * qsa.head_dim],
        q_norm: vec![1.0; qsa.head_dim],
        k_norm: vec![1.0; qsa.head_dim],
    }
}

fn attention(geometry: &Qwen4Geometry) -> Qwen35AttentionWeights {
    let hidden = geometry.hidden;
    let kv_dim = geometry.kv_heads * geometry.head_dim;
    let mut qkv = vec![0.0; hidden * (hidden + 2 * kv_dim)];
    for (index, value) in qkv.iter_mut().enumerate() {
        *value = 0.25 + (index % 7) as f32 * 0.125;
    }
    Qwen35AttentionWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::from(qkv),
        gate: crate::llm::qwen35::ProjectionWeight::from(vec![0.5; hidden * hidden]),
        q_norm: vec![1.0; geometry.head_dim],
        k_norm: vec![1.0; geometry.head_dim],
        out: crate::llm::qwen35::ProjectionWeight::from(vec![0.5; hidden * hidden]),
    }
}

fn approx(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance,
            "index {index}: {a} vs {e} (tolerance {tolerance})"
        );
    }
}

#[test]
fn qwen4_qsa_pool_means_and_rotation_hand_computed() {
    // Two tokens per group; the second group starts at token 2, so its pool is
    // rotated at position 2.
    let geometry = geometry();
    let weights = indexer(&geometry, 0.0);
    let raw = [1.0, 0.0, 3.0, 0.0, 0.0, 2.0, 0.0, 4.0];
    let mut pool = pool_means(&raw[..4], 2, 2, 2).unwrap();
    assert_eq!(pool, vec![2.0, 0.0]);
    rotate_pool(&mut pool, 0, &geometry, &weights).unwrap();
    // RMS over both widths: 2 / sqrt((4 + 0) / 2) = sqrt(2); position 0 is a
    // zero rotation.
    approx(&pool, &[2.0f32.sqrt(), 0.0], 1e-6);

    let mut pool = pool_means(&raw[4..], 2, 2, 2).unwrap();
    assert_eq!(pool, vec![0.0, 3.0]);
    rotate_pool(&mut pool, 2, &geometry, &weights).unwrap();
    // 3 / sqrt((0 + 9) / 2) = sqrt(2) at pair 0; position 2 rotates by
    // 2 * 10000^0 = 2 rad: (x, y) = (0, sqrt 2) -> (-sqrt 2 sin 2, sqrt 2 cos 2).
    let scale = 2.0f32.sqrt();
    approx(&pool, &[-scale * 2.0f32.sin(), scale * 2.0f32.cos()], 1e-6);
}

#[test]
fn qwen4_qsa_scores_rectify_and_scale() {
    let geometry = QsaGeometry {
        group: 2,
        top_k: 2,
        heads: 1,
        head_dim: 2,
    };
    let pooled = [1.0, 0.0, 0.0, 1.0, -1.0, -1.0];
    let scores = score_pools(&[1.0, 2.0], &pooled, &geometry).unwrap();
    let scale = 1.0 / 2.0f32.sqrt();
    approx(&scores, &[scale, 2.0 * scale, 0.0], 1e-6);
}

#[test]
fn qwen4_qsa_top_pools_order_and_ties() {
    assert_eq!(top_pools(&[1.0, 3.0, 3.0, 0.0], 2), vec![1, 2]);
    assert_eq!(top_pools(&[1.0, 3.0, 3.0, 0.0], 9), vec![1, 2, 0, 3]);
    assert_eq!(top_pools(&[], 4), [] as [usize; 0]);
}

#[test]
fn qwen4_qsa_gather_selected_then_tail() {
    let geometry = QsaGeometry {
        group: 2,
        top_k: 2,
        heads: 1,
        head_dim: 1,
    };
    // Position 5: own group 2 with two complete members, one selected pool.
    assert_eq!(gather_cells(&[0], 5, &geometry).unwrap(), vec![0, 1, 4, 5]);
    // Position 6: the tail has one member, the second slot is absent.
    assert_eq!(
        gather_cells(&[0], 6, &geometry).unwrap(),
        vec![0, 1, 6, u32::MAX]
    );
    // Position 1: no pool is visible, only the partial own group.
    assert_eq!(gather_cells(&[], 1, &geometry).unwrap(), vec![0, 1]);
    // A pool must precede the query's own group.
    assert!(gather_cells(&[2], 5, &geometry).is_err());
}

#[test]
fn qwen4_qsa_mask_row_keeps_gathered_cells() {
    let mask = mask_row(&[0, 2, u32::MAX], 4);
    assert_eq!(mask, vec![0.0, BLOCKED, 0.0, BLOCKED]);
}

#[test]
fn qwen4_qsa_selection_never_reaches_own_group_or_future() {
    let geometry = geometry();
    let weights = indexer(&geometry, 0.25);
    let mut state = QsaIndexerState::new(&geometry).unwrap();
    for token in 0..8u64 {
        let raw = [token as f32, 1.0];
        state.push_key(&raw, token, &geometry, &weights).unwrap();
        let selection = state.select(&[1.0, 0.5], token).unwrap();
        let position = token as usize;
        for &cell in &selection.cells {
            if cell != u32::MAX {
                assert!(cell as usize <= position, "cell {cell} > {position}");
            }
        }
        // Never selects the query's own group as a complete pool.
        assert!(selection.groups.iter().all(|&pool| pool < position / 2));
        assert_eq!(selection.mask.len(), position + 1);
        // Every kept mask entry is a gathered cell below the prefix length.
        let kept = selection.mask.iter().filter(|value| **value == 0.0).count();
        let gathered = selection
            .cells
            .iter()
            .filter(|cell| **cell != u32::MAX)
            .count();
        assert_eq!(kept, gathered);
        for (key, value) in selection.mask.iter().enumerate() {
            if *value == 0.0 {
                assert!(selection.cells.contains(&(key as u32)));
            }
        }
    }
    // At position 1 no pool is complete yet: the tail is the whole selection.
    let mut fresh = QsaIndexerState::new(&geometry).unwrap();
    fresh.push_key(&[1.0, 0.0], 0, &geometry, &weights).unwrap();
    fresh.push_key(&[2.0, 0.0], 1, &geometry, &weights).unwrap();
    let selection = fresh.select(&[1.0, 0.0], 1).unwrap();
    assert_eq!(selection.groups, [] as [usize; 0]);
    assert_eq!(selection.cells, vec![0, 1]);
}

#[test]
fn qwen4_qsa_group_boundary_512() {
    let geometry = QsaGeometry {
        group: 4,
        top_k: 2048,
        heads: 1,
        head_dim: 2,
    };
    geometry.validate().unwrap();
    assert_eq!(geometry.selected_groups(), MAX_SELECTED_GROUPS);
    assert_eq!(geometry.selected_entries(), 2048 + 4);
    // First token of the 513th group: 512 complete pools plus the full tail.
    let groups: Vec<usize> = (0..MAX_SELECTED_GROUPS).collect();
    let cells = gather_cells(&groups, 2051, &geometry).unwrap();
    assert_eq!(cells.len(), 2048 + 4);
    assert_eq!(cells[0], 0);
    assert_eq!(cells[2047], 2047);
    assert!(cells.iter().all(|cell| *cell != u32::MAX));
    // One token earlier the tail is short by one.
    let cells = gather_cells(&groups, 2050, &geometry).unwrap();
    assert_eq!(cells[cells.len() - 1], u32::MAX);
    // At the last token of the 512th group only 511 pools are visible.
    let visible: Vec<usize> = (0..MAX_SELECTED_GROUPS - 1).collect();
    let cells = gather_cells(&visible, 2047, &geometry).unwrap();
    assert_eq!(cells.len(), 511 * 4 + 4);
    assert_eq!(cells[cells.len() - 1], 2047);
    // A 513th group is rejected by the geometry cap.
    let over = QsaGeometry {
        top_k: 2052,
        ..geometry
    };
    assert!(over.validate().is_err());
}

#[test]
fn qwen4_qsa_indexer_rewind_rebuilds_exact_pools() {
    let geometry = geometry();
    let weights = indexer(&geometry, 0.5);
    let mut state = QsaIndexerState::new(&geometry).unwrap();
    for token in 0..5u64 {
        state
            .push_key(&[token as f32, 2.0], token, &geometry, &weights)
            .unwrap();
    }
    let pooled = state.pooled.clone();
    assert_eq!(state.pools(), 2);
    state.rewind(3).unwrap();
    assert_eq!(state.len(), 3);
    assert_eq!(state.pools(), 1);
    for token in 3..5u64 {
        state
            .push_key(&[token as f32, 2.0], token, &geometry, &weights)
            .unwrap();
    }
    assert_eq!(state.pooled, pooled);
    assert!(state.rewind(6).is_err());
}

#[test]
fn qwen4_qsa_attend_matches_dense_attention_until_a_key_is_dropped() {
    let geometry = geometry();
    let attention_weights = attention(&geometry);
    let indexer_weights = indexer(&geometry, 0.25);
    let hybrid = geometry.hybrid_geometry();
    let mut sparse = QsaState::new(&geometry).unwrap();
    let mut dense = Qwen35AttentionState::new(&hybrid).unwrap();
    let cancel = RequestCancel::new();
    for token in 0..4usize {
        let x = [0.5 + token as f32, 1.0, -0.25, 0.75];
        let sparse_row = sparse
            .attend(&x, &geometry, &attention_weights, &indexer_weights, &cancel)
            .unwrap();
        let dense_row = dense
            .append(&x, &hybrid, &attention_weights, &cancel)
            .unwrap();
        assert_eq!(sparse_row, dense_row, "token {token}");
    }
    // Position 4 sees two complete pools but keeps one: a key is now masked.
    let x = [1.5, 1.0, -0.25, 0.75];
    sparse
        .attend(&x, &geometry, &attention_weights, &indexer_weights, &cancel)
        .unwrap();
    let selection = sparse.indexer.select(&[1.0, 0.5], 4).unwrap();
    assert_eq!(selection.groups.len(), 1);
    assert!(selection.mask.contains(&BLOCKED));
    assert_eq!(sparse.len(), 5);
}

#[test]
fn qwen4_qsa_prefill_matches_token_decode() {
    let geometry = geometry();
    let attention_weights = attention(&geometry);
    let indexer_weights = indexer(&geometry, 0.25);
    let rows = 6;
    let mut x = Vec::with_capacity(rows * geometry.hidden);
    for row in 0..rows {
        x.extend([row as f32 * 0.5, 1.0, -0.5, 0.25]);
    }
    let prefill_rows = prefill(
        &x,
        &[true; 6],
        &geometry,
        &attention_weights,
        &indexer_weights,
    )
    .unwrap();
    let mut state = QsaState::new(&geometry).unwrap();
    let cancel = RequestCancel::new();
    let mut decoded = Vec::new();
    for row in 0..rows {
        decoded.extend(
            state
                .attend(
                    &x[row * geometry.hidden..(row + 1) * geometry.hidden],
                    &geometry,
                    &attention_weights,
                    &indexer_weights,
                    &cancel,
                )
                .unwrap(),
        );
    }
    assert_eq!(prefill_rows, decoded);
}

#[test]
fn qwen4_qsa_padding_blocks_but_keeps_cell_positions() {
    let geometry = geometry();
    let attention_weights = attention(&geometry);
    let indexer_weights = indexer(&geometry, 0.25);
    let x = [1.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0];
    // A masked row between two valid rows never changes the first row and
    // still occupies a cache cell for the third.
    let all = prefill(
        &x,
        &[true; 3],
        &geometry,
        &attention_weights,
        &indexer_weights,
    )
    .unwrap();
    let padded = prefill(
        &x,
        &[true, false, true],
        &geometry,
        &attention_weights,
        &indexer_weights,
    )
    .unwrap();
    assert_eq!(all[..4], padded[..4]);
    assert_ne!(all[8..], padded[8..]);
    assert!(padded.iter().all(|value| value.is_finite()));
}

#[test]
fn qwen4_qsa_rejects_bad_geometry_and_inputs() {
    let mut bad = geometry();
    bad.qsa.group = 1;
    assert!(bad.validate().is_err());
    bad.qsa.group = 3;
    bad.qsa.top_k = 2;
    assert!(bad.validate().is_err());
    let geometry = geometry();
    let attention_weights = attention(&geometry);
    let indexer_weights = indexer(&geometry, 0.25);
    assert!(prefill(&[], &[], &geometry, &attention_weights, &indexer_weights).is_err());
    assert!(
        prefill(
            &[1.0],
            &[true],
            &geometry,
            &attention_weights,
            &indexer_weights
        )
        .is_err()
    );
    // Non-finite raw keys are rejected before they enter the cache.
    let mut state = QsaIndexerState::new(&geometry).unwrap();
    assert!(
        state
            .push_key(&[f32::NAN, 0.0], 0, &geometry, &indexer_weights)
            .is_err()
    );
    assert!(state.is_empty());
}

#[test]
fn qwen4_qsa_indexer_projections_match_cpu_on_gpu() {
    let Some(matmul) = crate::llm::qwen4::tests::matmul() else {
        return;
    };
    let geometry = geometry();
    let weights = indexer(&geometry, 0.25);
    let tokens = 3;
    let x: Vec<f32> = (0..tokens * geometry.hidden)
        .map(|index| index as f32 * 0.125 - 0.5)
        .collect();
    approx(
        &raw_keys_gpu(&x, tokens, &geometry, &weights, &matmul).unwrap(),
        &raw_keys(&x, tokens, &geometry, &weights).unwrap(),
        1.0e-5,
    );
    approx(
        &queries_gpu(&x, tokens, 2, &geometry, &weights, &matmul).unwrap(),
        &queries(&x, tokens, 2, &geometry, &weights).unwrap(),
        1.0e-5,
    );
}
