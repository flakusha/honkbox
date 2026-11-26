//! CPU-only proof for Qwen-Image/Edit 2.1 segment attention and prefix reuse.
//!
//! Resource contract: deterministic in-memory tensors only. No Vulkan device,
//! checkpoint, tokenizer, fixed path, port, DB, global or ordering dependence;
//! every test owns its local data and can run in any order in parallel.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "synthetic fixtures use small integer indices and exact mask sentinels"
)]

use honkbox_ash_backend::qwen_image21::{
    AttentionLayout, PrefixCache, PrefixKey, ProofError, Segment, SegmentKind, build_segment_mask,
    cpu_attention,
};

const TOLERANCE: f32 = 1e-5;

fn layout() -> AttentionLayout {
    AttentionLayout {
        heads: 2,
        head_dim: 2,
        value_dim: 2,
    }
}

fn key(layer: usize) -> PrefixKey {
    PrefixKey {
        fixture: 1,
        layer,
        layout: layout(),
    }
}

fn segments() -> Vec<Segment> {
    vec![
        Segment::new(SegmentKind::Text, 0, 2).expect("text segment"),
        Segment::new(SegmentKind::Bidirectional, 2, 4).expect("reference segment"),
        Segment::new(SegmentKind::Text, 4, 5).expect("second text segment"),
        Segment::new(SegmentKind::Bidirectional, 5, 7).expect("target segment"),
    ]
}

fn prefix_segments() -> Vec<Segment> {
    vec![
        Segment::new(SegmentKind::Text, 0, 2).expect("text segment"),
        Segment::new(SegmentKind::Bidirectional, 2, 4).expect("reference segment"),
        Segment::new(SegmentKind::Text, 4, 5).expect("second text segment"),
    ]
}

fn tensors(seed: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let l = layout();
    let seq_len = 7;
    let mut q = Vec::with_capacity(seq_len * l.heads * l.head_dim);
    let mut k_t = Vec::with_capacity(l.heads * l.head_dim * seq_len);
    let mut v = Vec::with_capacity(seq_len * l.heads * l.value_dim);
    for token in 0..seq_len {
        for head in 0..l.heads {
            for dim in 0..l.head_dim {
                q.push(0.1 * (seed + token as f32 + 3.0 * head as f32 + dim as f32));
            }
            for column in 0..l.value_dim {
                v.push(0.07 * (seed + 2.0 * token as f32 + head as f32 + column as f32));
            }
        }
    }
    for head in 0..l.heads {
        for dim in 0..l.head_dim {
            for token in 0..seq_len {
                k_t.push(0.13 * (seed + token as f32 + 2.0 * head as f32 + dim as f32));
            }
        }
    }
    (q, k_t, v)
}

fn head_block(k_t: &[f32], from: usize, to: usize) -> Vec<f32> {
    let l = layout();
    let mut out = Vec::new();
    for head in 0..l.heads {
        for dim in 0..l.head_dim {
            let base = (head * l.head_dim + dim) * 7;
            out.extend_from_slice(&k_t[base + from..base + to]);
        }
    }
    out
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= TOLERANCE,
            "element {index}: got {got}, want {want}"
        );
    }
}

#[test]
fn segment_mask_matches_block_causal_contract() {
    let l = layout();
    let mask = build_segment_mask(&segments(), 7, l).expect("valid mask");
    let at = |query: usize, key: usize| mask[query * 7 + key];
    assert_eq!(at(0, 0), 0.0);
    assert!(at(0, 1).is_infinite());
    assert!(at(0, 5).is_infinite());
    assert_eq!(at(1, 0), 0.0);
    assert_eq!(at(1, 1), 0.0);
    assert_eq!(at(2, 2), 0.0);
    assert_eq!(at(2, 3), 0.0);
    assert!(at(2, 4).is_infinite());
    assert_eq!(at(4, 0), 0.0);
    assert_eq!(at(4, 4), 0.0);
    assert!(at(4, 5).is_infinite());
    assert_eq!(at(5, 6), 0.0);
    assert_eq!(at(6, 5), 0.0);
}

#[test]
fn future_and_prefix_key_leakage_negatives() {
    let l = layout();
    let (q, k_t, v) = tensors(1.0);
    let mask = build_segment_mask(&segments(), 7, l).expect("valid mask");
    let baseline = cpu_attention(&q, &k_t, &v, 7, 7, l, &mask).expect("baseline");
    let mut future = k_t.clone();
    for dim in 0..l.head_dim {
        future[dim * 7 + 6] += 2.0;
    }
    let changed = cpu_attention(&q, &future, &v, 7, 7, l, &mask).expect("changed future");
    for token in 0..5 {
        let start = token * l.heads * l.value_dim;
        let end = start + l.heads * l.value_dim;
        assert_close(&changed[start..end], &baseline[start..end]);
    }
    let target_start = 5 * l.heads * l.value_dim;
    let target_changed = changed[target_start..]
        .iter()
        .zip(&baseline[target_start..])
        .any(|(a, b)| (a - b).abs() > 1e-6);
    assert!(
        target_changed,
        "future key inside target segment must change target output"
    );

    let mut prefix = k_t;
    for dim in 0..l.head_dim {
        prefix[dim * 7] += 2.0;
    }
    let changed = cpu_attention(&q, &prefix, &v, 7, 7, l, &mask).expect("changed prefix");
    let prefix_visible = changed[target_start..]
        .iter()
        .zip(&baseline[target_start..])
        .any(|(a, b)| (a - b).abs() > 1e-6);
    assert!(
        prefix_visible,
        "allowed prefix key must change later output"
    );
}

#[test]
fn malformed_layouts_and_tensors_fail_before_dispatch() {
    let l = layout();
    assert_eq!(
        build_segment_mask(&[], 7, l),
        Err(ProofError::Empty("segments"))
    );
    assert_eq!(
        Segment::new(SegmentKind::Text, 2, 2),
        Err(ProofError::Malformed("segment range must be non-empty"))
    );
    let gap = vec![
        Segment::new(SegmentKind::Text, 0, 2).expect("first"),
        Segment::new(SegmentKind::Text, 3, 7).expect("gap"),
    ];
    assert_eq!(
        build_segment_mask(&gap, 7, l),
        Err(ProofError::Malformed("segment gaps, overlap or bound"))
    );
    let over = vec![Segment::new(SegmentKind::Text, 0, 8).expect("over")];
    assert_eq!(
        build_segment_mask(&over, 7, l),
        Err(ProofError::Malformed("segment gaps, overlap or bound"))
    );
    let zero_heads = AttentionLayout { heads: 0, ..l };
    assert_eq!(
        build_segment_mask(&segments(), 7, zero_heads),
        Err(ProofError::Malformed("attention layout"))
    );

    let (mut q, k_t, v) = tensors(1.0);
    let mask = build_segment_mask(&segments(), 7, l).expect("valid mask");
    q[0] = f32::NAN;
    assert_eq!(
        cpu_attention(&q, &k_t, &v, 7, 7, l, &mask),
        Err(ProofError::NonFinite("query"))
    );
    assert_eq!(
        cpu_attention(&k_t, &k_t, &v, 7, 7, l, &mask[..7]),
        Err(ProofError::Length("attention inputs or mask"))
    );
}

#[test]
fn prefix_reuse_matches_uncached_target_evaluation() {
    let l = layout();
    let all = segments();
    let prefix = prefix_segments();
    let (q, k_t, v) = tensors(1.0);
    let prefix_len = 5;
    let prefix_k = head_block(&k_t, 0, prefix_len);
    let prefix_v = v[..prefix_len * l.heads * l.value_dim].to_vec();
    let mut cache = PrefixCache::new();
    let bytes = cache
        .store(key(0), &prefix, &prefix_k, &prefix_v)
        .expect("stored prefix");
    assert!(bytes.kv_bytes > 0);
    assert_eq!(bytes.ram_bytes, bytes.kv_bytes);

    let target_q = q[prefix_len * l.heads * l.head_dim..].to_vec();
    let target_k = head_block(&k_t, prefix_len, 7);
    let target_v = v[prefix_len * l.heads * l.value_dim..].to_vec();
    let reused = cache
        .reuse(
            key(0),
            SegmentKind::Bidirectional,
            &target_q,
            &target_k,
            &target_v,
        )
        .expect("cached reuse");

    let mask = build_segment_mask(&all, 7, l).expect("valid mask");
    let full = cpu_attention(&q, &k_t, &v, 7, 7, l, &mask).expect("full attention");
    let target_offset = prefix_len * l.heads * l.value_dim;
    assert_close(&reused, &full[target_offset..]);
}

#[test]
fn prefix_miss_and_layer_isolation_force_uncached_fallback() {
    let l = layout();
    let prefix = prefix_segments();
    let (q, k_t, v) = tensors(1.0);
    let prefix_k = head_block(&k_t, 0, 5);
    let prefix_v = v[..5 * l.heads * l.value_dim].to_vec();
    let target_q = q[5 * l.heads * l.head_dim..].to_vec();
    let target_k = head_block(&k_t, 5, 7);
    let target_v = v[5 * l.heads * l.value_dim..].to_vec();
    let mut cache = PrefixCache::new();
    cache
        .store(key(0), &prefix, &prefix_k, &prefix_v)
        .expect("stored layer 0");

    assert_eq!(
        cache.reuse(
            key(1),
            SegmentKind::Bidirectional,
            &target_q,
            &target_k,
            &target_v,
        ),
        Err(ProofError::CacheMiss("no stored prefix for fixture/layer"))
    );
    cache.invalidate(key(0));
    assert_eq!(
        cache.reuse(
            key(0),
            SegmentKind::Bidirectional,
            &target_q,
            &target_k,
            &target_v,
        ),
        Err(ProofError::CacheMiss("no stored prefix for fixture/layer"))
    );
}
