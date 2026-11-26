use super::*;

fn layout() -> AttentionLayout {
    AttentionLayout {
        heads: 1,
        head_dim: 1,
        value_dim: 1,
    }
}

fn key(layer: usize) -> PrefixKey {
    PrefixKey {
        fixture: 7,
        layer,
        layout: layout(),
    }
}

fn segments() -> Vec<Segment> {
    vec![Segment::new(SegmentKind::Text, 0, 2).expect("valid segment")]
}

fn prefix() -> (Vec<f32>, Vec<f32>) {
    (vec![1.0, 2.0], vec![3.0, 4.0])
}

fn target() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (vec![1.0], vec![1.0], vec![1.0])
}

fn seeded() -> PrefixCache {
    let mut cache = PrefixCache::new();
    let (k, v) = prefix();
    cache
        .store(key(0), &segments(), &k, &v)
        .expect("valid prefix");
    cache
}

#[test]
fn corrupt_checksum_misses_without_writing_target_state() {
    let mut cache = seeded();
    cache.entries.get_mut(&key(0)).expect("stored layer").k_t[0] = 9.0;
    let (q, k, v) = target();
    assert_eq!(
        cache.reuse(key(0), SegmentKind::Text, &q, &k, &v),
        Err(ProofError::CacheMiss("stored prefix failed checksum"))
    );
    assert_eq!(cache.entries.len(), 1);
}

#[test]
fn recomputed_but_truncated_prefix_misses_on_shape() {
    let mut cache = seeded();
    let entry = cache.entries.get_mut(&key(0)).expect("stored layer");
    entry.v.truncate(1);
    entry.checksum = checksum(&entry.k_t, &entry.v);
    let (q, k, v) = target();
    assert_eq!(
        cache.reuse(key(0), SegmentKind::Text, &q, &k, &v),
        Err(ProofError::CacheMiss("stored prefix shape"))
    );
}

#[test]
fn allocation_failure_misses_and_leaves_other_layers_intact() {
    let mut cache = PrefixCache::with_capacity_limit(1);
    let (k, v) = prefix();
    cache
        .store(key(0), &segments(), &k, &v)
        .expect("first layer admitted");
    assert_eq!(
        cache.store(key(1), &segments(), &k, &v),
        Err(ProofError::Overflow("prefix cache allocation"))
    );
    let (q, tk, tv) = target();
    assert_eq!(
        cache.reuse(key(1), SegmentKind::Text, &q, &tk, &tv),
        Err(ProofError::CacheMiss("no stored prefix for fixture/layer"))
    );
    assert!(cache.reuse(key(0), SegmentKind::Text, &q, &tk, &tv).is_ok());
}
