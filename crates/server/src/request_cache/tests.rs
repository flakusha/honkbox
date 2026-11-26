use super::*;

fn cache(max: usize, ttl: Duration) -> RequestCache<i32> {
    RequestCache::new(max, ttl)
}

#[test]
fn hit_and_miss() {
    let c = cache(4, Duration::from_secs(60));
    assert!(c.get("missing").is_none());
    c.put("a".into(), 7);
    assert_eq!(*c.get("a").unwrap(), 7);
    // A get clones the same shared Arc, not a second allocation.
    assert!(Arc::ptr_eq(&c.get("a").unwrap(), &c.get("a").unwrap()));
}

#[test]
fn unknown_identity_never_hits_or_inserts() {
    let c = cache(4, Duration::from_secs(60));
    c.put("known".into(), 7);
    assert_eq!(
        *c.get_identified(&CacheKey::Identified("known".into()))
            .expect("known key hits"),
        7
    );
    assert!(c.get_identified(&CacheKey::Unknown).is_none());
    c.put_identified(CacheKey::Unknown, 9);
    c.put_identified(CacheKey::Identified("other".into()), 11);
    assert!(c.get_identified(&CacheKey::Unknown).is_none());
    assert_eq!(c.len(), 2, "unknown identity inserted nothing");
}

#[test]
fn ttl_expiry() {
    let c = cache(4, Duration::from_secs(1));
    // Insert an entry already 2s old against a 1s TTL: expired on read.
    c.put_backdated("old".into(), 1, Duration::from_secs(2));
    assert!(c.get("old").is_none());
    assert_eq!(c.len(), 0);
    c.put("fresh".into(), 2);
    assert_eq!(c.len(), 1);
    c.prune();
    assert_eq!(c.len(), 1);
}

#[test]
fn distinct_hashes_do_not_collide() {
    let c = cache(4, Duration::from_secs(60));
    c.put("hash-a".into(), 10);
    c.put("hash-b".into(), 20);
    assert_eq!(*c.get("hash-a").unwrap(), 10);
    assert_eq!(*c.get("hash-b").unwrap(), 20);
}

#[test]
fn eviction_is_oldest_first() {
    let c = cache(2, Duration::from_secs(60));
    c.put("a".into(), 1);
    c.put("b".into(), 2);
    c.put("c".into(), 3);
    assert!(c.get("a").is_none());
    assert_eq!(*c.get("b").unwrap(), 2);
    assert_eq!(*c.get("c").unwrap(), 3);
    assert_eq!(c.len(), 2);
    c.clear();
    assert_eq!(c.len(), 0);
}
