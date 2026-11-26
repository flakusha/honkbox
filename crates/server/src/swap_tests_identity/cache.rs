//! Verbatim test bodies extracted from `swap_tests_identity.rs`.

use super::*;

#[test]
fn same_path_replacement_forces_embedding_reload() {
    let dir = scratch("embed-replace");
    let weights = dir.join("embed.gguf");
    write_file(&weights, b"aaaa");
    let e = entry(
        "emb",
        "llm:embed.gguf",
        &weights,
        honkbox_api_types::ModelKind::Embedding,
    );
    let (loader, count) = counting_loader();
    let cache = EmbedCache::with_identity(
        loader,
        Duration::from_secs(3600),
        catalog_embed_identity_resolver(),
    );
    let _first = cache.get(&e, KeepAlive::Default).expect("first load");
    assert_eq!(count.load(Ordering::SeqCst), 1);
    // Warm hit: no reload.
    let _warm = cache.get(&e, KeepAlive::Default).expect("warm hit");
    assert_eq!(count.load(Ordering::SeqCst), 1);
    // Same-length replacement with a later mtime.
    write_file(&weights, b"bbbb");
    bump_mtime(&weights);
    let _second = cache
        .get(&e, KeepAlive::Default)
        .expect("reload after replacement");
    assert_eq!(count.load(Ordering::SeqCst), 2);
    // The new pipeline is cached under the new identity.
    let _again = cache
        .get(&e, KeepAlive::Default)
        .expect("warm hit on new identity");
    assert_eq!(count.load(Ordering::SeqCst), 2);
}
#[test]
fn identity_flip_mid_load_fails_by_name() {
    let dir = scratch("embed-flip");
    let weights = dir.join("embed.gguf");
    write_file(&weights, b"aaaa");
    let e = entry(
        "emb",
        "llm:embed.gguf",
        &weights,
        honkbox_api_types::ModelKind::Embedding,
    );
    let (loader, count) = counting_loader();
    // A resolver whose answer flips on every call, then settles: a
    // replacement is observed across both load attempts.
    let flips = Arc::new(AtomicUsize::new(0));
    let flips_handle = Arc::clone(&flips);
    let resolver: EmbedIdentityResolver = Arc::new(move |_| {
        let n = flips_handle.fetch_add(1, Ordering::SeqCst);
        let key = crate::jobs::determinism::sha256_hex(match n {
            0 => b"a",
            1 => b"b",
            _ => b"c",
        });
        Ok(ResolvedIdentity {
            key,
            slug: "llm:embed.gguf".to_owned(),
        })
    });
    let cache = EmbedCache::with_identity(loader, Duration::from_secs(3600), resolver);
    let Err(err) = cache.get(&e, KeepAlive::Default) else {
        panic!("identity flipped under load");
    };
    assert!(err.contains("changed on disk while loading"), "got: {err}");
    assert_eq!(count.load(Ordering::SeqCst), 2);
    // Nothing was cached: a third lookup (stable identity now) misses and
    // loads afresh.
    let _third = cache
        .get(&e, KeepAlive::Default)
        .expect("stable identity loads");
    assert_eq!(count.load(Ordering::SeqCst), 3);
}
