//! Verbatim test bodies extracted from `swap_tests_identity.rs`.

use super::*;

/// The embed residency readout (TASK-embed-cache-parity) projects the seven
/// `EmbedResidentInfo` fields, reports the idle budget the shared readout
/// needs, and never claims a measurement.
#[test]
fn embed_residency_projects_readout_fields() {
    let dir = scratch("embed-residency");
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
    assert!(
        cache.residency().is_empty(),
        "nothing resident before a load"
    );

    let pipe = cache.get(&e, KeepAlive::Default).expect("first load");
    assert_eq!(count.load(Ordering::SeqCst), 1);
    let resident = cache.residency();
    assert_eq!(resident.len(), 1);
    let info = &resident[0];
    assert_eq!(info.slug, "llm:embed.gguf");
    assert!(info.loaded_at > 0, "loaded_at is a Unix timestamp");
    assert!(
        info.last_use_secs >= info.loaded_at,
        "last touch is never before the load"
    );
    assert!(!info.pinned);
    assert!(info.in_use, "the caller clone is a second Arc holder");
    assert_eq!(
        info.weights_bytes, e.bytes,
        "registry-scan estimate at load"
    );
    assert!(!info.measured, "no harness measures embed loads");
    let ttl = info.ttl_secs.expect("idle window present");
    assert!(
        (3598..=3600).contains(&ttl),
        "freshly loaded entry should report near-full remaining ttl, got {ttl}"
    );

    // No holder besides the cache: the in-flight flag goes quiet.
    drop(pipe);
    assert!(!cache.residency()[0].in_use);

    // A session pin keeps the entry resident with no idle budget.
    let _pinned = cache.get(&e, KeepAlive::Pin).expect("pin hit");
    assert_eq!(
        count.load(Ordering::SeqCst),
        1,
        "a pin is a hit, not a load"
    );
    let pinned = &cache.residency()[0];
    assert!(pinned.pinned);
    assert_eq!(pinned.ttl_secs, None);

    // Capacity 1, but pin outranks capacity: a second identity is
    // refused by name while the slot is pinned, and the pinned model
    // stays resident.
    let other = dir.join("other.gguf");
    write_file(&other, b"cccc");
    let second = entry(
        "emb2",
        "llm:other.gguf",
        &other,
        honkbox_api_types::ModelKind::Embedding,
    );
    let error = cache
        .get(&second, KeepAlive::Default)
        .err()
        .expect("pinned resident refuses the second model");
    assert!(
        error.contains("llm:embed.gguf"),
        "names the pinned model: {error}"
    );
    assert!(error.contains("pinned"), "refusal names the pin: {error}");
    let resident = cache.residency();
    assert_eq!(resident.len(), 1, "the pinned model was not evicted");
    assert_eq!(resident[0].slug, "llm:embed.gguf");
}

/// A pinned resident (R1-3) is never evicted: a request for a different
/// model while the slot is pinned fails with the pinned-resident refusal
/// and the pinned entry stays resident.
#[test]
fn pinned_embed_resident_refuses_second_model() {
    let dir = scratch("embed-pin-refusal");
    let weights = dir.join("embed.gguf");
    write_file(&weights, b"aaaa");
    let pinned_entry = entry(
        "emb",
        "llm:embed.gguf",
        &weights,
        honkbox_api_types::ModelKind::Embedding,
    );
    let other = dir.join("other.gguf");
    write_file(&other, b"bbbb");
    let second = entry(
        "emb2",
        "llm:other.gguf",
        &other,
        honkbox_api_types::ModelKind::Embedding,
    );
    let (loader, count) = counting_loader();
    let cache = EmbedCache::with_identity(
        loader,
        Duration::from_secs(3600),
        catalog_embed_identity_resolver(),
    );
    cache
        .get(&pinned_entry, KeepAlive::Pin)
        .expect("pin the first model");
    assert_eq!(count.load(Ordering::SeqCst), 1);

    let error = cache
        .get(&second, KeepAlive::Default)
        .err()
        .expect("pinned resident refuses the second model");
    assert!(error.contains("pinned"), "refusal names the pin: {error}");
    assert!(
        error.contains("llm:embed.gguf"),
        "names the pinned model: {error}"
    );
    // No load happened for the refused model.
    assert_eq!(count.load(Ordering::SeqCst), 1);
    let resident = cache.residency();
    assert_eq!(resident.len(), 1, "the pinned model is still resident");
    assert_eq!(resident[0].slug, "llm:embed.gguf");
    assert!(resident[0].pinned);
}

/// The entries lock is never held across the load (R1-4): the residency
/// readout returns while a model load is in progress.
#[test]
fn embed_cache_load_does_not_block_residency() {
    let dir = scratch("embed-lock-scope");
    let weights = dir.join("embed.gguf");
    write_file(&weights, b"aaaa");
    let e = entry(
        "emb",
        "llm:embed.gguf",
        &weights,
        honkbox_api_types::ModelKind::Embedding,
    );
    // The loader parks until the test releases it; the started signal
    // proves the load is in flight when residency() is called.
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    // `EmbedLoader` is `Send + Sync`; wrap the receiver so the parked
    // loader closure satisfies the `Sync` bound.
    let release_rx = std::sync::Mutex::new(release_rx);
    let loader: EmbedLoader = Arc::new(move |_| {
        let _ = started_tx.send(());
        let _ = release_rx.lock().expect("release lock").recv();
        Ok(Arc::new(honkbox_llm_worker::StubEmbed))
    });
    let cache = Arc::new(EmbedCache::with_identity(
        loader,
        Duration::from_secs(3600),
        catalog_embed_identity_resolver(),
    ));
    let worker = {
        let cache = Arc::clone(&cache);
        std::thread::spawn(move || cache.get(&e, KeepAlive::Default))
    };
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("load started");
    // While the loader is parked, the readout must not block on the
    // entries mutex.
    let resident = cache.residency();
    assert!(resident.is_empty(), "nothing resident mid-load");
    release_tx.send(()).expect("release the loader");
    worker
        .join()
        .expect("worker thread")
        .expect("load completed");
    assert_eq!(cache.residency().len(), 1, "loaded entry is resident");
}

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
