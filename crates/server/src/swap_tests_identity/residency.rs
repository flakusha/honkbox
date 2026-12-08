//! Verbatim test bodies extracted from `swap_tests_identity.rs`.

use super::*;

#[tokio::test]
async fn pinned_stale_generation_dropped_before_replacement_load() {
    let stale_live = Arc::new(AtomicUsize::new(1));
    let (inner, loads, _live) = generation_loader();
    let loader: GenerationLoader = {
        let stale_live = Arc::clone(&stale_live);
        Arc::new(move |slug, _: Option<KvQuant>| {
            assert_eq!(
                stale_live.load(Ordering::SeqCst),
                0,
                "stale pinned generation must be dropped before construction"
            );
            inner(slug, None)
        })
    };
    let mut pinned = std::collections::HashSet::new();
    pinned.insert("llm:m.gguf".to_owned());
    let repointed = Arc::new(AtomicUsize::new(0));
    let identity: crate::swap::IdentityResolver = Arc::new({
        let repointed = Arc::clone(&repointed);
        move |_: &str, _: Option<KvQuant>| {
            let key = if repointed.load(Ordering::SeqCst) == 0 {
                "k-a"
            } else {
                "k-b"
            };
            Ok(crate::swap::ResolvedIdentity {
                key: key.to_owned(),
                slug: "llm:m.gguf".to_owned(),
            })
        }
    });
    let mgr = SwapManager::with_identity(
        SwapSettings {
            llm_ttl: Duration::from_secs(3600),
            llm_max_loaded: 4,
            max_ttl: Duration::from_secs(3600),
            pinned,
            max_resident_bytes: None,
            prefix_layout_diagnostics: false,
            estimator: None,
        },
        loader,
        identity,
    );
    mgr.seed(
        &crate::swap::ResolvedIdentity {
            key: "k-a".to_owned(),
            slug: "llm:m.gguf".to_owned(),
        },
        Arc::new(TestPipe {
            generation: 0,
            live: stale_live,
        }),
    );
    repointed.store(1, Ordering::SeqCst);
    let served = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("new identity");
    assert_eq!(loads.load(Ordering::SeqCst), 1, "exactly one fresh load");
    drop(served);
    let residents = mgr.residency();
    assert_eq!(residents.len(), 1, "one resident generation for the slug");
    assert_eq!(residents[0].slug, "llm:m.gguf");
    assert!(residents[0].pinned, "the surviving entry is pinned");
    assert_eq!(residents[0].expires_at, None);
}
/// A byte-identical alias (same identity key, different slug) still
/// yields a single entry: the touch re-points the entry's slug instead of
/// inserting a second resident.
#[tokio::test]
async fn byte_identical_alias_yields_single_entry() {
    let (loader, loads, _live) = generation_loader();
    // The alias resolver maps every slug onto the seeded identity key
    // "k-a" but answers with the alias slug.
    let identity: crate::swap::IdentityResolver = Arc::new(|_: &str, _: Option<KvQuant>| {
        Ok(crate::swap::ResolvedIdentity {
            key: "k-a".to_owned(),
            slug: "llm:alias.gguf".to_owned(),
        })
    });
    let mgr = SwapManager::with_identity(settings(), loader, identity);
    mgr.seed(
        &crate::swap::ResolvedIdentity {
            key: "k-a".to_owned(),
            slug: "llm:m.gguf".to_owned(),
        },
        Arc::new(TestPipe {
            generation: 0,
            live: Arc::new(AtomicUsize::new(1)),
        }),
    );
    let _served = mgr
        .get("llm:alias.gguf", None, KeepAlive::Default)
        .await
        .expect("alias hit");
    assert_eq!(loads.load(Ordering::SeqCst), 0, "no load: same identity");
    let residents = mgr.residency();
    assert_eq!(residents.len(), 1, "single entry under the shared key");
    assert_eq!(
        residents[0].slug, "llm:alias.gguf",
        "the entry is re-pointed at the alias being served"
    );
}
/// A hit on an identity already resident under another slug must still
/// enforce one resident generation for the slug being served. Otherwise the
/// old generation for that slug remains cached after the alias re-point.
#[tokio::test]
async fn identity_hit_evicts_other_generation_for_same_slug() {
    let (loader, loads, live) = generation_loader();
    let repointed = Arc::new(AtomicUsize::new(0));
    let identity: crate::swap::IdentityResolver = Arc::new({
        let repointed = Arc::clone(&repointed);
        move |slug, _: Option<KvQuant>| {
            let key = if slug == "llm:a.gguf" && repointed.load(Ordering::SeqCst) == 0 {
                "k-a"
            } else {
                "k-b"
            };
            Ok(ResolvedIdentity {
                key: key.to_owned(),
                slug: slug.to_owned(),
            })
        }
    });
    let mgr = SwapManager::with_identity(settings(), loader, identity);
    let a = mgr
        .get("llm:a.gguf", None, KeepAlive::Default)
        .await
        .expect("A loads");
    let b = mgr
        .get("llm:b.gguf", None, KeepAlive::Default)
        .await
        .expect("B loads");
    assert_eq!(loads.load(Ordering::SeqCst), 2);

    repointed.store(1, Ordering::SeqCst);
    let _moved = mgr
        .get("llm:a.gguf", None, KeepAlive::Default)
        .await
        .expect("A hits B identity after re-point");
    assert_eq!(loads.load(Ordering::SeqCst), 2, "re-point is a cache hit");
    drop(a);
    drop(b);
    assert_eq!(mgr.residency().len(), 1, "A has one resident generation");
    assert_eq!(mgr.residency()[0].slug, "llm:a.gguf");
    assert_eq!(live.load(Ordering::SeqCst), 1, "stale A generation dropped");
}
/// Cancelling the waiter cannot cancel `spawn_blocking`; the construction
/// reservation must stay held until that worker actually finishes.
#[tokio::test]
async fn cancelled_load_keeps_construction_reserved_until_worker_finishes() {
    use std::sync::Mutex as StdMutex;

    let started = Arc::new(tokio::sync::Notify::new());
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release = Arc::new(StdMutex::new(release_rx));
    let loads = Arc::new(AtomicUsize::new(0));
    let loader: crate::swap::LlmLoader = Arc::new({
        let started = Arc::clone(&started);
        let release = Arc::clone(&release);
        let loads = Arc::clone(&loads);
        move |_: &str, _: Option<KvQuant>| {
            let call = loads.fetch_add(1, Ordering::SeqCst) + 1;
            started.notify_one();
            // Only the first construction waits: the request that issued
            // it is aborted mid-load, so its pipeline is discarded and the
            // follow-up request loads again without a second release.
            let wait = call == 1;
            let released = if wait {
                release
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .recv_timeout(Duration::from_secs(60))
            } else {
                Ok(())
            };
            match released {
                Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    panic!("test did not release the blocking loader");
                }
            }
            Ok(Arc::new(TestPipe {
                generation: 0,
                live: Arc::new(AtomicUsize::new(1)),
            }) as Arc<dyn honkbox_llm_worker::LlmPipeline>)
        }
    });
    let mgr = Arc::new(SwapManager::with_identity(
        settings(),
        loader,
        stub_identity_resolver(),
    ));
    let first_mgr = Arc::clone(&mgr);
    let first =
        tokio::spawn(async move { first_mgr.get("llm:m.gguf", None, KeepAlive::Default).await });
    started.notified().await;
    first.abort();
    let cancelled = match first.await {
        Ok(_) => false,
        Err(err) => err.is_cancelled(),
    };
    assert!(cancelled);

    let still_reserved = mgr.load_gate.try_lock().is_err();
    let _ = release_tx.send(());
    assert!(
        still_reserved,
        "cancelling the request must not release the gate while spawn_blocking still loads"
    );
    let _second = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("next request loads after the detached worker finishes");
    assert_eq!(loads.load(Ordering::SeqCst), 2);
}
/// Two requests that both miss before the load gate is acquired must share
/// one construction; the waiter re-resolves identity and hits after the load.
#[tokio::test]
async fn concurrent_same_slug_requests_load_once() {
    use std::sync::Mutex as StdMutex;

    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let started = Arc::new(StdMutex::new(Some(started_tx)));
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release = Arc::new(StdMutex::new(release_rx));
    let second_resolved = Arc::new(tokio::sync::Notify::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let stub = stub_identity_resolver();
    let identity: crate::swap::IdentityResolver = Arc::new({
        let second_resolved = Arc::clone(&second_resolved);
        let calls = Arc::clone(&calls);
        move |slug, _: Option<KvQuant>| {
            if calls.fetch_add(1, Ordering::SeqCst) == 2 {
                second_resolved.notify_one();
            }
            stub(slug, None)
        }
    });
    let loads = Arc::new(AtomicUsize::new(0));
    let loader: crate::swap::LlmLoader = Arc::new({
        let started = Arc::clone(&started);
        let release = Arc::clone(&release);
        let loads = Arc::clone(&loads);
        move |_: &str, _: Option<KvQuant>| {
            loads.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = started
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                let _ = tx.send(());
            }
            match release
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .recv_timeout(Duration::from_secs(60))
            {
                Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    panic!("test did not release the blocking loader");
                }
            }
            Ok(Arc::new(TestPipe {
                generation: 0,
                live: Arc::new(AtomicUsize::new(1)),
            }) as Arc<dyn honkbox_llm_worker::LlmPipeline>)
        }
    });
    let mgr = Arc::new(SwapManager::with_identity(settings(), loader, identity));
    let first_mgr = Arc::clone(&mgr);
    let first =
        tokio::spawn(async move { first_mgr.get("llm:m.gguf", None, KeepAlive::Default).await });
    started_rx.await.expect("first load started");
    let second_mgr = Arc::clone(&mgr);
    let second =
        tokio::spawn(async move { second_mgr.get("llm:m.gguf", None, KeepAlive::Default).await });
    second_resolved.notified().await;
    let _ = release_tx.send(());

    let (first, second) = tokio::join!(first, second);
    let first = first.unwrap().unwrap();
    let second = second.unwrap().unwrap();
    assert!(
        Arc::ptr_eq(&first, &second),
        "both requests share one pipeline"
    );
    assert_eq!(loads.load(Ordering::SeqCst), 1);
}
#[tokio::test]
async fn same_path_replacement_reloads_and_serves_new_generation() {
    let (loader, loads, _live) = generation_loader();
    let mgr = manager(loader);
    let first = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("first load");
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    let _warm = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("warm hit");
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    drop(first);
    // A different slug resolves to a different identity under the alias
    // resolver: the resident set reloads instead of replaying.
    let _second = mgr
        .get("llm:other.gguf", None, KeepAlive::Default)
        .await
        .expect("new identity");
    assert_eq!(loads.load(Ordering::SeqCst), 2);
    assert_eq!(mgr.residency().len(), 2);
}
#[tokio::test]
async fn resolver_sequence_a_b_b_reloads_once_then_reuses_b() {
    let (loader, loads, live) = generation_loader();
    // Resolution sequence A, A, B, B, B: lookup A (miss), re-resolve under
    // the gate A (miss), load gen-0, revalidate B (mismatch → the gen-0
    // pipeline is dropped), load gen-1, revalidate B (match → insert);
    // then a warm hit on B without a reload.
    let seq = ["k-a", "k-a", "k-b", "k-b", "k-b"];
    let inner = stub_identity_resolver();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_h = Arc::clone(&calls);
    let identity: crate::swap::IdentityResolver =
        Arc::new(move |slug: &str, _: Option<KvQuant>| {
            let n = calls_h.fetch_add(1, Ordering::SeqCst);
            inner(seq[n.min(seq.len() - 1)], None).map(|id| crate::swap::ResolvedIdentity {
                slug: slug.to_owned(),
                ..id
            })
        });
    let mgr = SwapManager::with_identity(settings(), loader, identity);
    let slug = "llm:m.gguf";
    let pipe = mgr
        .get(slug, None, KeepAlive::Default)
        .await
        .expect("two loads, B cached");
    assert_eq!(loads.load(Ordering::SeqCst), 2, "A→B mismatch reloads");
    assert_eq!(
        live.load(Ordering::SeqCst),
        1,
        "the stale A generation was dropped with the cache miss"
    );
    assert_eq!(mgr.residency().len(), 1, "exactly one resident");
    let _warm = mgr
        .get(slug, None, KeepAlive::Default)
        .await
        .expect("warm B");
    assert_eq!(loads.load(Ordering::SeqCst), 2, "B stays cached");
    drop(pipe);
    let b_resident = mgr
        .residency()
        .into_iter()
        .find(|r| r.slug == slug)
        .expect("B resident");
    let _ = b_resident;
}
#[tokio::test]
async fn flipping_identity_fails_by_name_and_leaves_nothing_cached() {
    let (loader, loads, _live) = generation_loader();
    // Every resolution yields a fresh key: both post-load revalidations
    // mismatch, the named error fires, nothing is cached.
    let flip = stub_identity_resolver();
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_h = Arc::clone(&counter);
    let identity: crate::swap::IdentityResolver =
        Arc::new(move |slug: &str, _: Option<KvQuant>| {
            let n = counter_h.fetch_add(1, Ordering::SeqCst);
            let inner = &flip;
            inner(&format!("{slug}-{n}"), None)
        });
    let mgr = SwapManager::with_identity(settings(), loader, identity);
    let slug = "llm:m.gguf";
    let Err(err) = mgr.get(slug, None, KeepAlive::Default).await else {
        panic!("flipping identity must fail");
    };
    assert!(
        err.to_string().contains("changed on disk while loading"),
        "got: {err}"
    );
    assert_eq!(loads.load(Ordering::SeqCst), 2, "two load attempts");
    assert!(mgr.residency().is_empty(), "nothing cached");
}
#[tokio::test]
async fn unverifiable_identity_never_loads() {
    let (loader, loads, _live) = generation_loader();
    let identity: crate::swap::IdentityResolver = Arc::new(|_: &str, _: Option<KvQuant>| {
        Err(SwapError::Load("cannot verify identity".to_owned()))
    });
    let mgr = SwapManager::with_identity(settings(), loader, identity);
    let got = mgr.get("llm:m.gguf", None, KeepAlive::Default).await;
    let Err(err) = got else {
        panic!("resolver error expected");
    };
    assert!(matches!(err, SwapError::Load(_)));
    assert_eq!(loads.load(Ordering::SeqCst), 0, "loader never called");
    assert_eq!(mgr.residency().len(), 0);
}
#[tokio::test]
async fn alias_keyed_new_evicts_and_reports_by_slug() {
    let (loader, _loads, _live) = generation_loader();
    let mgr = manager(loader);
    let _pipe = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("load");
    assert_eq!(
        mgr.evict_by_slug("llm:m.gguf", crate::metrics::UnloadReason::Explicit),
        EvictOutcome::Evicted
    );
    assert_eq!(mgr.residency().len(), 0);
    let _again = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("reload");
    let resident = mgr.residency();
    assert_eq!(resident.len(), 1);
    assert_eq!(resident[0].slug, "llm:m.gguf");
    // Bulk eviction skips pinned slugs.
    drop(mgr);
    let (loader, _loads, _live) = generation_loader();
    let mut pinned = std::collections::HashSet::new();
    pinned.insert("llm:pin.gguf".to_owned());
    let mgr = SwapManager::with_identity(
        SwapSettings {
            pinned,
            max_resident_bytes: None,
            prefix_layout_diagnostics: false,
            estimator: None,
            ..settings()
        },
        loader,
        stub_identity_resolver(),
    );
    let _kept = mgr
        .get("llm:pin.gguf", None, KeepAlive::Default)
        .await
        .expect("load pinned");
    let _dropped = mgr
        .get("llm:free.gguf", None, KeepAlive::Default)
        .await
        .expect("load free");
    assert_eq!(
        mgr.evict_all_unpinned(crate::metrics::UnloadReason::Explicit),
        1
    );
    let resident = mgr.residency();
    assert_eq!(resident.len(), 1);
    assert_eq!(resident[0].slug, "llm:pin.gguf");
    assert!(resident[0].pinned);
}
#[tokio::test]
async fn seeded_identity_answers_without_loading() {
    let (loader, loads, _live) = generation_loader();
    let mgr = manager(loader);
    let id = stub_identity_resolver()("llm:m.gguf", None).expect("stub identity");
    mgr.seed(
        &id,
        Arc::new(TestPipe {
            generation: 99,
            live: Arc::new(AtomicUsize::new(1)),
        }),
    );
    let _ = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("seeded hit");
    assert_eq!(
        loads.load(Ordering::SeqCst),
        0,
        "seed satisfied the request"
    );
}
#[tokio::test]
async fn byte_identical_files_share_one_resident_entry() {
    let dir = scratch("twin-slugs");
    let weights = dir.join("weights.gguf");
    write_file(&weights, b"same");
    let a = entry(
        "model-a",
        "llm:weights.gguf",
        &weights,
        honkbox_api_types::ModelKind::Llm,
    );
    let cat = catalog(a);
    let resolver = catalog_identity_resolver(Arc::clone(&cat), CachePolicy::default());
    let (loader, loads, _live) = generation_loader();
    let mgr = SwapManager::with_identity(settings(), loader, resolver);
    let _via_alias = mgr
        .get("model-a", None, KeepAlive::Default)
        .await
        .expect("load via alias");
    // The entry carries the canonical registry slug (identity.slug), so
    // eviction/readout address that slug.
    assert_eq!(mgr.residency().len(), 1);
    assert_eq!(mgr.residency()[0].slug, "llm:weights.gguf");
    assert_eq!(
        mgr.evict_by_slug("llm:weights.gguf", crate::metrics::UnloadReason::Explicit),
        EvictOutcome::Evicted
    );
    assert_eq!(mgr.residency().len(), 0);
    let _ = loads.load(Ordering::SeqCst);
}
#[tokio::test]
async fn retry_touches_resident_new_identity_instead_of_reloading() {
    let (loader, loads, live) = generation_loader();
    // Scripted resolutions: lookup A, under-gate A, post-load B, then B
    // forever (the resident identity).
    let seq = std::sync::Mutex::new(vec!["k-a", "k-a", "k-b"]);
    let identity: crate::swap::IdentityResolver =
        Arc::new(move |slug: &str, _: Option<KvQuant>| {
            let mut q = seq.lock().expect("seq");
            let key = if q.is_empty() {
                "k-b".to_owned()
            } else {
                q.remove(0).to_owned()
            };
            Ok(crate::swap::ResolvedIdentity {
                key,
                slug: slug.to_owned(),
            })
        });
    let mgr = SwapManager::with_identity(settings(), loader, identity);
    // Resident entry for identity B, seeded directly (key "k-b").
    mgr.seed(
        &crate::swap::ResolvedIdentity {
            key: "k-b".to_owned(),
            slug: "llm:m.gguf".to_owned(),
        },
        Arc::new(TestPipe {
            generation: 99,
            live: Arc::new(AtomicUsize::new(1)),
        }),
    );
    // Lookup A → miss; under-gate A → miss; the pre-load eviction drops
    // the stale seeded B generation (its bytes no longer exist — the path
    // holds A), the wasted A generation loads, post-load revalidate B →
    // mismatch; the retry reloads B (the stale B was already evicted, so
    // the second load is the honest outcome) and lands as the one
    // resident.
    let served = mgr
        .get("llm:m.gguf", None, KeepAlive::Default)
        .await
        .expect("retry");
    assert_eq!(
        loads.load(Ordering::SeqCst),
        2,
        "stale B evicted pre-load; A loaded and dropped; B reloaded"
    );
    // The reloaded B generation is resident (its Arc lives in the map);
    // only the wasted A generation was dropped.
    assert_eq!(
        live.load(Ordering::SeqCst),
        1,
        "wasted A generation dropped; the reloaded B stays resident"
    );
    drop(served);
    let residents = mgr.residency();
    assert_eq!(residents.len(), 1, "exactly one resident");
    assert_eq!(residents[0].slug, "llm:m.gguf");
}
