//! Deterministic prefix-KV reuse and layout diagnostics for the swap cache.
//!
//! Reuse is gated on the verified inference identity AND an explicit K/V
//! layout descriptor; a bare slug never stands in for either one.

// No lib target on this binary crate, so include the modules swap.rs needs.
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[path = "../src/swap.rs"]
mod swap;

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use honkbox_api_types::KeepAlive;
use honkbox_llm_worker::{KvQuant, LlmPipeline, StubLlm, kv_cache_bytes_per_token};
use swap::{
    PrefixDiagnostic, PrefixLayout, PrefixLayoutMismatch, ResolvedIdentity, SwapManager,
    SwapSettings,
};

fn manager() -> SwapManager {
    let loader: swap::LlmLoader =
        Arc::new(|_, _| Ok(Arc::new(StubLlm::default()) as Arc<dyn LlmPipeline>));
    SwapManager::with_identity(
        SwapSettings {
            llm_ttl: Duration::from_secs(3600),
            llm_max_loaded: 4,
            max_ttl: Duration::from_secs(3600),
            pinned: HashSet::new(),
            max_resident_bytes: None,
            prefix_layout_diagnostics: false,
            estimator: None,
        },
        loader,
        swap::stub_identity_resolver(),
    )
}

fn identity(slug: &str) -> ResolvedIdentity {
    swap::stub_identity_resolver()(slug, None).expect("verified identity")
}

fn layout(prefix_tokens: u32, layers: u32, kv_dim: u32, quant: KvQuant) -> PrefixLayout {
    PrefixLayout {
        prefix_tokens,
        layers,
        kv_dim,
        quant,
    }
}

#[test]
fn identical_identity_and_layout_reuses_the_cached_prefix() {
    let mgr = manager();
    let id = identity("llm:alpha.gguf");
    let shape = layout(512, 32, 4096, KvQuant::Q8_0);
    let pipe: Arc<dyn LlmPipeline> = Arc::new(StubLlm::default());
    mgr.seed_with_prefix(&id, shape, Arc::clone(&pipe));

    let first = mgr
        .reuse_prefix(&id, shape)
        .expect("matching layout reuses")
        .expect("resident prefix");
    assert!(Arc::ptr_eq(&first, &pipe));
    let second = mgr
        .reuse_prefix(&id, shape)
        .expect("second reuse")
        .expect("resident prefix");
    assert!(Arc::ptr_eq(&second, &pipe));
    assert_eq!(mgr.residency().len(), 1);

    let diagnostics = mgr.prefix_layout_diagnostics();
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(
        diagnostics[0],
        PrefixDiagnostic {
            key: id.key.clone(),
            slug: id.slug.clone(),
            prefix_tokens: 512,
            layers: 32,
            kv_dim: 4096,
            quant: KvQuant::Q8_0,
            bytes_per_token: kv_cache_bytes_per_token(4096, 32, KvQuant::Q8_0),
        }
    );
}

#[test]
fn different_identity_never_reuses_the_cached_prefix() {
    let mgr = manager();
    let alpha = identity("llm:alpha.gguf");
    let beta = identity("llm:beta.gguf");
    assert_ne!(alpha.key, beta.key);
    let shape = layout(512, 32, 4096, KvQuant::Q8_0);
    mgr.seed_with_prefix(&alpha, shape, Arc::new(StubLlm::default()));

    assert!(
        mgr.reuse_prefix(&beta, shape)
            .expect("a miss is not a mismatch")
            .is_none(),
        "a different identity must never reuse this prefix"
    );
    let residents = mgr.residency();
    assert_eq!(residents.len(), 1);
    assert_eq!(residents[0].slug, alpha.slug);
    assert_eq!(mgr.prefix_layout_diagnostics()[0].key, alpha.key);

    // The right identity still reuses after the rejected one.
    assert!(
        mgr.reuse_prefix(&alpha, shape)
            .expect("matching layout reuses")
            .is_some()
    );
}

#[test]
fn mismatched_layout_is_rejected_with_a_named_diagnostic() {
    let mgr = manager();
    let id = identity("llm:alpha.gguf");
    let shape = layout(256, 16, 2048, KvQuant::F16);
    let pipe: Arc<dyn LlmPipeline> = Arc::new(StubLlm::default());
    mgr.seed_with_prefix(&id, shape, Arc::clone(&pipe));

    let rejected = [
        layout(257, 16, 2048, KvQuant::F16),
        layout(256, 17, 2048, KvQuant::F16),
        layout(256, 16, 4096, KvQuant::F16),
        layout(256, 16, 2048, KvQuant::Q8_0),
    ];
    for requested in rejected {
        let Err(err) = mgr.reuse_prefix(&id, requested) else {
            panic!("a different K/V layout must not reuse the resident prefix");
        };
        assert_eq!(
            err,
            PrefixLayoutMismatch {
                key: id.key.clone(),
                requested,
                resident: shape,
            }
        );
        assert!(err.to_string().contains("layout mismatch"), "{err}");
    }

    // Rejection leaves the resident and its layout untouched.
    let reused = mgr
        .reuse_prefix(&id, shape)
        .expect("resident unchanged")
        .expect("prefix");
    assert!(Arc::ptr_eq(&reused, &pipe));
    assert_eq!(mgr.prefix_layout_diagnostics()[0].prefix_tokens, 256);
}

#[test]
fn diagnostics_report_verified_identity_and_layout_fields() {
    let mgr = manager();
    let alpha = identity("llm:alpha.gguf");
    let beta = identity("llm:beta.gguf");
    let plain = identity("llm:plain.gguf");
    let shape_a = layout(128, 12, 1024, KvQuant::F16);
    let shape_b = layout(64, 24, 2048, KvQuant::Q8_0);
    mgr.seed_with_prefix(&beta, shape_b, Arc::new(StubLlm::default()));
    mgr.seed_with_prefix(&alpha, shape_a, Arc::new(StubLlm::default()));
    // A non-prefix seed keeps working and stays out of prefix diagnostics.
    mgr.seed(&plain, Arc::new(StubLlm::default()));

    let diagnostics = mgr.prefix_layout_diagnostics();
    assert_eq!(diagnostics.len(), 2);
    assert!(diagnostics[0].key < diagnostics[1].key, "sorted by key");
    let find = |key: &str| {
        diagnostics
            .iter()
            .find(|diag| diag.key == key)
            .expect("diagnostic for seeded identity")
    };
    let diag_a = find(&alpha.key);
    assert_eq!(diag_a.slug, alpha.slug);
    assert_eq!(diag_a.prefix_tokens, 128);
    assert_eq!(diag_a.layers, 12);
    assert_eq!(diag_a.kv_dim, 1024);
    assert_eq!(diag_a.quant, KvQuant::F16);
    assert_eq!(
        diag_a.bytes_per_token,
        kv_cache_bytes_per_token(1024, 12, KvQuant::F16)
    );

    let diag_b = find(&beta.key);
    assert_eq!(diag_b.slug, beta.slug);
    assert_eq!(diag_b.prefix_tokens, 64);
    assert_eq!(diag_b.layers, 24);
    assert_eq!(diag_b.kv_dim, 2048);
    assert_eq!(diag_b.quant, KvQuant::Q8_0);
    assert_eq!(
        diag_b.bytes_per_token,
        kv_cache_bytes_per_token(2048, 24, KvQuant::Q8_0)
    );

    assert_eq!(mgr.residency().len(), 3, "plain callers unaffected");
    assert!(
        mgr.reuse_prefix(&plain, shape_a)
            .expect("no declared prefix is a miss")
            .is_none()
    );
}

#[tokio::test]
async fn resolved_identity_admission_reuses_only_the_exact_layout() {
    let mgr = manager();
    let id = mgr
        .resolve("llm:alpha.gguf", None)
        .await
        .expect("verified identity");
    let shape = layout(512, 32, 4096, KvQuant::Q8_0);
    let pipe: Arc<dyn LlmPipeline> = Arc::new(StubLlm::default());
    mgr.seed_with_prefix(&id, shape, Arc::clone(&pipe));

    let hit = mgr
        .reuse_prefix(&id, shape)
        .expect("exact layout reuses")
        .expect("resident prefix");
    assert!(Arc::ptr_eq(&hit, &pipe));

    let mismatch = layout(512, 32, 4096, KvQuant::F16);
    let Err(err) = mgr.reuse_prefix(&id, mismatch) else {
        panic!("quant mismatch must be rejected by name");
    };
    assert_eq!(err.key, id.key);
    assert_eq!(err.requested, mismatch);
    assert_eq!(err.resident, shape);
}

#[tokio::test]
async fn resolved_identity_miss_never_falls_back_to_a_bare_slug() {
    let mgr = manager();
    let id = mgr
        .resolve("llm:alpha.gguf", None)
        .await
        .expect("verified identity");
    let shape = layout(128, 8, 1024, KvQuant::F16);
    let seeded: Arc<dyn LlmPipeline> = Arc::new(StubLlm::default());
    mgr.seed_with_prefix(&id, shape, Arc::clone(&seeded));

    let other = mgr
        .resolve("llm:beta.gguf", None)
        .await
        .expect("verified identity");
    assert!(
        mgr.reuse_prefix(&other, shape)
            .expect("miss is not a mismatch")
            .is_none()
    );
    let admitted = mgr
        .get("llm:beta.gguf", None, KeepAlive::Default)
        .await
        .expect("ordinary admission");
    assert!(!Arc::ptr_eq(&admitted, &seeded));
    assert_eq!(mgr.prefix_layout_diagnostics()[0].key, id.key);
}
