use super::*;

/// The cache policy keys the knobs by slug; an undeclared slug keeps the
/// backend defaults, and the loader's options follow the knobs plus the
/// global VRAM ceiling.
#[test]
fn cache_policy_keys_the_knobs_by_slug() {
    let mut knobs = BTreeMap::new();
    knobs.insert(
        "llm:a.gguf".to_owned(),
        CacheConfig {
            n_ctx: Some(4096),
            kv_quant: Some(KvQuantConfig::Q8_0),
            offload: Some(false),
            n_gpu_layers: None,
        },
    );
    let policy = CachePolicy::new(knobs, Some(8_000_000_000));
    let declared = policy.for_slug("llm:a.gguf");
    assert_eq!(declared.n_ctx, Some(4096));
    assert_eq!(declared.kv_quant, Some(KvQuantConfig::Q8_0));
    assert_eq!(declared.offload, Some(false));
    // An undeclared slug keeps the defaults.
    assert_eq!(policy.for_slug("llm:other.gguf"), CacheConfig::default());

    let opts = llm_options(
        declared,
        policy.vram_budget_bytes,
        policy.moe,
        None,
        None,
        false,
    );
    assert_eq!(opts.n_ctx, 4096);
    assert_eq!(opts.kv_quant, KvQuant::Q8_0);
    assert!(!opts.offload_kqv);
    assert_eq!(opts.vram_budget_bytes, Some(8_000_000_000));
    // The MoE knobs ride the policy (unconfigured here = upstream defaults).
    assert_eq!(
        opts.moe_cache,
        honkbox_llm_worker::MoeCacheSettings::default()
    );

    // No knobs declared -> the backend defaults, with the ceiling.
    let opts = llm_options(
        CacheConfig::default(),
        Some(42),
        honkbox_llm_worker::MoeCacheSettings {
            bytes: Some(1 << 20),
            cpu_share: Some(0.5),
        },
        None,
        None,
        false,
    );
    assert_eq!(opts.n_ctx, LlmOptions::default().n_ctx);
    assert_eq!(opts.kv_quant, KvQuant::F16);
    assert!(opts.offload_kqv);
    assert_eq!(opts.vram_budget_bytes, Some(42));
    // The `[llm] kv_cache_quant` global default applies when the slug
    // declares no per-slug type, and the per-slug knob wins over it.
    let opts = llm_options(
        CacheConfig::default(),
        None,
        honkbox_llm_worker::MoeCacheSettings::default(),
        Some(KvQuantConfig::Q4_0),
        None,
        false,
    );
    assert_eq!(opts.kv_quant, KvQuant::Q4_0);
    let opts = llm_options(
        CacheConfig {
            kv_quant: Some(KvQuantConfig::Bf16),
            ..CacheConfig::default()
        },
        None,
        honkbox_llm_worker::MoeCacheSettings::default(),
        Some(KvQuantConfig::Q4_0),
        None,
        false,
    );
    assert_eq!(opts.kv_quant, KvQuant::Bf16);
}

/// The catalog resolves a request (an alias or the slug) to the knobs
/// keyed by the registry slug.
#[test]
fn cache_policy_resolves_a_request_to_its_slug() {
    let mut knobs = BTreeMap::new();
    knobs.insert(
        "llm:a.gguf".to_owned(),
        CacheConfig {
            n_ctx: Some(4096),
            ..CacheConfig::default()
        },
    );
    let policy = CachePolicy::new(knobs, None);
    let catalog = ModelCatalog {
        object: "list".to_owned(),
        data: vec![ModelCatalogEntry {
            provenance: None,
            aliases: Vec::new(),
            id: "alpha".to_owned(),
            slug: "llm:a.gguf".to_owned(),
            kind: ModelKind::Llm,
            owned_by: "local".to_owned(),
            context_length: None,
            max_output: None,
            thinking: false,
            tool_calling: false,
            modalities: vec!["text".to_owned()],
            modality: honkbox_api_types::ModelModalities::empty(),
            capabilities: honkbox_api_types::ModelCapabilities::for_kind(ModelKind::Llm),
            category: "root".to_owned(),
            path: "/models/a.gguf".to_owned(),
            bytes: 1,
            metadata: None,
            components: Vec::new(),
        }],
    };
    assert_eq!(policy.for_request(&catalog, "alpha").n_ctx, Some(4096));
    assert_eq!(policy.for_request(&catalog, "llm:a.gguf").n_ctx, Some(4096));
    // An unrequested model gets the defaults.
    assert_eq!(
        policy.for_request(&catalog, "other"),
        CacheConfig::default()
    );
}

/// Pin the settings plumbing: clone + equality on the tunables the
/// config layer feeds in (real behavior lives in the integration tests).
#[test]
fn settings_clone_roundtrip() {
    let settings = SwapSettings {
        llm_ttl: Duration::from_secs(600),
        llm_max_loaded: 1,
        max_ttl: Duration::from_hours(24),
        pinned: HashSet::from(["llm:pin.gguf".to_owned()]),
        max_resident_bytes: None,
        prefix_layout_diagnostics: false,
        estimator: None,
    };
    let cloned = settings.clone();
    assert_eq!(cloned.llm_ttl, settings.llm_ttl);
    assert_eq!(cloned.llm_max_loaded, settings.llm_max_loaded);
    assert_eq!(cloned.max_ttl, settings.max_ttl);
    assert_eq!(cloned.pinned, settings.pinned);
}

fn keep_alive_manager() -> SwapManager {
    let settings = SwapSettings {
        llm_ttl: Duration::from_secs(10),
        llm_max_loaded: 2,
        max_ttl: Duration::from_secs(60),
        pinned: HashSet::new(),
        max_resident_bytes: None,
        prefix_layout_diagnostics: false,
        estimator: None,
    };
    let loader: LlmLoader = Arc::new(|_, _| {
        Ok(Arc::new(honkbox_llm_worker::StubLlm::default()) as Arc<dyn LlmPipeline>)
    });
    SwapManager::new(settings, loader)
}

#[test]
fn keep_alive_extends_clamps_and_pins() {
    let manager = keep_alive_manager();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let slug = "llm:keep.gguf";

    runtime
        .block_on(manager.get(slug, None, KeepAlive::Seconds(30)))
        .expect("load");
    let resident = manager.residency().pop().expect("resident");
    assert!(
        matches!(resident.ttl_secs, Some(29 | 30)),
        "ttl_secs={:?}",
        resident.ttl_secs
    );
    assert_eq!(resident.requested_keep_alive.as_deref(), Some("30"));

    runtime
        .block_on(manager.get(slug, None, KeepAlive::Seconds(100)))
        .expect("extend");
    let resident = manager.residency().pop().expect("resident");
    assert!(
        matches!(resident.ttl_secs, Some(59 | 60)),
        "ttl_secs={:?}",
        resident.ttl_secs
    );
    assert_eq!(resident.requested_keep_alive.as_deref(), Some("100"));

    runtime
        .block_on(manager.get(slug, None, KeepAlive::Pin))
        .expect("pin");
    let resident = manager.residency().pop().expect("resident");
    assert!(resident.pinned);
    assert_eq!(resident.expires_at, None);
    assert_eq!(resident.ttl_secs, None);
    assert_eq!(resident.requested_keep_alive.as_deref(), Some("null"));

    // A pinned entry ignores TTL advice, including unload.
    runtime
        .block_on(manager.get(slug, None, KeepAlive::Unload))
        .expect("pinned unload is ignored");
    assert_eq!(manager.residency().len(), 1);
}

#[test]
fn trim_lru_keeps_session_pin_on_identity_key() {
    let pipe: Arc<dyn LlmPipeline> = Arc::new(honkbox_llm_worker::StubLlm::default());
    let mut entries = HashMap::new();
    let entry = |slug: &str, last_use: Instant, request_pin: bool| Entry {
        pipe: Arc::clone(&pipe),
        last_use,
        ttl: Duration::from_secs(60),
        loaded_at: 0,
        requested_keep_alive: Some("null".to_owned()),
        request_pin,
        slug: slug.to_owned(),
        prefix: None,
        bytes: ResidentBytes::unknown(),
        last_eviction: None,
    };
    #[allow(clippy::unchecked_time_subtraction)] // fixture: now - 1s cannot underflow
    entries.insert(
        "identity:pin".to_owned(),
        entry(
            "llm:pin.gguf",
            Instant::now() - Duration::from_secs(1),
            true,
        ),
    );
    entries.insert(
        "identity:other".to_owned(),
        entry("llm:other.gguf", Instant::now(), false),
    );

    let manager = keep_alive_manager();
    manager.trim_lru(&mut entries, 1);

    assert!(
        entries.contains_key("identity:pin"),
        "session pin outranks capacity"
    );
    assert!(
        !entries.contains_key("identity:other"),
        "LRU victim was evicted"
    );
}

#[test]
fn keep_alive_zero_evicts_but_keeps_in_flight_pipe() {
    let manager = keep_alive_manager();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let slug = "llm:unload.gguf";
    let pipe = runtime
        .block_on(manager.get(slug, None, KeepAlive::Seconds(30)))
        .expect("load");
    runtime
        .block_on(manager.get(slug, None, KeepAlive::Unload))
        .expect("unload");
    assert_eq!(manager.residency().len(), 0);
    assert_eq!(Arc::strong_count(&pipe), 1, "caller still owns the pipe");
}
