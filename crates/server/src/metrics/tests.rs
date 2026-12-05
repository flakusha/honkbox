use super::*;

#[test]
fn slots_map_known_and_unknown() {
    assert_eq!(route_label("/v1/chat"), "/v1/chat");
    assert_eq!(route_label("/nope/xyz"), "other");
    assert_eq!(route_slot("other"), ROUTES.len());
    assert_eq!(code_slot(429), 4);
    assert_eq!(code_slot(418), CODES.len());
}

/// Numeric tail of the first exposition line with the given prefix.
fn series_value(body: &str, prefix: &str) -> u64 {
    body.lines()
        .find(|line| line.starts_with(prefix))
        .unwrap_or_else(|| panic!("missing series line: {prefix}"))
        .rsplit(' ')
        .next()
        .expect("series line has a value")
        .parse()
        .expect("series value parses as u64")
}

#[test]
fn exposition_counts_requests_and_buckets() {
    // Parallel unit tests share the process-wide statics: assert >=, not ==.
    record_request("/v1/models", 200, Duration::from_millis(12));
    record_request("/v1/chat/stream", 200, Duration::from_nanos(5_000_000));
    let body = exposition();

    assert!(body.contains("# TYPE honkbox_requests_total counter"));
    let models_line = "honkbox_requests_total{route=\"/v1/models\",code=\"200\"}";
    assert!(series_value(&body, models_line) >= 1);
    let stream_line = "honkbox_requests_total{route=\"/v1/chat/stream\",code=\"200\"}";
    assert!(series_value(&body, stream_line) >= 1);
    // 12ms lands in le=0.025 (and above); 5ms exactly on the le=0.005 edge.
    let le25 = "honkbox_request_duration_seconds_bucket{le=\"0.025\"}";
    assert!(series_value(&body, le25) >= 1);
    let le005 = "honkbox_request_duration_seconds_bucket{le=\"0.005\"}";
    assert!(series_value(&body, le005) >= 1);
    assert!(body.contains("# TYPE honkbox_request_duration_seconds histogram"));
    assert!(body.contains("honkbox_request_duration_seconds_bucket{le=\"+Inf\"}"));
    // Family presence only: the cumulative sum crosses 1s when other
    // tests in this binary recorded routed requests first (serial -j1),
    // so a value-shape assert here would be ordering-dependent.
    assert!(body.contains("honkbox_request_duration_seconds_sum "));
    assert!(series_value(&body, "honkbox_request_duration_seconds_count") >= 2);

    assert!(body.contains("# TYPE honkbox_gpu_slot_busy_rejections_total counter"));
    note_gpu_slot_busy(BusyReason::NoWait);
    assert!(
        series_value(
            &exposition(),
            "honkbox_gpu_slot_busy_rejections_total{reason=\"no_wait\"}"
        ) >= 1
    );
}

/// The closed job-kind vocabulary the exposition must render (kept
/// local: `metrics` must not depend on `jobs_registry`).
const EXPECTED_JOB_KINDS: [&str; 13] = [
    "chat",
    "embeddings",
    "images",
    "transcribe",
    "synthesize",
    "translations",
    "image_ops",
    "blender",
    "openscad",
    "ocr",
    "comfy_workflow",
    "command",
    "video",
];

#[test]
fn jobs_total_renders_bounded_grid() {
    note_job_started("blender");
    note_job_started("not_a_job_kind");
    let body = exposition();

    assert!(body.contains("# TYPE honkbox_jobs_total counter"));
    // Counters are process-global: assert >=, never ==.
    assert!(series_value(&body, "honkbox_jobs_total{kind=\"blender\"}") >= 1);
    // The full bounded grid renders (unpopulated kinds expose their `0`).
    for kind in EXPECTED_JOB_KINDS {
        let prefix = format!("honkbox_jobs_total{{kind=\"{kind}\"}}");
        assert!(body.contains(&prefix), "missing job series: {prefix}");
    }
    // An unknown label adds no series.
    assert!(!body.contains("not_a_job_kind"));
    let series = body
        .lines()
        .filter(|line| line.starts_with("honkbox_jobs_total{"))
        .count();
    assert_eq!(series, EXPECTED_JOB_KINDS.len());
}

#[test]
fn build_info_is_present() {
    let body = exposition();
    assert!(body.starts_with("# HELP honkbox_build_info"));
    assert!(body.contains("# TYPE honkbox_build_info gauge"));
    assert!(body.contains("honkbox_build_info{version=\""));
    assert!(body.ends_with('\n'));
}

#[test]
fn kind_slots_match_model_kind_order() {
    assert_eq!(kind_slot(ModelKind::Llm), 0);
    assert_eq!(kind_slot(ModelKind::Tts), 7);
    // Legacy slots never shift: new kinds append after `ocr`.
    assert_eq!(kind_slot(ModelKind::Ocr), 8);
    let new_kinds = [
        (ModelKind::TextEncoder, "text-encoder"),
        (ModelKind::Tae, "tae"),
        (ModelKind::VisionProjector, "vision-projector"),
        (ModelKind::SpeculativeDecoder, "speculative-decoder"),
        (ModelKind::Upscaler, "upscaler"),
        (ModelKind::ControlLora, "control-lora"),
        (ModelKind::IpAdapter, "ip-adapter"),
        (ModelKind::Unknown, "unknown"),
    ];
    for (offset, (kind, label)) in new_kinds.into_iter().enumerate() {
        let slot = 9 + offset;
        assert_eq!(kind_slot(kind), slot);
        assert_eq!(KIND_LABELS[slot], label);
    }
    assert_eq!(kind_slot(ModelKind::Unknown), KIND_SLOTS - 1);
    assert_eq!(load_reason_slot(LoadReason::Manual), LOAD_REASONS.len() - 1);
    assert_eq!(
        unload_reason_slot(UnloadReason::Evict),
        UNLOAD_REASONS.len() - 1
    );
}

/// The kind-labeled families render a full bounded grid (17 kinds x
/// reasons), so unpopulated kinds still expose their `0` series.
#[test]
fn kind_labeled_families_render_bounded_grids() {
    note_model_load(ModelKind::Llm, LoadReason::Request);
    note_model_load(ModelKind::Tts, LoadReason::Preload);
    note_model_unload(ModelKind::Llm, UnloadReason::Ttl);
    note_model_unload(ModelKind::Sd, UnloadReason::Evict);
    note_swap_eviction(ModelKind::Llm);
    note_cache_hit(ModelKind::Llm);
    note_cache_miss(ModelKind::Llm);
    note_model_load_duration(ModelKind::Llm, Duration::from_millis(25));
    let body = exposition();

    assert!(body.contains("# TYPE honkbox_model_loads_total counter"));
    assert!(
        series_value(
            &body,
            "honkbox_model_loads_total{kind=\"llm\",reason=\"request\"}"
        ) >= 1
    );
    assert!(
        series_value(
            &body,
            "honkbox_model_loads_total{kind=\"tts\",reason=\"preload\"}"
        ) >= 1
    );
    // Unpopulated slots still render (bounded pre-declared grid).
    assert!(body.contains("honkbox_model_loads_total{kind=\"vae\",reason=\"manual\"} 0"));

    assert!(body.contains("# TYPE honkbox_model_unloads_total counter"));
    assert!(
        series_value(
            &body,
            "honkbox_model_unloads_total{kind=\"llm\",reason=\"ttl\"}"
        ) >= 1
    );
    assert!(
        series_value(
            &body,
            "honkbox_model_unloads_total{kind=\"sd\",reason=\"evict\"}"
        ) >= 1
    );

    assert!(body.contains("# TYPE honkbox_swap_evictions_total counter"));
    assert!(series_value(&body, "honkbox_swap_evictions_total{kind=\"llm\"}") >= 1);
    assert!(body.contains("honkbox_swap_evictions_total{kind=\"stt\"} 0"));

    assert!(body.contains("# TYPE honkbox_cache_hits_total counter"));
    assert!(series_value(&body, "honkbox_cache_hits_total{kind=\"llm\"}") >= 1);
    assert!(body.contains("honkbox_cache_hits_total{kind=\"stt\"} 0"));
    assert!(body.contains("# TYPE honkbox_cache_misses_total counter"));
    assert!(series_value(&body, "honkbox_cache_misses_total{kind=\"llm\"}") >= 1);

    assert!(body.contains("# TYPE honkbox_model_load_duration_seconds histogram"));
    // 25ms lands in le=0.025 (and above), llm row only.
    let le25 = "honkbox_model_load_duration_seconds_bucket{kind=\"llm\",le=\"0.025\"}";
    assert!(series_value(&body, le25) >= 1);
    assert!(body.contains("honkbox_model_load_duration_seconds_bucket{kind=\"sd\",le=\"+Inf\"} 0"));
    assert!(body.contains("honkbox_model_load_duration_seconds_count{kind=\"llm\"}"));
    assert!(body.contains("honkbox_model_load_duration_seconds_sum{kind=\"llm\"} 0."));
}

/// Ledger gauges report committed (estimates) vs configured capacity with
/// bounded `kind`/`reason` labels only; an unmanaged budget renders no
/// `capacity` series instead of a fabricated zero.
#[test]
fn ledger_resource_gauges_report_committed_vs_capacity() {
    use honkbox_residency::{Demand, Ledger, LedgerConfig, ResourceKind};
    let mut config = LedgerConfig::new();
    config.capacities.vram_bytes = 10_000;
    config.capacities.cpu_threads = 8;
    config.kind_mut(ResourceKind::Sd).demand = Demand {
        gpu_slots: 1,
        vram_bytes: 4_000,
        ram_bytes: 0,
        cpu_threads: 2,
    };
    let ledger = Ledger::with_config(config);
    let lease = ledger.try_acquire(ResourceKind::Sd).expect("sd lease");

    let mut out = String::new();
    push_ledger_resources(&mut out, &ledger.resource_snapshot());
    assert!(out.contains("# TYPE honkbox_ledger_vram_bytes gauge"));
    assert!(out.contains("# TYPE honkbox_ledger_gpu_slots gauge"));
    assert!(out.contains("# TYPE honkbox_ledger_ram_bytes gauge"));
    assert!(out.contains("# TYPE honkbox_ledger_cpu_threads gauge"));
    // Committed: aggregate + the per-kind row that holds the lease.
    assert_eq!(
        series_value(
            &out,
            "honkbox_ledger_vram_bytes{kind=\"all\",reason=\"committed\"}"
        ),
        4_000
    );
    assert_eq!(
        series_value(
            &out,
            "honkbox_ledger_vram_bytes{kind=\"sd\",reason=\"committed\"}"
        ),
        4_000
    );
    assert_eq!(
        series_value(
            &out,
            "honkbox_ledger_vram_bytes{kind=\"llm\",reason=\"committed\"}"
        ),
        0
    );
    assert_eq!(
        series_value(
            &out,
            "honkbox_ledger_cpu_threads{kind=\"sd\",reason=\"committed\"}"
        ),
        2
    );
    assert_eq!(
        series_value(
            &out,
            "honkbox_ledger_gpu_slots{kind=\"all\",reason=\"committed\"}"
        ),
        1
    );
    // Configured pressure: managed budgets render their capacity.
    assert_eq!(
        series_value(
            &out,
            "honkbox_ledger_vram_bytes{kind=\"all\",reason=\"capacity\"}"
        ),
        10_000
    );
    assert_eq!(
        series_value(
            &out,
            "honkbox_ledger_cpu_threads{kind=\"all\",reason=\"capacity\"}"
        ),
        8
    );
    // Unmanaged RAM: no capacity series at all (never a zero budget).
    assert!(!out.contains("honkbox_ledger_ram_bytes{kind=\"all\",reason=\"capacity\"}"));
    assert!(out.contains("NOT a device measurement"));
    // Bounded labels: 10 kinds + `all` committed, plus one capacity
    // series per managed budget; only `kind`/`reason` labels appear.
    for (family, expected) in [
        ("honkbox_ledger_gpu_slots{", 12),
        ("honkbox_ledger_vram_bytes{", 12),
        ("honkbox_ledger_ram_bytes{", 11),
        ("honkbox_ledger_cpu_threads{", 12),
    ] {
        let lines: Vec<&str> = out
            .lines()
            .filter(|line| line.starts_with(family))
            .collect();
        assert_eq!(lines.len(), expected, "{family} series count");
        assert!(
            lines
                .iter()
                .all(|line| line.contains("kind=") && line.contains("reason="))
        );
    }
    assert!(out.contains("honkbox_ledger_gpu_slots{kind=\"all\",reason=\"capacity\"} 1"));

    lease.release();
    let mut idle = String::new();
    push_ledger_resources(&mut idle, &ledger.resource_snapshot());
    assert_eq!(
        series_value(
            &idle,
            "honkbox_ledger_vram_bytes{kind=\"all\",reason=\"committed\"}"
        ),
        0
    );
    // The served exposition carries the families too.
    let body = exposition();
    assert!(body.contains("# TYPE honkbox_ledger_cpu_threads gauge"));
}
