use super::*;

#[test]
fn slots_map_known_and_unknown() {
    assert_eq!(route_label("/v1/chat"), "/v1/chat");
    assert_eq!(route_label("/nope/xyz"), "other");
    assert_eq!(route_slot("other"), ROUTES.len());
    assert_eq!(code_slot(401), 2);
    assert_eq!(code_slot(429), 8);
    assert_eq!(code_slot(418), CODES.len());
}

/// The job-content mount is a template route: the ULID and the file name
/// must never reach a label, and a nested name is not a content hit.
#[test]
fn route_label_templates_job_content_paths() {
    assert_eq!(
        route_label("/v1/jobs/01JABCDEFGHJKMNPQRSTVWXYZ00/content/a.png"),
        "/v1/jobs/{id}/content/{name}"
    );
    assert_eq!(route_label("/v1/jobs/01J/content/a/b.png"), "other");
}

/// The catalog detail mount captures slashed HF `owner/name` ids; the whole
/// tail must label to the mount wildcard template, never `"other"` and
/// never the single-segment `{id}` template.
#[test]
fn route_label_templates_slashed_catalog_ids() {
    assert_eq!(
        route_label("/v1/model-catalog/hf/hf-internal-testing/tiny-random-gpt2"),
        "/v1/model-catalog/{source}/{**id}"
    );
    assert_eq!(
        route_label("/v1/model-catalog/hf/gpt2"),
        "/v1/model-catalog/{source}/{**id}"
    );
}

/// `/v1/docs` is the browse index and its tail wildcard serves nested
/// markdown paths: both keep their own label, never `"other"`.
#[test]
fn route_label_templates_docs_paths() {
    assert_eq!(route_label("/v1/docs"), "/v1/docs");
    assert_eq!(
        route_label("/v1/docs/guide/configuration.md"),
        "/v1/docs/{**path}"
    );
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
    let _guard = METRICS_GRID_LOCK.blocking_lock();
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
const EXPECTED_JOB_KINDS: [&str; 14] = [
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
    "location_panorama",
];

#[test]
fn jobs_total_renders_bounded_grid() {
    let _guard = METRICS_GRID_LOCK.blocking_lock();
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
    let _guard = METRICS_GRID_LOCK.blocking_lock();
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
    let _guard = METRICS_GRID_LOCK.blocking_lock();
    note_model_load(ModelKind::Llm, LoadReason::Request);
    note_model_load(ModelKind::Tts, LoadReason::Preload);
    note_model_unload(ModelKind::Llm, UnloadReason::Ttl);
    note_model_unload(ModelKind::Sd, UnloadReason::Evict);
    note_swap_eviction(ModelKind::Llm, honkbox_api_types::EvictionReason::Lru);
    note_prefix_layout(PrefixOutcome::Hit);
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
    assert!(
        series_value(
            &body,
            "honkbox_swap_evictions_total{kind=\"llm\",reason=\"lru\"}"
        ) >= 1
    );
    // Unpopulated slots still render the full bounded grid (17 x 6).
    assert!(body.contains("honkbox_swap_evictions_total{kind=\"stt\",reason=\"lru\"} 0"));

    assert!(body.contains("# TYPE honkbox_prefix_layout_total counter"));
    assert!(series_value(&body, "honkbox_prefix_layout_total{outcome=\"hit\"}") >= 1);
    assert!(body.contains("honkbox_prefix_layout_total{outcome=\"excluded_attached\"} 0"));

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
    let _guard = METRICS_GRID_LOCK.blocking_lock();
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

/// The exact `# TYPE` family set served by `GET /metrics`: the server
/// exporters, the downloads fragment and the residency ledger fragment.
const EXPECTED_FAMILIES: [&str; 30] = [
    "honkbox_audio_admission_wait_seconds",
    "honkbox_build_info",
    "honkbox_cache_hits_total",
    "honkbox_cache_misses_total",
    "honkbox_download_bytes_total",
    "honkbox_download_failures_total",
    "honkbox_gc_entries_total",
    "honkbox_gc_reclaimed_bytes_total",
    "honkbox_gpu_slot_busy_rejections_total",
    "honkbox_jobs_total",
    "honkbox_ledger_admissions_total",
    "honkbox_ledger_cpu_threads",
    "honkbox_ledger_gpu_slots",
    "honkbox_ledger_lease_hold_seconds",
    "honkbox_ledger_oom_near_misses_total",
    "honkbox_ledger_queue_depth",
    "honkbox_ledger_queue_evictions_total",
    "honkbox_ledger_queue_wait_seconds",
    "honkbox_ledger_ram_bytes",
    "honkbox_ledger_rejections_total",
    "honkbox_ledger_running",
    "honkbox_ledger_vram_bytes",
    "honkbox_managed_disk_cache_total",
    "honkbox_model_load_duration_seconds",
    "honkbox_model_loads_total",
    "honkbox_model_unloads_total",
    "honkbox_request_duration_seconds",
    "honkbox_prefix_layout_total",
    "honkbox_requests_total",
    "honkbox_swap_evictions_total",
];

/// Independent copy of the closed route vocabulary: drift in `ROUTES` must
/// fail this golden, not silently update it.
const EXPECTED_ROUTES: [&str; 101] = [
    "/health",
    "/api/version",
    "/v1/openapi.json",
    "/v1/models",
    "/v1/models/refresh",
    "/v1/models/import",
    "/v1/models/{slug}/unload",
    "/v1/shared-library/export",
    "/v1/memory",
    "/v1/chat",
    "/v1/chat/stream",
    "/v1/chat/completions",
    "/v1/transcribe",
    "/v1/synthesize",
    "/running",
    "/api/models/unload",
    "/api/models/unload/{model}",
    "/metrics",
    "/v1/apps",
    "/v1/apps/{id}",
    "/v1/apps/{id}/start",
    "/v1/apps/{id}/stop",
    "/comfyui/status",
    "/comfyui/queue",
    "/comfyui/history/{id}",
    "/comfyui/view",
    "/v1/presets",
    "/v1/presets/{id}",
    "/v1/status/warnings",
    "/v1/jobs/blender",
    "/v1/capabilities",
    "/v1/catalog",
    "/v1/external-tools",
    "/v1/external-tools/{id}",
    "/v1/external-tools/reload",
    "/v1/downloads",
    "/v1/downloads/{id}",
    "/v1/downloads/verify",
    "/v1/artifacts",
    "/v1/artifacts/{id}/bytes",
    "/v1/queue",
    "/v1/jobs/{id}/bundle.zip",
    "/v1/jobs/{id}/content/{name}",
    "/v1/jobs/{id}/replay",
    "/v1/jobs/records",
    "/v1/jobs/records/{id}",
    // models_runtime
    "/v1/models/fit",
    "/v1/models/{slug}",
    "/v1/models/{slug}/fit",
    "/v1/catalog/provenance/refresh",
    "/v1/model-catalog/search",
    "/v1/model-catalog/{source}/{**id}",
    "/v1/mesh/reroute",
    "/mesh/v1/models",
    // generation
    "/v1/rerank",
    "/v1/rerank/",
    "/v1/embeddings",
    "/v1/tokenize",
    "/v1/rag/ingest",
    "/v1/rag/query",
    "/v1/rag/eval",
    "/v1/rag/indexes/{id}",
    "/v1/image-ops",
    "/v1/images/caption",
    "/v1/commands",
    "/v1/commands/plan",
    "/v1/images/generations",
    "/v1/jobs/comfyui",
    "/v1/jobs/openscad",
    "/v1/jobs/video-frames",
    "/v1/scene-specs/plan",
    "/v1/texture-postprocess",
    "/v1/shader-validate",
    "/v1/recognize",
    // specials
    "/v1/jobs",
    "/v1/jobs/{id}",
    "/v1/jobs/{id}/cancel",
    "/v1/events",
    "/v1/chat/websocket",
    "/v1/systemone",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/audio/diarize",
    "/v1/images/edits",
    // tools_audio
    "/v1/fizgig/train",
    "/v1/fizgig/jobs/{id}",
    "/v1/fizgig/jobs/{id}/cancel",
    "/v1/asset-packs/fetch",
    "/v1/audio/speech",
    "/v1/audio/voices",
    "/v1/jobs/location-panorama",
    "/v1/ocr/ingest",
    // blocks
    "/v1/blocks",
    "/v1/scenarios",
    "/v1/blocks/{id}",
    "/v1/blocks/{id}/{version}",
    "/v1/scenarios/{id}/{version}",
    // health_downloads
    "/v1/content-urls",
    // apps_ui
    "/comfyui/start",
    // docs
    "/v1/docs",
    "/v1/docs/{**path}",
];
const EXPECTED_CODES: [&str; 11] = [
    "200", "400", "401", "403", "404", "409", "413", "415", "429", "500", "503",
];

const EXPECTED_MODEL_KINDS: [&str; 17] = [
    "llm",
    "sd",
    "controlnet",
    "lora",
    "embedding",
    "vae",
    "stt",
    "tts",
    "ocr",
    "text-encoder",
    "tae",
    "vision-projector",
    "speculative-decoder",
    "upscaler",
    "control-lora",
    "ip-adapter",
    "unknown",
];

const EXPECTED_LEDGER_KINDS: [&str; 10] = [
    "sd", "llm", "ocr", "embed", "rag", "comfy", "blender", "3d", "training", "cpu",
];
const EXPECTED_DOWNLOAD_KINDS: [&str; 7] = ["llm", "sd", "stt", "tts", "upscaler", "asset", "ocr"];

/// Body served by `GET /metrics` (`routes/health.rs` concatenates the three
/// exporters in this exact order).
fn served_exposition() -> String {
    crate::metrics::exposition()
        + &crate::downloads::exposition()
        + &honkbox_residency::global().exposition()
}

/// Distinct label values for one family, sorted for set comparison. Series
/// lines only: no sample values and no HELP/TYPE headers.
fn label_values<'a>(body: &'a str, family: &str, label: &str) -> Vec<&'a str> {
    let family_prefix = format!("{family}{{");
    let label_prefix = format!("{label}=\"");
    let mut values: Vec<&str> = body
        .lines()
        .filter(|line| line.starts_with(&family_prefix))
        .filter_map(|line| {
            let labels = line.split_once('{')?.1.rsplit_once('}')?.0;
            labels
                .split(',')
                .find_map(|part| part.strip_prefix(label_prefix.as_str()))
                .and_then(|rest| rest.split_once('\"'))
                .map(|(value, _)| value)
        })
        .collect();
    values.sort_unstable();
    values.dedup();
    values
}

fn assert_label_vocabulary(body: &str, family: &str, label: &str, expected: &[&str]) {
    let mut expected = expected.to_vec();
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(
        label_values(body, family, label),
        expected,
        "{family} {label}"
    );
}

fn assert_label_subset(body: &str, family: &str, label: &str, allowed: &[&str]) {
    for value in label_values(body, family, label) {
        assert!(
            allowed.contains(&value),
            "{family} {label}={value} outside the closed set"
        );
    }
}

/// No family may be added or removed in any exporter without updating this
/// golden; order and sample values are deliberately ignored.
#[test]
fn served_exposition_has_exact_family_set() {
    let _guard = METRICS_GRID_LOCK.blocking_lock();
    let body = served_exposition();
    let mut families: Vec<&str> = body
        .lines()
        .filter_map(|line| line.strip_prefix("# TYPE "))
        .map(|line| line.split_whitespace().next().expect("family name"))
        .collect();
    families.sort_unstable();
    let mut expected = EXPECTED_FAMILIES.to_vec();
    expected.sort_unstable();
    assert_eq!(families, expected);
}

/// Closed label vocabularies from series lines only; the four `kind`
/// namespaces stay disjoint.
#[test]
#[allow(clippy::too_many_lines)] // one exhaustive vocabulary table
fn served_exposition_has_closed_label_vocabularies() {
    let _guard = METRICS_GRID_LOCK.blocking_lock();
    let body = served_exposition();
    let mut routes = EXPECTED_ROUTES.to_vec();
    routes.push("other");
    assert_label_vocabulary(&body, "honkbox_requests_total", "route", &routes);
    let mut codes = EXPECTED_CODES.to_vec();
    codes.push("other");
    assert_label_vocabulary(&body, "honkbox_requests_total", "code", &codes);
    assert_label_vocabulary(
        &body,
        "honkbox_gpu_slot_busy_rejections_total",
        "reason",
        &["no_wait", "queue_full", "queue_timeout"],
    );

    for family in [
        "honkbox_model_loads_total",
        "honkbox_model_unloads_total",
        "honkbox_swap_evictions_total",
        "honkbox_cache_hits_total",
        "honkbox_cache_misses_total",
        "honkbox_model_load_duration_seconds_count",
    ] {
        assert_label_vocabulary(&body, family, "kind", &EXPECTED_MODEL_KINDS);
    }
    assert_label_vocabulary(&body, "honkbox_jobs_total", "kind", &EXPECTED_JOB_KINDS);
    assert_label_vocabulary(
        &body,
        "honkbox_audio_admission_wait_seconds_count",
        "route",
        &AUDIO_WAIT_ROUTES,
    );
    for family in [
        "honkbox_download_bytes_total",
        "honkbox_download_failures_total",
    ] {
        assert_label_vocabulary(&body, family, "kind", &EXPECTED_DOWNLOAD_KINDS);
    }
    assert_label_subset(
        &body,
        "honkbox_gc_reclaimed_bytes_total",
        "reason",
        &GC_REASONS,
    );
    assert_label_subset(&body, "honkbox_gc_entries_total", "reason", &GC_REASONS);
    assert_label_subset(
        &body,
        "honkbox_managed_disk_cache_total",
        "result",
        &MANAGED_CACHE_RESULTS,
    );
    assert_label_vocabulary(&body, "honkbox_model_loads_total", "reason", &LOAD_REASONS);
    assert_label_vocabulary(
        &body,
        "honkbox_model_unloads_total",
        "reason",
        &UNLOAD_REASONS,
    );
    assert_label_vocabulary(
        &body,
        "honkbox_swap_evictions_total",
        "reason",
        &EVICTION_REASONS,
    );
    assert_label_vocabulary(
        &body,
        "honkbox_prefix_layout_total",
        "outcome",
        &PREFIX_OUTCOMES,
    );

    // Ledger families use their own closed kind vocabulary: the catalog
    // namespaces never join (`embedding` vs `embed`, `ocr` sets differ).
    let mut ledger_with_all = EXPECTED_LEDGER_KINDS.to_vec();
    ledger_with_all.push("all");
    for family in [
        "honkbox_ledger_gpu_slots",
        "honkbox_ledger_vram_bytes",
        "honkbox_ledger_ram_bytes",
        "honkbox_ledger_cpu_threads",
    ] {
        assert_label_vocabulary(&body, family, "kind", &ledger_with_all);
        assert_label_subset(&body, family, "reason", &["committed", "capacity"]);
    }
    for family in [
        "honkbox_ledger_queue_depth",
        "honkbox_ledger_running",
        "honkbox_ledger_admissions_total",
        "honkbox_ledger_queue_evictions_total",
        "honkbox_ledger_oom_near_misses_total",
        "honkbox_ledger_queue_wait_seconds_count",
        "honkbox_ledger_lease_hold_seconds_count",
        "honkbox_ledger_rejections_total",
    ] {
        assert_label_vocabulary(&body, family, "kind", &EXPECTED_LEDGER_KINDS);
    }
    assert_label_subset(
        &body,
        "honkbox_ledger_rejections_total",
        "reason",
        &["busy", "queue_full", "capacity"],
    );

    let model_kinds = label_values(&body, "honkbox_cache_hits_total", "kind");
    let ledger_kinds = label_values(&body, "honkbox_ledger_running", "kind");
    let job_kinds = label_values(&body, "honkbox_jobs_total", "kind");
    let download_kinds = label_values(&body, "honkbox_download_bytes_total", "kind");
    assert!(model_kinds.contains(&"embedding"));
    assert!(!model_kinds.contains(&"embed"));
    assert!(ledger_kinds.contains(&"embed"));
    assert!(!ledger_kinds.contains(&"embedding"));
    assert!(job_kinds.contains(&"chat") && !job_kinds.contains(&"llm"));
    assert!(download_kinds.contains(&"llm") && !download_kinds.contains(&"chat"));
}

/// Audio admission waits land in the route-labeled histogram; an unknown
/// route label is silently ignored, keeping the series set bounded.
#[test]
fn audio_admission_wait_records_by_route() {
    let _guard = METRICS_GRID_LOCK.blocking_lock();
    note_audio_admission_wait("/v1/audio/speech", Duration::from_millis(3));
    note_audio_admission_wait("/v1/audio/nope", Duration::from_millis(3));
    let body = exposition();

    let speech = "honkbox_audio_admission_wait_seconds_count{route=\"/v1/audio/speech\"}";
    assert!(series_value(&body, speech) >= 1);
    assert!(
        body.contains(
            "honkbox_audio_admission_wait_seconds_bucket{route=\"/v1/audio/speech\",le=\"0.005\"}"
        ),
        "3ms observation missing from the le=0.005 bucket: {body}"
    );
    assert!(body.contains("honkbox_audio_admission_wait_seconds_sum{route=\"/v1/audio/speech\"} "));
    assert!(!body.contains("route=\"/v1/audio/nope\""));
}

/// The native audio routes (`POST /v1/transcribe`, `POST /v1/synthesize`)
/// record admission waits exactly like the OpenAI-shaped audio routes: each
/// granted label gets count/sum/bucket rows, and an unknown label is still
/// ignored, keeping the series set bounded.
#[test]
fn native_audio_admission_wait_records_by_route() {
    let _guard = METRICS_GRID_LOCK.blocking_lock();
    note_audio_admission_wait("/v1/transcribe", Duration::from_millis(4));
    note_audio_admission_wait("/v1/synthesize", Duration::from_millis(4));
    note_audio_admission_wait("/v1/audio/still-nope", Duration::from_millis(4));
    let body = exposition();

    for route in ["/v1/transcribe", "/v1/synthesize"] {
        let count = format!("honkbox_audio_admission_wait_seconds_count{{route=\"{route}\"}}");
        assert!(series_value(&body, &count) >= 1, "missing {count}: {body}");
        let bucket = format!(
            "honkbox_audio_admission_wait_seconds_bucket{{route=\"{route}\",le=\"0.005\"}}"
        );
        assert!(
            body.contains(&bucket),
            "4ms observation missing from the le=0.005 bucket for {route}: {body}"
        );
        let sum = format!("honkbox_audio_admission_wait_seconds_sum{{route=\"{route}\"}}");
        assert!(body.contains(&sum), "missing {sum}: {body}");
    }
    assert!(!body.contains("route=\"/v1/audio/still-nope\""));
}

/// The audio admission-wait label vocabulary holds exactly the six
/// contending audio routes: the four OpenAI-shaped mounts plus the two
/// native `/v1/transcribe` and `/v1/synthesize` paths, so a renamed or new
/// audio route cannot silently fall out of (or slip into) the histogram.
#[test]
fn audio_wait_route_vocabulary_is_six_contending_routes() {
    assert_eq!(
        AUDIO_WAIT_ROUTES,
        [
            "/v1/audio/transcriptions",
            "/v1/audio/translations",
            "/v1/audio/diarize",
            "/v1/audio/speech",
            "/v1/transcribe",
            "/v1/synthesize",
        ]
    );
}

/// Closed-vocabulary guard (R5-5): every streaming route label must be a
/// member of `ROUTES`, so the counter grid stays bounded and a renamed or
/// removed mount cannot silently add a label or strand the const.
#[test]
fn stream_route_labels_are_within_routes_vocabulary() {
    for stream_route in STREAM_ROUTE_LABELS {
        assert!(
            ROUTES.contains(&stream_route),
            "STREAM_ROUTE_LABELS entry {stream_route} is not a ROUTES member"
        );
    }
    // The mounts known to stream at HEAD must all be labeled: SSE events,
    // the streamed chat response, the WS chat upgrade, and the mesh SSE
    // reroute proxy.
    for expected in [
        "/v1/events",
        "/v1/chat/stream",
        "/v1/chat/websocket",
        "/v1/mesh/reroute",
    ] {
        assert!(
            STREAM_ROUTE_LABELS.contains(&expected),
            "streaming mount {expected} missing from STREAM_ROUTE_LABELS"
        );
    }
}

/// `record_request_count` bumps exactly the counter/status cell
/// `record_request` bumps (one increment per call on the same cell) while
/// leaving the duration histogram sample count untouched. Both grids are
/// process-wide, so the test holds `METRICS_GRID_LOCK` for the whole
/// before/after window: sibling tests that record routed requests take
/// the same lock (per request in the HTTP helpers), which makes the
/// exact deltas below deterministic under parallel execution.
#[test]
fn record_request_count_skips_duration_histogram() {
    let _guard = METRICS_GRID_LOCK.blocking_lock();
    let route = "/v1/chat/stream";
    let code = 200u16;
    let label = format!("honkbox_requests_total{{route=\"{route}\",code=\"{code}\"}}");

    let counter_before = series_value(&exposition(), &label);
    let duration_before = series_value(&exposition(), "honkbox_request_duration_seconds_count");

    record_request_count(route, code);
    record_request_count(route, code);

    let counter_after = series_value(&exposition(), &label);
    let duration_after = series_value(&exposition(), "honkbox_request_duration_seconds_count");

    // Same cell semantics as `record_request`: exactly +2 for +2 calls.
    assert_eq!(counter_after - counter_before, 2);
    // And zero duration samples for the same observations (the whole
    // point: TTFB-only elapsed must not reach the histogram).
    assert_eq!(duration_after, duration_before);
}
