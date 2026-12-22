//! Model provenance contract tests (`TASK-model-provenance-contract`):
//! persistence across DB close/reopen, offline stale marking, component
//! edges, structured policy verdicts (LTX-2.x / `MiniMax` H3), named
//! `model_provenance_*` refusal before bundle writes, canonical
//! `inputs_sha256` invariance, URL redaction, and bearer negative-auth.

// No lib target on this binary crate, so include the routes module directly.
#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/artifacts.rs"]
mod artifacts;
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/container.rs"]
mod container;
// `determinism` arrives through the included `jobs` module (its production
// home); a second top-level `mod` would load the file twice.
#[allow(dead_code)]
use jobs::determinism;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/job_journal.rs"]
mod job_journal;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[path = "../src/routes.rs"]
mod routes;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;
// Included only so `routes.rs`'s `crate::swap` paths resolve in this test
// binary; the swap module itself is not exercised here.
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;

#[allow(dead_code)]
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[allow(dead_code)]
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;

#[path = "support/listener.rs"]
mod listener;

use honkbox_api_types::{
    ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelIdentityStatus, ModelModalities,
    ModelProvenancePolicyResult, ModelProvenanceRelation,
};
use listener::TestServer;
use reqwest::StatusCode;
use routes::provenance::{
    build_provenance, canonical_projection, policy_verdict, redact_source_url,
    require_verified_provenance,
};
use routes::{AppConfig, AuthConfig, AuthMode};

/// One minimal registry catalog entry for the fixture path.
fn reg_entry(
    slug: &str,
    kind: honkbox_registry::ModelKind,
    path: &std::path::Path,
) -> honkbox_registry::CatalogEntry {
    honkbox_registry::CatalogEntry {
        slug: slug.to_owned(),
        kind,
        category: "root".to_owned(),
        path: path.to_path_buf(),
        bytes: 64,
        metadata: None,
        detection: None,
        components: Vec::new(),
    }
}

/// One minimal wire entry for the gate tests.
fn wire_entry(slug: &str, path: &std::path::Path) -> ModelCatalogEntry {
    ModelCatalogEntry {
        id: slug.to_owned(),
        slug: slug.to_owned(),
        aliases: Vec::new(),
        kind: honkbox_api_types::ModelKind::Lora,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        modality: ModelModalities::empty(),
        capabilities: ModelCapabilities::for_kind(honkbox_api_types::ModelKind::Lora),
        category: "root".to_owned(),
        path: path.display().to_string(),
        bytes: 64,
        metadata: None,
        components: Vec::new(),
        provenance: None,
    }
}

/// An unknown-identity verdict fixture.
fn unknown_provenance() -> honkbox_api_types::ModelProvenance {
    let path = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("honkbox-prov-unknown.gguf");
    let entry = reg_entry("lora:local.gguf", honkbox_registry::ModelKind::Lora, &path);
    let record = routes::provenance::record_for(&entry);
    build_provenance(&entry, &record, false, None)
}

/// Persistence: upsert, close, reopen — the verdict, reason and evidence
/// survive; `probed_at` rides its own column.
#[test]
fn provenance_persists_across_db_close_reopen() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-prov-persist-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let db_path = dir.join("registry.sqlite3");
    let file = dir.join("weights.gguf");
    std::fs::write(&file, b"GGUFfake").expect("fixture file");
    let entry = reg_entry("llm:weights.gguf", honkbox_registry::ModelKind::Llm, &file);
    let record = routes::provenance::record_for(&entry);

    {
        let db = honkbox_registry::Db::open(&db_path).expect("open db");
        db.upsert_provenance(std::slice::from_ref(&record))
            .expect("upsert");
    }
    let db = honkbox_registry::Db::open(&db_path).expect("reopen db");
    let loaded = db.load_provenance().expect("load");
    assert_eq!(loaded.len(), 1);
    let restored = &loaded[0];
    assert_eq!(restored.slug, record.slug);
    assert_eq!(restored.identity_status, record.identity_status);
    assert_eq!(restored.confidence, record.confidence);
    assert_eq!(restored.reason_code, record.reason_code);
    assert_eq!(restored.evidence, record.evidence);
    assert_eq!(restored.canonical_json(), record.canonical_json());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Offline fallback: an entry cached in the registry DB whose file is absent
/// is served with `stale: true`, never presented as fresh.
#[test]
fn offline_cache_absent_file_is_marked_stale() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-prov-stale-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let db_path = dir.join("registry.sqlite3");
    let file = dir.join("gone.gguf");
    let entry = reg_entry("llm:gone.gguf", honkbox_registry::ModelKind::Llm, &file);
    let record = routes::provenance::record_for(&entry);
    {
        let db = honkbox_registry::Db::open(&db_path).expect("open db");
        db.upsert_entries(std::slice::from_ref(&entry), record.probed_at)
            .expect("cache entries");
        db.upsert_provenance(std::slice::from_ref(&record))
            .expect("upsert");
    }
    let _ = std::fs::remove_file(&file);
    let catalog = routes::refresh_catalog(&[], Some(&dir), &[]).expect("refresh");
    assert_eq!(catalog.data.len(), 1, "cached entry is served");
    let provenance = catalog.data[0]
        .provenance
        .as_ref()
        .expect("cached entry carries provenance");
    assert!(provenance.stale, "offline verdict must be marked stale");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Restrictive-parent propagation and component edges: the composite keeps
/// its own curated license (a permissive component never relicenses it),
/// split parts are required `component_of` edges, and the base tag is a
/// `derived_from` edge.
#[test]
fn component_edges_and_restrictive_parent_propagation() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-prov-comp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let base = dir.join("composite.gguf");
    let part = dir.join("composite-00001-of-00002.gguf");
    let entry = honkbox_registry::CatalogEntry {
        slug: "llm:composite.gguf".to_owned(),
        kind: honkbox_registry::ModelKind::Llm,
        category: "root".to_owned(),
        path: base.clone(),
        bytes: 64,
        metadata: None,
        detection: None,
        components: vec![honkbox_registry::SplitGgufComponent {
            slug: "llm:composite-00001-of-00002.gguf".to_owned(),
            path: part.clone(),
            bytes: 32,
            part_index: 1,
            part_total: 2,
        }],
    };
    let mut record = routes::provenance::record_for(&entry);
    record.base_model = Some("qwen-text-encoder".to_owned());
    let provenance = build_provenance(&entry, &record, false, None);
    // The Qwen Apache encoder edge carries no license override, so the
    // composite stays restricted through its own curated record.
    let components = &provenance.components;
    assert_eq!(components.len(), 2, "split part + base edge");
    assert!(components[0].required, "split parts are required");
    assert_eq!(components[1].relation, ModelProvenanceRelation::DerivedFrom);
    assert_eq!(
        components[1].license, None,
        "permissive component never relicenses"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Structured policy fixtures: LTX-2.x paid authorization at least $10M,
/// `MiniMax` H3 over $20M with EU/UK/KR/USA excluded, unknown fails closed.
#[test]
fn policy_ltx_and_minimax_revenue_territory() {
    let cfg = crate::config::Config::default();
    let ltx = crate::catalog::licenses::LicenseRecord {
        license: "ltx-2-license".to_owned(),
        license_url: None,
        territory: None,
        commercial_terms: "commercial".to_owned(),
        gated: false,
        source_url: None,
        sha256: None,
        attribution_text: None,
    };
    let verdict = |record, cfg: &crate::config::Config, band, auth| {
        policy_verdict("fixture", Some(record), cfg, band, auth).expect("policy")
    };
    let ok = verdict(&ltx, &cfg, Some("at_least_10m"), Some("paid"));
    assert_eq!(ok.result, ModelProvenancePolicyResult::Allowed);
    let below = verdict(&ltx, &cfg, Some("under_10m"), Some("paid"));
    assert_eq!(below.result, ModelProvenancePolicyResult::Refused);
    assert_eq!(below.reason.as_deref(), Some("revenue_below_threshold"));
    let unknown_band = verdict(&ltx, &cfg, None, Some("paid"));
    assert_eq!(unknown_band.result, ModelProvenancePolicyResult::Unknown);

    let minimax = crate::catalog::licenses::LicenseRecord {
        license: "minimax-h3-license".to_owned(),
        license_url: None,
        territory: Some("excludes-eu-uk-kr-usa".to_owned()),
        commercial_terms: "commercial".to_owned(),
        gated: false,
        source_url: None,
        sha256: None,
        attribution_text: None,
    };
    let over = verdict(&minimax, &cfg, Some("over_20m"), Some("paid"));
    assert_eq!(
        over.result,
        ModelProvenancePolicyResult::Unknown,
        "undeclared territory fails closed"
    );
    let excluded = crate::config::Config {
        territory: "usa".to_owned(),
        ..cfg.clone()
    };
    let refused = verdict(&minimax, &excluded, Some("over_20m"), Some("paid"));
    assert_eq!(refused.result, ModelProvenancePolicyResult::Refused);
    assert_eq!(refused.reason.as_deref(), Some("territory_excluded"));
    let allowed = crate::config::Config {
        territory: "brasil".to_owned(),
        ..cfg.clone()
    };
    let fine = verdict(&minimax, &allowed, Some("over_20m"), Some("paid"));
    assert_eq!(fine.result, ModelProvenancePolicyResult::Allowed);
}

/// The named refusal fires before any bundle/admission hook: unknown and
/// ambiguous identity refuse; a local-only `user_supplied` file stays visible.
#[test]
fn provenance_refusal_before_bundle_hook() {
    let path = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("honkbox-prov-refusal.gguf");
    let mut entry = wire_entry("lora:local.gguf", &path);
    assert!(
        require_verified_provenance(&entry).is_ok(),
        "user_supplied visible"
    );
    entry.provenance = Some(unknown_provenance());
    let err = require_verified_provenance(&entry).expect_err("unknown refuses");
    assert_eq!(err.code(), "model_provenance_unknown");
    assert_eq!(err.status(), StatusCode::PRECONDITION_FAILED);
    let mut ambiguous = unknown_provenance();
    ambiguous.identity_status = ModelIdentityStatus::Ambiguous;
    entry.provenance = Some(ambiguous);
    let err = require_verified_provenance(&entry).expect_err("ambiguous refuses");
    assert_eq!(err.code(), "model_provenance_ambiguous");
}

/// Checksum sidecar state at the provenance gate: absent (`unknown`) and
/// verified sidecars do not refuse; a `mismatch` marker refuses with the
/// existing named code before bundle/admission hooks and keeps the bytes.
#[test]
fn checksum_mismatch_refuses_and_unknown_or_verified_pass_gate() {
    let path = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-prov-checksum-{}.gguf", ulid::Ulid::new()));
    std::fs::write(&path, b"weights").expect("write weights");
    let entry = wire_entry("lora:checksum.gguf", &path);
    assert!(
        require_verified_provenance(&entry).is_ok(),
        "absent sidecar (unknown) passes"
    );
    let admitted = honkbox_registry::artifact_meta::admit(&path).expect("admit loose file");
    assert_eq!(
        admitted.state,
        honkbox_registry::artifact_meta::ChecksumState::Verified
    );
    assert!(
        require_verified_provenance(&entry).is_ok(),
        "verified sidecar passes"
    );
    let sidecar = format!("{}.sha256.json", path.display());
    std::fs::write(
        &sidecar,
        serde_json::json!({
            "sha256": "0".repeat(64),
            "origin": "source",
            "bytes": 7,
            "mtime_secs": 0,
            "mtime_nanos": 0,
            "checksum_state": "mismatch",
        })
        .to_string(),
    )
    .expect("write mismatch sidecar");
    let err = require_verified_provenance(&entry).expect_err("mismatch refuses");
    assert_eq!(err.code(), "checksum_mismatch");
    assert_eq!(err.status(), StatusCode::CONFLICT);
    assert!(err.message().contains("bytes kept"), "{}", err.message());
    assert!(path.exists(), "mismatch bytes must be kept");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&sidecar);
}
/// Canonical projection: `probed_at` and `download_id` never move the hash;
/// identity and digest changes do.
#[test]
fn canonical_hash_invariance_and_sensitivity() {
    let path = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("honkbox-prov-hash.gguf");
    let entry = reg_entry("llm:hash.gguf", honkbox_registry::ModelKind::Llm, &path);
    let record = routes::provenance::record_for(&entry);
    let base = build_provenance(&entry, &record, false, Some("dl-1"));
    let other = build_provenance(&entry, &record, false, Some("dl-2"));
    assert_eq!(
        base.canonical_hash, other.canonical_hash,
        "volatile fields excluded"
    );
    let mut digest_record = record.clone();
    digest_record.file_sha256 = Some("deadbeef".to_owned());
    let digest = build_provenance(&entry, &digest_record, false, Some("dl-1"));
    assert_ne!(
        base.canonical_hash, digest.canonical_hash,
        "digest change moves the hash"
    );
    let mut identity_record = record.clone();
    identity_record.identity_status = honkbox_registry::provenance::IdentityStatus::Identified;
    let identity = build_provenance(&entry, &identity_record, false, Some("dl-1"));
    assert_ne!(
        base.canonical_hash, identity.canonical_hash,
        "identity change moves the hash"
    );
}

/// Source URLs never carry credentials: userinfo is stripped and query
/// credentials never re-emerge.
#[test]
fn source_urls_are_redacted() {
    assert_eq!(
        redact_source_url(Some("https://user:secret@huggingface.co/repo/file?token=x")),
        Some("https://huggingface.co/repo/file".to_owned())
    );
    // An `@` inside the PATH is not userinfo: the revision pin survives.
    assert_eq!(
        redact_source_url(Some(
            "https://user:pass@huggingface.co/owner/repo@deadbeef/model.gguf?token=xyz"
        )),
        Some("https://huggingface.co/owner/repo@deadbeef/model.gguf".to_owned())
    );
    assert_eq!(
        redact_source_url(Some("https://hf.co/repo")),
        Some("https://hf.co/repo".to_owned())
    );
    assert_eq!(redact_source_url(Some("   ")), None);
    assert_eq!(redact_source_url(None), None);
}

/// Salvo negative-auth: bearer mode rejects missing and wrong credentials
/// before any registry read, and the valid env key passes. Edition-2024
/// `set_var` is unsafe, so the parent re-execs this test in a child that
/// receives the key variable.
#[tokio::test]
async fn salvo_bearer_negative_auth() {
    const KEY_ENV: &str = "HONKBOX_PROV_BEARER_AUTH_TEST";
    if std::env::var_os(KEY_ENV).is_none() {
        let status = std::process::Command::new(std::env::current_exe().expect("test exe"))
            .arg("--exact")
            .arg("salvo_bearer_negative_auth")
            .env(KEY_ENV, "prov-secret")
            .status()
            .expect("spawn auth child");
        assert!(status.success(), "auth child test failed");
        return;
    }
    let cfg = AuthConfig {
        mode: AuthMode::Bearer,
        api_key_env: KEY_ENV.to_owned(),
        jwt: AuthConfig::default().jwt,
    };
    let app = std::sync::Arc::new(AppConfig {
        recognition: std::sync::Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: cfg,
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: std::sync::Arc::new(std::sync::RwLock::new(std::sync::Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: Vec::new(),
        }))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: None,
        tts_model: None,
        llm: std::sync::Arc::new(honkbox_llm_worker::StubLlm::default()),
        stt: std::sync::Arc::new(honkbox_audio_worker::StubStt),
        tts: std::sync::Arc::new(honkbox_audio_worker::StubTts),
        sd: std::sync::Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: std::sync::Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: None,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: std::sync::Arc::new(
            downloads::DownloadManager::new(None).expect("download manager"),
        ),
    });
    let server = TestServer::start(salvo_app::router(&app)).await;
    let missing = server.get("/v1/models").await;
    assert_eq!(missing.status, StatusCode::UNAUTHORIZED);
    let client = TestServer::client();
    let wrong = server
        .request(
            client
                .get(server.url("/v1/models"))
                .header("Authorization", "Bearer nope"),
        )
        .await;
    assert_eq!(wrong.status, StatusCode::UNAUTHORIZED);
    let ok = server
        .request(
            client
                .get(server.url("/v1/models"))
                .header("Authorization", "Bearer prov-secret"),
        )
        .await;
    assert_eq!(ok.status, StatusCode::OK);
    // The env key stays admin on the lifecycle verb the middleware owns:
    // provenance refresh passes the gate (the handler owns the reply).
    let refresh = server
        .request(
            client
                .post(server.url("/v1/catalog/provenance/refresh"))
                .header("Authorization", "Bearer prov-secret"),
        )
        .await;
    assert_ne!(refresh.status, StatusCode::UNAUTHORIZED);
    assert_ne!(refresh.status, StatusCode::FORBIDDEN);
    server.shutdown().await;
}

/// One `AppConfig` for the bearer/JWT Salvo tests: empty scan roots, a
/// seeded catalog snapshot, no data dir.
fn auth_app(
    auth: AuthConfig,
    data: Vec<ModelCatalogEntry>,
    data_dir: Option<std::path::PathBuf>,
) -> std::sync::Arc<AppConfig> {
    std::sync::Arc::new(AppConfig {
        recognition: std::sync::Arc::new(honkbox_recognition_worker::StubRecognition),
        auth,
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: std::sync::Arc::new(std::sync::RwLock::new(std::sync::Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data,
        }))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: None,
        tts_model: None,
        llm: std::sync::Arc::new(honkbox_llm_worker::StubLlm::default()),
        stt: std::sync::Arc::new(honkbox_audio_worker::StubStt),
        tts: std::sync::Arc::new(honkbox_audio_worker::StubTts),
        sd: std::sync::Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: std::sync::Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: std::sync::Arc::new(
            downloads::DownloadManager::new(None).expect("download manager"),
        ),
    })
}

/// One request against the test server; returns just the status.
async fn req(
    server: &listener::TestServer,
    method: reqwest::Method,
    path: &str,
    token: Option<&str>,
) -> reqwest::StatusCode {
    let mut request = TestServer::client().request(method, server.url(path));
    if let Some(token) = token {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    server.request(request).await.status
}

/// Mint one HS256 token for the JWT negative matrix.
fn hs256_token(claims: &serde_json::Value, secret: &str) -> String {
    jsonwebtoken::encode(
        &jsonwebtoken::Header::new(jsonwebtoken::Algorithm::HS256),
        claims,
        &jsonwebtoken::EncodingKey::from_secret(secret.as_bytes()),
    )
    .expect("token encodes")
}

/// `canonical_projection` carries identity/digest/components/policy and
/// never the volatile `probed_at`/`download_id`/`canonical_hash` fields.
fn assert_bundle_projection_shape(projection: &serde_json::Value) {
    let map = projection.as_object().expect("projection object");
    assert!(map.contains_key("identity_status"));
    assert!(map.contains_key("file_sha256"));
    assert!(map.contains_key("components"));
    assert!(map.contains_key("policy"));
    assert!(
        !map.contains_key("probed_at")
            && !map.contains_key("download_id")
            && !map.contains_key("canonical_hash"),
        "volatile and derived fields stay out of the projection"
    );
}

/// Bundle sidecar `inputs_sha256` invariance and sensitivity, driven through
/// `determinism::bundle_record_hash` exactly as the sidecars do: mutating
/// `probed_at`/`download_id` keeps the key byte-identical, while identity
/// status, file digest, a component digest, or the policy result each move
/// it. The projection itself never carries the volatile fields.
#[test]
fn bundle_inputs_sha256_invariance_and_sensitivity() {
    let path = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("honkbox-prov-bundle.gguf");
    let entry = reg_entry("llm:bundle.gguf", honkbox_registry::ModelKind::Llm, &path);
    let record = routes::provenance::record_for(&entry);
    let prov = build_provenance(&entry, &record, false, Some("dl-1"));
    let projection = canonical_projection(&prov);
    assert_bundle_projection_shape(&projection);
    let inputs = |prov: Option<serde_json::Value>| crate::jobs::BundleInputs {
        model_slug: "llm:bundle.gguf".to_owned(),
        prompt: "p".to_owned(),
        seed: 1,
        steps: 1,
        width: 8,
        height: 8,
        format: honkbox_sd_core::OutputFormat::Png,
        backend_id: "stub",
        model_sha256: None,
        engine_version: None,
        sampler: "euler".to_owned(),
        executed_kernel: None,
        scheduler: "normal".to_owned(),
        cfg_scale: 7.0,
        negative_prompt: None,
        loras: Vec::new(),
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: None,
        recipe: None,
        hires: None,
        annotations: Vec::new(),
        provenance: prov,
    };
    let key =
        |prov: Option<serde_json::Value>| crate::determinism::bundle_record_hash(&inputs(prov));
    let base = key(Some(canonical_projection(&prov)));
    // Volatile churn: probed_at and download_id move nothing.
    let mut volatile_record = record.clone();
    volatile_record.probed_at += 999;
    let volatile = build_provenance(&entry, &volatile_record, false, Some("dl-2"));
    assert_eq!(base, key(Some(canonical_projection(&volatile))));
    // Sensitivity: identity, file digest, component digest, policy result.
    let mut identity_record = record.clone();
    identity_record.identity_status = honkbox_registry::provenance::IdentityStatus::Identified;
    let identity = build_provenance(&entry, &identity_record, false, Some("dl-1"));
    assert_ne!(base, key(Some(canonical_projection(&identity))));
    let mut digest_record = record.clone();
    digest_record.file_sha256 = Some("aa".repeat(32));
    let digest = build_provenance(&entry, &digest_record, false, Some("dl-1"));
    assert_ne!(base, key(Some(canonical_projection(&digest))));
    let split_entry = honkbox_registry::CatalogEntry {
        slug: "llm:split.gguf".to_owned(),
        kind: honkbox_registry::ModelKind::Llm,
        category: "root".to_owned(),
        path: path.clone(),
        bytes: 64,
        metadata: None,
        detection: None,
        components: vec![honkbox_registry::SplitGgufComponent {
            slug: "llm:split-00001-of-00002.gguf".to_owned(),
            path: path.with_extension("part.gguf"),
            bytes: 32,
            part_index: 1,
            part_total: 2,
        }],
    };
    let split_prov = build_provenance(&split_entry, &record, false, Some("dl-1"));
    let mut component_digest = split_prov.clone();
    component_digest.components[0].sha256 = Some("bb".repeat(32));
    assert_ne!(
        key(Some(canonical_projection(&split_prov))),
        key(Some(canonical_projection(&component_digest))),
        "a component digest change moves the key"
    );
    let ltx = crate::catalog::licenses::LicenseRecord {
        license: "ltx-2-license".to_owned(),
        license_url: None,
        territory: None,
        commercial_terms: "commercial".to_owned(),
        gated: false,
        source_url: None,
        sha256: None,
        attribution_text: None,
    };
    let cfg = crate::config::Config::default();
    let mut with_policy = prov.clone();
    with_policy.policy =
        policy_verdict("ltx", Some(&ltx), &cfg, Some("at_least_10m"), Some("paid"));
    let mut refused = with_policy.clone();
    refused.policy.as_mut().expect("policy verdict").result = ModelProvenancePolicyResult::Refused;
    assert_ne!(
        key(Some(canonical_projection(&with_policy))),
        key(Some(canonical_projection(&refused))),
        "a policy result change moves the key"
    );
    // Absent provenance (stub/local-only) is its own distinct key.
    assert_ne!(base, key(None));
}

const OFFLINE_CHILD_ENV: &str = "HONKBOX_PROV_OFFLINE_NET_TEST";

/// Offline refresh: with dead proxy env pointed at a refused port, the
/// refresh + provenance build + refusal gate complete with zero HTTP fetch
/// attempts and zero bundle writes on disk.
#[test]
fn offline_refresh_makes_zero_network_and_bundle_writes() {
    if std::env::var_os(OFFLINE_CHILD_ENV).is_none() {
        let status = std::process::Command::new(std::env::current_exe().expect("test exe"))
            .arg("--exact")
            .arg("offline_refresh_makes_zero_network_and_bundle_writes")
            .env(OFFLINE_CHILD_ENV, "1")
            // Any HTTP attempt (weights, license text, JWKS) dies on the
            // refused port, so a green child proves zero fetches.
            .env("HTTP_PROXY", "http://127.0.0.1:1")
            .env("HTTPS_PROXY", "http://127.0.0.1:1")
            .env("ALL_PROXY", "http://127.0.0.1:1")
            .env("NO_PROXY", "")
            .status()
            .expect("spawn offline child");
        assert!(status.success(), "offline child failed");
        return;
    }
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-prov-offline-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let db_path = dir.join("registry.sqlite3");
    let file = dir.join("weights.gguf");
    std::fs::write(&file, b"GGUFfake").expect("fixture file");
    let entry = reg_entry("llm:weights.gguf", honkbox_registry::ModelKind::Llm, &file);
    let record = routes::provenance::record_for(&entry);
    {
        let db = honkbox_registry::Db::open(&db_path).expect("open db");
        db.upsert_entries(std::slice::from_ref(&entry), record.probed_at)
            .expect("cache entries");
        db.upsert_provenance(std::slice::from_ref(&record))
            .expect("upsert");
    }
    let before = std::fs::read_dir(&dir).expect("read dir").count();
    let catalog = routes::refresh_catalog(&[], Some(&dir), &[]).expect("offline refresh");
    assert_eq!(catalog.data.len(), 1, "cached entry served offline");
    let provenance = catalog.data[0]
        .provenance
        .as_ref()
        .expect("cached provenance");
    let mut wire = wire_entry("llm:weights.gguf", &file);
    wire.provenance = Some(provenance.clone());
    // The refusal gate fires before any bundle write; nothing appears.
    let refused = require_verified_provenance(&wire).expect_err("unknown refuses");
    assert_eq!(refused.code(), "model_provenance_unknown");
    assert_eq!(
        std::fs::read_dir(&dir).expect("read dir").count(),
        before,
        "zero bundle writes on refusal"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// HS256 JWT negative matrix through the Salvo bearer hoop: missing/invalid
/// credentials, expired `exp`, bad signature, wrong `iss`, wrong `aud`, and
/// insufficient scope all fail closed (401/403) before ANY registry read or
/// mutation; the full-scope token passes.
#[tokio::test]
#[allow(clippy::too_many_lines)] // one sequential negative-auth matrix; splitting scatters token/failure pairing
async fn salvo_jwt_negative_auth_matrix() {
    use std::sync::Arc;
    const SECRET_ENV: &str = "HONKBOX_PROV_JWT_SECRET_TEST";
    routes::set_env_var(SECRET_ENV, Some("prov-jwt-secret"));
    let auth = AuthConfig {
        mode: AuthMode::Bearer,
        // Never set: only the JWT arm can authenticate.
        api_key_env: "HONKBOX_PROV_JWT_API_KEY_UNSET".to_owned(),
        jwt: crate::config::JwtConfig {
            secret_env: Some(SECRET_ENV.to_owned()),
            issuer: Some("prov-iss".to_owned()),
            audience: Some("prov-aud".to_owned()),
            ..crate::config::JwtConfig::default()
        },
    };
    let app = auth_app(auth, Vec::new(), None);
    let server = TestServer::start(salvo_app::router(&app.clone())).await;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_secs();
    let token = |scope: &str, exp: u64, iss: &str, aud: &str, secret: &str| {
        hs256_token(
            &serde_json::json!({"exp": exp, "iss": iss, "aud": aud, "scope": scope}),
            secret,
        )
    };
    let full = token(
        "read write admin",
        now + 3600,
        "prov-iss",
        "prov-aud",
        "prov-jwt-secret",
    );
    let read_only = token(
        "read",
        now + 3600,
        "prov-iss",
        "prov-aud",
        "prov-jwt-secret",
    );
    let expired = token(
        "read write admin",
        now - 3600,
        "prov-iss",
        "prov-aud",
        "prov-jwt-secret",
    );
    let bad_sig = token(
        "read write admin",
        now + 3600,
        "prov-iss",
        "prov-aud",
        "wrong-secret",
    );
    let wrong_iss = token(
        "read write admin",
        now + 3600,
        "other-iss",
        "prov-aud",
        "prov-jwt-secret",
    );
    let wrong_aud = token(
        "read write admin",
        now + 3600,
        "prov-iss",
        "other-aud",
        "prov-jwt-secret",
    );
    let before = Arc::clone(&app.catalog.read().expect("catalog lock"));
    // Missing credentials: 401 on every family, zero mutation.
    assert_eq!(
        req(&server, reqwest::Method::GET, "/v1/models", None).await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        req(&server, reqwest::Method::GET, "/v1/capabilities", None).await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        req(&server, reqwest::Method::POST, "/v1/models/refresh", None).await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        req(&server, reqwest::Method::DELETE, "/v1/models/gone", None).await,
        StatusCode::UNAUTHORIZED
    );
    // Invalid tokens: 401 on any claim failure, fail-closed.
    assert_eq!(
        req(
            &server,
            reqwest::Method::GET,
            "/v1/models",
            Some("not-a-jwt")
        )
        .await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        req(&server, reqwest::Method::GET, "/v1/models", Some(&expired)).await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        req(&server, reqwest::Method::GET, "/v1/models", Some(&bad_sig)).await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        req(
            &server,
            reqwest::Method::GET,
            "/v1/models",
            Some(&wrong_iss)
        )
        .await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        req(
            &server,
            reqwest::Method::GET,
            "/v1/models",
            Some(&wrong_aud)
        )
        .await,
        StatusCode::UNAUTHORIZED
    );
    // Insufficient scope: read-only token refused 403 on admin/write verbs.
    assert_eq!(
        req(
            &server,
            reqwest::Method::POST,
            "/v1/models/refresh",
            Some(&read_only)
        )
        .await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        req(
            &server,
            reqwest::Method::DELETE,
            "/v1/models/gone",
            Some(&read_only)
        )
        .await,
        StatusCode::FORBIDDEN
    );
    // Provenance refresh is an admin verb: a write token is refused 403.
    assert_eq!(
        req(
            &server,
            reqwest::Method::POST,
            "/v1/catalog/provenance/refresh",
            Some(&read_only)
        )
        .await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        req(
            &server,
            reqwest::Method::GET,
            "/v1/models",
            Some(&read_only)
        )
        .await,
        StatusCode::OK
    );
    // No refusal mutated the registry snapshot.
    let after = Arc::clone(&app.catalog.read().expect("catalog lock"));
    assert!(
        Arc::ptr_eq(&before, &after),
        "failed auth must not mutate the registry"
    );
    // The full-scope token passes reads and the admin refresh.
    assert_eq!(
        req(&server, reqwest::Method::GET, "/v1/models", Some(&full)).await,
        StatusCode::OK
    );
    assert_eq!(
        req(
            &server,
            reqwest::Method::GET,
            "/v1/capabilities",
            Some(&full)
        )
        .await,
        StatusCode::OK
    );
    assert_eq!(
        req(
            &server,
            reqwest::Method::POST,
            "/v1/models/refresh",
            Some(&full)
        )
        .await,
        StatusCode::OK
    );
    let delete = req(
        &server,
        reqwest::Method::DELETE,
        "/v1/models/gone",
        Some(&full),
    )
    .await;
    assert_ne!(delete, StatusCode::UNAUTHORIZED);
    assert_ne!(delete, StatusCode::FORBIDDEN);
    // The admin token also passes provenance refresh (the removed handler
    // re-check used to 403 every JWT bearer here).
    let refresh = req(
        &server,
        reqwest::Method::POST,
        "/v1/catalog/provenance/refresh",
        Some(&full),
    )
    .await;
    assert_ne!(refresh, StatusCode::UNAUTHORIZED);
    assert_ne!(refresh, StatusCode::FORBIDDEN);
    routes::set_env_var(SECRET_ENV, None);
    server.shutdown().await;
}

/// No-leak projection: `/v1/models` and `/v1/capabilities` never carry
/// token values, unredacted credential-bearing source URLs, or the
/// caller-selected registry DB directory.
#[tokio::test]
async fn projections_never_leak_credentials_or_paths() {
    const KEY_ENV: &str = "HONKBOX_PROV_LEAK_KEY_TEST";
    routes::set_env_var(KEY_ENV, Some("prov-leak-secret"));
    // Weights and the registry DB live in separate dirs: the model file path
    // is legitimately served by `/v1/models`, only the DB dir must stay off
    // the wire.
    let db_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("honkbox-prov-dbmarker-db");
    let secrets_dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join("honkbox-prov-dbmarker-secrets");
    let weights = secrets_dir.join("weights.gguf");
    let entry = reg_entry("llm:leak.gguf", honkbox_registry::ModelKind::Llm, &weights);
    let prov = build_provenance(
        &entry,
        &routes::provenance::record_for(&entry),
        false,
        Some("dl-9"),
    );
    let mut wire = wire_entry("llm:leak.gguf", &weights);
    wire.provenance = Some(prov);
    let auth = AuthConfig {
        mode: AuthMode::Bearer,
        api_key_env: KEY_ENV.to_owned(),
        jwt: AuthConfig::default().jwt,
    };
    // Caller-selected registry DB location must never reach the wire.
    let app = auth_app(auth, vec![wire], Some(db_dir.clone()));
    let server = TestServer::start(salvo_app::router(&app)).await;
    for path in ["/v1/models", "/v1/capabilities"] {
        let mut request = TestServer::client().get(server.url(path));
        request = request.header("Authorization", "Bearer prov-leak-secret");
        let response = server.request(request).await;
        assert_eq!(response.status, StatusCode::OK);
        let body = response.text();
        if path == "/v1/models" {
            assert!(body.contains("llm:leak.gguf"), "model served");
        }
        assert!(!body.contains("prov-leak-secret"), "token value leaked");
        assert!(!body.contains("user:secret"), "userinfo leaked");
        assert!(!body.contains("?token="), "query credential leaked");
        assert!(
            !body.contains(&db_dir.display().to_string()),
            "registry DB path leaked"
        );
    }
    routes::set_env_var(KEY_ENV, None);
    let _ = std::fs::remove_dir_all(&db_dir);
    let _ = std::fs::remove_dir_all(&secrets_dir);
    server.shutdown().await;
}
