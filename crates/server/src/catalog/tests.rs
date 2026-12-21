use super::*;
use honkbox_api_types::{ModelCatalog, ModelCatalogEntry};

const GIB: u64 = 1024 * 1024 * 1024;

/// Snapshot helper (no header metadata — pills need bytes only).
fn snapshot_entry(kind: ModelKind, path: &str, bytes: u64) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        id: path.trim_start_matches('/').to_owned(),
        slug: path.trim_start_matches('/').to_owned(),
        kind,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        modality: honkbox_api_types::ModelModalities {
            input: Vec::new(),
            output: Vec::new(),
        },
        capabilities: honkbox_api_types::ModelCapabilities::for_kind(kind),
        category: "root".to_owned(),
        path: path.to_owned(),
        bytes,
        metadata: None,
        components: Vec::new(),
    }
}

fn snapshot(entries: Vec<ModelCatalogEntry>) -> ModelCatalog {
    ModelCatalog {
        object: "list".to_owned(),
        data: entries,
    }
}

/// The checked-in manifest parses, stays ≤30 entries, and every row is
/// complete (ids unique, dates current, review fields filled).
#[test]
fn manifest_is_valid_and_bounded() {
    let manifest = manifest();
    assert!(!manifest.is_empty(), "manifest must not be empty");
    assert!(manifest.len() <= 30, "≤30 entries per the NEW-5 review");
    let mut ids: Vec<&str> = Vec::new();
    for entry in manifest {
        assert_ne!(entry.id.len(), 0);
        assert_ne!(entry.repo.len(), 0);
        assert!(entry.repo.split_once('/').is_some(), "repo is owner/name");
        assert_ne!(entry.file.len(), 0);
        assert_ne!(entry.quant.len(), 0);
        assert_ne!(entry.license.len(), 0);
        assert_ne!(entry.notes.len(), 0);
        assert!(
            matches!(entry.verified_date.as_str(), "2026-11" | "2026-12"),
            "verified this release: {}",
            entry.verified_date
        );
        assert!(matches!(
            entry.kind,
            ModelKind::Llm | ModelKind::Sd | ModelKind::Stt | ModelKind::Tts | ModelKind::Upscaler
        ));
        ids.push(&entry.id);
    }
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), manifest.len(), "ids unique");
}

/// Per-kind estimate factors: llm ×1.35, sd +2.5 GiB, stt/tts ×1.25,
/// video upscaler = file size + frame-scaled activation term.
#[test]
fn est_vram_per_kind_factors() {
    assert_eq!(est_vram_bytes(ModelKind::Llm, 100), 135);
    assert_eq!(est_vram_bytes(ModelKind::Stt, 100), 125);
    assert_eq!(est_vram_bytes(ModelKind::Tts, 100), 125);
    assert_eq!(est_vram_bytes(ModelKind::Sd, 1024), 1024 + 2_684_354_560);
    assert_eq!(
        est_vram_bytes(ModelKind::Sd, 4 * GIB),
        4 * GIB + 2_684_354_560
    );
    let upscaler = est_vram_bytes(ModelKind::Upscaler, 1000);
    assert_eq!(
        upscaler,
        honkbox_sd_core::video_upscale::video_upscale_vram_bytes(
            1000,
            honkbox_sd_core::video_upscale::DEFAULT_TEMPORAL_CHUNK_SIZE,
            1024,
            1024,
            honkbox_sd_core::video_upscale::VIDEO_LATENT_CHANNELS,
        )
    );
    assert!(upscaler > 1000, "activation term is added");
    // Saturating, never wrapping/panicking.
    assert_eq!(est_vram_bytes(ModelKind::Llm, u64::MAX), u64::MAX);
    assert_eq!(est_vram_bytes(ModelKind::Sd, u64::MAX), u64::MAX);
    assert_eq!(est_vram_bytes(ModelKind::Upscaler, u64::MAX), u64::MAX);
}

/// Pill boundaries: `est <= budget` ok, `bytes <= budget < est` slow,
/// `bytes > budget` fail — inclusive at both edges.
#[test]
fn pill_boundaries() {
    let (bytes, est) = (100, 135);
    assert_eq!(pill_for(bytes, est, 135), Pill::Ok);
    assert_eq!(pill_for(bytes, est, 134), Pill::Slow);
    assert_eq!(pill_for(bytes, est, 100), Pill::Slow);
    assert_eq!(pill_for(bytes, est, 99), Pill::Fail);
}

/// Merge: present entries carry the matched slug + bytes, absent ones
/// have no `local`; matching is by (kind, file name).
#[test]
fn merge_matches_present_and_absent() {
    let snap = snapshot(vec![
        snapshot_entry(
            ModelKind::Llm,
            "/models/llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            808,
        ),
        snapshot_entry(ModelKind::Stt, "/models/stt/ggml-base.bin", 147),
    ]);
    let list = build(&snap, None);
    let by_id = |id: &str| {
        list.data
            .iter()
            .find(|entry| entry.id == id)
            .unwrap_or_else(|| panic!("{id} in list"))
    };
    let llama = by_id("llama-3.2-1b-q4");
    let local = llama.local.as_ref().expect("llama present");
    assert_eq!(local.bytes, 808);
    assert!(local.slug.ends_with("Llama-3.2-1B-Instruct-Q4_K_M.gguf"));
    let whisper = by_id("whisper-base");
    let local = whisper.local.as_ref().expect("whisper present");
    assert_eq!(local.bytes, 147);
    assert!(local.slug.ends_with("ggml-base.bin"));
    // Same file name under the WRONG kind must not match.
    let wrong = snapshot(vec![snapshot_entry(
        ModelKind::Tts,
        "/models/tts/ggml-base.bin",
        147,
    )]);
    assert!(
        build(&wrong, None)
            .data
            .iter()
            .all(|entry| entry.id != "whisper-base" || entry.local.is_none())
    );
    // No matching file anywhere → no `local`.
    let flux = by_id("flux1-schnell-bf16");
    assert!(flux.local.is_none(), "flux absent from the snapshot");
}

/// Budget on: advisory fields present and correct; budget off: omitted
/// even when the file is present.
#[test]
fn budget_gates_advisory_fields() {
    let snap = snapshot(vec![snapshot_entry(
        ModelKind::Llm,
        "/models/llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        100,
    )]);
    // No budget: bytes only.
    let list = build(&snap, None);
    let local = &list
        .data
        .iter()
        .find(|e| e.id == "llama-3.2-1b-q4")
        .expect("entry")
        .local;
    let local = local.as_ref().expect("present");
    assert_eq!(local.est_vram_bytes, None);
    assert_eq!(local.pill, None);
    // Budget 135: green at the boundary.
    let list = build(&snap, Some(135));
    let local = list
        .data
        .iter()
        .find(|e| e.id == "llama-3.2-1b-q4")
        .expect("entry")
        .local
        .as_ref()
        .expect("present");
    assert_eq!(local.est_vram_bytes, Some(135));
    assert_eq!(local.pill, Some(Pill::Ok));
    // Budget 134: yellow.
    let list = build(&snap, Some(134));
    let local = list
        .data
        .iter()
        .find(|e| e.id == "llama-3.2-1b-q4")
        .expect("entry")
        .local
        .as_ref()
        .expect("present");
    assert_eq!(local.pill, Some(Pill::Slow));
    // Budget 99: red.
    let list = build(&snap, Some(99));
    let local = list
        .data
        .iter()
        .find(|e| e.id == "llama-3.2-1b-q4")
        .expect("entry")
        .local
        .as_ref()
        .expect("present");
    assert_eq!(local.pill, Some(Pill::Fail));
}

/// Output sorted by id; envelope shape matches the other lists.
#[test]
fn output_sorted_with_envelope() {
    let list = build(&snapshot(Vec::new()), None);
    assert_eq!(list.object, "list");
    let mut ids: Vec<&str> = list.data.iter().map(|entry| entry.id.as_str()).collect();
    assert!(ids.is_sorted(), "entries sorted by id");
    let sorted = ids.clone();
    ids.sort_unstable();
    assert_eq!(ids, sorted);
}

/// Upscaler license-manifest gate (TASK-upscale-license-manifest): the two
/// landed ESRGAN rows resolve by (kind, file name) with BSD-3-Clause
/// attribution; an unlisted weight has no record (local-only path, never a
/// curated grant).
#[test]
fn upscaler_license_rows_key_on_landed_manifest() {
    for file in ["RealESRGAN_x4plus.pth", "RealESRGAN_x4plus_anime_6B.pth"] {
        let record = licenses::record_for_entry("upscaler", file)
            .unwrap_or_else(|| panic!("upscaler row for {file} must resolve"));
        assert_eq!(record.license, "BSD-3-Clause", "license for {file}");
        assert!(
            record
                .attribution_text
                .as_deref()
                .is_some_and(|text| text.contains("Real-ESRGAN")),
            "attribution for {file}"
        );
    }
    assert!(
        licenses::record_for_entry("upscaler", "UnlistedUpscaler_v9.pth").is_none(),
        "unlisted upscaler must have no curated record"
    );
}

/// The lookup matches every name an entry declares, so a secondary upscaler
/// alias resolves the landed ESRGAN row instead of the local-only fallback.
#[test]
fn upscaler_alias_resolves_the_landed_manifest_row() {
    let mut entry = snapshot_entry(
        ModelKind::Upscaler,
        "/models/upscale_models/RealESRGAN_x4plus.pth",
        1,
    );
    entry.id = "realesrgan-x4plus".to_owned();
    entry.slug = "comfy:upscale_models/RealESRGAN_x4plus.pth".to_owned();
    entry.aliases = vec!["realesrgan-x4plus".to_owned(), "esrgan".to_owned()];
    let catalog = snapshot(vec![entry]);
    let alias = licenses::record_for_slug("esrgan", &catalog).expect("alias record");
    assert_eq!(alias.license, "BSD-3-Clause");
}

/// The 7 legal/lineage fields project verbatim from the manifest onto the
/// public DTO (TASK-curated-model-docs-and-lineage-labels), including the
/// empty-`commercial_terms` -> `None` mapping.
#[test]
fn lineage_fields_project_onto_catalog_entry() {
    let list = build(&snapshot(Vec::new()), None);
    let find = |id: &str| {
        list.data
            .iter()
            .find(|e| e.id == id)
            .unwrap_or_else(|| panic!("{id} missing"))
    };

    let llama = find("llama-3.2-1b-q4");
    assert_eq!(llama.license_url, None);
    assert_eq!(llama.territory, None);
    assert_eq!(llama.commercial_terms.as_deref(), Some("commercial"));
    assert!(!llama.gated);
    assert_eq!(
        llama.source_url.as_deref(),
        Some("https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF")
    );
    assert_eq!(llama.sha256, None);
    assert_eq!(llama.attribution_text, None);

    let qwen = find("qwen2.5-0.5b-q4");
    assert_eq!(
        qwen.license_url.as_deref(),
        Some("https://spdx.org/licenses/Apache-2.0.html")
    );

    let hunyuan = find("hunyuan3d-2.1");
    assert_eq!(hunyuan.territory.as_deref(), Some("excludes-eu-uk-kr"));

    let flux2 = find("flux2-dev-vae");
    assert!(flux2.gated);
    assert_eq!(flux2.commercial_terms.as_deref(), Some("non-commercial"));

    let zero = find("zero123plus-v1.2");
    assert_eq!(
        zero.attribution_text.as_deref(),
        Some("Zero123++ (sudo-ai/zero123plus-v1.2), CC BY-NC 4.0")
    );
    assert_eq!(
        zero.license_url.as_deref(),
        Some("https://creativecommons.org/licenses/by-nc/4.0/")
    );
}

/// The curated Muse-Glimmer row (G-L2): `muse_glimmer` family via the
/// registry mapping, Apache-2.0 with an SPDX terms URL, and honest
/// unknowns — no published digest, no measurement claims.
#[test]
fn muse_glimmer_row_is_licensed_and_undigested() {
    let list = build(&snapshot(Vec::new()), None);
    let glimmer = list
        .data
        .iter()
        .find(|e| e.id == "muse-glimmer-30b-q4")
        .unwrap_or_else(|| panic!("muse-glimmer-30b-q4 missing"));
    assert_eq!(glimmer.repo, "meta-models/Muse-Glimmer-30B-GGUF");
    assert_eq!(glimmer.file, "Muse-Glimmer-30B-Q4_K_M.gguf");
    assert_eq!(glimmer.kind, ModelKind::Llm);
    assert_eq!(glimmer.quant, "Q4_K_M");
    assert_eq!(glimmer.license, "apache-2.0");
    assert_eq!(
        glimmer.license_url.as_deref(),
        Some("https://spdx.org/licenses/Apache-2.0.html")
    );
    assert_eq!(
        glimmer.source_url.as_deref(),
        Some("https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF")
    );
    // Honesty: no digest is claimed and no measurement-backed assertion is
    // implied (sha256 stays None; notes say text-only until the vision slice).
    assert_eq!(glimmer.sha256, None);
    assert!(glimmer.notes.contains("muse_glimmer"));
    assert!(glimmer.notes.contains("text-only"));
}
