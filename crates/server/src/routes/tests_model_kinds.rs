//! Server catalog projection for the 8 registry-native model kinds: each
//! projects through `catalog_entry` / `modality_for` into the expected
//! `ModelCatalogEntry` (kind, wire string, modality, capabilities).
//! Synthetic `CatalogEntry` fixtures over per-test tmp dirs — no weights,
//! no downloads, no GPU.

use super::bindings::ModelBindings;
use super::catalog::catalog_entry;
use honkbox_api_types::{ModelCapabilities, ModelCatalogEntry, ModelKind, ModelModalities};

/// Synthetic registry `CatalogEntry` with `path` inside a per-test tmp dir
/// (removed first so reruns never see a stale dir). The file holds one
/// fixture byte: `catalog_entry` only stats the parent dir for a sibling
/// mmproj, never the weights.
fn tmp_entry(
    tag: &str,
    file: &str,
    category: &str,
    kind: honkbox_registry::ModelKind,
) -> honkbox_registry::CatalogEntry {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-model-kind-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("test dir");
    let path = dir.join(file);
    std::fs::write(&path, b"fixture").expect("fixture file");
    honkbox_registry::CatalogEntry {
        slug: format!("comfy:{category}/{file}"),
        kind,
        category: category.to_owned(),
        path,
        bytes: 64,
        metadata: None,
        detection: None,
        components: Vec::new(),
    }
}

/// Project one registry kind and assert the full DTO surface: the slug and
/// bytes ride through, the kind serializes to its wire string, and the
/// nested `modality` plus capabilities match the kind defaults. The tmp dir
/// is removed after the projection (the sibling-mmproj lookup already ran
/// inside `catalog_entry`).
#[allow(
    clippy::too_many_arguments,
    reason = "test helper projects the full DTO surface"
)]
fn check(
    tag: &str,
    file: &str,
    category: &str,
    registry_kind: honkbox_registry::ModelKind,
    kind: ModelKind,
    wire: &str,
    input: &[&str],
    output: &[&str],
) {
    let entry = tmp_entry(tag, file, category, registry_kind);
    let (slug, dir) = (
        entry.slug.clone(),
        entry
            .path
            .parent()
            .expect("tmp file has a parent")
            .to_owned(),
    );
    let record = super::provenance::record_for(&entry);
    let entry: ModelCatalogEntry =
        catalog_entry(entry, &ModelBindings::default(), Some(&record), false);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(entry.slug, slug, "{tag}: slug rides through");
    assert_eq!(entry.bytes, 64, "{tag}: bytes ride through");
    assert_eq!(entry.kind, kind, "{tag}: kind projects");
    assert_eq!(
        serde_json::to_string(&entry.kind).expect("kind serializes"),
        format!("\"{wire}\""),
        "{tag}: wire string"
    );
    let owned = |ss: &[&str]| ss.iter().map(ToString::to_string).collect::<Vec<_>>();
    assert_eq!(
        entry.modality,
        ModelModalities {
            input: owned(input),
            output: owned(output),
        },
        "{tag}: modality"
    );
    assert_eq!(
        entry.capabilities,
        ModelCapabilities::for_kind(kind),
        "{tag}: capabilities"
    );
}

#[test]
fn text_encoder_projects() {
    check(
        "text-encoder",
        "clip.safetensors",
        "text_encoders",
        honkbox_registry::ModelKind::TextEncoder,
        ModelKind::TextEncoder,
        "text-encoder",
        &["text"],
        &[],
    );
}

#[test]
fn tae_projects() {
    check(
        "tae",
        "tae.safetensors",
        "vae_approx",
        honkbox_registry::ModelKind::Tae,
        ModelKind::Tae,
        "tae",
        &[],
        &[],
    );
}

#[test]
fn vision_projector_projects() {
    check(
        "vision-projector",
        "mmproj-model-f16.gguf",
        "root",
        honkbox_registry::ModelKind::VisionProjector,
        ModelKind::VisionProjector,
        "vision-projector",
        &[],
        &[],
    );
}

#[test]
fn speculative_decoder_projects() {
    check(
        "speculative-decoder",
        "draft-eagle3.safetensors",
        "root",
        honkbox_registry::ModelKind::SpeculativeDecoder,
        ModelKind::SpeculativeDecoder,
        "speculative-decoder",
        &["text"],
        &["text"],
    );
}

#[test]
fn upscaler_projects() {
    check(
        "upscaler",
        "up.safetensors",
        "upscale_models",
        honkbox_registry::ModelKind::Upscaler,
        ModelKind::Upscaler,
        "upscaler",
        &["image"],
        &["image"],
    );
}

#[test]
fn control_lora_projects() {
    check(
        "control-lora",
        "ctrl.safetensors",
        "controlnet",
        honkbox_registry::ModelKind::ControlLora,
        ModelKind::ControlLora,
        "control-lora",
        &[],
        &[],
    );
}

#[test]
fn ip_adapter_projects() {
    check(
        "ip-adapter",
        "ip.safetensors",
        "controlnet",
        honkbox_registry::ModelKind::IpAdapter,
        ModelKind::IpAdapter,
        "ip-adapter",
        &[],
        &[],
    );
}

#[test]
fn unknown_projects() {
    check(
        "unknown",
        "mystery.safetensors",
        "extras",
        honkbox_registry::ModelKind::Unknown,
        ModelKind::Unknown,
        "unknown",
        &[],
        &[],
    );
}
