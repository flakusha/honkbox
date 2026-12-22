//! Unit tests for [`ModelCatalogEntry::matches_name`], the single predicate
//! behind every catalog resolution site (`openai_chat`, `swap`, `licenses`,
//! `model_fit`, `swap/bytes`): a request `model` value must match the served
//! `id`, the registry `slug`, or any declared alias — exactly and nothing
//! else, so an unknown name never silently resolves to another entry.

use super::{ModelCapabilities, ModelCatalogEntry, ModelKind, ModelMetadata, ModelModalities};

fn entry(id: &str, slug: &str, aliases: &[&str]) -> ModelCatalogEntry {
    ModelCatalogEntry {
        id: id.to_owned(),
        slug: slug.to_owned(),
        aliases: aliases.iter().map(|alias| (*alias).to_owned()).collect(),
        kind: ModelKind::Llm,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        modality: ModelModalities::empty(),
        capabilities: ModelCapabilities::for_kind(ModelKind::Llm),
        category: "root".to_owned(),
        path: format!("/models/{slug}"),
        bytes: 1,
        metadata: None,
        components: Vec::new(),
        provenance: None,
    }
}

#[test]
fn matches_by_id() {
    let entry = entry("qwen-chat", "llm:qwen-q4.gguf", &[]);
    assert!(entry.matches_name("qwen-chat"));
}

#[test]
fn matches_by_slug() {
    let entry = entry("qwen-chat", "llm:qwen-q4.gguf", &[]);
    assert!(entry.matches_name("llm:qwen-q4.gguf"));
}

#[test]
fn matches_by_any_alias() {
    let entry = entry("qwen-chat", "llm:qwen-q4.gguf", &["qwen4", "helper"]);
    assert!(entry.matches_name("qwen4"));
    assert!(entry.matches_name("helper"));
}

#[test]
fn unknown_name_does_not_match() {
    let entry = entry("qwen-chat", "llm:qwen-q4.gguf", &["qwen4"]);
    assert!(!entry.matches_name("gpt-4"));
}

#[test]
fn alias_prefix_does_not_match() {
    let entry = entry("qwen-chat", "llm:qwen-q4.gguf", &["flux-vae"]);
    // `"flux"` is a prefix of the alias but not equal to it.
    assert!(!entry.matches_name("flux"));
    assert!(!entry.matches_name("flux-"));
    // The full alias still matches.
    assert!(entry.matches_name("flux-vae"));
}

#[test]
fn id_and_slug_match_is_exact_case() {
    let entry = entry("Qwen-Chat", "llm:Qwen-Q4.gguf", &["Qwen4"]);
    // The predicate compares with `==` — no lowercasing, no trimming.
    assert!(!entry.matches_name("qwen-chat"));
    assert!(!entry.matches_name("qwen-chat "));
    assert!(!entry.matches_name(" qwen-chat"));
    assert!(!entry.matches_name("llm:qwen-q4.gguf"));
    assert!(!entry.matches_name("qwen4"));
}

#[test]
fn gguf_metadata_keeps_probed_arch_and_quant() {
    let meta = ModelMetadata::Gguf(super::GgufMetadata {
        version: 3,
        tensor_count: 4,
        name: None,
        architecture: Some("Qwen35".to_owned()),
        context_length: Some(262_144),
        file_type: Some(15),
        quant_label: Some("Q4_K_M".to_owned()),
        quantization_version: Some(2),
        general_type: None,
        family_id: Some("qwen35".to_owned()),
        probe_state: super::ProbeState::Ok,
    });
    let value = serde_json::to_value(&meta).expect("serialize metadata");
    assert_eq!(value["format"], "gguf");
    assert_eq!(value["architecture"], "Qwen35");
    assert_eq!(value["file_type"], 15);
    assert_eq!(value["quant_label"], "Q4_K_M");
    assert_eq!(value["family_id"], "qwen35");
    assert_eq!(value["probe_state"], "ok");
}

#[test]
fn unreadable_metadata_states_the_probe_outcome() {
    let meta = ModelMetadata::Unreadable(super::UnreadableMetadata {
        container: "gguf".to_owned(),
        probe_state: super::ProbeState::Failed,
    });
    let value = serde_json::to_value(&meta).expect("serialize metadata");
    assert_eq!(value["format"], "unreadable");
    assert_eq!(value["container"], "gguf");
    assert_eq!(value["probe_state"], "failed");
}
