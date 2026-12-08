//! Component/base provenance edges from local evidence
//! (`TASK-model-provenance-contract`): split-GGUF parts, base-model tags
//! and adapter kinds, with the restrictive-parent ambiguity helper.

use honkbox_api_types::{ModelProvenanceComponent, ModelProvenanceRelation};

use honkbox_registry::provenance::ProvenanceRecord;

/// Component/base edges from the local evidence: split-GGUF parts are
/// `component_of` (required), a raw base-model tag is `derived_from`, and
/// adapter kinds are `adapter_for`. A component's own (permissive) license
/// never relabels the composite: the composite's curated record stays
/// authoritative, so components carry no license override of their parent.
pub(super) fn components_for(
    entry: &honkbox_registry::CatalogEntry,
    record: &ProvenanceRecord,
) -> Vec<ModelProvenanceComponent> {
    let mut out = Vec::new();
    for part in &entry.components {
        out.push(ModelProvenanceComponent {
            slug: part.slug.clone(),
            role: "split_part".to_owned(),
            relation: ModelProvenanceRelation::ComponentOf,
            required: true,
            revision: None,
            sha256: None,
            license: None,
        });
    }
    if let Some(base) = &record.base_model {
        out.push(ModelProvenanceComponent {
            slug: base.clone(),
            role: "base_model".to_owned(),
            relation: ModelProvenanceRelation::DerivedFrom,
            required: false,
            revision: None,
            sha256: None,
            license: None,
        });
    }
    if is_adapter(entry.kind) {
        out.push(ModelProvenanceComponent {
            slug: entry.slug.clone(),
            role: "adapter".to_owned(),
            relation: ModelProvenanceRelation::AdapterFor,
            required: false,
            revision: record.revision.clone(),
            sha256: record.file_sha256.clone(),
            license: None,
        });
    }
    out
}

/// Adapter kinds: an adapter with an unknown base is ambiguous
/// (restrictive-parent edge helper for the identity downgrade).
pub(super) fn is_adapter(kind: honkbox_registry::ModelKind) -> bool {
    matches!(
        kind,
        honkbox_registry::ModelKind::Lora
            | honkbox_registry::ModelKind::IpAdapter
            | honkbox_registry::ModelKind::ControlLora
    )
}
