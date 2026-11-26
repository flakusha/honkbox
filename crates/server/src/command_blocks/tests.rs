use super::*;

#[test]
fn catalog_is_sorted_closed_and_self_hashed() {
    let ids: Vec<&str> = BLOCKS.iter().map(|block| block.id.as_str()).collect();
    assert_eq!(ids, ["image.edit", "image.generate", "image.resize"]);
    for block in BLOCKS.iter() {
        assert_eq!(block.sha256, hash(block), "{}", block.id);
        assert_eq!(block.sha256.len(), 64);
        assert_eq!(block.verification.state, BlockVerificationState::Registered);
        assert!(block.verification.evidence.is_empty());
        for port in block.inputs.iter().chain(block.outputs.iter()) {
            if let Some(default) = &port.default {
                let kind = match default {
                    BlockValue::Text { .. } => BlockPortType::Text,
                    BlockValue::Number { .. } => BlockPortType::Number,
                    BlockValue::U64 { .. } => BlockPortType::U64,
                    BlockValue::Bool { .. } => BlockPortType::Bool,
                    BlockValue::Enum { .. } => BlockPortType::Enum,
                    BlockValue::Model { .. } => BlockPortType::Model,
                    BlockValue::Artifact { .. } => BlockPortType::Artifact,
                    BlockValue::ArtifactList { .. } => BlockPortType::ArtifactList,
                };
                assert_eq!(kind, port.port_type, "{}:{}", block.id, port.name);
            }
        }
    }
}

#[test]
fn capability_is_derived_from_registered_catalogs() {
    validate_registry();
    let capability = capability();
    assert_eq!(capability.schema_version, SCHEMA_VERSION);
    assert_eq!(
        capability.blocks,
        ["image.edit@1", "image.generate@1", "image.resize@1"]
    );
    assert!(capability.scenarios.is_empty());
    assert!(scenarios().scenarios.is_empty());
    assert!(by_version("image.generate", "2").is_none());
}
