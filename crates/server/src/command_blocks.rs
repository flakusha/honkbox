//! Static command-block catalog: the contract half of stage admission.
//!
//! These descriptors declare typed ports, effects, limits, and verification
//! state for already-served routes. They do NOT execute commands, reserve the
//! GPU slot, or promote a block to runtime-available — registration is an
//! honest, contract-only claim (see `BlockVerificationState::Registered`).
#[path = "command_blocks/registry.rs"]
mod registry;

use std::sync::LazyLock;

use honkbox_api_types::{
    BlockDescriptor, BlockEffect, BlockLimits, BlockPortType, BlockRef, BlockRequirement,
    BlockValue, BlockVerification, BlockVerificationState, CommandBlocksCapability, PortDescriptor,
    ScenarioDescriptor, ScenarioDescriptorList,
};

use registry::BlockRegistry;
#[cfg(test)]
use registry::{RegistryError, hash_block, hash_scenario};
pub(crate) use registry::{canonical, evaluate_block_availability, evaluate_scenario_availability};

pub(super) const SCHEMA_VERSION: u32 = 1;
/// Scenario catalog wire schema. No scenario is registered yet.
pub(super) const SCENARIO_SCHEMA_VERSION: u32 = 1;

static REGISTRY: LazyLock<BlockRegistry> = LazyLock::new(|| {
    BlockRegistry::from_descriptors(
        vec![generate_block(), edit_block(), resize_block()],
        vec![refine_scenario()],
    )
    .expect("built-in command-block registry must be valid")
});

/// Registered descriptors, sorted by `(id, version)` so the HTTP response is
/// byte-stable across processes. A duplicate key with a different digest is
/// a startup failure, never an ambiguous catalog.
pub(super) static BLOCKS: LazyLock<Vec<BlockDescriptor>> =
    LazyLock::new(|| REGISTRY.blocks().to_vec());

/// Scenario descriptors: none registered until an executor + fixture land.
pub(super) static SCENARIOS: LazyLock<Vec<ScenarioDescriptor>> =
    LazyLock::new(|| REGISTRY.scenarios().to_vec());

/// Look up one descriptor by stable id (lowest/only version).
pub(super) fn by_id(id: &str) -> Option<&'static BlockDescriptor> {
    BLOCKS.iter().find(|block| block.id == id)
}

/// Look up one exact `(id, version)`; no implicit "latest" resolution.
pub(super) fn by_version(id: &str, version: &str) -> Option<&'static BlockDescriptor> {
    REGISTRY.by_version(id, version)
}

/// Look up one exact scenario version; none exists until an executor lands.
pub(super) fn by_scenario_version(id: &str, version: &str) -> Option<&'static ScenarioDescriptor> {
    REGISTRY.by_scenario_version(id, version)
}

/// Scenario catalog envelope; empty today, never fabricated from blocks.
pub(super) fn scenarios() -> ScenarioDescriptorList {
    ScenarioDescriptorList {
        schema_version: SCENARIO_SCHEMA_VERSION,
        scenarios: SCENARIOS.clone(),
    }
}

/// Additive capability block derived from the catalogs, never from prose.
pub(super) fn capability() -> CommandBlocksCapability {
    REGISTRY.capability()
}

/// Force catalog validation at startup: duplicate ids with different
/// digests, non-canonical hashes, and unbounded fields panic loudly before
/// any route can serve them.
pub(crate) fn validate_registry() {
    let _ = &*REGISTRY;
    let _ = &*BLOCKS;
    let _ = &*SCENARIOS;
    for block in BLOCKS.iter() {
        assert!(
            block.verification.state == BlockVerificationState::Registered
                && block.verification.evidence.is_empty(),
            "{}:{} claims runtime evidence without a fixture",
            block.id,
            block.version
        );
    }
}

fn port(name: &str, port_type: BlockPortType, required: bool) -> PortDescriptor {
    PortDescriptor {
        name: name.to_owned(),
        port_type,
        required,
        default: None,
        max_items: None,
        media: None,
    }
}

fn with_default(mut port: PortDescriptor, default: BlockValue) -> PortDescriptor {
    port.default = Some(default);
    port
}

fn with_items(mut port: PortDescriptor, max_items: u32) -> PortDescriptor {
    port.max_items = Some(max_items);
    port
}

fn with_media(mut port: PortDescriptor, media: &str) -> PortDescriptor {
    port.media = Some(media.to_owned());
    port
}

fn registered() -> BlockVerification {
    BlockVerification {
        state: BlockVerificationState::Registered,
        evidence: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)] // fixed descriptor shape mirrors the block wire contract
fn descriptor(
    id: &str,
    title: &str,
    description: &str,
    inputs: Vec<PortDescriptor>,
    outputs: Vec<PortDescriptor>,
    effects: Vec<BlockEffect>,
    requirements: Vec<BlockRequirement>,
    resource_profile: &str,
    limits: BlockLimits,
) -> BlockDescriptor {
    BlockDescriptor {
        id: id.to_owned(),
        version: "1".to_owned(),
        sha256: String::new(),
        title: title.to_owned(),
        description: description.to_owned(),
        inputs,
        outputs,
        effects,
        resource_profile: resource_profile.to_owned(),
        requirements,
        retryable: true,
        cancellable: true,
        limits,
        verification: registered(),
        availability: None,
    }
}

/// Contract of `POST /v1/images/generations`. Limits mirror the route's
/// validation: <=2048px edge (`sd-core::MAX_EDGE`), n clamped to [1, 4],
/// steps [1, 100], `cfg_scale` [1, 30].
fn generate_block() -> BlockDescriptor {
    descriptor(
        "image.generate",
        "Text-to-image generation",
        "Contract of POST /v1/images/generations; artifact mode writes job bundles",
        vec![
            port("prompt", BlockPortType::Text, true),
            port("model", BlockPortType::Model, false),
            with_default(
                port("size", BlockPortType::Text, false),
                BlockValue::Text {
                    value: "1024x1024".to_owned(),
                },
            ),
            with_default(
                port("n", BlockPortType::U64, false),
                BlockValue::U64 { value: 1 },
            ),
            port("steps", BlockPortType::U64, false),
            port("cfg_scale", BlockPortType::Number, false),
            port("seed", BlockPortType::U64, false),
            with_default(
                port("output_format", BlockPortType::Enum, false),
                BlockValue::Enum {
                    value: "png".to_owned(),
                },
            ),
        ],
        vec![with_items(
            port("artifacts", BlockPortType::ArtifactList, true),
            4,
        )],
        vec![BlockEffect::ArtifactWrite, BlockEffect::GpuWork],
        vec![
            BlockRequirement::SdPipeline,
            BlockRequirement::ArtifactStore,
        ],
        "sd.gpu.v1",
        BlockLimits {
            max_edge_px: Some(2048),
            max_outputs: Some(4),
            max_steps: Some(100),
            max_cfg: Some(30.0),
            max_artifacts: Some(4),
            max_total_pixels: None,
        },
    )
}

/// Contract of `POST /v1/images/edits`: an input artifact plus a prompt.
fn edit_block() -> BlockDescriptor {
    descriptor(
        "image.edit",
        "Image-conditioned generation",
        "Contract of POST /v1/images/edits; input artifact + prompt -> job bundle",
        vec![
            with_media(port("image", BlockPortType::Artifact, true), "image/png"),
            port("prompt", BlockPortType::Text, true),
            port("mask", BlockPortType::Artifact, false),
            with_default(
                port("size", BlockPortType::Text, false),
                BlockValue::Text {
                    value: "1024x1024".to_owned(),
                },
            ),
            port("seed", BlockPortType::U64, false),
        ],
        vec![with_items(
            port("artifacts", BlockPortType::ArtifactList, true),
            4,
        )],
        vec![BlockEffect::ArtifactWrite, BlockEffect::GpuWork],
        vec![
            BlockRequirement::SdPipeline,
            BlockRequirement::ArtifactStore,
        ],
        "sd.gpu.v1",
        BlockLimits {
            max_edge_px: Some(2048),
            max_outputs: Some(4),
            max_steps: Some(100),
            max_cfg: Some(30.0),
            max_artifacts: Some(4),
            max_total_pixels: None,
        },
    )
}

/// Contract of one `resize` command on `POST /v1/image-ops`. No upscaler or
/// arbitrary-angle rotation is advertised — those routes reject them.
fn resize_block() -> BlockDescriptor {
    descriptor(
        "image.resize",
        "Deterministic image resize",
        "Contract of POST /v1/image-ops with a single resize command (Lanczos3)",
        vec![
            with_media(port("image", BlockPortType::Artifact, true), "image/png"),
            port("width", BlockPortType::U64, true),
            port("height", BlockPortType::U64, true),
            with_default(
                port("output_format", BlockPortType::Enum, false),
                BlockValue::Enum {
                    value: "png".to_owned(),
                },
            ),
        ],
        vec![with_items(
            port("artifacts", BlockPortType::ArtifactList, true),
            8,
        )],
        vec![BlockEffect::ArtifactWrite, BlockEffect::CpuWork],
        vec![BlockRequirement::ArtifactStore, BlockRequirement::CpuOps],
        "image.cpu.v1",
        BlockLimits {
            max_edge_px: Some(8192),
            max_total_pixels: Some(16_777_216),
            max_artifacts: Some(8),
            max_outputs: None,
            max_steps: None,
            max_cfg: None,
        },
    )
}

/// Linear three-stage scenario: `image.generate@1 -> image.resize@1 -> image.edit@1`.
/// Registered with honest `Registered` verification until its conformance test runs.
fn refine_scenario() -> ScenarioDescriptor {
    ScenarioDescriptor {
        id: "image.refine".to_owned(),
        version: "1".to_owned(),
        sha256: String::new(),
        title: "Generate, resize, and refine image".to_owned(),
        description: "Linear chain: image.generate@1 -> image.resize@1 -> image.edit@1".to_owned(),
        blocks: vec![
            BlockRef {
                id: "image.generate".to_owned(),
                version: "1".to_owned(),
            },
            BlockRef {
                id: "image.resize".to_owned(),
                version: "1".to_owned(),
            },
            BlockRef {
                id: "image.edit".to_owned(),
                version: "1".to_owned(),
            },
        ],
        slots: vec![
            port("prompt", BlockPortType::Text, true),
            port("edit_prompt", BlockPortType::Text, false),
            port("model", BlockPortType::Model, false),
            with_default(
                port("size", BlockPortType::Text, false),
                BlockValue::Text {
                    value: "512x512".to_owned(),
                },
            ),
            port("width", BlockPortType::U64, true),
            port("height", BlockPortType::U64, true),
            port("seed", BlockPortType::U64, false),
            port("steps", BlockPortType::U64, false),
            port("cfg_scale", BlockPortType::Number, false),
            with_default(
                port("output_format", BlockPortType::Enum, false),
                BlockValue::Enum {
                    value: "png".to_owned(),
                },
            ),
        ],
        outputs: vec![with_items(
            port("artifacts", BlockPortType::ArtifactList, true),
            4,
        )],
        resource_envelope: "sd.gpu.v1".to_owned(),
        verification: registered(),
        availability: None,
    }
}

#[cfg(test)]
#[path = "command_blocks/tests.rs"]
mod tests;
