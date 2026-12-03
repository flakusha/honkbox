//! Static command-block catalog: the contract half of stage admission.
//!
//! These descriptors declare typed ports, effects, limits, and verification
//! state for already-served routes. They do NOT execute commands, reserve the
//! GPU slot, or promote a block to runtime-available — registration is an
//! honest, contract-only claim (see `BlockVerificationState::Registered`).
// size-allow: 400

use std::fmt::Write as _;
use std::sync::LazyLock;

use honkbox_api_types::{
    BlockDescriptor, BlockEffect, BlockLimits, BlockPortType, BlockRequirement, BlockValue,
    BlockVerification, BlockVerificationState, CommandBlocksCapability, PortDescriptor,
    ScenarioDescriptor, ScenarioDescriptorList,
};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub(super) const SCHEMA_VERSION: u32 = 1;
/// Scenario catalog wire schema. No scenario is registered yet.
pub(super) const SCENARIO_SCHEMA_VERSION: u32 = 1;

/// Bounds enforced at registry construction (fail startup, never clamp).
const MAX_ID_LEN: usize = 128;
const MAX_VERSION_LEN: usize = 32;
const MAX_TEXT_LEN: usize = 4096;
const MAX_VEC_LEN: usize = 64;
const MAX_EVIDENCE_LEN: usize = 64;

/// Registered descriptors, sorted by `(id, version)` so the HTTP response is
/// byte-stable across processes. A duplicate key with a different digest is
/// a startup failure, never an ambiguous catalog.
pub(super) static BLOCKS: LazyLock<Vec<BlockDescriptor>> = LazyLock::new(build_blocks);

/// Scenario descriptors: none registered until an executor + fixture land.
pub(super) static SCENARIOS: LazyLock<Vec<ScenarioDescriptor>> = LazyLock::new(Vec::new);

fn build_blocks() -> Vec<BlockDescriptor> {
    let mut blocks = vec![generate_block(), edit_block(), resize_block()];
    blocks.sort_by(|a, b| (&a.id, &a.version).cmp(&(&b.id, &b.version)));
    let mut seen: BTreeMap<(String, String), String> = BTreeMap::new();
    for block in &mut blocks {
        block.sha256 = hash(block);
        let key = (block.id.clone(), block.version.clone());
        if let Some(previous) = seen.insert(key.clone(), block.sha256.clone()) {
            assert_eq!(previous, block.sha256, "conflicting contract for {key:?}");
        }
    }
    blocks
}

/// Look up one descriptor by stable id (lowest/only version).
pub(super) fn by_id(id: &str) -> Option<&'static BlockDescriptor> {
    BLOCKS.iter().find(|block| block.id == id)
}

/// Look up one exact `(id, version)`; no implicit "latest" resolution.
pub(super) fn by_version(id: &str, version: &str) -> Option<&'static BlockDescriptor> {
    BLOCKS
        .iter()
        .find(|block| block.id == id && block.version == version)
}

/// Look up one exact scenario version; none exists until an executor lands.
pub(super) fn by_scenario_version(id: &str, version: &str) -> Option<&'static ScenarioDescriptor> {
    SCENARIOS
        .iter()
        .find(|scenario| scenario.id == id && scenario.version == version)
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
    CommandBlocksCapability {
        schema_version: SCHEMA_VERSION,
        blocks: BLOCKS
            .iter()
            .map(|block| format!("{}@{}", block.id, block.version))
            .collect(),
        scenarios: SCENARIOS
            .iter()
            .map(|scenario| format!("{}@{}", scenario.id, scenario.version))
            .collect(),
    }
}

/// Force catalog validation at startup: duplicate ids with different
/// digests, non-canonical hashes, and unbounded fields panic loudly before
/// any route can serve them.
pub(crate) fn validate_registry() {
    let _ = &*BLOCKS;
    let _ = &*SCENARIOS;
    for block in BLOCKS.iter() {
        assert!(
            is_lowercase_hex(&block.sha256),
            "{}:{} has a non-canonical digest",
            block.id,
            block.version
        );
        assert!(block.id.len() <= MAX_ID_LEN, "{}: id too long", block.id);
        assert!(
            block.version.len() <= MAX_VERSION_LEN,
            "{}: version too long",
            block.id
        );
        assert!(
            block.title.len() <= MAX_TEXT_LEN,
            "{}: title too long",
            block.id
        );
        assert!(
            block.description.len() <= MAX_TEXT_LEN,
            "{}: description too long",
            block.id
        );
        assert!(
            block.inputs.len() <= MAX_VEC_LEN && block.outputs.len() <= MAX_VEC_LEN,
            "{}: too many ports",
            block.id
        );
        assert!(
            block.verification.evidence.len() <= MAX_EVIDENCE_LEN,
            "{}: too much evidence",
            block.id
        );
        assert!(
            block.verification.state == BlockVerificationState::Registered
                && block.verification.evidence.is_empty(),
            "{}:{} claims runtime evidence without a fixture",
            block.id,
            block.version
        );
        for port in block.inputs.iter().chain(block.outputs.iter()) {
            assert!(port.name.len() <= MAX_ID_LEN, "{}: port too long", block.id);
            if let Some(BlockValue::Text { value }) = &port.default {
                assert!(
                    value.chars().count() <= MAX_TEXT_LEN,
                    "{}:{} default text too long",
                    block.id,
                    port.name
                );
            }
            if let Some(BlockValue::ArtifactList { artifact_ids }) = &port.default {
                assert!(
                    artifact_ids.len() <= MAX_VEC_LEN,
                    "{}:{} default list too long",
                    block.id,
                    port.name
                );
            }
        }
    }
}

fn is_lowercase_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
/// Canonical JSON: object keys sorted by UTF-8 byte order, array order kept.
/// Shared with the command planner, whose hashes are taken over the same form.
pub(crate) fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for key in keys {
                out.insert(key.clone(), canonical(&map[key]));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

/// SHA-256 over the canonical descriptor with `sha256` zeroed. Recomputable
/// by any consumer from the received wire form — no hidden input.
fn hash(descriptor: &BlockDescriptor) -> String {
    let mut value = serde_json::to_value(descriptor).expect("serialize block descriptor");
    value["sha256"] = Value::String(String::new());
    let bytes = serde_json::to_vec(&canonical(&value)).expect("serialize canonical descriptor");
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        write!(&mut out, "{byte:02x}").expect("write hex digest");
    }
    out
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

#[cfg(test)]
#[path = "command_blocks/tests.rs"]
mod tests;
