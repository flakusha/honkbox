//! Immutable command-block and scenario registry with canonical digesting,
//! conflict rejection, and live availability evaluation separate from recorded
//! verification evidence.
// size-allow: 420

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

use honkbox_api_types::{
    BlockAvailability, BlockDescriptor, BlockEffect, BlockRequirement, BlockValue,
    BlockVerification, BlockVerificationState, CommandBlocksCapability, PortDescriptor,
    ScenarioDescriptor,
};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::SCHEMA_VERSION;

/// Bounds enforced at registry construction (fail closed, never clamp).
const MAX_ID_LEN: usize = 128;
const MAX_VERSION_LEN: usize = 32;
const MAX_TEXT_LEN: usize = 4096;
const MAX_VEC_LEN: usize = 64;
const MAX_EVIDENCE_LEN: usize = 64;

/// Hand-rolled registry construction error; conflicting bytes or invalid
/// descriptors fail startup or local-registry construction loudly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RegistryError {
    ConflictingDigest {
        id: String,
        version: String,
    },
    InvalidField {
        id: String,
        field: &'static str,
    },
    PortDefaultTypeMismatch {
        id: String,
        port: String,
    },
    InvalidVerification {
        id: String,
        version: String,
    },
    UnknownScenarioBlock {
        scenario: String,
        block_id: String,
        block_version: String,
    },
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConflictingDigest { id, version } => {
                write!(f, "conflicting contract digest for {id}@{version}")
            }
            Self::InvalidField { id, field } => {
                write!(f, "descriptor {id:?} has invalid field {field}")
            }
            Self::PortDefaultTypeMismatch { id, port } => {
                write!(
                    f,
                    "descriptor {id:?} port {port:?} default does not match port_type"
                )
            }
            Self::InvalidVerification { id, version } => {
                write!(f, "descriptor {id}@{version} has inconsistent verification")
            }
            Self::UnknownScenarioBlock {
                scenario,
                block_id,
                block_version,
            } => write!(
                f,
                "scenario {scenario:?} references unregistered block {block_id}@{block_version}"
            ),
        }
    }
}

impl std::error::Error for RegistryError {}

/// Immutable server-owned (or test-local) registry keyed by `(id, version)`.
#[derive(Debug, Clone)]
pub(crate) struct BlockRegistry {
    blocks: Vec<BlockDescriptor>,
    scenarios: Vec<ScenarioDescriptor>,
}

impl BlockRegistry {
    /// Validate, canonicalize, digest-verify, and freeze a set of block and
    /// scenario descriptors. Order-independent for non-semantic sets (`effects`,
    /// `requirements`) and descriptor list order.
    pub(crate) fn from_descriptors(
        mut raw_blocks: Vec<BlockDescriptor>,
        mut raw_scenarios: Vec<ScenarioDescriptor>,
    ) -> Result<Self, RegistryError> {
        for block in &mut raw_blocks {
            canonicalize_block(block);
            validate_block(block)?;
        }
        raw_blocks.sort_by(|a, b| (&a.id, &a.version).cmp(&(&b.id, &b.version)));
        let mut seen_blocks: BTreeMap<(String, String), String> = BTreeMap::new();
        let mut blocks = Vec::with_capacity(raw_blocks.len());
        for mut block in raw_blocks {
            let computed = hash_block(&block);
            if !block.sha256.is_empty() && block.sha256 != computed {
                return Err(RegistryError::ConflictingDigest {
                    id: block.id,
                    version: block.version,
                });
            }
            block.sha256 = computed;
            let key = (block.id.clone(), block.version.clone());
            if let Some(previous) = seen_blocks.insert(key, block.sha256.clone()) {
                if previous != block.sha256 {
                    return Err(RegistryError::ConflictingDigest {
                        id: block.id,
                        version: block.version,
                    });
                }
                continue;
            }
            blocks.push(block);
        }

        for scenario in &mut raw_scenarios {
            scenario.availability = None;
            validate_scenario(scenario, &seen_blocks)?;
        }
        raw_scenarios.sort_by(|a, b| (&a.id, &a.version).cmp(&(&b.id, &b.version)));
        let mut seen_scenarios: BTreeMap<(String, String), String> = BTreeMap::new();
        let mut scenarios = Vec::with_capacity(raw_scenarios.len());
        for mut scenario in raw_scenarios {
            let computed = hash_scenario(&scenario);
            if !scenario.sha256.is_empty() && scenario.sha256 != computed {
                return Err(RegistryError::ConflictingDigest {
                    id: scenario.id,
                    version: scenario.version,
                });
            }
            scenario.sha256 = computed;
            let key = (scenario.id.clone(), scenario.version.clone());
            if let Some(previous) = seen_scenarios.insert(key, scenario.sha256.clone()) {
                if previous != scenario.sha256 {
                    return Err(RegistryError::ConflictingDigest {
                        id: scenario.id,
                        version: scenario.version,
                    });
                }
                continue;
            }
            scenarios.push(scenario);
        }

        Ok(Self { blocks, scenarios })
    }

    pub(crate) fn blocks(&self) -> &[BlockDescriptor] {
        &self.blocks
    }

    pub(crate) fn scenarios(&self) -> &[ScenarioDescriptor] {
        &self.scenarios
    }

    #[allow(dead_code)] // exercised by unit tests and future callers
    pub(crate) fn by_version(&self, id: &str, version: &str) -> Option<&BlockDescriptor> {
        self.blocks
            .iter()
            .find(|block| block.id == id && block.version == version)
    }

    #[allow(dead_code)] // exercised by unit tests and future callers
    pub(crate) fn by_scenario_version(
        &self,
        id: &str,
        version: &str,
    ) -> Option<&ScenarioDescriptor> {
        self.scenarios
            .iter()
            .find(|scenario| scenario.id == id && scenario.version == version)
    }

    #[allow(dead_code)] // exercised by unit tests and global wrapper
    pub(crate) fn capability(&self) -> CommandBlocksCapability {
        CommandBlocksCapability {
            schema_version: SCHEMA_VERSION,
            blocks: self
                .blocks
                .iter()
                .map(|block| format!("{}@{}", block.id, block.version))
                .collect(),
            scenarios: self
                .scenarios
                .iter()
                .map(|scenario| format!("{}@{}", scenario.id, scenario.version))
                .collect(),
        }
    }
}

fn effect_key(effect: BlockEffect) -> &'static str {
    match effect {
        BlockEffect::ArtifactWrite => "artifact_write",
        BlockEffect::CpuWork => "cpu_work",
        BlockEffect::GpuWork => "gpu_work",
    }
}

fn requirement_key(req: BlockRequirement) -> &'static str {
    match req {
        BlockRequirement::ArtifactStore => "artifact_store",
        BlockRequirement::CpuOps => "cpu_ops",
        BlockRequirement::SdPipeline => "sd_pipeline",
    }
}

fn canonicalize_block(block: &mut BlockDescriptor) {
    block.availability = None;
    block.effects.sort_by_key(|effect| effect_key(*effect));
    block.effects.dedup();
    block.requirements.sort_by_key(|req| requirement_key(*req));
    block.requirements.dedup();
}

fn validate_verification(
    id: &str,
    version: &str,
    verification: &BlockVerification,
) -> Result<(), RegistryError> {
    if verification.evidence.len() > MAX_EVIDENCE_LEN {
        return Err(RegistryError::InvalidField {
            id: id.to_owned(),
            field: "verification.evidence",
        });
    }
    let needs_evidence = matches!(
        verification.state,
        BlockVerificationState::ConformanceRecorded
            | BlockVerificationState::RuntimeAvailable
            | BlockVerificationState::RuntimeVerified
    );
    if (needs_evidence && verification.evidence.is_empty())
        || (verification.state == BlockVerificationState::Registered
            && !verification.evidence.is_empty())
    {
        return Err(RegistryError::InvalidVerification {
            id: id.to_owned(),
            version: version.to_owned(),
        });
    }
    Ok(())
}

fn validate_ports(id: &str, ports: &[PortDescriptor]) -> Result<(), RegistryError> {
    if ports.len() > MAX_VEC_LEN {
        return Err(RegistryError::InvalidField {
            id: id.to_owned(),
            field: "ports",
        });
    }
    for port in ports {
        if port.name.is_empty() || port.name.len() > MAX_ID_LEN {
            return Err(RegistryError::InvalidField {
                id: id.to_owned(),
                field: "port.name",
            });
        }
        if let Some(default) = &port.default {
            if default.port_type() != port.port_type {
                return Err(RegistryError::PortDefaultTypeMismatch {
                    id: id.to_owned(),
                    port: port.name.clone(),
                });
            }
            match default {
                BlockValue::Text { value } if value.chars().count() > MAX_TEXT_LEN => {
                    return Err(RegistryError::InvalidField {
                        id: id.to_owned(),
                        field: "port.default",
                    });
                }
                BlockValue::Number { value } if !value.is_finite() => {
                    return Err(RegistryError::InvalidField {
                        id: id.to_owned(),
                        field: "port.default",
                    });
                }
                BlockValue::ArtifactList { artifact_ids } if artifact_ids.len() > MAX_VEC_LEN => {
                    return Err(RegistryError::InvalidField {
                        id: id.to_owned(),
                        field: "port.default",
                    });
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn validate_block(block: &BlockDescriptor) -> Result<(), RegistryError> {
    if block.id.is_empty() || block.id.len() > MAX_ID_LEN {
        return Err(RegistryError::InvalidField {
            id: block.id.clone(),
            field: "id",
        });
    }
    if block.version.is_empty() || block.version.len() > MAX_VERSION_LEN {
        return Err(RegistryError::InvalidField {
            id: block.id.clone(),
            field: "version",
        });
    }
    if block.title.len() > MAX_TEXT_LEN || block.description.len() > MAX_TEXT_LEN {
        return Err(RegistryError::InvalidField {
            id: block.id.clone(),
            field: "text",
        });
    }
    if block.limits.max_cfg.is_some_and(|cfg| !cfg.is_finite()) {
        return Err(RegistryError::InvalidField {
            id: block.id.clone(),
            field: "limits.max_cfg",
        });
    }
    validate_ports(&block.id, &block.inputs)?;
    validate_ports(&block.id, &block.outputs)?;
    validate_verification(&block.id, &block.version, &block.verification)
}

fn validate_scenario(
    scenario: &ScenarioDescriptor,
    blocks: &BTreeMap<(String, String), String>,
) -> Result<(), RegistryError> {
    if scenario.id.is_empty() || scenario.id.len() > MAX_ID_LEN {
        return Err(RegistryError::InvalidField {
            id: scenario.id.clone(),
            field: "id",
        });
    }
    if scenario.version.is_empty() || scenario.version.len() > MAX_VERSION_LEN {
        return Err(RegistryError::InvalidField {
            id: scenario.id.clone(),
            field: "version",
        });
    }
    if scenario.title.len() > MAX_TEXT_LEN || scenario.description.len() > MAX_TEXT_LEN {
        return Err(RegistryError::InvalidField {
            id: scenario.id.clone(),
            field: "text",
        });
    }
    if scenario.blocks.is_empty() || scenario.blocks.len() > MAX_VEC_LEN {
        return Err(RegistryError::InvalidField {
            id: scenario.id.clone(),
            field: "blocks",
        });
    }
    for reference in &scenario.blocks {
        if !blocks.contains_key(&(reference.id.clone(), reference.version.clone())) {
            return Err(RegistryError::UnknownScenarioBlock {
                scenario: scenario.id.clone(),
                block_id: reference.id.clone(),
                block_version: reference.version.clone(),
            });
        }
    }
    validate_ports(&scenario.id, &scenario.slots)?;
    validate_ports(&scenario.id, &scenario.outputs)?;
    validate_verification(&scenario.id, &scenario.version, &scenario.verification)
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

fn hash_contract(mut value: Value) -> String {
    value["sha256"] = Value::String(String::new());
    if let Some(object) = value.as_object_mut() {
        object.remove("availability");
    }
    let bytes = serde_json::to_vec(&canonical(&value)).expect("serialize canonical descriptor");
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        write!(&mut out, "{byte:02x}").expect("write hex digest");
    }
    out
}

/// SHA-256 over the canonical block descriptor with `sha256` zeroed and
/// runtime `availability` stripped.
pub(crate) fn hash_block(descriptor: &BlockDescriptor) -> String {
    hash_contract(serde_json::to_value(descriptor).expect("serialize block descriptor"))
}

/// SHA-256 over the canonical scenario descriptor with `sha256` zeroed and
/// runtime `availability` stripped.
pub(crate) fn hash_scenario(descriptor: &ScenarioDescriptor) -> String {
    hash_contract(serde_json::to_value(descriptor).expect("serialize scenario descriptor"))
}

/// Evaluate live availability for one block against mounted handlers/config.
/// Availability is reported separately from recorded verification evidence and
/// never claims `RuntimeVerified`.
pub(crate) fn evaluate_block_availability(
    block: &BlockDescriptor,
    has_data_dir: bool,
) -> BlockAvailability {
    let mut missing = Vec::new();
    for requirement in &block.requirements {
        let satisfied = match requirement {
            BlockRequirement::ArtifactStore => has_data_dir,
            BlockRequirement::CpuOps | BlockRequirement::SdPipeline => true,
        };
        if !satisfied {
            missing.push(*requirement);
        }
    }
    let available = missing.is_empty();
    BlockAvailability {
        available,
        state: if available {
            BlockVerificationState::RuntimeAvailable
        } else {
            BlockVerificationState::Registered
        },
        missing_requirements: missing,
    }
}

/// Evaluate live availability for one scenario from its referenced blocks.
pub(crate) fn evaluate_scenario_availability(
    scenario: &ScenarioDescriptor,
    blocks: &[BlockDescriptor],
    has_data_dir: bool,
) -> BlockAvailability {
    let mut missing = Vec::new();
    for reference in &scenario.blocks {
        if let Some(block) = blocks
            .iter()
            .find(|block| block.id == reference.id && block.version == reference.version)
        {
            for req in evaluate_block_availability(block, has_data_dir).missing_requirements {
                if !missing.contains(&req) {
                    missing.push(req);
                }
            }
        }
    }
    missing.sort_by_key(|req| requirement_key(*req));
    let available = missing.is_empty();
    BlockAvailability {
        available,
        state: if available {
            BlockVerificationState::RuntimeAvailable
        } else {
            BlockVerificationState::Registered
        },
        missing_requirements: missing,
    }
}
