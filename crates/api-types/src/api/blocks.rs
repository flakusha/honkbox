//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Closed vocabulary of a command-block port's wire type. A port accepts
/// exactly its declared value shape — no open-ended JSON objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlockPortType {
    /// Bounded UTF-8 text (prompt, size string, output container name).
    Text,
    /// Finite `f64` (guidance scale, absolute position).
    Number,
    /// Unsigned integer (steps, pixel dimensions, item counts).
    U64,
    /// Boolean flag.
    Bool,
    /// One value from the descriptor's declared closed set.
    Enum,
    /// Registry model slug reference.
    Model,
    /// Content-addressed artifact id reference.
    Artifact,
    /// Bounded list of artifact ids.
    ArtifactList,
}

/// Honest verification state of a registered command block. `Registered`
/// means contract-only: no conformance run, no runtime probe, no promotion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlockVerificationState {
    /// Static descriptor only.
    Registered,
    /// Contract fixture checks pass; no runtime claims.
    ContractValidated,
    /// Recorded conformance evidence exists for a fixed fixture.
    ConformanceRecorded,
    /// Backend/runtime reported as available by a live probe.
    RuntimeAvailable,
    /// Runtime behavior verified end to end.
    RuntimeVerified,
}

/// Finite-number deserializer for block values: non-finite JSON numbers are
/// rejected at the trust boundary, never carried into a descriptor default.
pub(crate) fn deserialize_finite_f64<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = f64::deserialize(deserializer)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("non-finite number"))
    }
}

/// Optional finite-number deserializer: rejects NaN/±Infinity on optional limits.
pub(crate) fn deserialize_opt_finite_f64<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<f64>::deserialize(deserializer)?;
    match value {
        Some(v) if !v.is_finite() => Err(serde::de::Error::custom("non-finite number")),
        other => Ok(other),
    }
}

/// Bounded UTF-8 text deserializer (max 4096 Unicode scalar values).
fn deserialize_bounded_text<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if value.chars().count() <= 4096 {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("text value exceeds 4096 chars"))
    }
}

/// Closed-set enum value deserializer: non-empty, <= 128 bytes, no control chars.
fn deserialize_enum_value<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if !value.is_empty() && value.len() <= 128 && value.chars().all(|ch| !ch.is_control()) {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("malformed enum value"))
    }
}

/// Lowercase 64-hex SHA-256 deserializer for immutable descriptor digests.
fn deserialize_lower_sha256<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if valid_artifact_id(&value) {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("malformed lowercase sha256"))
    }
}

/// Artifact ids are content-addressed: exactly 64 lowercase hex chars.
fn valid_artifact_id(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn deserialize_artifact_id<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if valid_artifact_id(&value) {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("malformed artifact id"))
    }
}

fn deserialize_artifact_ids<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let values = Vec::<String>::deserialize(deserializer)?;
    if values.len() <= 64 && values.iter().all(|value| valid_artifact_id(value)) {
        Ok(values)
    } else {
        Err(serde::de::Error::custom("malformed artifact id list"))
    }
}

/// Model refs are registry slugs/aliases: bounded, non-empty, no control
/// chars. Never a filesystem path promise (the registry resolves it).
fn deserialize_model_slug<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if !value.is_empty() && value.len() <= 256 && value.chars().all(|ch| !ch.is_control()) {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("malformed model slug"))
    }
}

/// One typed value carried by a block port. Internally tagged with `kind`
/// and closed to unknown fields, so a client cannot smuggle an untyped
/// payload through a descriptor default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BlockValue {
    /// Text value.
    Text {
        /// Bounded UTF-8 string (<= 4096 chars).
        #[serde(deserialize_with = "deserialize_bounded_text")]
        value: String,
    },
    /// Finite number value.
    Number {
        /// Rejects NaN/±Infinity on deserialize.
        #[serde(deserialize_with = "deserialize_finite_f64")]
        value: f64,
    },
    /// Unsigned integer value.
    U64 {
        /// Integer value.
        value: u64,
    },
    /// Boolean value.
    Bool {
        /// Boolean value.
        value: bool,
    },
    /// Closed-set enum value.
    Enum {
        /// One of the values declared by the port.
        #[serde(deserialize_with = "deserialize_enum_value")]
        value: String,
    },
    /// Model reference.
    Model {
        /// Registry slug; never a filesystem path.
        #[serde(deserialize_with = "deserialize_model_slug")]
        slug: String,
    },
    /// Artifact reference.
    Artifact {
        /// Content-addressed artifact id (64 lowercase hex chars).
        #[serde(deserialize_with = "deserialize_artifact_id")]
        artifact_id: String,
    },
    /// Bounded artifact-id list.
    ArtifactList {
        /// Content-addressed artifact ids.
        #[serde(deserialize_with = "deserialize_artifact_ids")]
        artifact_ids: Vec<String>,
    },
}

impl BlockValue {
    /// Closed port type corresponding to this tagged value.
    #[must_use]
    pub const fn port_type(&self) -> BlockPortType {
        match self {
            Self::Text { .. } => BlockPortType::Text,
            Self::Number { .. } => BlockPortType::Number,
            Self::U64 { .. } => BlockPortType::U64,
            Self::Bool { .. } => BlockPortType::Bool,
            Self::Enum { .. } => BlockPortType::Enum,
            Self::Model { .. } => BlockPortType::Model,
            Self::Artifact { .. } => BlockPortType::Artifact,
            Self::ArtifactList { .. } => BlockPortType::ArtifactList,
        }
    }
}

/// One declared block input or output. Ports are closed to unknown fields;
/// `default` (when present) must have the same kind as `port_type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct PortDescriptor {
    /// Stable within the descriptor (e.g. `prompt`, `model`, `artifacts`).
    pub name: String,
    /// The only wire shape this port accepts.
    pub port_type: BlockPortType,
    /// Whether stage admission must supply this input.
    #[serde(default)]
    pub required: bool,
    /// Optional typed default; absent means no default is advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<BlockValue>,
    /// Upper bound for `ArtifactList`/repeated values, when bounded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_items: Option<u32>,
    /// Optional media annotation (e.g. `image/png`), never a decoder promise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media: Option<String>,
}

/// Side effects a block declares so stage admission can refuse unadvertised
/// work. No effect is implied by a descriptor outside this set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlockEffect {
    /// Writes one or more job artifacts.
    ArtifactWrite,
    /// CPU-bound pixel/container work.
    CpuWork,
    /// GPU-slot work (residency admission applies).
    GpuWork,
}

/// Route-backed limits advertised by a descriptor. Absent fields are NOT
/// unbounded claims — they mean the route does not enforce that dimension.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockLimits {
    /// Longest image edge, in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_edge_px: Option<u32>,
    /// Number of images produced per call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_outputs: Option<u32>,
    /// Diffusion steps per image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    /// Classifier-free guidance upper bound.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_opt_finite_f64"
    )]
    pub max_cfg: Option<f64>,
    /// Total decoded pixels per image (edge × edge), when bounded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_total_pixels: Option<u64>,
    /// Artifact ids emitted in one call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_artifacts: Option<u32>,
}

/// Verification evidence attached to a descriptor. Registered blocks carry
/// no runtime evidence: a name is not a successful run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockVerification {
    /// Highest honestly reached state.
    pub state: BlockVerificationState,
    /// Machine-checkable evidence identifiers (empty when registered-only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
}

/// Verification states above `contract_validated` require recorded evidence;
/// `registered` must carry none. Applied on every descriptor field so a name
/// alone can never render as a tested working block.
fn deserialize_verification<'de, D>(deserializer: D) -> Result<BlockVerification, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let verification = BlockVerification::deserialize(deserializer)?;
    let needs_evidence = matches!(
        verification.state,
        BlockVerificationState::ConformanceRecorded
            | BlockVerificationState::RuntimeAvailable
            | BlockVerificationState::RuntimeVerified
    );
    if needs_evidence && verification.evidence.is_empty() {
        return Err(serde::de::Error::custom(
            "verification state requires evidence",
        ));
    }
    if verification.state == BlockVerificationState::Registered && !verification.evidence.is_empty()
    {
        return Err(serde::de::Error::custom(
            "registered verification cannot carry evidence",
        ));
    }
    Ok(verification)
}

/// Closed vocabulary of backend/tool requirements a block declares. These
/// are capability ids, not runtime availability claims.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlockRequirement {
    /// Needs the diffusion pipeline seam (any compiled SD backend).
    SdPipeline,
    /// Needs the binary artifact store (resolved data dir).
    ArtifactStore,
    /// Needs the CPU image-ops executor.
    CpuOps,
}

/// Live runtime availability of a block or scenario in this process, reported
/// separately from recorded verification evidence so that "requirements
/// present" is never confused with "runtime verified".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockAvailability {
    /// Whether every declared requirement is currently satisfied by this server.
    pub available: bool,
    /// Honest availability state (`runtime_available` when requirements hold,
    /// `registered` otherwise — never `runtime_verified`).
    pub state: BlockVerificationState,
    /// Requirement ids missing in the current process (empty when available).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_requirements: Vec<BlockRequirement>,
}

/// One immutable command-block contract. `sha256` is SHA-256 over the
/// canonical JSON of this same descriptor with `sha256` set to `""`; consumers
/// recompute it by zeroing the field, never by hashing the received digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockDescriptor {
    /// Stable id (e.g. `image.generate`), unique per server catalog.
    pub id: String,
    /// Contract version (e.g. `1`); bump on any wire-shape change.
    pub version: String,
    /// Self-hash of the descriptor with this field zeroed (64 lowercase hex).
    #[serde(deserialize_with = "deserialize_lower_sha256")]
    pub sha256: String,
    /// Short human title.
    pub title: String,
    /// Honest description naming the route whose contract this carries.
    pub description: String,
    /// Declared inputs.
    pub inputs: Vec<PortDescriptor>,
    /// Declared outputs.
    pub outputs: Vec<PortDescriptor>,
    /// Declared side effects.
    pub effects: Vec<BlockEffect>,
    /// Referenced resource-profile id; the profile itself is not defined here.
    pub resource_profile: String,
    /// Backend/tool capability ids this block needs; never an availability claim.
    pub requirements: Vec<BlockRequirement>,
    /// Whether a failed run may be retried under a new job id.
    pub retryable: bool,
    /// Whether an in-flight run honours the cancel token.
    pub cancellable: bool,
    /// Route-enforced limits.
    pub limits: BlockLimits,
    /// Honest verification state.
    #[serde(deserialize_with = "deserialize_verification")]
    pub verification: BlockVerification,
    /// Live runtime availability, computed at request time and excluded from
    /// `sha256` so the contract digest stays immutable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub availability: Option<BlockAvailability>,
}

/// `GET /v1/blocks` envelope. Blocks are sorted by `(id, version)` so the
/// wire form is byte-stable for identical catalogs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockDescriptorList {
    /// Catalog schema version; bump on catalog-wide wire changes.
    pub schema_version: u32,
    /// Registered descriptors.
    pub blocks: Vec<BlockDescriptor>,
}

/// One immutable reference to a registered block version inside a scenario.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockRef {
    /// Referenced block id.
    pub id: String,
    /// Exact block version; no implicit "latest" resolution.
    pub version: String,
}

/// One immutable scenario contract: an ordered block chain, typed slots, and
/// declared outputs. A descriptor alone does NOT mean an executor exists.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ScenarioDescriptor {
    /// Stable scenario id.
    pub id: String,
    /// Contract version.
    pub version: String,
    /// Self-hash with `sha256` zeroed (64 lowercase hex, same rule as `BlockDescriptor`).
    #[serde(deserialize_with = "deserialize_lower_sha256")]
    pub sha256: String,
    /// Short human title.
    pub title: String,
    /// Honest description of the scenario's contract.
    pub description: String,
    /// Ordered, version-pinned block references.
    pub blocks: Vec<BlockRef>,
    /// Typed scenario inputs.
    pub slots: Vec<PortDescriptor>,
    /// Typed scenario outputs.
    pub outputs: Vec<PortDescriptor>,
    /// Referenced resource-envelope id; not a reservation.
    pub resource_envelope: String,
    /// Honest verification state.
    #[serde(deserialize_with = "deserialize_verification")]
    pub verification: BlockVerification,
    /// Live runtime availability, computed at request time and excluded from
    /// `sha256` so the contract digest stays immutable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub availability: Option<BlockAvailability>,
}

/// `GET /v1/scenarios` envelope. Empty until a scenario executor and its
/// fixture land — no scenario is fabricated from a block list alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ScenarioDescriptorList {
    /// Scenario catalog schema version.
    pub schema_version: u32,
    /// Registered scenario descriptors, sorted by `(id, version)`.
    pub scenarios: Vec<ScenarioDescriptor>,
}

/// Additive capability block derived from the server-owned registry: the
/// advertised ids are the ones the catalog actually serves, and availability
/// is NOT implied by registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandBlocksCapability {
    /// Block catalog schema version.
    pub schema_version: u32,
    /// Registered `id@version` strings in catalog order.
    pub blocks: Vec<String>,
    /// Registered scenario `id@version` strings in catalog order.
    pub scenarios: Vec<String>,
}
