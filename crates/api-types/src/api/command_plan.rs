//! DTOs for `POST /v1/commands/plan` (`honkbox.command.v1`): the plan
//! request (a bounded static step DAG or a scenario invocation), its
//! execution policy, and the deterministic plan the server answers with.
//! Validation lives in the server; these types only fix the wire shape.

use std::collections::BTreeMap;

use super::{
    BlockPortType, BlockValue, BlockVerificationState, Deserialize, Serialize, TS, ToSchema,
};

/// Wire schema tag a plan request must carry.
pub const COMMAND_PLAN_SCHEMA: &str = "honkbox.command.v1";
/// Plan request body cap in bytes; larger bodies are rejected, never read.
pub const COMMAND_PLAN_MAX_BODY_BYTES: usize = 64 * 1024;
/// Most block invocations one command may declare.
pub const COMMAND_PLAN_MAX_STEPS: usize = 32;
/// Most data edges (step references) one command may declare.
pub const COMMAND_PLAN_MAX_EDGES: usize = 128;
/// Longest dependency chain, in edges, a command may declare.
pub const COMMAND_PLAN_MAX_DEPTH: usize = 16;
/// Most committed artifacts one command may reference.
pub const COMMAND_PLAN_MAX_INPUT_ARTIFACTS: usize = 64;
/// Largest wall-time bound, in seconds, a policy may request.
pub const COMMAND_PLAN_MAX_WALL_SECS: u32 = 3600;
/// Longest step id, in bytes.
pub const COMMAND_PLAN_MAX_ID_LEN: usize = 64;
/// `planner_version` of every plan this build answers with; bumped whenever
/// the stage model, the hash preimage, or a reason code changes.
pub const COMMAND_PLANNER_VERSION: &str = "1";

/// A `honkbox.command.v1` command to validate: either a bounded static DAG
/// of block invocations (`steps`) or one registered scenario invocation -
/// never both. Every field is validated, never clamped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandPlanRequest {
    /// Must be `honkbox.command.v1`.
    pub schema: String,
    /// Scenario invocation; mutually exclusive with `steps`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<CommandPlanScenario>,
    /// Static DAG of block invocations, in authoring order (execution order
    /// is derived from the references).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<CommandPlanStep>,
    /// Scenario slot values by slot name; must be empty for a step DAG.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, BlockValue>,
    /// Declared command outputs by name; at least one for a step DAG, empty
    /// for a scenario (its descriptor declares the outputs).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub outputs: BTreeMap<String, CommandPlanOutput>,
    /// Execution policy.
    #[serde(default)]
    pub policy: CommandPlanPolicy,
}

/// One registered scenario invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandPlanScenario {
    /// Registered scenario id (for example `image.refine`).
    pub id: String,
    /// Exact scenario version.
    pub version: String,
    /// Optional digest pin for the exact scenario version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// One block invocation in the static DAG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandPlanStep {
    /// Unique step id: `1..=64` bytes of `[a-z0-9_-]`.
    pub id: String,
    /// Registered block id (for example `image.resize`).
    pub block: String,
    /// Exact block version - no implicit "latest" resolution.
    pub version: String,
    /// Optional digest pin for the exact block version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Typed inputs by input port name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, CommandPlanInput>,
}

/// How one input port of a step is fed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CommandPlanInput {
    /// A typed literal value.
    Value {
        /// The literal.
        value: BlockValue,
    },
    /// One declared output of another step in this command.
    Ref {
        /// The producing step id.
        step: String,
        /// A declared output port of that step's block.
        port: String,
        /// Required for `artifact_list` outputs, forbidden otherwise.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        index: Option<u32>,
    },
}

/// One command output: a declared output of a step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandPlanOutput {
    /// The producing step id.
    pub step: String,
    /// A declared output port of that step's block.
    pub port: String,
    /// Required for `artifact_list` outputs, forbidden otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<u32>,
}

/// Optimization policy. Closed vocabulary: `exact` only.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum CommandOptimization {
    /// The declared plan is the executed plan; no rewrites.
    #[default]
    Exact,
}

/// Scheduling priority class of the command.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, TS, ToSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CommandPriority {
    /// Default: background scheduling.
    #[default]
    Background,
    /// Foreground scheduling.
    Interactive,
}

/// Execution policy of a command; every field is validated, never clamped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandPlanPolicy {
    /// Optimization policy.
    #[serde(default)]
    pub optimization: CommandOptimization,
    /// Whether external-tool stages may be planned; `true` is refused until
    /// an external policy exists.
    #[serde(default)]
    pub allow_external: bool,
    /// Scheduling priority class.
    #[serde(default)]
    pub priority: CommandPriority,
    /// Wall-time bound in seconds, `1..=3600`.
    #[serde(default = "default_max_wall_secs")]
    pub max_wall_secs: u32,
}

fn default_max_wall_secs() -> u32 {
    120
}

impl Default for CommandPlanPolicy {
    fn default() -> Self {
        Self {
            optimization: CommandOptimization::Exact,
            allow_external: false,
            priority: CommandPriority::Background,
            max_wall_secs: default_max_wall_secs(),
        }
    }
}

/// What the planner checked feasibility against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ResourceBasis {
    /// GPU-slot count only; no stage demand profile is registered.
    SlotOnly,
    /// Registered per-stage demand profiles (once
    /// `TASK-command-stage-admission` lands).
    DemandProfiles,
}

/// Runtime an executor declares for a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum CommandRuntime {
    /// In-process image operations (`cpu_ops`).
    CpuOps,
    /// The configured SD pipeline (`sd_pipeline`).
    SdPipeline,
}

/// Why the planner shaped the plan the way it did.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, TS, ToSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CommandPlanReasonCode {
    /// Stages are in topological order; ties break by step id.
    TopologicalOrder,
    /// At least one omitted optional input was materialized from its
    /// registry default.
    DefaultsMaterialized,
    /// The declared plan is the executed plan; no rewrites.
    ExactOptimization,
    /// Feasibility used GPU slots only.
    ResourceBasisSlotOnly,
    /// Every block is contract-registered; runtime availability and weights
    /// are not verified by a plan.
    BlocksRegisteredOnly,
    /// The scenario was expanded into its declared block chain.
    ScenarioExpanded,
}

/// One planner explanation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandPlanReason {
    /// Stable machine-readable code.
    pub code: CommandPlanReasonCode,
    /// Human-readable explanation; never echoes request text.
    pub detail: String,
}

/// Where a planned input comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum CommandPlanSource {
    /// A caller-supplied typed value (the value is never echoed).
    Value,
    /// The registry default of an omitted optional port.
    Default,
    /// A declared output of another step.
    Ref,
}

/// One output slot of a step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandPlanSlot {
    /// The producing step id.
    pub step: String,
    /// The declared output port.
    pub port: String,
    /// Set for `artifact_list` outputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<u32>,
}

/// One planned input: the port and where it is fed from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandPlanBoundInput {
    /// Input port name.
    pub port: String,
    /// Kind of source.
    pub source: CommandPlanSource,
    /// The producing slot; set only for `ref`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<CommandPlanSlot>,
}

/// One execution stage of the plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandPlanStage {
    /// Zero-based position in execution order.
    pub order: u32,
    /// Step id.
    pub step: String,
    /// Registered block id.
    pub block: String,
    /// Resolved block version.
    pub version: String,
    /// Registry digest of that block version.
    pub sha256: String,
    /// Step ids this stage consumes, sorted.
    pub depends_on: Vec<String>,
    /// Inputs in port-name order.
    pub inputs: Vec<CommandPlanBoundInput>,
    /// Declared executor runtime.
    pub runtime: CommandRuntime,
    /// Resolved backend id for the runtime (`cpu`, or the configured SD
    /// backend for `sd_pipeline`).
    pub backend: String,
    /// Resource kind the stage holds (`cpu` or `sd`).
    pub resource_kind: String,
    /// Recorded verification evidence of the block.
    pub verification: BlockVerificationState,
}

/// One resolved block or scenario descriptor the plan uses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandPlanDescriptor {
    /// Descriptor id.
    pub id: String,
    /// Resolved version.
    pub version: String,
    /// Registry digest.
    pub sha256: String,
    /// Recorded verification evidence.
    pub verification: BlockVerificationState,
}

/// One command output: a step output slot, or (scenario only) a slot the
/// scenario descriptor declares.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandPlanNamedOutput {
    /// Output name from the request (or the scenario descriptor).
    pub name: String,
    /// Declared output port type.
    pub port_type: BlockPortType,
    /// The producing slot; `None` for a scenario-declared output, whose
    /// producing block is not part of the scenario contract.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<CommandPlanSlot>,
}

/// The deterministic plan: what the command would execute, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandPlan {
    /// Response schema version, always `1`.
    pub schema_version: u32,
    /// Planner algorithm version.
    pub planner_version: String,
    /// SHA-256 over the canonical JSON of the request command.
    pub command_sha256: String,
    /// SHA-256 over the canonical JSON of the resolved plan.
    pub plan_hash: String,
    /// What feasibility was checked against.
    pub resource_basis: ResourceBasis,
    /// The invoked scenario; `None` for a step DAG.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<CommandPlanDescriptor>,
    /// Scenario slot bindings in slot-name order; empty for a step DAG.
    pub inputs: Vec<CommandPlanBoundInput>,
    /// Blocks used, sorted by id then version.
    pub blocks: Vec<CommandPlanDescriptor>,
    /// Stages in execution order.
    pub stages: Vec<CommandPlanStage>,
    /// Command outputs sorted by name.
    pub outputs: Vec<CommandPlanNamedOutput>,
    /// Explanations, sorted by code.
    pub reasons: Vec<CommandPlanReason>,
}
