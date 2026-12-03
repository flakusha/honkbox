//! V5 hashing: the command hash covers the semantic request, the plan hash
//! covers exactly what execution would run, and both are SHA-256 over
//! canonical JSON (keys sorted, array order fixed by construction), so
//! authoring order and JSON key order never reach a hash. Verification
//! evidence and reasons are explanatory and stay out of the preimages.

use honkbox_api_types::{
    CommandPlan, CommandPlanDescriptor, CommandPlanReason, CommandPlanReasonCode,
    CommandPlanRequest,
};
use sha2::{Digest as _, Sha256};

use super::facts::PlanFacts;
use crate::routes::image_ops_dedup::sha256_hex;

/// SHA-256 over the canonical JSON of `value`.
fn hash(value: &serde_json::Value) -> String {
    sha256_hex(&Sha256::digest(
        serde_json::to_vec(&crate::routes::command_blocks::canonical(value))
            .expect("canonical JSON serializes"),
    ))
}

/// Command hash: the request with steps sorted by id.
pub(super) fn command_hash(request: &CommandPlanRequest) -> String {
    let mut value = serde_json::to_value(request).expect("request serializes");
    if let Some(steps) = value
        .get_mut("steps")
        .and_then(|steps| steps.as_array_mut())
    {
        steps.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    }
    hash(&value)
}

/// Plan hash preimage: exactly what execution would run.
fn plan_preimage(plan: &CommandPlan) -> serde_json::Value {
    let descriptor = |block: &CommandPlanDescriptor| serde_json::json!({ "id": block.id, "version": block.version, "sha256": block.sha256 });
    serde_json::json!({
        "planner_version": plan.planner_version,
        "command_sha256": plan.command_sha256,
        "resource_basis": plan.resource_basis,
        "scenario": plan.scenario.as_ref().map(descriptor),
        "inputs": plan.inputs,
        "blocks": plan.blocks.iter().map(descriptor).collect::<Vec<_>>(),
        "stages": plan.stages.iter().map(|stage| serde_json::json!({
            "step": stage.step,
            "block": stage.block,
            "version": stage.version,
            "sha256": stage.sha256,
            "depends_on": stage.depends_on,
            "inputs": stage.inputs,
            "runtime": stage.runtime,
            "backend": stage.backend,
            "resource_kind": stage.resource_kind,
        })).collect::<Vec<_>>(),
        "outputs": plan.outputs.iter().map(|output| serde_json::json!({
            "name": output.name, "port_type": output.port_type, "slot": output.slot,
        })).collect::<Vec<_>>(),
    })
}

fn reason(code: CommandPlanReasonCode, detail: impl Into<String>) -> CommandPlanReason {
    CommandPlanReason {
        code,
        detail: detail.into(),
    }
}

fn reasons(defaults: bool, scenario: bool, facts: &PlanFacts) -> Vec<CommandPlanReason> {
    let mut reasons = Vec::new();
    if scenario {
        reasons.push(reason(
            CommandPlanReasonCode::ScenarioExpanded,
            "the scenario was expanded into its declared block chain",
        ));
    }
    reasons.push(reason(
        CommandPlanReasonCode::TopologicalOrder,
        "stages are in topological order; ties break by step id",
    ));
    if defaults {
        reasons.push(reason(
            CommandPlanReasonCode::DefaultsMaterialized,
            "omitted optional inputs take their registry (or route) default",
        ));
    }
    reasons.push(reason(
        CommandPlanReasonCode::ExactOptimization,
        "the declared plan is the executed plan; nothing is rewritten",
    ));
    reasons.push(reason(
        CommandPlanReasonCode::ResourceBasisSlotOnly,
        format!(
            "feasibility used the configured GPU slot count only ({} configured, {} busy); busy is not a rejection and no demand profile is registered",
            facts.gpu_slots, facts.gpu_busy
        ),
    ));
    reasons.push(reason(
        CommandPlanReasonCode::BlocksRegisteredOnly,
        "every block is contract-registered; runtime availability and weights are not verified by a plan",
    ));
    reasons
}

/// Fill in the plan hash and the reasons.
pub(super) fn finish(
    mut plan: CommandPlan,
    defaults: bool,
    scenario: bool,
    facts: &PlanFacts,
) -> CommandPlan {
    plan.plan_hash = hash(&plan_preimage(&plan));
    plan.reasons = reasons(defaults, scenario, facts);
    plan
}
