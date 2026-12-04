//! V5 plan construction: the resolved command as stages in execution order,
//! with every array sorted by construction.

use std::collections::BTreeMap;

use honkbox_api_types::{
    BlockDescriptor, BlockPortType, BlockVerificationState, COMMAND_PLANNER_VERSION, CommandPlan,
    CommandPlanBoundInput, CommandPlanDescriptor, CommandPlanNamedOutput, CommandPlanRequest,
    CommandPlanSlot, CommandPlanSource, CommandPlanStage, ResourceBasis,
};

use super::catalog::ResolvedScenario;
use super::facts::{PlanFacts, backend, resource_kind, runtime};
use super::hash::{command_hash, finish};
use super::order::Ordered;
use super::resolve::Binding;

/// The hash-bearing skeleton both plan kinds share.
fn skeleton(request: &CommandPlanRequest) -> CommandPlan {
    CommandPlan {
        schema_version: 1,
        planner_version: COMMAND_PLANNER_VERSION.to_owned(),
        command_sha256: command_hash(request),
        plan_hash: String::new(),
        resource_basis: ResourceBasis::SlotOnly,
        scenario: None,
        inputs: Vec::new(),
        blocks: Vec::new(),
        stages: Vec::new(),
        outputs: Vec::new(),
        reasons: Vec::new(),
    }
}

fn descriptor(
    id: &str,
    version: &str,
    sha256: &str,
    state: BlockVerificationState,
) -> CommandPlanDescriptor {
    CommandPlanDescriptor {
        id: id.to_owned(),
        version: version.to_owned(),
        sha256: sha256.to_owned(),
        verification: state,
    }
}

fn block_descriptor(block: &BlockDescriptor) -> CommandPlanDescriptor {
    descriptor(
        &block.id,
        &block.version,
        &block.sha256,
        block.verification.state,
    )
}

fn slot(step: &str, port: &str, index: Option<u32>) -> CommandPlanSlot {
    CommandPlanSlot {
        step: step.to_owned(),
        port: port.to_owned(),
        index,
    }
}

/// Resolved inputs in port-name order; also reports whether any omitted
/// optional port was materialized.
fn bound_inputs(inputs: &BTreeMap<&str, Binding<'_>>) -> (Vec<CommandPlanBoundInput>, bool) {
    let mut defaults = false;
    let bound = inputs
        .iter()
        .map(|(port, binding)| {
            let (source, from) = match binding {
                Binding::Value(_) => (CommandPlanSource::Value, None),
                Binding::Default => {
                    defaults = true;
                    (CommandPlanSource::Default, None)
                }
                Binding::Ref {
                    step,
                    port: output,
                    index,
                } => (
                    CommandPlanSource::Ref,
                    Some(slot(step, &output.name, *index)),
                ),
            };
            CommandPlanBoundInput {
                port: (*port).to_owned(),
                source,
                from,
            }
        })
        .collect();
    (bound, defaults)
}

fn stage(
    order: usize,
    step: &str,
    block: &BlockDescriptor,
    depends_on: Vec<String>,
    inputs: Vec<CommandPlanBoundInput>,
    facts: &PlanFacts,
) -> CommandPlanStage {
    CommandPlanStage {
        order: u32::try_from(order).expect("V0 bounds the stage count"),
        step: step.to_owned(),
        block: block.id.clone(),
        version: block.version.clone(),
        sha256: block.sha256.clone(),
        depends_on,
        inputs,
        runtime: runtime(block),
        backend: backend(block, facts),
        resource_kind: resource_kind(block).to_owned(),
        verification: block.verification.state,
    }
}

fn port_type_of(ordered: &Ordered<'_>, step: &str, port: &str) -> BlockPortType {
    ordered
        .steps
        .iter()
        .find(|resolved| resolved.id == step)
        .expect("V2 resolved every output to a step")
        .block
        .outputs
        .iter()
        .find(|candidate| candidate.name == port)
        .expect("V2 resolved every output to a port")
        .port_type
}

/// Plan a step DAG from its resolved execution order.
pub(super) fn plan_dag(
    request: &CommandPlanRequest,
    ordered: &Ordered<'_>,
    facts: &PlanFacts,
) -> CommandPlan {
    let mut plan = skeleton(request);
    let mut defaults = false;
    plan.stages = ordered
        .steps
        .iter()
        .enumerate()
        .map(|(index, step)| {
            let (inputs, materialized) = bound_inputs(&step.inputs);
            defaults |= materialized;
            let depends_on = ordered.deps[step.id]
                .iter()
                .map(|id| (*id).to_owned())
                .collect();
            stage(index, step.id, step.block, depends_on, inputs, facts)
        })
        .collect();
    plan.blocks = ordered
        .steps
        .iter()
        .map(|step| block_descriptor(step.block))
        .collect();
    plan.blocks
        .sort_by(|a, b| (&a.id, &a.version).cmp(&(&b.id, &b.version)));
    plan.blocks
        .dedup_by(|a, b| a.id == b.id && a.version == b.version && a.sha256 == b.sha256);
    plan.outputs = request
        .outputs
        .iter()
        .map(|(name, output)| CommandPlanNamedOutput {
            name: name.clone(),
            port_type: port_type_of(ordered, &output.step, &output.port),
            slot: Some(slot(&output.step, &output.port, output.index)),
        })
        .collect();
    finish(plan, defaults, false, facts)
}

fn scenario_step(index: usize) -> String {
    format!("s{index:02}")
}

/// Plan a scenario invocation: its declared block chain, in order, every
/// block input on its default (the scenario contract carries no slot map).
pub(super) fn plan_scenario(
    request: &CommandPlanRequest,
    scenario: &ResolvedScenario<'_>,
    facts: &PlanFacts,
) -> CommandPlan {
    let mut plan = skeleton(request);
    let (inputs, defaults) = bound_inputs(&scenario.slots);
    plan.inputs = inputs;
    let scenario_descriptor = scenario.descriptor;
    plan.scenario = Some(descriptor(
        &scenario_descriptor.id,
        &scenario_descriptor.version,
        &scenario_descriptor.sha256,
        scenario_descriptor.verification.state,
    ));
    plan.blocks = scenario
        .blocks
        .iter()
        .map(|block| block_descriptor(block))
        .collect();
    plan.stages = scenario
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            let depends_on = if index == 0 {
                Vec::new()
            } else {
                vec![scenario_step(index - 1)]
            };
            let inputs = block
                .inputs
                .iter()
                .map(|port| CommandPlanBoundInput {
                    port: port.name.clone(),
                    source: CommandPlanSource::Default,
                    from: None,
                })
                .collect();
            stage(
                index,
                &scenario_step(index),
                block,
                depends_on,
                inputs,
                facts,
            )
        })
        .collect();
    plan.outputs = scenario
        .descriptor
        .outputs
        .iter()
        .map(|port| CommandPlanNamedOutput {
            name: port.name.clone(),
            port_type: port.port_type,
            slot: None,
        })
        .collect();
    finish(plan, defaults, true, facts)
}
