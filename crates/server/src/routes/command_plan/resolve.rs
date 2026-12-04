//! V2 for a step DAG: type-check every input against its port, resolve
//! references to declared outputs of other steps, materialize omitted
//! optional ports, and close the graph over the declared outputs.

use std::collections::BTreeMap;

use honkbox_api_types::{
    BlockDescriptor, BlockPortType, BlockValue, CommandPlanInput, CommandPlanRequest,
    PortDescriptor,
};

use super::Rejection;
use super::catalog::resolve_block;
use super::facts::PlanStore;
use super::validate::bad;
use super::values::{check_index, check_value};

/// How a step input is fed, after V2.
#[derive(Debug)]
pub(super) enum Binding<'a> {
    /// A caller-supplied typed value.
    Value(&'a BlockValue),
    /// An omitted optional port: the registry default when one is
    /// advertised, else the route's own unadvertised default.
    Default,
    /// One declared output of another step.
    Ref {
        step: &'a str,
        port: &'static PortDescriptor,
        index: Option<u32>,
    },
}

/// One step after V1/V2.
#[derive(Debug)]
pub(super) struct ResolvedStep<'a> {
    pub(super) id: &'a str,
    pub(super) block: &'static BlockDescriptor,
    pub(super) inputs: BTreeMap<&'a str, Binding<'a>>,
}

impl ResolvedStep<'_> {
    /// Every literal value with the port it was supplied to and the block
    /// whose limits apply.
    pub(super) fn literals(&self) -> Vec<super::facts::Literal<'_>> {
        self.inputs
            .iter()
            .filter_map(|(name, binding)| match binding {
                Binding::Value(value) => Some((
                    Some(self.block),
                    self.block.inputs.iter().find(|port| port.name == *name)?,
                    *value,
                )),
                _ => None,
            })
            .collect()
    }
}

fn resolve_input<'a>(
    request: &'a CommandPlanRequest,
    blocks: &[&'static BlockDescriptor],
    store: &dyn PlanStore,
    step_id: &'a str,
    port: &'static PortDescriptor,
    input: &'a CommandPlanInput,
) -> Result<Binding<'a>, Rejection> {
    match input {
        CommandPlanInput::Value { value } => {
            check_value(port, value, store)?;
            Ok(Binding::Value(value))
        }
        CommandPlanInput::Ref {
            step: from,
            port: output,
            index,
        } => {
            if *from == step_id {
                return Err(bad(
                    "command_cycle",
                    format!("step {step_id:?} references its own output"),
                ));
            }
            let dangling = |message: String| bad("command_dangling_ref", message);
            let target = request
                .steps
                .iter()
                .position(|other| other.id == *from)
                .ok_or_else(|| {
                    dangling(format!(
                        "step {step_id:?} port {:?} references unknown step {from:?}",
                        port.name
                    ))
                })?;
            let target_block = blocks[target];
            let output_port = target_block
                .outputs
                .iter()
                .find(|candidate| candidate.name == *output)
                .ok_or_else(|| {
                    dangling(format!(
                        "step {from:?} ({}) has no output port {output:?}",
                        target_block.id
                    ))
                })?;
            // An indexed ref selects one artifact from an artifact_list output.
            let indexed_list = output_port.port_type == BlockPortType::ArtifactList
                && port.port_type == BlockPortType::Artifact
                && index.is_some();
            if output_port.port_type != port.port_type && !indexed_list {
                return Err(bad(
                    "command_input_type_mismatch",
                    format!(
                        "step {step_id:?} port {:?} expects {:?}, but {from:?}.{output} is {:?}",
                        port.name, port.port_type, output_port.port_type
                    ),
                ));
            }
            check_index(output_port, *index)?;
            Ok(Binding::Ref {
                step: request.steps[target].id.as_str(),
                port: output_port,
                index: *index,
            })
        }
    }
}

/// V1+V2 for a step DAG: resolve blocks in authoring order, type-check
/// every input, and materialize omitted optional ports.
pub(super) fn resolve_steps<'a>(
    request: &'a CommandPlanRequest,
    catalog: &super::catalog::Catalog,
    store: &dyn PlanStore,
) -> Result<Vec<ResolvedStep<'a>>, Rejection> {
    let mut blocks = Vec::with_capacity(request.steps.len());
    for step in &request.steps {
        blocks.push(resolve_block(
            catalog,
            &step.block,
            &step.version,
            step.sha256.as_deref(),
        )?);
    }
    let mut steps = Vec::with_capacity(request.steps.len());
    for (step, block) in request.steps.iter().zip(blocks.iter().copied()) {
        let mut inputs = BTreeMap::new();
        for (name, input) in &step.inputs {
            let port = block
                .inputs
                .iter()
                .find(|port| port.name == *name)
                .ok_or_else(|| {
                    bad(
                        "unknown_command_port",
                        format!(
                            "step {:?}: block {} has no input port {name:?}",
                            step.id, block.id
                        ),
                    )
                })?;
            inputs.insert(
                name.as_str(),
                resolve_input(request, &blocks, store, step.id.as_str(), port, input)?,
            );
        }
        for port in &block.inputs {
            if !inputs.contains_key(port.name.as_str()) {
                if port.required {
                    return Err(bad(
                        "command_required_input_missing",
                        format!(
                            "step {:?}: required input {:?} is not supplied",
                            step.id, port.name
                        ),
                    ));
                }
                inputs.insert(port.name.as_str(), Binding::Default);
            }
        }
        steps.push(ResolvedStep {
            id: step.id.as_str(),
            block,
            inputs,
        });
    }
    check_outputs(request, &steps)?;
    Ok(steps)
}

/// Output closure: every declared output names a real slot, and every step
/// feeds one (a step that feeds nothing is not executable work).
fn check_outputs(
    request: &CommandPlanRequest,
    steps: &[ResolvedStep<'_>],
) -> Result<(), Rejection> {
    let dangling = |message: String| bad("command_dangling_ref", message);
    let mut feeding: BTreeMap<&str, bool> = steps.iter().map(|step| (step.id, false)).collect();
    for (name, output) in &request.outputs {
        let step = steps
            .iter()
            .find(|step| step.id == output.step)
            .ok_or_else(|| {
                dangling(format!(
                    "output {name:?} references unknown step {:?}",
                    output.step
                ))
            })?;
        let port = step
            .block
            .outputs
            .iter()
            .find(|port| port.name == output.port)
            .ok_or_else(|| {
                dangling(format!(
                    "output {name:?}: step {:?} ({}) has no output port {:?}",
                    step.id, step.block.id, output.port
                ))
            })?;
        check_index(port, output.index)?;
        feeding.insert(step.id, true);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for step in steps {
            if feeding[step.id] {
                continue;
            }
            // A step feeds an output when a step already feeding an output
            // references it; consuming a feeding step does not make this one live.
            let feeds_output = steps.iter().any(|other| {
                feeding[other.id]
                    && other.inputs.values().any(|binding| {
                        matches!(binding, Binding::Ref { step: from, .. } if *from == step.id)
                    })
            });
            if feeds_output {
                feeding.insert(step.id, true);
                changed = true;
            }
        }
    }
    match steps.iter().find(|step| !feeding[step.id]) {
        Some(dead) => Err(bad(
            "command_unused_step",
            format!("step {:?} does not feed any declared output", dead.id),
        )),
        None => Ok(()),
    }
}
