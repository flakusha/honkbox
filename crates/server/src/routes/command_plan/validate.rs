//! V0: request shape and command-wide bounds. Every rejection here is a
//! named 400 raised before any registry lookup, so an oversized or
//! self-contradictory command fails fast.

use honkbox_api_types::{
    BlockValue, COMMAND_PLAN_MAX_EDGES, COMMAND_PLAN_MAX_ID_LEN, COMMAND_PLAN_MAX_INPUT_ARTIFACTS,
    COMMAND_PLAN_MAX_STEPS, COMMAND_PLAN_MAX_WALL_SECS, COMMAND_PLAN_SCHEMA, CommandPlanInput,
    CommandPlanRequest,
};
use salvo::http::StatusCode;

use super::Rejection;

/// A named 400.
pub(super) fn bad(code: &'static str, message: impl Into<String>) -> Rejection {
    (StatusCode::BAD_REQUEST, message.into(), code)
}

/// A command-wide bound was exceeded.
pub(super) fn bounds(message: impl Into<String>) -> Rejection {
    bad("command_plan_bounds", message)
}

/// Step and output name vocabulary: `1..=64` bytes of `[a-z0-9_-]`.
pub(super) fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= COMMAND_PLAN_MAX_ID_LEN
        && id.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'_' | b'-')
        })
}

fn artifact_count(value: &BlockValue) -> usize {
    match value {
        BlockValue::Artifact { .. } => 1,
        BlockValue::ArtifactList { artifact_ids } => artifact_ids.len(),
        _ => 0,
    }
}

fn check_shape(request: &CommandPlanRequest) -> Result<(), Rejection> {
    let invalid = |message: &str| bad("invalid_command_plan", message);
    match (request.scenario.as_ref(), request.steps.is_empty()) {
        (Some(_), false) => {
            return Err(invalid("a scenario invocation cannot also declare steps"));
        }
        (None, true) => {
            return Err(invalid("a command needs steps or a scenario"));
        }
        _ => {}
    }
    if request.scenario.is_some() {
        if !request.outputs.is_empty() {
            return Err(invalid(
                "a scenario invocation cannot declare outputs; the scenario descriptor declares them",
            ));
        }
        return Ok(());
    }
    if !request.inputs.is_empty() {
        return Err(invalid(
            "top-level inputs are scenario slots; step values go in steps[].inputs",
        ));
    }
    if request.outputs.is_empty() {
        return Err(bad(
            "missing_outputs",
            "a step DAG must declare at least one output",
        ));
    }
    if let Some(name) = request.outputs.keys().find(|name| !valid_id(name)) {
        return Err(invalid(&format!(
            "output name {name:?} must be 1..={COMMAND_PLAN_MAX_ID_LEN} bytes of [a-z0-9_-]"
        )));
    }
    Ok(())
}

/// Validate the request shape and the command-wide bounds.
pub(super) fn validate(request: &CommandPlanRequest) -> Result<(), Rejection> {
    if request.schema != COMMAND_PLAN_SCHEMA {
        return Err(bad(
            "invalid_command_plan",
            format!(
                "schema must be {COMMAND_PLAN_SCHEMA:?}; got {:?}",
                request.schema
            ),
        ));
    }
    let wall = request.policy.max_wall_secs;
    if wall == 0 || wall > COMMAND_PLAN_MAX_WALL_SECS {
        return Err(bounds(format!(
            "policy.max_wall_secs must be in [1, {COMMAND_PLAN_MAX_WALL_SECS}]; got {wall}"
        )));
    }
    check_shape(request)?;
    if request.steps.len() > COMMAND_PLAN_MAX_STEPS {
        return Err(bounds(format!(
            "at most {COMMAND_PLAN_MAX_STEPS} steps; got {}",
            request.steps.len()
        )));
    }
    let mut ids: Vec<&str> = Vec::with_capacity(request.steps.len());
    let (mut edges, mut artifacts) = (0usize, 0usize);
    for step in &request.steps {
        if !valid_id(&step.id) {
            return Err(bad(
                "invalid_command_plan",
                format!(
                    "step id {:?} must be 1..={COMMAND_PLAN_MAX_ID_LEN} bytes of [a-z0-9_-]",
                    step.id
                ),
            ));
        }
        if ids.contains(&step.id.as_str()) {
            return Err(bad(
                "invalid_command_plan",
                format!("duplicate step id {:?}", step.id),
            ));
        }
        ids.push(step.id.as_str());
        for input in step.inputs.values() {
            match input {
                CommandPlanInput::Ref { .. } => edges += 1,
                CommandPlanInput::Value { value } => artifacts += artifact_count(value),
            }
        }
    }
    artifacts += request.inputs.values().map(artifact_count).sum::<usize>();
    if edges > COMMAND_PLAN_MAX_EDGES {
        return Err(bounds(format!(
            "at most {COMMAND_PLAN_MAX_EDGES} references; got {edges}"
        )));
    }
    if artifacts > COMMAND_PLAN_MAX_INPUT_ARTIFACTS {
        return Err(bounds(format!(
            "at most {COMMAND_PLAN_MAX_INPUT_ARTIFACTS} input artifacts; got {artifacts}"
        )));
    }
    Ok(())
}
