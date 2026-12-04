//! `POST /v1/commands/plan`: static validation of a `honkbox.command.v1`
//! command against the command-block registry and the server's current
//! capability/resource facts.
//!
//! The planner is a pure function of (request, registry, facts): it creates
//! no job, lease, bundle, artifact, cache entry, registry mutation, or
//! upstream call, and it previews no queue behaviour. Five phases, each
//! failing before the next runs: V0 shape and bounds, V1 registry lookup,
//! V2 static semantics, V3 capability and limit resolution, V4 slot-only
//! feasibility, then V5 plan construction (topological order, canonical
//! hashes).

use honkbox_api_types::{
    BlockDescriptor, COMMAND_PLAN_MAX_BODY_BYTES, CommandPlan, CommandPlanRequest, OpenAiError,
};
use salvo::http::{ParseError, StatusCode};
use salvo::prelude::{Depot, Request, Response};

use self::validate::bad;
use super::AppConfig;
use super::openai_constraints::{json_response, openai_error_response};
use crate::salvo_support::{config, respond};

#[path = "command_plan/catalog.rs"]
mod catalog;
#[path = "command_plan/facts.rs"]
mod facts;
#[path = "command_plan/hash.rs"]
mod hash;
#[path = "command_plan/order.rs"]
mod order;
#[path = "command_plan/resolve.rs"]
mod resolve;
#[path = "command_plan/stages.rs"]
mod stages;
#[path = "command_plan/validate.rs"]
mod validate;
#[path = "command_plan/values.rs"]
mod values;

use self::facts::{Literal, PlanFacts, PlanStore};
#[cfg(test)]
#[path = "command_plan/tests.rs"]
mod tests;

/// A named rejection: HTTP status, human message, machine-readable code.
pub(crate) type Rejection = (StatusCode, String, &'static str);

#[utoipa::path(
    post,
    path = "/v1/commands/plan",
    request_body = CommandPlanRequest,
    responses(
        (status = 200, description = "Deterministic plan preview", body = CommandPlan),
        (status = 400, description = "Invalid command (named `code`)", body = OpenAiError),
        (status = 404, description = "Unknown block/scenario version, model, or artifact", body = OpenAiError),
        (status = 409, description = "Digest pin mismatch", body = OpenAiError),
        (status = 413, description = "Body exceeds 64 KiB", body = OpenAiError),
        (status = 501, description = "External stages requested", body = OpenAiError),
        (status = 503, description = "Requirement unavailable or resource infeasible", body = OpenAiError),
    )
)]
pub(crate) async fn post_command_plan(config: &AppConfig, body: Vec<u8>) -> Response {
    let facts = PlanFacts::capture(config);
    let config = config.clone();
    match tokio::task::spawn_blocking(move || plan(&config, &facts, &body)).await {
        Ok(Ok(plan)) => json_response(StatusCode::OK, plan),
        Ok(Err((status, message, code))) => openai_error_response(status, message, Some(code)),
        Err(error) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("planner task failed: {error}"),
            Some("command_plan_failed"),
        ),
    }
}

/// Salvo endpoint: bounded body read, then the planner.
#[salvo::handler]
pub(crate) async fn post_command_plan_endpoint(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) {
    let config = config(depot);
    let body = match req.payload_with_max_size(COMMAND_PLAN_MAX_BODY_BYTES).await {
        Ok(bytes) => bytes.to_vec(),
        Err(ParseError::PayloadTooLarge) => {
            return respond(
                res,
                openai_error_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!("plan request exceeds {COMMAND_PLAN_MAX_BODY_BYTES} bytes"),
                    Some("command_plan_too_large"),
                ),
            );
        }
        Err(error) => {
            return respond(
                res,
                openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("unreadable plan request body: {error}"),
                    Some("invalid_command_plan"),
                ),
            );
        }
    };
    respond(res, post_command_plan(&config, body).await);
}

/// Plan an already-parsed `CommandPlanRequest` against the live config and
/// server registry (shared by `POST /v1/commands`).
pub(crate) fn plan_request(
    config: &AppConfig,
    request: &CommandPlanRequest,
) -> Result<CommandPlan, Rejection> {
    let facts = PlanFacts::capture(config);
    plan_with(request, &catalog::Catalog::production(), config, &facts)
}

/// Plan a request body against the server registry and the captured facts.
pub(crate) fn plan(
    config: &AppConfig,
    facts: &PlanFacts,
    body: &[u8],
) -> Result<CommandPlan, Rejection> {
    let request: CommandPlanRequest = serde_json::from_slice(body).map_err(|error| {
        bad(
            "invalid_command_plan",
            format!("invalid command plan request: {error}"),
        )
    })?;
    plan_with(&request, &catalog::Catalog::production(), config, facts)
}

/// The pure planner: V0 → V5 over a request, a catalog, a store, and the facts.
pub(super) fn plan_with(
    request: &CommandPlanRequest,
    catalog: &catalog::Catalog,
    store: &dyn PlanStore,
    facts: &PlanFacts,
) -> Result<CommandPlan, Rejection> {
    validate::validate(request)?;
    if request.scenario.is_some() {
        let scenario = catalog::resolve_scenario(request, catalog, store)?;
        facts::check_capabilities(
            &scenario.blocks,
            &scenario.literals(),
            request.policy,
            facts,
            store,
        )?;
        facts::check_feasibility(&scenario.blocks, facts)?;
        return Ok(stages::plan_scenario(request, &scenario, facts));
    }
    let steps = resolve::resolve_steps(request, catalog, store)?;
    let ordered = order::order(&steps)?;
    let blocks: Vec<&'static BlockDescriptor> =
        ordered.steps.iter().map(|step| step.block).collect();
    let mut literals: Vec<Literal<'_>> = Vec::new();
    for step in &ordered.steps {
        literals.extend(step.literals());
    }
    facts::check_capabilities(&blocks, &literals, request.policy, facts, store)?;
    facts::check_feasibility(&blocks, facts)?;
    Ok(stages::plan_dag(request, &ordered, facts))
}
