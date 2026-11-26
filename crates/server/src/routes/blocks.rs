//! Read-only command-block registry routes. Descriptors declare typed ports,
//! effects, and honest verification state for already-served routes; nothing
//! here executes a block or reserves the GPU slot.

use honkbox_api_types::{
    BlockDescriptor, BlockDescriptorList, ScenarioDescriptor, ScenarioDescriptorList,
};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::command_blocks;
use super::openai_constraints::json_response;

/// Envelope for the catalog (schema version + sorted descriptors).
fn catalog() -> BlockDescriptorList {
    BlockDescriptorList {
        schema_version: command_blocks::SCHEMA_VERSION,
        blocks: command_blocks::BLOCKS.clone(),
    }
}

/// `GET /v1/blocks`: every registered command-block descriptor.
#[utoipa::path(
    get,
    path = "/v1/blocks",
    responses(
        (status = 200, description = "Versioned command-block descriptors", body = BlockDescriptorList),
    )
)]
pub(crate) async fn get_blocks() -> Response {
    json_response(StatusCode::OK, catalog())
}

/// `GET /v1/blocks/{id}`: one descriptor by stable id. Unknown ids are a
/// named 400, never a silent empty document or a 500.
#[utoipa::path(
    get,
    path = "/v1/blocks/{id}",
    params(("id" = String, Path, description = "Stable block id")),
    responses(
        (status = 200, description = "One registered block descriptor", body = BlockDescriptor),
        (status = 400, description = "Unknown block id", body = String),
    )
)]
pub(crate) async fn get_block(id: String) -> Response {
    match command_blocks::by_id(&id) {
        Some(block) => json_response(StatusCode::OK, block),
        None => super::openai_error_response(
            StatusCode::BAD_REQUEST,
            format!("unknown block id {id:?}"),
            Some("unknown_block"),
        ),
    }
}

/// `GET /v1/blocks/{id}/{version}`: one exact contract version. An unknown
/// version is a named 400 — no implicit "latest" fallback.
#[utoipa::path(
    get,
    path = "/v1/blocks/{id}/{version}",
    params(
        ("id" = String, Path, description = "Stable block id"),
        ("version" = String, Path, description = "Exact contract version"),
    ),
    responses(
        (status = 200, description = "One exact block descriptor", body = BlockDescriptor),
        (status = 400, description = "Unknown block id or version", body = String),
    )
)]
pub(crate) async fn get_block_version(id: String, version: String) -> Response {
    match command_blocks::by_version(&id, &version) {
        Some(block) => json_response(StatusCode::OK, block),
        None => super::openai_error_response(
            StatusCode::BAD_REQUEST,
            format!("unknown block version {id:?}@{version:?}"),
            Some("unknown_block_version"),
        ),
    }
}

/// `GET /v1/scenarios`: registered scenario contracts. Empty until a real
/// executor and fixture exist — blocks alone never become a scenario.
#[utoipa::path(
    get,
    path = "/v1/scenarios",
    responses(
        (status = 200, description = "Versioned scenario descriptors", body = ScenarioDescriptorList),
    )
)]
pub(crate) async fn get_scenarios() -> Response {
    json_response(StatusCode::OK, command_blocks::scenarios())
}

/// `GET /v1/scenarios/{id}/{version}`: exact scenario contract. The catalog
/// is empty today, so every id/version is a named 400 — never a fabricated
/// scenario synthesized from blocks.
#[utoipa::path(
    get,
    path = "/v1/scenarios/{id}/{version}",
    params(
        ("id" = String, Path, description = "Stable scenario id"),
        ("version" = String, Path, description = "Exact contract version"),
    ),
    responses(
        (status = 200, description = "One exact scenario descriptor", body = ScenarioDescriptor),
        (status = 400, description = "Unknown scenario id or version", body = String),
    )
)]
pub(crate) async fn get_scenario_version(id: String, version: String) -> Response {
    match command_blocks::by_scenario_version(&id, &version) {
        Some(scenario) => json_response(StatusCode::OK, scenario),
        None => super::openai_error_response(
            StatusCode::BAD_REQUEST,
            format!("unknown scenario version {id:?}@{version:?}"),
            Some("unknown_scenario_version"),
        ),
    }
}
