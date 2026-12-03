//! V3/V4: resolve the plan against the server's current facts - the
//! external policy, block requirements, route-backed limits, the compiled
//! output formats, the model catalog, and GPU-slot feasibility. Nothing is
//! reserved: feasibility is slot-count only, and a busy slot is
//! explanatory, never a rejection.

use std::io::Read as _;

use honkbox_api_types::{
    BlockDescriptor, BlockEffect, BlockPortType, BlockRequirement, BlockValue, CommandPlanPolicy,
    CommandRuntime, PortDescriptor,
};
use salvo::http::StatusCode;

use super::AppConfig;
use super::Rejection;
use super::validate::bad;

/// Bytes read from a stored blob to identify its container.
const SNIFF_BYTES: usize = 512;

/// Server facts one plan is resolved against (captured once per request).
#[derive(Debug, Clone)]
pub(crate) struct PlanFacts {
    /// Backend id of the configured SD pipeline.
    pub(crate) sd_backend: String,
    /// Writable output container names, from the compiled format registry.
    pub(crate) output_formats: Vec<String>,
    /// Configured GPU slots; `0` means GPU stages can never be admitted.
    pub(crate) gpu_slots: u32,
    /// GPU slots committed right now (explanatory only, never a rejection).
    pub(crate) gpu_busy: u32,
    /// Whether the binary artifact store can resolve committed artifacts.
    pub(crate) artifacts_available: bool,
}

impl PlanFacts {
    /// Capture the facts from the live config and ledger; nothing is reserved.
    pub(crate) fn capture(config: &AppConfig) -> Self {
        let ledger = honkbox_residency::global();
        let admission = ledger.admission_info();
        let committed = ledger.resource_snapshot().committed.gpu_slots;
        Self {
            sd_backend: config.sd.backend_id().to_owned(),
            output_formats: crate::formats::output_rows()
                .map(|row| row.name.to_owned())
                .collect(),
            gpu_slots: admission.gpu_slots,
            gpu_busy: committed,
            artifacts_available: config.data_dir.is_some(),
        }
    }
}

/// Read-only probes into server state. Tests inject a fake, so the planner
/// itself never needs a store or catalog global.
pub(crate) trait PlanStore {
    /// Sniffed media type of a committed artifact; `None` when nothing is
    /// stored under `id`.
    fn artifact_media(&self, id: &str) -> Option<&'static str>;
    /// Whether a model reference is the configured model or a catalog
    /// slug/alias.
    fn model_known(&self, model: &str) -> bool;
}

impl PlanStore for AppConfig {
    fn artifact_media(&self, id: &str) -> Option<&'static str> {
        let (path, _) = self.artifacts.stored_blob(id)?;
        let mut header = [0u8; SNIFF_BYTES];
        let read = std::fs::File::open(path).ok()?.read(&mut header).ok()?;
        crate::formats::sniff(&header[..read]).map(|row| row.mime)
    }

    fn model_known(&self, model: &str) -> bool {
        crate::routes::ui::validate_model(
            Some(model),
            self.sd_model.as_deref(),
            &self.catalog_snapshot(),
        )
        .is_ok()
    }
}

/// One literal value with the port it was supplied to and, for a step
/// input, the block whose limits apply (a scenario slot is bound to no
/// block by its contract, so only block-independent limits apply).
pub(super) type Literal<'a> = (
    Option<&'static BlockDescriptor>,
    &'static PortDescriptor,
    &'a BlockValue,
);

fn unavailable(code: &'static str, message: impl Into<String>) -> Rejection {
    (StatusCode::SERVICE_UNAVAILABLE, message.into(), code)
}

/// The runtime a stage runs on: the SD pipeline seam when the block
/// requires it, else the in-process CPU image ops.
pub(super) fn runtime(block: &BlockDescriptor) -> CommandRuntime {
    if block.requirements.contains(&BlockRequirement::SdPipeline) {
        CommandRuntime::SdPipeline
    } else {
        CommandRuntime::CpuOps
    }
}

/// The backend id a stage resolves to.
pub(super) fn backend(block: &BlockDescriptor, facts: &PlanFacts) -> String {
    match runtime(block) {
        CommandRuntime::SdPipeline => facts.sd_backend.clone(),
        CommandRuntime::CpuOps => "cpu".to_owned(),
    }
}

/// The resource kind a stage holds, from its declared effects.
pub(super) fn resource_kind(block: &BlockDescriptor) -> &'static str {
    if block.effects.contains(&BlockEffect::GpuWork) {
        "sd"
    } else {
        "cpu"
    }
}

fn limit(message: impl Into<String>) -> Rejection {
    bad("command_limit_exceeded", message)
}

/// The `size` string must parse and stay inside the block's edge bound.
fn check_pixels(block: &BlockDescriptor, value: &str) -> Result<(), Rejection> {
    let (width, height) =
        crate::jobs::parse_size(value).map_err(|error| limit(format!("port \"size\": {error}")))?;
    let max = block.limits.max_edge_px.unwrap_or(u32::MAX);
    if width > max || height > max {
        return Err(limit(format!(
            "size {width}x{height} exceeds the {max}px edge limit of {}",
            block.id
        )));
    }
    Ok(())
}

/// Count-like `u64` ports must sit in `[1, <route-backed bound>]`.
fn check_count(
    block: &BlockDescriptor,
    port: &PortDescriptor,
    value: &u64,
) -> Result<(), Rejection> {
    let bound = match port.name.as_str() {
        "n" => block.limits.max_outputs,
        "steps" => block.limits.max_steps,
        "width" | "height" => block.limits.max_edge_px,
        _ => None,
    };
    match bound {
        Some(bound) if *value == 0 || *value > u64::from(bound) => Err(limit(format!(
            "port {:?} must be in [1, {bound}] for {}; got {value}",
            port.name, block.id
        ))),
        _ => Ok(()),
    }
}

fn check_cfg(block: &BlockDescriptor, value: &f64) -> Result<(), Rejection> {
    let max = block.limits.max_cfg.unwrap_or(f64::INFINITY);
    if *value < 1.0 || *value > max {
        Err(limit(format!(
            "port \"cfg_scale\" must be in [1.0, {max}] for {}; got {value}",
            block.id
        )))
    } else {
        Ok(())
    }
}

fn check_format(facts: &PlanFacts, value: &str) -> Result<(), Rejection> {
    if facts.output_formats.iter().any(|format| format == value) {
        Ok(())
    } else {
        Err(bad(
            "unsupported_enum_value",
            format!(
                "port \"output_format\" does not support {value:?}: accepted values are {}",
                facts.output_formats.join(", ")
            ),
        ))
    }
}

fn check_model(store: &dyn PlanStore, slug: &str) -> Result<(), Rejection> {
    if store.model_known(slug) {
        Ok(())
    } else {
        Err((
            StatusCode::NOT_FOUND,
            format!(
                "unknown model {slug:?}: not a catalog slug or alias (see GET /v1/models) and not the configured model"
            ),
            "unknown_model",
        ))
    }
}

/// Configured limits of one literal: the descriptor's route-backed bounds
/// (when a block is bound), prompt safety, the compiled output formats,
/// and the model catalog.
fn check_literal(
    (block, port, value): Literal<'_>,
    facts: &PlanFacts,
    store: &dyn PlanStore,
) -> Result<(), Rejection> {
    match (port.port_type, value) {
        (BlockPortType::Text, BlockValue::Text { value }) => match port.name.as_str() {
            "prompt" => crate::routes::images_inputs::validate_prompt_safety(value)
                .map_err(|(message, code)| (StatusCode::BAD_REQUEST, message, code)),
            "size" => block.map_or(Ok(()), |block| check_pixels(block, value)),
            _ => Ok(()),
        },
        (BlockPortType::U64, BlockValue::U64 { value }) => {
            block.map_or(Ok(()), |block| check_count(block, port, value))
        }
        (BlockPortType::Number, BlockValue::Number { value }) if port.name == "cfg_scale" => {
            block.map_or(Ok(()), |block| check_cfg(block, value))
        }
        (BlockPortType::Enum, BlockValue::Enum { value }) if port.name == "output_format" => {
            check_format(facts, value)
        }
        (BlockPortType::Model, BlockValue::Model { slug }) => check_model(store, slug),
        _ => Ok(()),
    }
}

/// A block with a total-pixel bound must have it checked across both edges.
fn check_pixel_total(block: &BlockDescriptor, literals: &[Literal<'_>]) -> Result<(), Rejection> {
    let Some(max) = block.limits.max_total_pixels else {
        return Ok(());
    };
    let edge = |name: &str| {
        literals.iter().find_map(|(owner, port, value)| {
            (owner.is_some_and(|owner| owner.id == block.id) && port.name == name).then_some(value)
        })
    };
    let (Some(BlockValue::U64 { value: width }), Some(BlockValue::U64 { value: height })) =
        (edge("width"), edge("height"))
    else {
        return Ok(());
    };
    if width.saturating_mul(*height) > max {
        return Err(limit(format!(
            "width x height {width}x{height} exceeds the {max}-pixel cap of {}",
            block.id
        )));
    }
    Ok(())
}

/// V3: the external policy, every block requirement, and the configured
/// limits of every literal.
pub(super) fn check_capabilities(
    blocks: &[&'static BlockDescriptor],
    literals: &[Literal<'_>],
    policy: &CommandPlanPolicy,
    facts: &PlanFacts,
    store: &dyn PlanStore,
) -> Result<(), Rejection> {
    if policy.allow_external {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "no external-tool stage policy exists; allow_external cannot be honored".to_owned(),
            "external_stages_unsupported",
        ));
    }
    for block in blocks {
        if block
            .requirements
            .contains(&BlockRequirement::ArtifactStore)
            && !facts.artifacts_available
        {
            return Err(unavailable(
                "artifact_store_unavailable",
                format!(
                    "block {} needs the binary artifact store, but no data dir is configured",
                    block.id
                ),
            ));
        }
    }
    for literal in literals {
        check_literal(*literal, facts, store)?;
    }
    for block in blocks {
        check_pixel_total(block, literals)?;
    }
    Ok(())
}

/// V4: slot-only feasibility. GPU stages on a server with zero GPU slots
/// can never be admitted.
pub(super) fn check_feasibility(
    blocks: &[&'static BlockDescriptor],
    facts: &PlanFacts,
) -> Result<(), Rejection> {
    if facts.gpu_slots == 0 && blocks.iter().any(|block| resource_kind(block) == "sd") {
        return Err(unavailable(
            "command_resource_infeasible",
            "the plan holds GPU stages but this server has 0 GPU slots".to_owned(),
        ));
    }
    Ok(())
}
