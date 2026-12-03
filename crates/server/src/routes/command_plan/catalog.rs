//! V1: the catalogs a plan is resolved against, and descriptor resolution at
//! the exact pinned version and digest. Production uses the server-owned
//! registry; tests inject fixture catalogs without touching process state.

use std::collections::BTreeMap;

use honkbox_api_types::{BlockDescriptor, CommandPlanRequest, ScenarioDescriptor};
use salvo::http::StatusCode;

use super::Rejection;
use super::facts::PlanStore;
use super::resolve::Binding;
use super::validate::bad;
use super::values::{check_value, not_found};

/// The catalogs a plan is resolved against.
#[derive(Clone, Copy)]
pub(crate) struct Catalog {
    blocks: &'static [BlockDescriptor],
    scenarios: &'static [ScenarioDescriptor],
}

impl Catalog {
    /// The server-owned block and scenario registries.
    pub(crate) fn production() -> Self {
        Self {
            blocks: &crate::routes::command_blocks::BLOCKS,
            scenarios: &crate::routes::command_blocks::SCENARIOS,
        }
    }

    /// A fixture catalog.
    #[cfg(test)]
    pub(super) fn new(
        blocks: &'static [BlockDescriptor],
        scenarios: &'static [ScenarioDescriptor],
    ) -> Self {
        Self { blocks, scenarios }
    }

    fn block(&self, id: &str, version: &str) -> Option<&'static BlockDescriptor> {
        self.blocks
            .iter()
            .find(|block| block.id == id && block.version == version)
    }

    fn scenario(&self, id: &str, version: &str) -> Option<&'static ScenarioDescriptor> {
        self.scenarios
            .iter()
            .find(|scenario| scenario.id == id && scenario.version == version)
    }
}

/// The exact `(id, version)` must be registered, and a digest pin must
/// match the registered contract.
pub(super) fn resolve_block(
    catalog: &Catalog,
    id: &str,
    version: &str,
    pin: Option<&str>,
) -> Result<&'static BlockDescriptor, Rejection> {
    let block = catalog.block(id, version).ok_or_else(|| {
        not_found(
            "unknown_command_block",
            format!("{id}@{version} is not a registered block version"),
        )
    })?;
    if let Some(pin) = pin
        && pin != block.sha256
    {
        return Err((
            StatusCode::CONFLICT,
            format!("{id}@{version}: the digest pin does not match the registered contract"),
            "command_block_digest_mismatch",
        ));
    }
    Ok(block)
}

/// A scenario invocation after V1/V2.
pub(super) struct ResolvedScenario<'a> {
    pub(super) descriptor: &'static ScenarioDescriptor,
    pub(super) blocks: Vec<&'static BlockDescriptor>,
    pub(super) slots: BTreeMap<&'a str, Binding<'a>>,
}

impl ResolvedScenario<'_> {
    /// Every literal slot value; no block is bound, because the scenario
    /// contract carries no slot-to-block map.
    pub(super) fn literals(&self) -> Vec<super::facts::Literal<'_>> {
        self.slots
            .iter()
            .filter_map(|(name, binding)| match binding {
                Binding::Value(value) => Some((
                    None,
                    self.descriptor
                        .slots
                        .iter()
                        .find(|slot| slot.name == *name)?,
                    *value,
                )),
                _ => None,
            })
            .collect()
    }
}

/// V1+V2 for a scenario invocation: resolve the scenario and its block
/// chain, then bind every slot (supplied, or omitted-optional).
pub(super) fn resolve_scenario<'a>(
    request: &'a CommandPlanRequest,
    catalog: &Catalog,
    store: &dyn PlanStore,
) -> Result<ResolvedScenario<'a>, Rejection> {
    let reference = request
        .scenario
        .as_ref()
        .expect("V0 requires a scenario or steps");
    let descriptor = catalog
        .scenario(&reference.id, &reference.version)
        .ok_or_else(|| {
            not_found(
                "unknown_scenario_version",
                format!(
                    "{}@{} is not a registered scenario version",
                    reference.id, reference.version
                ),
            )
        })?;
    if let Some(pin) = reference.sha256.as_deref()
        && pin != descriptor.sha256
    {
        return Err((
            StatusCode::CONFLICT,
            format!(
                "{}@{}: the digest pin does not match the registered contract",
                descriptor.id, descriptor.version
            ),
            "command_scenario_digest_mismatch",
        ));
    }
    let mut slots = BTreeMap::new();
    for (name, value) in &request.inputs {
        let slot = descriptor
            .slots
            .iter()
            .find(|slot| slot.name == *name)
            .ok_or_else(|| {
                bad(
                    "unknown_slot",
                    format!("scenario {} has no slot {name:?}", descriptor.id),
                )
            })?;
        check_value(slot, value, store)?;
        slots.insert(name.as_str(), Binding::Value(value));
    }
    for slot in &descriptor.slots {
        if !slots.contains_key(slot.name.as_str()) {
            if slot.required {
                return Err(bad(
                    "command_required_input_missing",
                    format!("required slot {:?} is not supplied", slot.name),
                ));
            }
            slots.insert(slot.name.as_str(), Binding::Default);
        }
    }
    let blocks = descriptor
        .blocks
        .iter()
        .map(|reference| {
            catalog
                .block(&reference.id, &reference.version)
                .ok_or_else(|| {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        format!(
                            "scenario {} references unregistered block {}@{}",
                            descriptor.id, reference.id, reference.version
                        ),
                        "command_registry_inconsistent",
                    )
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ResolvedScenario {
        descriptor,
        blocks,
        slots,
    })
}
