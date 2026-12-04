//! Named-axis grid sweep validation, expansion, and provenance
//! (`TASK-grid-sweep-axes`).
//!
//! Pure request planning on top of the existing `POST /v1/images/generations`
//! batch pipeline: one lease, serial cells, closed axis vocabulary
//! (`sampler|steps|cfg|seed|model|preset|prompt`), bounded total cell count,
//! server-side per-cell preset resolution, and canonical per-cell hashes via
//! `determinism::canonical_hash`.

use std::collections::{BTreeMap, BTreeSet};

use honkbox_api_types::{
    GridAxisKind, GridAxisValue, GridSweepAxis, ImageVariantFailure, ImagesGenerationRequest,
    ModelCatalog,
};
use honkbox_registry::Preset;
use honkbox_sd_core::Sampler;
use salvo::http::StatusCode;
use salvo::prelude::Response;
use serde_json::{Value, json};

use super::AppConfig;
use super::images_generate::image_scheduler_name;
use super::images_inputs::validate_prompt_safety;
use super::images_recipe::{
    IMAGE_CFG_SCALE_RANGE, IMAGE_STEPS_RANGE, ImageRecipe, resolve_sd_model,
};
use super::presets::{compose_prompt, lookup_preset};
use super::resolve_model_entry;
use crate::catalog::license_gate::LicenseRefusal;
use crate::jobs::determinism::canonical_hash;

/// Maximum total cells across the Cartesian product of grid axes (matches
/// `IMAGE_BATCH_MAX` so one lease bounds total render work).
pub(super) const GRID_SWEEP_MAX_CELLS: usize = 16;

/// Maximum number of axes in a single grid sweep declaration.
pub(super) const GRID_SWEEP_MAX_AXES: usize = 4;

#[derive(Debug, Clone)]
enum ResolvedAxisValue {
    Sampler {
        raw: String,
        value: Sampler,
    },
    Steps(u32),
    Cfg {
        raw: f64,
        value: f32,
    },
    Seed(u64),
    Model {
        slug: String,
        model_sha256: Option<String>,
    },
    Preset {
        preset: Preset,
        digest: String,
    },
    Prompt(String),
}

impl ResolvedAxisValue {
    fn json_value(&self) -> Value {
        match self {
            Self::Sampler { raw, .. } => json!(raw),
            Self::Steps(steps) => json!(steps),
            Self::Cfg { raw, .. } => json!(raw),
            Self::Seed(seed) => json!(seed),
            Self::Model { slug, .. } => json!(slug),
            Self::Preset { preset, .. } => json!(preset.id),
            Self::Prompt(prompt) => json!(prompt),
        }
    }

    fn label_value(&self) -> String {
        match self {
            Self::Sampler { raw, .. } | Self::Model { slug: raw, .. } | Self::Prompt(raw) => {
                raw.clone()
            }
            Self::Steps(steps) => steps.to_string(),
            Self::Cfg { raw, .. } => format!("{raw}"),
            Self::Seed(seed) => seed.to_string(),
            Self::Preset { preset, .. } => preset.id.clone(),
        }
    }
}

#[derive(Debug, Clone)]
struct ResolvedAxis {
    kind: GridAxisKind,
    values: Vec<ResolvedAxisValue>,
}

/// Pinned preset metadata for one grid cell (when resolved via a `preset` axis).
#[derive(Debug, Clone)]
pub(super) struct GridCellPreset {
    pub(super) id: String,
    pub(super) version: u32,
    pub(super) sha256: String,
}

/// One resolved cell in a grid sweep: concrete render inputs plus canonical
/// identity and coordinate metadata for sidecars and the contact sheet.
#[derive(Debug, Clone)]
pub(super) struct GridCellPlan {
    pub(super) index: u32,
    pub(super) coordinates: Vec<usize>,
    pub(super) assignments: BTreeMap<String, Value>,
    pub(super) label: String,
    pub(super) prompt: String,
    pub(super) negative_prompt: Option<String>,
    pub(super) sampler: Sampler,
    pub(super) steps: u32,
    pub(super) cfg_scale: f32,
    pub(super) seed: u64,
    pub(super) model_slug: String,
    pub(super) model_sha256: Option<String>,
    pub(super) preset: Option<GridCellPreset>,
    pub(super) cell_hash: String,
}

/// Validated grid sweep ready for serial execution under one GPU lease.
#[derive(Debug, Clone)]
pub(super) struct GridSweepPlan {
    pub(super) axes: Vec<GridSweepAxis>,
    pub(super) cells: Vec<GridCellPlan>,
}

impl GridSweepPlan {
    /// Total cells in the sweep (`1..=GRID_SWEEP_MAX_CELLS`).
    #[must_use]
    pub(super) fn cell_count(&self) -> u32 {
        u32::try_from(self.cells.len()).unwrap_or(u32::MAX)
    }
}

/// Validate `grid_axes` against `batch`/`n`, resolve every axis value
/// (including presets and models), and expand the bounded Cartesian product
/// before any GPU lease is acquired.
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
pub(super) fn plan_grid_sweep(
    config: &AppConfig,
    req: &ImagesGenerationRequest,
    catalog: &ModelCatalog,
    recipe: &ImageRecipe,
    base_model_slug: &str,
    base_model_sha256: Option<&str>,
    width: u32,
    height: u32,
) -> Result<Option<GridSweepPlan>, Response> {
    let Some(axes) = req.grid_axes.as_ref() else {
        return Ok(None);
    };
    if req.batch.is_some() {
        return Err(bad_request(
            "grid_axes cannot be combined with batch: use one expansion mode".to_owned(),
            "grid_conflicts_with_batch",
        ));
    }
    if req.n.is_some() {
        return Err(bad_request(
            "grid_axes cannot be combined with n: use one count mode".to_owned(),
            "grid_conflicts_with_n",
        ));
    }
    if axes.is_empty() || axes.len() > GRID_SWEEP_MAX_AXES {
        return Err(bad_request(
            format!(
                "grid_axes must declare between 1 and {GRID_SWEEP_MAX_AXES} axes; got {}",
                axes.len()
            ),
            "invalid_grid_axes",
        ));
    }
    let mut seen_axes = BTreeSet::new();
    let mut total_cells: usize = 1;
    let mut resolved_axes = Vec::with_capacity(axes.len());
    for axis in axes {
        if !seen_axes.insert(axis.axis) {
            return Err(bad_request(
                format!("duplicate grid axis {:?}", axis.axis.name()),
                "duplicate_grid_axis",
            ));
        }
        if axis.values.is_empty() {
            return Err(bad_request(
                format!(
                    "grid axis {:?} must have at least one value",
                    axis.axis.name()
                ),
                "empty_grid_axis",
            ));
        }
        total_cells = total_cells
            .checked_mul(axis.values.len())
            .filter(|count| *count <= GRID_SWEEP_MAX_CELLS)
            .ok_or_else(|| {
                bad_request(
                    format!(
                        "grid sweep exceeds max {GRID_SWEEP_MAX_CELLS} total cells: rejected, not clamped"
                    ),
                    "grid_sweep_too_large",
                )
            })?;
        let mut values = Vec::with_capacity(axis.values.len());
        for raw_val in &axis.values {
            values.push(resolve_axis_value(config, catalog, axis.axis, raw_val)?);
        }
        resolved_axes.push(ResolvedAxis {
            kind: axis.axis,
            values,
        });
    }
    let base_record = json!({
        "prompt": req.prompt,
        "negative_prompt": recipe.negative_prompt,
        "size": format!("{width}x{height}"),
        "sampler": recipe.sampler.name(),
        "scheduler": image_scheduler_name(recipe.scheduler),
        "steps": recipe.steps,
        "cfg_scale": recipe.cfg_scale,
        "seed_base": recipe.seed_base,
        "recipe": recipe.name,
        "model_slug": base_model_slug,
    });
    let mut cells = Vec::with_capacity(total_cells);
    let mut coords = vec![0usize; resolved_axes.len()];
    expand_cells(
        &resolved_axes,
        0,
        &mut coords,
        &base_record,
        &req.prompt,
        recipe,
        base_model_slug,
        base_model_sha256,
        &mut cells,
    )?;
    Ok(Some(GridSweepPlan {
        axes: axes.clone(),
        cells,
    }))
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn expand_cells(
    axes: &[ResolvedAxis],
    depth: usize,
    coords: &mut [usize],
    base_record: &Value,
    base_prompt: &str,
    recipe: &ImageRecipe,
    base_model_slug: &str,
    base_model_sha256: Option<&str>,
    out: &mut Vec<GridCellPlan>,
) -> Result<(), Response> {
    if depth == axes.len() {
        let index = u32::try_from(out.len()).unwrap_or(u32::MAX);
        let cell = build_cell(
            axes,
            coords,
            index,
            base_record,
            base_prompt,
            recipe,
            base_model_slug,
            base_model_sha256,
        )?;
        out.push(cell);
        return Ok(());
    }
    for value_idx in 0..axes[depth].values.len() {
        coords[depth] = value_idx;
        expand_cells(
            axes,
            depth + 1,
            coords,
            base_record,
            base_prompt,
            recipe,
            base_model_slug,
            base_model_sha256,
            out,
        )?;
    }
    Ok(())
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn build_cell(
    axes: &[ResolvedAxis],
    coords: &[usize],
    index: u32,
    base_record: &Value,
    base_prompt: &str,
    recipe: &ImageRecipe,
    base_model_slug: &str,
    base_model_sha256: Option<&str>,
) -> Result<GridCellPlan, Response> {
    let mut prompt = base_prompt.to_owned();
    let mut negative_prompt = recipe.negative_prompt.clone();
    let mut sampler = recipe.sampler;
    let mut steps = recipe.steps;
    let mut cfg_scale = recipe.cfg_scale;
    let mut seed = recipe.seed_base.wrapping_add(u64::from(index));
    let mut model_slug = base_model_slug.to_owned();
    let mut model_sha256 = base_model_sha256.map(str::to_owned);
    let mut preset_applied: Option<(&Preset, &str)> = None;
    let mut assignments = BTreeMap::new();
    let mut label_parts = Vec::with_capacity(axes.len());

    for (axis, &val_idx) in axes.iter().zip(coords) {
        let val = &axis.values[val_idx];
        assignments.insert(axis.kind.name().to_owned(), val.json_value());
        label_parts.push(format!("{}={}", axis.kind.name(), val.label_value()));
        match val {
            ResolvedAxisValue::Sampler { value, .. } => sampler = *value,
            ResolvedAxisValue::Steps(v) => steps = *v,
            ResolvedAxisValue::Cfg { value, .. } => cfg_scale = *value,
            ResolvedAxisValue::Seed(v) => seed = *v,
            ResolvedAxisValue::Model {
                slug,
                model_sha256: sha,
            } => {
                model_slug.clone_from(slug);
                model_sha256.clone_from(sha);
            }
            ResolvedAxisValue::Preset { preset, digest } => {
                preset_applied = Some((preset, digest.as_str()));
            }
            ResolvedAxisValue::Prompt(text) => prompt.clone_from(text),
        }
    }

    let preset = if let Some((preset, digest)) = preset_applied {
        let (composed_prompt, composed_neg) =
            compose_prompt(&prompt, negative_prompt.as_deref(), preset);
        prompt = composed_prompt;
        negative_prompt = composed_neg;
        Some(GridCellPreset {
            id: preset.id.clone(),
            version: preset.version,
            sha256: digest.to_owned(),
        })
    } else {
        None
    };

    if let Err((message, code)) = validate_prompt_safety(&prompt) {
        return Err(bad_request(message, code));
    }

    let preset_json = preset.as_ref().map(|p| {
        json!({
            "id": p.id,
            "version": p.version,
            "sha256": p.sha256,
        })
    });
    let cell_hash = canonical_hash(&json!({
        "base": base_record,
        "axes": &assignments,
        "preset": &preset_json,
        "model_slug": &model_slug,
        "model_sha256": &model_sha256,
    }));

    Ok(GridCellPlan {
        index,
        coordinates: coords.to_vec(),
        assignments,
        label: label_parts.join(","),
        prompt,
        negative_prompt,
        sampler,
        steps,
        cfg_scale,
        seed,
        model_slug,
        model_sha256,
        preset,
        cell_hash,
    })
}

#[allow(clippy::result_large_err)]
#[allow(clippy::too_many_lines)] // flat closed-axis dispatch; splitting hides validation order
fn resolve_axis_value(
    config: &AppConfig,
    catalog: &ModelCatalog,
    axis: GridAxisKind,
    raw: &GridAxisValue,
) -> Result<ResolvedAxisValue, Response> {
    match axis {
        GridAxisKind::Sampler => {
            let GridAxisValue::Text(name) = raw else {
                return Err(bad_request(
                    "grid axis \"sampler\" requires string values".to_owned(),
                    "invalid_grid_axis_value",
                ));
            };
            let trimmed = name.trim();
            let sampler = Sampler::parse(trimmed).ok_or_else(|| {
                bad_request(
                    format!(
                        "unknown sampler {trimmed:?} in grid axis: accepted values are {}",
                        honkbox_sd_core::SAMPLER_NAMES.join(", ")
                    ),
                    "unknown_sampler",
                )
            })?;
            Ok(ResolvedAxisValue::Sampler {
                raw: trimmed.to_owned(),
                value: sampler,
            })
        }
        GridAxisKind::Steps => {
            let GridAxisValue::Int(val) = raw else {
                return Err(bad_request(
                    "grid axis \"steps\" requires integer values".to_owned(),
                    "invalid_grid_axis_value",
                ));
            };
            let steps = u32::try_from(*val)
                .ok()
                .filter(|v| IMAGE_STEPS_RANGE.contains(v))
                .ok_or_else(|| {
                    bad_request(
                        format!(
                            "grid axis \"steps\" value {val} outside accepted range [1, 100]: rejected, not clamped"
                        ),
                        "invalid_steps",
                    )
                })?;
            Ok(ResolvedAxisValue::Steps(steps))
        }
        GridAxisKind::Cfg => {
            let cfg_f64 = match raw {
                GridAxisValue::Float(v) => *v,
                GridAxisValue::Int(v) => u16::try_from(*v).map_or(f64::INFINITY, f64::from),
                GridAxisValue::Text(_) => {
                    return Err(bad_request(
                        "grid axis \"cfg\" requires finite numeric values".to_owned(),
                        "invalid_grid_axis_value",
                    ));
                }
            };
            if !cfg_f64.is_finite() {
                return Err(bad_request(
                    "grid axis \"cfg\" requires finite numeric values".to_owned(),
                    "invalid_cfg_scale",
                ));
            }
            let cfg_f32 = f64_to_f32(cfg_f64);
            if !cfg_f32.is_finite() || !IMAGE_CFG_SCALE_RANGE.contains(&cfg_f32) {
                return Err(bad_request(
                    format!(
                        "grid axis \"cfg\" value {cfg_f64} outside accepted range [1.0, 30.0]: rejected, not clamped"
                    ),
                    "invalid_cfg_scale",
                ));
            }
            Ok(ResolvedAxisValue::Cfg {
                raw: cfg_f64,
                value: cfg_f32,
            })
        }
        GridAxisKind::Seed => {
            let GridAxisValue::Int(seed) = raw else {
                return Err(bad_request(
                    "grid axis \"seed\" requires unsigned integer values".to_owned(),
                    "invalid_grid_axis_value",
                ));
            };
            Ok(ResolvedAxisValue::Seed(*seed))
        }
        GridAxisKind::Model => {
            let GridAxisValue::Text(model) = raw else {
                return Err(bad_request(
                    "grid axis \"model\" requires string values".to_owned(),
                    "invalid_grid_axis_value",
                ));
            };
            let trimmed = model.trim();
            if trimmed.is_empty() {
                return Err(bad_request(
                    "grid axis \"model\" values must be non-empty".to_owned(),
                    "invalid_grid_axis_value",
                ));
            }
            let slug = resolve_sd_model(trimmed, catalog).ok_or_else(|| {
                super::openai_error_response(
                    StatusCode::NOT_FOUND,
                    format!(
                        "unknown model {trimmed:?} in grid axis: not an SD catalog slug or alias"
                    ),
                    Some("model_not_found"),
                )
            })?;
            if let Err(refusal) =
                crate::catalog::license_gate::gate(slug, catalog, crate::config::licenses())
            {
                return Err(super::openai_error_response(
                    LicenseRefusal::status(),
                    refusal.message(),
                    Some(refusal.code()),
                ));
            }
            let model_sha256 = resolve_model_entry(slug, catalog)
                .map(|entry| std::path::PathBuf::from(&entry.path))
                .as_deref()
                .and_then(crate::downloads::artifact_sha256);
            Ok(ResolvedAxisValue::Model {
                slug: slug.to_owned(),
                model_sha256,
            })
        }
        GridAxisKind::Preset => {
            let GridAxisValue::Text(preset_id) = raw else {
                return Err(bad_request(
                    "grid axis \"preset\" requires string values".to_owned(),
                    "invalid_grid_axis_value",
                ));
            };
            let trimmed = preset_id.trim();
            if trimmed.is_empty() {
                return Err(bad_request(
                    "grid axis \"preset\" values must be non-empty".to_owned(),
                    "invalid_grid_axis_value",
                ));
            }
            let preset = lookup_preset(config, trimmed)?;
            let digest = canonical_hash(&serde_json::to_value(&preset).unwrap_or(Value::Null));
            Ok(ResolvedAxisValue::Preset { preset, digest })
        }
        GridAxisKind::Prompt => {
            let GridAxisValue::Text(prompt) = raw else {
                return Err(bad_request(
                    "grid axis \"prompt\" requires string values".to_owned(),
                    "invalid_grid_axis_value",
                ));
            };
            let trimmed = prompt.trim();
            if trimmed.is_empty() {
                return Err(bad_request(
                    "grid axis \"prompt\" values must be non-empty".to_owned(),
                    "invalid_grid_axis_value",
                ));
            }
            if let Err((message, code)) = validate_prompt_safety(trimmed) {
                return Err(bad_request(message, code));
            }
            Ok(ResolvedAxisValue::Prompt(trimmed.to_owned()))
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

fn bad_request(message: String, code: &'static str) -> Response {
    super::openai_error_response(StatusCode::BAD_REQUEST, message, Some(code))
}

/// Per-cell provenance block embedded into each cell's PNG/JPEG/WebP record
/// and `final_XX.json` sidecar.
#[must_use]
pub(super) fn cell_metadata(cell: &GridCellPlan) -> Value {
    json!({
        "index": cell.index,
        "label": cell.label,
        "coordinates": cell.coordinates,
        "axes": cell.assignments,
        "cell_hash": cell.cell_hash,
        "preset": cell.preset.as_ref().map(|p| json!({
            "id": p.id,
            "version": p.version,
            "sha256": p.sha256,
        })),
        "model_slug": cell.model_slug,
        "model_sha256": cell.model_sha256,
    })
}

/// Contact-sheet provenance block embedded into BOTH `contact_sheet.json` and
/// the PNG `honkbox_generation_record` text chunk via `image_metadata::embed_record`.
#[must_use]
pub(super) fn sheet_metadata(
    plan: &GridSweepPlan,
    succeeded_artifacts: &BTreeMap<u32, String>,
    failures: &[ImageVariantFailure],
) -> Value {
    let failure_by_index: BTreeMap<u32, &ImageVariantFailure> = failures
        .iter()
        .map(|failure| (failure.index, failure))
        .collect();
    let cells: Vec<Value> = plan
        .cells
        .iter()
        .map(|cell| {
            let artifact = succeeded_artifacts.get(&cell.index);
            let failure = failure_by_index.get(&cell.index);
            let status = if artifact.is_some() {
                "ok"
            } else if failure.is_some() {
                "failed"
            } else {
                "skipped"
            };
            json!({
                "index": cell.index,
                "label": cell.label,
                "coordinates": cell.coordinates,
                "axes": cell.assignments,
                "cell_hash": cell.cell_hash,
                "preset": cell.preset.as_ref().map(|p| json!({
                    "id": p.id,
                    "version": p.version,
                    "sha256": p.sha256,
                })),
                "model_slug": cell.model_slug,
                "model_sha256": cell.model_sha256,
                "status": status,
                "artifact": artifact,
                "error": failure.map(|f| f.error.as_str()),
            })
        })
        .collect();
    json!({
        "axes": plan.axes,
        "total_cells": plan.cells.len(),
        "cells": cells,
    })
}
