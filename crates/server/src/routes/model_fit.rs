//! Read-only hardware-fit routes (`FEAT-model-hardware-fit-analysis`):
//! `GET /v1/models/fit` and `GET /v1/models/{slug}/fit`. Pure local
//! estimation over the shared catalog snapshot + the detected machine
//! profile: zero network, zero GPU probing, advisory output only.

use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::openai_constraints::json_response;
use honkbox_api_types::{
    AcceleratorKind as WireAccelerator, MachineHardwareProfile, ModelFitCatalog,
    ModelFitConfidence as WireConfidence, ModelFitLevel as WireLevel, ModelFitReport,
    ModelRunMode as WireRunMode, OpenAiError,
};
use honkbox_registry::{
    AcceleratorKind, FitConfidence, FitLevel, ModelFitInput, RunMode, analyze_fit,
    detect_local_machine_profile,
};

/// `GET /v1/models/fit`: the detected machine profile plus a fit report for
/// every entry in the shared catalog snapshot.
#[utoipa::path(
    get,
    path = "/v1/models/fit",
    responses(
        (status = 200, description = "Machine profile + fit report per catalog model", body = ModelFitCatalog),
    )
)]
pub(crate) async fn get_models_fit(config: AppConfig) -> Response {
    let catalog = config.catalog_snapshot();
    let profile = detect_local_machine_profile();
    let models = catalog
        .data
        .iter()
        .map(|entry| fit_report_for_entry(&profile, entry))
        .collect();
    json_response(
        StatusCode::OK,
        &ModelFitCatalog {
            profile: wire_profile(&profile),
            models,
        },
    )
}

/// `GET /v1/models/{slug}/fit`: one fit report, resolved by operator alias
/// or registry slug like every other model route; an unknown name is a
/// named 404 (`model_not_found`).
#[utoipa::path(
    get,
    path = "/v1/models/{slug}/fit",
    params(("slug" = String, Path, description = "Operator alias or registry slug")),
    responses(
        (status = 200, description = "Fit report for one model", body = ModelFitReport),
        (status = 404, description = "Unknown slug or alias", body = OpenAiError),
    )
)]
pub(crate) async fn get_model_fit(config: AppConfig, model: String) -> Response {
    let catalog = config.catalog_snapshot();
    let Some(entry) = catalog.data.iter().find(|entry| entry.matches_name(&model)) else {
        return super::openai_error_response(
            StatusCode::NOT_FOUND,
            format!("unknown model {model:?}: not a catalog slug or alias (see GET /v1/models)"),
            Some("model_not_found"),
        );
    };
    let profile = detect_local_machine_profile();
    json_response(StatusCode::OK, fit_report_for_entry(&profile, entry))
}

/// Analyze one catalog entry: quantization comes from a fresh GGUF header
/// probe (the wire snapshot omits the quant label), the `MoE` signal from the
/// architecture id; absent headers leave both unset rather than guessed.
fn fit_report_for_entry(
    profile: &honkbox_registry::MachineProfile,
    entry: &honkbox_api_types::ModelCatalogEntry,
) -> ModelFitReport {
    let architecture = entry.metadata.as_ref().and_then(|meta| match meta {
        honkbox_api_types::ModelMetadata::Gguf(gguf) => gguf.architecture.clone(),
        honkbox_api_types::ModelMetadata::Safetensors(_)
        | honkbox_api_types::ModelMetadata::Unreadable(_) => None,
    });
    let context_length = entry.metadata.as_ref().and_then(|meta| match meta {
        honkbox_api_types::ModelMetadata::Gguf(gguf) => gguf.context_length,
        honkbox_api_types::ModelMetadata::Safetensors(_)
        | honkbox_api_types::ModelMetadata::Unreadable(_) => None,
    });
    let quantization =
        honkbox_registry::probe_quant_label(std::path::Path::new(&entry.path)).map(str::to_owned);
    let input = ModelFitInput {
        slug: entry.slug.clone(),
        kind: serde_json::to_value(entry.kind)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_else(|| "unknown".to_owned()),
        bytes: entry.bytes,
        is_moe: ModelFitInput::moe_from_architecture(architecture.as_deref()),
        architecture,
        quantization,
        context_length,
        parameter_count_hint: None,
        split_parts: u32::try_from(entry.components.len())
            .unwrap_or(u32::MAX)
            .max(1),
    };
    wire_report(&analyze_fit(profile, &input))
}

/// Registry verdict -> wire DTO (additive mapping, one arm per variant).
fn wire_report(report: &honkbox_registry::FitReport) -> ModelFitReport {
    ModelFitReport {
        slug: report.slug.clone(),
        fit_level: wire_level(report.fit_level),
        run_mode: wire_run_mode(report.run_mode),
        confidence: wire_confidence(report.confidence),
        required_bytes: report.required_bytes,
        available_bytes: report.available_bytes,
        vram_budget_bytes: report.vram_budget_bytes,
        ram_budget_bytes: report.ram_budget_bytes,
        recommended_quant: report.recommended_quant.clone(),
        recommended_context: report.recommended_context,
        assumptions: report.assumptions.clone(),
        reasons: report.reasons.clone(),
    }
}

/// Registry machine profile -> wire DTO.
fn wire_profile(profile: &honkbox_registry::MachineProfile) -> MachineHardwareProfile {
    MachineHardwareProfile {
        total_ram_bytes: profile.total_ram_bytes,
        available_ram_bytes: profile.available_ram_bytes,
        vram_bytes: profile.vram_bytes,
        cpu_cores: profile.cpu_cores,
        cpu_arch: profile.cpu_arch.clone(),
        accelerator: wire_accelerator(profile.accelerator),
        unified_memory: profile.unified_memory,
    }
}

/// Verdict band enum mapping.
fn wire_level(level: FitLevel) -> WireLevel {
    match level {
        FitLevel::Perfect => WireLevel::Perfect,
        FitLevel::Good => WireLevel::Good,
        FitLevel::Marginal => WireLevel::Marginal,
        FitLevel::TooTight => WireLevel::TooTight,
        FitLevel::Unknown => WireLevel::Unknown,
    }
}

/// Run-mode enum mapping.
fn wire_run_mode(mode: RunMode) -> WireRunMode {
    match mode {
        RunMode::Gpu => WireRunMode::Gpu,
        RunMode::MoeOffload => WireRunMode::MoeOffload,
        RunMode::CpuGpu => WireRunMode::CpuGpu,
        RunMode::Cpu => WireRunMode::Cpu,
        RunMode::Unknown => WireRunMode::Unknown,
    }
}

/// Confidence enum mapping.
fn wire_confidence(confidence: FitConfidence) -> WireConfidence {
    match confidence {
        FitConfidence::Measured => WireConfidence::Measured,
        FitConfidence::Estimated => WireConfidence::Estimated,
        FitConfidence::Unknown => WireConfidence::Unknown,
    }
}

/// Accelerator enum mapping.
fn wire_accelerator(kind: AcceleratorKind) -> WireAccelerator {
    match kind {
        AcceleratorKind::Cuda => WireAccelerator::Cuda,
        AcceleratorKind::Rocm => WireAccelerator::Rocm,
        AcceleratorKind::Metal => WireAccelerator::Metal,
        AcceleratorKind::Vulkan => WireAccelerator::Vulkan,
        AcceleratorKind::CpuOnly => WireAccelerator::CpuOnly,
        AcceleratorKind::Unknown => WireAccelerator::Unknown,
    }
}
