//! Hardware-fit wire DTOs (`GET /v1/models/fit`, `GET /v1/models/{slug}/fit`).
//!
//! Mirror of the registry fit engine's verdict: advisory, deterministic, and
//! honest about what was measured. Enums are stable `snake_case` wire names;
//! no throughput (tok/s) field exists — the analysis never invents speed.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Fit verdict band (`fit_level` on the wire), best to worst.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelFitLevel {
    /// Fits the chosen budget with at least 15% headroom to spare.
    Perfect,
    /// Fits the chosen budget.
    Good,
    /// Fits only with strain (offload/split) or up to 15% over budget.
    Marginal,
    /// Exceeds every usable budget on this machine.
    TooTight,
    /// Not enough measured data to assert a band.
    Unknown,
}

/// Recommended execution mode (`run_mode` on the wire).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelRunMode {
    /// Fully resident in accelerator memory with headroom.
    Gpu,
    /// `MoE`: hot layers + KV in VRAM, expert weights served from RAM.
    MoeOffload,
    /// Partial VRAM residency plus RAM (split inference).
    CpuGpu,
    /// CPU/RAM only (no usable GPU, or weights exceed VRAM but fit RAM).
    Cpu,
    /// No usable memory budget could be asserted.
    Unknown,
}

/// How grounded the verdict is (`confidence` on the wire).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelFitConfidence {
    /// Binding budgets were directly measured (VRAM and/or available RAM).
    Measured,
    /// Binding budget derived conservatively from reported totals, or a
    /// positively GPU-less machine estimated from RAM alone.
    Estimated,
    /// A load-bearing quantity (e.g. the GPU) was undetectable.
    Unknown,
}

/// Detected accelerator family; `Unknown` never asserts CPU-only absence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum AcceleratorKind {
    /// NVIDIA `CUDA`.
    Cuda,
    /// AMD `ROCm`/HIP.
    Rocm,
    /// Apple Metal (unified memory).
    Metal,
    /// Vulkan-class accelerator (operator override).
    Vulkan,
    /// Positively no discrete GPU (operator override only).
    CpuOnly,
    /// Nothing positively detected.
    Unknown,
}

/// The machine the fit was computed against (`profile` on the catalog).
/// Every optionality is honest — `null` means "not detectable", never `0`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct MachineHardwareProfile {
    /// Total physical RAM in bytes; `null` when unmeasurable.
    pub total_ram_bytes: Option<u64>,
    /// Currently available RAM in bytes; `null` when unreported.
    pub available_ram_bytes: Option<u64>,
    /// Dedicated accelerator memory in bytes; `null` unless positively
    /// detected — never an invented number.
    pub vram_bytes: Option<u64>,
    /// Logical CPU count; `null` when unavailable.
    pub cpu_cores: Option<u32>,
    /// CPU architecture (`x86_64`, `aarch64`, …).
    pub cpu_arch: String,
    /// Detected accelerator family.
    pub accelerator: AcceleratorKind,
    /// `true` when CPU and GPU share one memory pool (Apple silicon).
    pub unified_memory: bool,
}

/// Deterministic fit verdict for one model (`GET /v1/models/{slug}/fit`,
/// one row of `GET /v1/models/fit`). `assumptions` names every heuristic
/// the verdict rests on; `recommended_*` are `null` unless the model's own
/// metadata supports a deterministic recommendation (the reason lives in
/// `reasons`). No throughput/latency field: the analysis never invents speed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ModelFitReport {
    /// Registry slug analyzed.
    pub slug: String,
    /// Verdict band.
    pub fit_level: ModelFitLevel,
    /// Recommended execution mode.
    pub run_mode: ModelRunMode,
    /// How grounded the verdict is.
    pub confidence: ModelFitConfidence,
    /// Estimated resident bytes (weights + documented overhead share).
    pub required_bytes: u64,
    /// Budget the verdict band was computed against; `null` when no budget
    /// could be asserted (split modes: the combined pool).
    pub available_bytes: Option<u64>,
    /// Usable accelerator budget; `null` when no GPU budget is asserted.
    pub vram_budget_bytes: Option<u64>,
    /// Usable RAM budget; `null` when RAM was never reported.
    pub ram_budget_bytes: Option<u64>,
    /// Lower-rung quant to try; `null` unless the header names a known quant
    /// and the stepped size deterministically fits the binding budget.
    pub recommended_quant: Option<String>,
    /// Halved context to try; `null` unless the header carries a training
    /// context and the halved one deterministically fits.
    pub recommended_context: Option<u64>,
    /// Every heuristic the verdict rests on, in words.
    pub assumptions: Vec<String>,
    /// Why recommendations were withheld, and what drove the band.
    pub reasons: Vec<String>,
}

/// Whole-catalog fit report (`GET /v1/models/fit`): the detected machine
/// plus one report per catalog entry, sorted like the catalog snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ModelFitCatalog {
    /// The machine the reports were computed against.
    pub profile: MachineHardwareProfile,
    /// One report per discovered model.
    pub models: Vec<ModelFitReport>,
}
